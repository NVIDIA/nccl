/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "gin.h"
#include "param.h"
#include "graph.h"
#include "transport.h"
#include "register_inline.h"
#include "gin/gin_host.h"
#include "gin/gin_host_proxy.h"
#include "dev_runtime.h"
#include "compiler.h"
#include <cmath>

extern int64_t ncclParamDmaBufEnable();
extern ncclResult_t getDmaBufFd(void* addr, size_t length, int* fd, bool forceNonDataDirect = false);

NCCL_PARAM(GinEnable, "GIN_ENABLE", 1);

// Backend version compatibility. Index: backend version. Value: min compatible NCCL version
const int proxyBackendMinVersions[] = {0, NCCL_VERSION(2, 30, 3), NCCL_VERSION(2, 30, 5), NCCL_VERSION(2, 32, 0)};
const int gdakiBackendMinVersions[] = {0, NCCL_VERSION(2, 30, 3), NCCL_VERSION(2, 30, 5), NCCL_VERSION(2, 33, 0)};
const int gpiBackendMinVersions[] = {0, NCCL_VERSION(2, 30, 5)};
constexpr int efaGdaBackendMinVersions[] = {0, NCCL_VERSION(2, 31, 0), NCCL_VERSION(2, 32, 0)};
const int mrcBackendMinVersions[] = {0, NCCL_VERSION(2, 32, 6)};

ncclResult_t ncclGetGinType(struct ncclComm* comm, ncclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) return ncclInternalError;

  *ginType =
    comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL ? NCCL_GIN_TYPE_NONE : comm->ginState.backends[0].ginType;
  return ncclSuccess;
}

ncclResult_t ncclGetRailedGinType(struct ncclComm* comm, ncclGinType_t* ginType) {
  if (comm == nullptr || ginType == nullptr) return ncclInternalError;

  *ginType =
    comm->globalGinSupport == NCCL_GIN_CONNECTION_NONE ? NCCL_GIN_TYPE_NONE : comm->ginState.backends[0].ginType;
  return ncclSuccess;
}

static void ginProgressWriteLock(struct ncclGinState* ginState) {
  // This logic assumes just 1 writer. That's okay for this use case.
  ginState->writePending.store(true);
  ginState->devCommRwMutex.lock();
}

static void ginProgressWriteUnlock(struct ncclGinState* ginState) {
  ginState->devCommRwMutex.unlock();
  ginState->writePending.store(false);
}

// Per-thread progress worker. Thread t owns GIN connections t, t+proxyNthreads, t+2*proxyNthreads, ...
// across all devComms.
void* ncclGinProgress(struct ncclGinState* ginState, int threadIdx) {
  if (ncclOsCpuCount(ginState->cpuAffinity)) {
    ncclOsSetAffinity(ginState->cpuAffinity);
  }
  while (1) {
    if (ginState->proxyThreadStopSignal.load()) return NULL;
    // Back off while the main thread needs to modify the devComms list.
    if (ginState->writePending.load()) {
      std::this_thread::yield();
      continue;
    }
    {
      std::shared_lock<std::shared_timed_mutex> rlock(ginState->devCommRwMutex);
      struct ncclGinStateDevComm* dc = ginState->devComms;
      while (dc) {
        struct ncclGinBackendState* backend = &ginState->backends[dc->backendIndex];
        for (int commIdx = threadIdx; commIdx < backend->ginCommCount; commIdx += ginState->proxyNthreads) {
          if (dc->devHandles[commIdx]->needsProxyProgress) {
            ncclResult_t ret = backend->ncclGin->ginProgress(dc->ginCtx[commIdx]);
            if (ret != ncclSuccess) {
              COMPILER_ATOMIC_STORE(&ginState->asyncResult, ret, std::memory_order_release);
              INFO_LOC(NCCL_ALL, "-> %d [GIN Progress Thread %d]", ret, threadIdx);
              return NULL;
            }
          }
        }
        dc = dc->next;
      }
    }
    std::this_thread::yield();
  }
}

NCCL_PARAM(GinNconnections, "GIN_NCONNECTIONS", -2);
NCCL_PARAM(GinProxyNthreads, "GIN_PROXY_NTHREADS", 1);

ncclResult_t ncclGinConnectOnce(struct ncclComm* comm) {
  ncclTeam_t ginTeam;
  struct ncclGinState* ginState = &comm->ginState;

  if (ginState->connected) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  if (ncclParamGinEnable() == 0) {
    WARN("GIN is disabled.");
    return ncclInternalError;
  }

  if (!ginState->supported) {
    WARN("GIN not supported.");
    return ncclInvalidUsage;
  }

  ginState->ginConnectionType = comm->globalGinSupport;

  if (!comm->symmetricSupport) {
    WARN("Communicator does not support symmetric memory!");
    return ncclInternalError;
  }

  int nLocalGinDevs;
  int localGinDevs[NCCL_TOPO_MAX_NODES];
  NCCLCHECK(ncclTopoGetLocalGinDevs(comm, localGinDevs, &nLocalGinDevs));
  if (nLocalGinDevs > NCCL_GIN_MAX_CONNECTIONS) {
    ATTN("Found %d local devices, but GIN supports at most %d connections. Using the first %d connections.",
         nLocalGinDevs, NCCL_GIN_MAX_CONNECTIONS, NCCL_GIN_MAX_CONNECTIONS);
  }

  void** handles = NULL;
  char* allHandles = NULL;
  void** listenComms = NULL;
  int ndev = 0;
  struct ncclGinBackendState* backend = NULL;
  int* ginCommCountHandles = NULL;
  char myHandles[NCCL_GIN_MAX_ACTIVE_BACKENDS * NCCL_GIN_MAX_CONNECTIONS * NCCL_NET_HANDLE_MAXSIZE];
  char devNames[NCCL_GIN_MAX_ACTIVE_BACKENDS][1024];
  int nSlots = 0, totalSlots = 0;

  NCCLCHECKGOTO(ncclCalloc(&listenComms, ginState->numActiveBackends * NCCL_GIN_MAX_CONNECTIONS), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ginCommCountHandles, comm->nRanks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&handles, comm->nRanks), ret, fail);

  // Connect the maximum supported connection type. Any future devComm may request
  // up to this connection type.
  ginTeam = ncclTeamWorld(comm);
  if (ginState->ginConnectionType != NCCL_GIN_CONNECTION_FULL) {
    ginTeam = {
      .nRanks = comm->nRanks / comm->contiguousRanksPerHost,
      .rank = comm->rank / comm->contiguousRanksPerHost,
      .stride = comm->contiguousRanksPerHost,
    };
  }

  for (int backendIdx = 0; backendIdx < ginState->numActiveBackends; backendIdx++) {
    backend = &ginState->backends[backendIdx];

    NCCLCHECKGOTO(backend->ncclGin->devices(&ndev), ret, fail);
    if (ndev <= 0) {
      WARN("No GIN-capable devices found.");
      ret = ncclInternalError;
      goto fail;
    }

    backend->ginCommCount = nLocalGinDevs;

    // Resolve the number of GIN progress threads. Default 1; Max NCCL_GIN_MAX_CONNECTIONS.
    ginState->proxyNthreads = 1;
    if (ncclParamGinProxyNthreads() > 1) ginState->proxyNthreads = ncclParamGinProxyNthreads();
    ginState->proxyNthreads = std::min<int>(NCCL_GIN_MAX_CONNECTIONS, ginState->proxyNthreads);

    if (ncclParamGinNconnections() != -2) backend->ginCommCount = ncclParamGinNconnections();
    backend->ginCommCount = std::min<int>(NCCL_GIN_MAX_CONNECTIONS, backend->ginCommCount);
    // Ensure ginCommCount >= proxyNthreads before AllGather.
    if (backend->ginCommCount < ginState->proxyNthreads) {
      backend->ginCommCount = ginState->proxyNthreads;
      INFO(NCCL_INIT, "GIN: increased ginCommCount to %d to match GIN_PROXY_NTHREADS", backend->ginCommCount);
    }

    ginCommCountHandles[comm->rank] = backend->ginCommCount;
    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, ginCommCountHandles, sizeof(int)), ret, fail);
    for (int r = 0; r < comm->nRanks; r++) {
      backend->ginCommCount = std::min(backend->ginCommCount, ginCommCountHandles[r]);
    }
    // After cross-rank min, proxyNthreads may exceed ginCommCount if ranks disagree
    // on NCCL_GIN_PROXY_NTHREADS (atypical — env vars are normally uniform across a job).
    // Extra threads simply idle in the stride loop; no correctness issue.

    // At most NCCL_GIN_MAX_CONNECTIONS (4) entries
    // bounded snprintf truncates oversized names without overflowing.
    devNames[backendIdx][0] = '\0';
    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      NCCLCHECKGOTO(backend->ncclGin->listen(backend->ginInstance, localGinDevs[commIdx % nLocalGinDevs],
                                             myHandles + NCCL_NET_HANDLE_MAXSIZE * (nSlots + commIdx),
                                             &listenComms[backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx]),
                    ret, fail);

      NCCLCHECKGOTO(backend->ncclGin->getProperties(localGinDevs[commIdx % nLocalGinDevs], backend->ginProps + commIdx),
                    ret, fail);

      // Topo logic queries backend 0 and assumes the device set and ordering is consistent across backends. Log if this is not true.
      if (backendIdx && commIdx < ginState->backends[0].ginCommCount &&
          (backend->ginProps[commIdx].guid != ginState->backends[0].ginProps[commIdx].guid ||
           backend->ginProps[commIdx].port != ginState->backends[0].ginProps[commIdx].port)) {
        ATTN("GIN: backend %s device order differs from backend %s at local index %d."
             "This may cause performance degredation. Please report this to the NCCL developers.",
             backend->ncclGin->name, ginState->backends[0].ncclGin->name, commIdx);
      }

      snprintf(devNames[backendIdx] + strlen(devNames[backendIdx]),
               sizeof(devNames[backendIdx]) - strlen(devNames[backendIdx]), " [%d]%s",
               localGinDevs[commIdx % nLocalGinDevs], backend->ginProps[commIdx].name);
    }
    nSlots += backend->ginCommCount;
  }

  // Exchange the handles of all backends and connections with a single AllGather.
  NCCLCHECKGOTO(ncclCalloc(&allHandles, (size_t)comm->nRanks * nSlots * NCCL_NET_HANDLE_MAXSIZE), ret, fail);
  memcpy(allHandles + (size_t)NCCL_NET_HANDLE_MAXSIZE * nSlots * comm->rank, myHandles,
         (size_t)NCCL_NET_HANDLE_MAXSIZE * nSlots);
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, NCCL_NET_HANDLE_MAXSIZE * nSlots), ret, fail);

  totalSlots = nSlots;
  nSlots = 0;
  for (int backendIdx = 0; backendIdx < ginState->numActiveBackends; backendIdx++) {
    backend = &ginState->backends[backendIdx];

    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      void*& listenComm = listenComms[backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx];
      for (int r = 0; r < ginTeam.nRanks; r++) {
        int worldRank = ncclTeamRankToWorld(comm, ginTeam, r);
        handles[r] = allHandles + NCCL_NET_HANDLE_MAXSIZE * (worldRank * totalSlots + nSlots + commIdx);
      }

      NCCLCHECKGOTO(backend->ncclGin->connect(backend->ginInstance, handles, ginTeam.nRanks, ginTeam.rank, listenComm,
                                              backend->ginComms + commIdx, comm->abortFlag),
                    ret, fail);

      NCCLCHECKGOTO(backend->ncclGin->closeListen(listenComm), ret, fail);
      listenComm = NULL;
    }
    nSlots += backend->ginCommCount;
    INFO(NCCL_INIT, "GIN: backend %s using %d connections on devices%s", backend->ncclGin->name, backend->ginCommCount,
         devNames[backendIdx]);
  }

exit:
  free(handles);
  free(allHandles);
  free(ginCommCountHandles);
  free(listenComms);
  if (ret == ncclSuccess) ginState->connected = true;
  return ret;
fail:
  for (int backendIdx = 0; backendIdx < ginState->numActiveBackends; backendIdx++) {
    backend = &ginState->backends[backendIdx];

    for (int commIdx = 0; commIdx < NCCL_GIN_MAX_CONNECTIONS; commIdx++) {
      void*& listenComm = listenComms[backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx];
      if (listenComm != NULL) {
        NCCLCHECKIGNORE(backend->ncclGin->closeListen(listenComm), ret);
      }
    }

    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      if (backend->ginComms[commIdx] != NULL) {
        NCCLCHECKIGNORE(backend->ncclGin->closeColl(backend->ginComms[commIdx]), ret);
        backend->ginComms[commIdx] = NULL;
      }
    }
  }
  goto exit;
}

ncclResult_t ncclGinValidateSignalRequest(struct ncclDevCommRequirements const* reqs,
                                          struct ncclGinBackendState* backend) {
  if (reqs->ginStrongSignalsRequired && !backend->supportsStrongSignals) {
    WARN("GIN strong signals are required, but the GIN plugin does not support them.");
    return ncclInvalidUsage;
  }

  if (reqs->ginVaSignalsRequired && !backend->supportsVASignals) {
    WARN("GIN VA signals are required, but the GIN plugin does not support them.");
    return ncclInvalidUsage;
  }

  return ncclSuccess;
}

static ncclResult_t ginValidateSpecializations(struct ncclDevCommRequirements const* reqs) {
  const int invalidSpecializationMask = ~(NCCL_GIN_SPECIALIZATION_FAST_SUBMISSION);
  if (reqs->ginSpecializations & invalidSpecializationMask) {
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

// Sizes NCCL's own barrier requirements for `backend`, then assigns every requirement its first signal id.
static ncclResult_t ginAssignSignals(struct ncclComm* comm, struct ncclDevCommRequirements const* reqs,
                                     struct ncclDevResourceRequirements* resReqs,
                                     struct ncclGinBarrierReq const* barrierReqs, int nBarrierReqs,
                                     struct ncclGinBackendState const* backend,
                                     struct ncclDevCommCompat const* devCompat, int* outSignalCount) {
  for (int i = 0; i < nBarrierReqs; i++) {
    NCCLCHECK(ncclGinBarrierSizeRequirement(comm, backend, devCompat, &barrierReqs[i]));
  }
  int total = reqs->ginSignalCount;
  for (struct ncclDevResourceRequirements* rr = resReqs; rr != nullptr; rr = rr->next) {
    if (rr->outGinSignalStart != nullptr) *rr->outGinSignalStart = total;
    total += rr->ginSignalCount;
  }
  *outSignalCount = total;
  return ncclSuccess;
}

static ncclResult_t ginDevCommSetupWithBackend(
  struct ncclComm* comm, struct ncclDevCommRequirements const* reqs, struct ncclDevResourceRequirements* resReqs,
  struct ncclGinBarrierReq const* barrierReqs, int nBarrierReqs, struct ncclDevComm* devComm,
  uint32_t deviceCodeVersion, struct ncclDevCommCompat const* devCompat, struct ncclGinBackendState* backend) {
  ncclGinConfig_t ginConfig;
  struct ncclGinState* ginState = &comm->ginState;

  const int* backendVersionArray;
  int nVersions;
  switch (backend->ginType) {
  case NCCL_GIN_TYPE_PROXY:
    backendVersionArray = proxyBackendMinVersions;
    nVersions = sizeof(proxyBackendMinVersions) / sizeof(int);
    break;
  case NCCL_GIN_TYPE_GDAKI:
    backendVersionArray = gdakiBackendMinVersions;
    nVersions = sizeof(gdakiBackendMinVersions) / sizeof(int);
    break;
  case NCCL_GIN_TYPE_GPI:
    backendVersionArray = gpiBackendMinVersions;
    nVersions = sizeof(gpiBackendMinVersions) / sizeof(int);
    break;
  case NCCL_GIN_TYPE_EFA_GDA:
    backendVersionArray = efaGdaBackendMinVersions;
    nVersions = sizeof(efaGdaBackendMinVersions) / sizeof(int);
    break;
  case NCCL_GIN_TYPE_MRC_GDA:
    backendVersionArray = mrcBackendMinVersions;
    nVersions = sizeof(mrcBackendMinVersions) / sizeof(int);
    break;
  default:
    WARN("Cannot get backend version for unsupported GIN type %d", backend->ginType);
    return ncclInternalError;
  }

  int backendVersion = 0;
  for (int i = 0; i < nVersions; i++) {
    if (deviceCodeVersion < backendVersionArray[i]) break;
    backendVersion = i;
  }

  // Must precede createContext, which allocates the signal table.
  int ginSignalCount = 0;
  NCCLCHECK(ginAssignSignals(comm, reqs, resReqs, barrierReqs, nBarrierReqs, backend, devCompat, &ginSignalCount));
  INFO(NCCL_INIT, "devCommCreate: GIN backend type %d: %d signals (%d requested at id 0), %d counters",
       backend->ginType, ginSignalCount, reqs->ginSignalCount, reqs->ginCounterCount);

  devComm->backendIndex = (uint8_t)(backend - ginState->backends);
  devComm->ginSignalCount = ginSignalCount;
  devComm->ginCounterCount = reqs->ginCounterCount;
  // Legacy signals default to what is specified in DevCommRequirements
  devComm->ginStrongLegacySignals = reqs->ginStrongSignalsRequired;

  // Allocate contexts
  int nContextsTotal = reqs->ginContextCount;
  devComm->ginConnectionCount = backend->ginCommCount;
  if (!reqs->ginExclusiveContexts) {
    // TODO: check if a shared devComm in the list could match our requirements.
  }

  nContextsTotal = ROUNDUP(nContextsTotal, backend->ginCommCount);
  devComm->ginContextCount = nContextsTotal;
  int nContextsPerComm = nContextsTotal / backend->ginCommCount;
  INFO(NCCL_INIT,
       "devCommCreate: creating %d contexts: %d GIN connections with %d contexts each (%d contexts total requested)",
       nContextsTotal, backend->ginCommCount, nContextsPerComm, reqs->ginContextCount);

  ncclResult_t ret = ncclSuccess;
  bool needsProxyProgress = false;
  int* peerArray = nullptr;
  int peerArrayCount = 0;
  int connectedStride = comm->ginState.ginConnectionType == NCCL_GIN_CONNECTION_FULL ? 1 : comm->contiguousRanksPerHost;

  struct ncclGinStateDevComm* ginStateDevComm = NULL;
  NCCLCHECKGOTO(ncclCalloc(&ginStateDevComm, 1), ret, end);
  ginStateDevComm->contextCount = nContextsTotal;
  ginStateDevComm->backendIndex = (int)(backend - ginState->backends);

  if (reqs->ginConnectionType == NCCL_GIN_CONNECTION_CUSTOM_ARRAY) {
    INFO(NCCL_INIT, "GIN: NCCL_GIN_CONNECTION_CUSTOM_ARRAY connecting to %d peer(s)", reqs->ginCustomArrayCount);

    if (connectedStride == 1) {
      NCCLCHECKGOTO(ncclCalloc(&peerArray, reqs->ginCustomArrayCount), ret, end);
      if (reqs->ginCustomArrayCount > 0) {
        memcpy(peerArray, reqs->ginCustomArray, reqs->ginCustomArrayCount * sizeof(int));
      }
      peerArrayCount = reqs->ginCustomArrayCount;
    } else {
      // Cluster only supports RAIL connectivity. Validate and translate to connectedStride indexing.
      NCCLCHECKGOTO(ncclCalloc(&peerArray, reqs->ginCustomArrayCount), ret, end);
      for (int i = 0; i < reqs->ginCustomArrayCount; i++) {
        int peer = reqs->ginCustomArray[i];
        if ((peer % connectedStride) != (comm->rank % connectedStride)) {
          WARN("Cannot create DevComm with requested connectivity: requested peer %d is not reachable (connections "
               "must be within stride %d)",
               peer, connectedStride);
          ret = ncclInvalidUsage;
          goto end;
        }
        peerArray[peerArrayCount++] = peer / connectedStride;
      }
    }
    // -1 is valid; ginContextStride is only used for barriers, which are not supported by
    // NCCL_GIN_CONNECTION_CUSTOM_ARRAY.
    devComm->ginContextStride = -1;
  } else {
    int requestedStride = 1;
    if (reqs->ginConnectionType == NCCL_GIN_CONNECTION_CUSTOM_STRIDE) {
      requestedStride = reqs->ginCustomStride;
    } else if (reqs->ginConnectionType == NCCL_GIN_CONNECTION_RAIL) {
      requestedStride = ncclTeamRail(comm).stride;
    }

    if (requestedStride == 0) {
      WARN("Cannot create DevComm with a GIN rank stride of 0. To disable GIN, set reqs->ginConnectionType to "
           "NCCL_GIN_CONNECTION_NONE.");
      ret = ncclInvalidUsage;
      goto end;
    }
    if (requestedStride > ncclTeamRail(comm).stride) {
      // Hierarchical barriers assume GIN is at least RAIL connected.
      WARN("Cannot create DevComm with a GIN rank stride %d greater than the rail team stride %d", requestedStride,
           ncclTeamRail(comm).stride);
      ret = ncclInvalidUsage;
      goto end;
    }
    if (requestedStride % connectedStride != 0) {
      WARN("Cannot create DevComm with the requested GIN rank stride %d, this comm only supports strides that are "
           "multiples of %d",
           requestedStride, connectedStride);
      ret = ncclInvalidUsage;
      goto end;
    }

    if (requestedStride <= 0 || comm->nRanks % requestedStride != 0) {
      WARN("invalid rank stride %d for nranks %d", requestedStride, comm->nRanks);
      ret = ncclInvalidUsage;
      goto end;
    }

    devComm->ginContextStride = requestedStride;

    int nPeers = comm->nRanks / requestedStride;
    NCCLCHECKGOTO(ncclCalloc(&peerArray, nPeers), ret, end);
    for (int i = 0; i < nPeers; i++) {
      int peer = (comm->rank + i * requestedStride) % comm->nRanks;
      peerArray[peerArrayCount++] = peer / connectedStride;
    }
  }
  devComm->ginConnectionStride = connectedStride;
  devComm->ginConnectionStride_rcp32 = idivRcp32(connectedStride);
  qsort(peerArray, peerArrayCount, sizeof(int), compareInts);
  for (int i = 0; i < peerArrayCount; i++) {
    if (peerArray[i] < 0 || peerArray[i] >= DIVUP(comm->nRanks, connectedStride) ||
        (i > 0 && peerArray[i] == peerArray[i - 1])) {
      WARN("Cannot create DevComm with requested connectivity: ginCustomArray must list distinct ranks in [0, %d)",
           comm->nRanks);
      ret = ncclInvalidUsage;
      goto end;
    }
  }

  ginConfig = {
    ginSignalCount,
    reqs->ginCounterCount,
    nContextsPerComm,
    reqs->ginQueueDepth,
    reqs->ginTrafficClass != NCCL_CONFIG_UNDEF_INT ? reqs->ginTrafficClass : comm->config.trafficClass,
    backendVersion,
    peerArray,
    peerArrayCount,
    reqs->ginSpecializations,
    reqs->ginSmallSignalsRequired,
    reqs->ginMulticastRequired,
  };

  for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
    NCCLCHECKGOTO(backend->ncclGin->createContext(backend->ginComms[commIdx], &ginConfig,
                                                  &ginStateDevComm->ginCtx[commIdx],
                                                  &ginStateDevComm->devHandles[commIdx]),
                  ret, end);
    if (ginStateDevComm->ginCtx[commIdx] == NULL || ginStateDevComm->devHandles[commIdx] == NULL ||
        ginStateDevComm->devHandles[commIdx]->handle == NULL) {
      WARN("GIN plugin %s returned invalid context for connection %d: ginCtx=%p devHandle=%p handle=%p",
           backend->ncclGin->name, commIdx, ginStateDevComm->ginCtx[commIdx], ginStateDevComm->devHandles[commIdx],
           ginStateDevComm->devHandles[commIdx] ? ginStateDevComm->devHandles[commIdx]->handle : NULL);
      ret = ncclInternalError;
      goto end;
    }
    devComm->ginNetDeviceTypes[commIdx] = ginStateDevComm->devHandles[commIdx]->netDeviceType;
    devComm->ginHandles[commIdx] = ginStateDevComm->devHandles[commIdx]->handle;
    if (ginStateDevComm->devHandles[commIdx]->needsProxyProgress) needsProxyProgress = true;
  }

  // Add devComm and (re)start progress threads as needed.
  {
    bool needsStart = needsProxyProgress && !ginState->proxyThreadsCreated;

    // Start the progress threads before linking the devComm, so that a failed thread creation leaves nothing in
    // the list for the threads already running and the error path can free the devComm.
    if (needsStart) {
      ginState->cpuAffinity = comm->cpuAffinity;
      ginState->proxyThreadsCreated = true;
      for (int t = 0; t < ginState->proxyNthreads; t++) {
        STDTHREADCREATE_GOTO(ginState->thread[t], ncclGinProgress, ret, failThreads, ginState, t);
        ncclSetThreadName(ginState->thread[t], "NCCL GIN P%d-%d", comm->cudaDev, t);
      }
    }

    if (ginState->proxyThreadsCreated) ginProgressWriteLock(ginState);
    struct ncclGinStateDevComm* last = ginState->devComms;
    if (last) {
      while (last->next) last = last->next;
      last->next = ginStateDevComm;
    } else {
      ginState->devComms = ginStateDevComm;
    }
    if (ginState->proxyThreadsCreated) ginProgressWriteUnlock(ginState);
  }

end:
  free(peerArray);
  if (ret != ncclSuccess) {
    if (ginStateDevComm) {
      for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
        if (ginStateDevComm->ginCtx[commIdx]) backend->ncclGin->destroyContext(ginStateDevComm->ginCtx[commIdx]);
      }
      free(ginStateDevComm);
    }
    devComm->backendIndex = 0;
    devComm->ginSignalCount = 0;
    devComm->ginCounterCount = 0;
    devComm->ginStrongLegacySignals = false;
    devComm->ginConnectionCount = 0;
    devComm->ginContextCount = 0;
    devComm->ginConnectionStride = 0;
    devComm->ginConnectionStride_rcp32 = 0;
    devComm->ginContextStride = 0;
    memset(devComm->ginNetDeviceTypes, 0, sizeof(devComm->ginNetDeviceTypes));
    memset(devComm->ginHandles, 0, sizeof(devComm->ginHandles));
  }
  return ret;
failThreads:
  // Stop the threads that did start and forget them, so that a later setup retries the creation.
  ginState->proxyThreadStopSignal.store(true);
  for (int t = 0; t < ginState->proxyNthreads; t++) {
    if (ginState->thread[t].joinable()) ginState->thread[t].join();
  }
  ginState->proxyThreadStopSignal.store(false);
  ginState->proxyThreadsCreated = false;
  goto end;
}

ncclResult_t ncclGinDevCommSetup(struct ncclComm* comm, struct ncclDevCommRequirements const* reqs,
                                 struct ncclDevResourceRequirements* resReqs,
                                 struct ncclGinBarrierReq const* barrierReqs, int nBarrierReqs,
                                 struct ncclDevComm* devComm, uint32_t deviceCodeVersion,
                                 struct ncclDevCommCompat const* devCompat) {
  struct ncclGinState* ginState = &comm->ginState;
  ncclGinType_t reqGinType = reqs->ginType;
  int64_t envGinType = ncclParamGinType();

  if (reqGinType == NCCL_GIN_TYPE_NONE && envGinType > NCCL_GIN_TYPE_NONE) {
    reqGinType = (ncclGinType_t)envGinType;
  }

  if (reqGinType >= NCCL_GIN_MAX_TYPES) {
    WARN("Invalid GIN type requested (%d)", reqGinType);
    return ncclInvalidUsage;
  }

  if (ncclSuccess != ginValidateSpecializations(reqs)) {
    WARN("Invalid GIN specializations requested");
    return ncclInvalidUsage;
  }

  for (int i = 0; i < ginState->numActiveBackends; i++) {
    struct ncclGinBackendState* candidate = &ginState->backends[i];

    if (reqGinType != NCCL_GIN_TYPE_NONE && candidate->ginType != reqGinType) {
      continue;
    }
    if (ncclSuccess != ncclGinValidateSignalRequest(reqs, candidate)) {
      continue;
    }

    if (ncclSuccess == ginDevCommSetupWithBackend(comm, reqs, resReqs, barrierReqs, nBarrierReqs, devComm,
                                                  deviceCodeVersion, devCompat, candidate)) {
      return ncclSuccess;
    }

    INFO(NCCL_INIT, "GIN: DevComm setup failed with backend type %d", candidate->ginType);
  }

  WARN("GIN: DevComm setup failed on all available backends");
  return ncclInternalError;
}

// Called from main thread.
ncclResult_t ncclGinDevCommFree(struct ncclComm* comm, struct ncclDevComm const* devComm) {
  // Find the resource associated with this devComm. Use the gin handle as key.
  struct ncclGinState* ginState = &comm->ginState;

  struct ncclGinStateDevComm *dc = ginState->devComms, *prevDc = NULL;
  while (1) {
    if (dc == NULL) {
      WARN("Dev comm not found\n");
      return ncclInternalError;
    }
    if (dc->devHandles[0]->handle == devComm->ginHandles[0]) break;
    prevDc = dc;
    dc = dc->next;
  }

  ginProgressWriteLock(ginState);
  // Remove from linked list
  if (prevDc) prevDc->next = dc->next;
  else ginState->devComms = dc->next;
  ginProgressWriteUnlock(ginState);

  struct ncclGinBackendState* backend = &ginState->backends[dc->backendIndex];
  // The devComm is now unreachable by any progress thread; safe to destroy
  // its contexts while the workers keep progressing the rest of the list.
  for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
    NCCLCHECK(backend->ncclGin->destroyContext(dc->ginCtx[commIdx]));
  }
  free(dc);
  return ncclSuccess;
}

ncclResult_t ncclGinHostFinalize(struct ncclComm* comm) {
  struct ncclGinState* ginState = &comm->ginState;
  if (!ginState->connected) return ncclSuccess;

  if (ginState->proxyThreadsCreated) {
    ginState->proxyThreadStopSignal.store(true);
    for (int t = 0; t < ginState->proxyNthreads; t++) {
      if (ginState->thread[t].joinable()) ginState->thread[t].join();
    }
  }

  for (int backendIdx = 0; backendIdx < ginState->numActiveBackends; backendIdx++) {
    struct ncclGinBackendState* backend = &ginState->backends[backendIdx];
    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      if (backend->ginComms[commIdx] != NULL) {
        NCCLCHECK(backend->ncclGin->closeColl(backend->ginComms[commIdx]));
        backend->ginComms[commIdx] = NULL;
      }
    }
  }
  ginState->connected = false;
  return ncclSuccess;
}

ncclResult_t ncclGinRegister(struct ncclComm* comm, void* address, size_t size,
                             void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS],
                             ncclGinWindow_t ginDevWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS],
                             int winFlags, bool multiSegment, int memType) {
  struct ncclGinState* ginState = &comm->ginState;
  int mrFlags = (winFlags & NCCL_WIN_STRICT_ORDERING) ? NCCL_NET_MR_FLAG_FORCE_SO : 0;
  for (int backendIdx = 0; backendIdx < ginState->numActiveBackends; backendIdx++) {
    struct ncclGinBackendState* backend = &ginState->backends[backendIdx];
    if (multiSegment) {
      // Multi-segment GIN registration requires DMABUF support on all GIN connections
      for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
        if (!(backend->ginProps[commIdx].ptrSupport & NCCL_PTR_DMABUF)) {
          WARN(
            "Window registration of addresses that span multiple physical segments requires DMABUF support with GIN.");
          return ncclInvalidArgument;
        }
      }
    }
    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      int slot = backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx;
      ncclResult_t res = ncclInvalidUsage;
      if (memType == NCCL_PTR_CUDA && ncclParamDmaBufEnable() && backend->ncclGin->regMrSymDmaBuf &&
          (backend->ginProps[commIdx].ptrSupport & NCCL_PTR_DMABUF)) {
        int fd = -1;
        if (getDmaBufFd(address, size, &fd) == ncclSuccess) {
          res = backend->ncclGin->regMrSymDmaBuf(backend->ginComms[commIdx], address, size, memType, 0, fd, mrFlags,
                                                 &ginHostWins[slot], &ginDevWins[slot]);
          close(fd);
        }
      }
      if (res != ncclSuccess) {
        res = backend->ncclGin->regMrSym(backend->ginComms[commIdx], address, size, memType, mrFlags,
                                         &ginHostWins[slot], &ginDevWins[slot]);
      }
      NCCLCHECK(res);
      if (ginHostWins[slot] == NULL) {
        WARN("rank %d - GIN Symmetric register failed: buff %p, size %ld", comm->rank, address, size);
        return ncclSystemError;
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclGinDeregister(struct ncclComm* comm,
                               void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS]) {
  struct ncclGinState* ginState = &comm->ginState;
  for (int backendIdx = 0; backendIdx < ginState->numActiveBackends; backendIdx++) {
    struct ncclGinBackendState* backend = &ginState->backends[backendIdx];
    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      int slot = backendIdx * NCCL_GIN_MAX_CONNECTIONS + commIdx;
      NCCLCHECK(backend->ncclGin->deregMrSym(backend->ginComms[commIdx], ginHostWins[slot]));
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclGinQueryLastError(struct ncclGinState* ginState, bool* hasError) {
  *hasError = false;
  std::shared_lock<std::shared_timed_mutex> rlock(ginState->devCommRwMutex);
  struct ncclGinStateDevComm* dc = ginState->devComms;
  while (dc) {
    struct ncclGinBackendState* backend = &ginState->backends[dc->backendIndex];
    for (int commIdx = 0; commIdx < backend->ginCommCount; commIdx++) {
      NCCLCHECK(backend->ncclGin->queryLastError(dc->ginCtx[commIdx], hasError));
      if (*hasError) return ncclSuccess;
    }
    dc = dc->next;
  }
  return ncclSuccess;
}
