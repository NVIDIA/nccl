/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "dev_runtime_internal.h"
#include "comm.h"
#include "nccl_device/core.h"
#include "nccl_device/gin_barrier.h"
#include "nccl_device/impl/core__types.h"
#include "nccl_device/lsa_barrier.h"
#include "rma/rma.h"
#include "rma/rma_ce.h"
#include "device.h"
#include "register.h"
#include "sym_kernels.h"
#include "transport.h"
#include "group.h"
#include "nccl_device.h"
#include "utils.h"
#if defined(NCCL_OS_WINDOWS)
#include "gin/gin_host_win_stub.h"
#else
#include "gin/gin_host.h"
#endif
#include "argcheck.h"
#include "dev_error_format.h"
#include <mutex>
#include <thread>

int64_t ncclParamEnqueueRearchEnable();

NCCL_PARAM(WinStride, "WIN_STRIDE", -1);
NCCL_PARAM(EnableVersionCheck, "ENABLE_VERSION_CHECK", 1);
NCCL_PARAM(ElasticBufferRegister, "ELASTIC_BUFFER_REGISTER", 1);
NCCL_PARAM(SymReuseSysmemHandles, "SYM_REUSE_SYSMEM_HANDLES", 0);
NCCL_PARAM(DevApiJit, "DEV_API_JIT", 0);
NCCL_PARAM(DevErrorQueueBlock, "DEV_ERROR_QUEUE_BLOCK", 0);
NCCL_PARAM(DevErrorDrainGraceMs, "DEV_ERROR_DRAIN_GRACE_MS", 10);

static std::mutex ncclDevErrorMutex;
static void devErrorQueueDrain(struct ncclComm* comm);

extern struct ncclDevCommCompat ncclDevCommCompat_v22902, ncclDevCommCompat_v22907, ncclDevCommCompat_v23000,
  ncclDevCommCompat_v23100, ncclDevCommCompat_v23204, ncclDevCommCompat_v23300;

// The order of entries in the array shouldn't matter (with the exception of the terminating nullptr)
static struct ncclDevCommCompat* devCommCompat[] = {&ncclDevCommCompat_v22902,
                                                    &ncclDevCommCompat_v22907,
                                                    &ncclDevCommCompat_v23000,
                                                    &ncclDevCommCompat_v23100,
                                                    &ncclDevCommCompat_v23204,
                                                    &ncclDevCommCompat_v23300,
                                                    nullptr};

// Device code before 2.32.4 has `barrierIndex * team.nRanks` compiled into ncclGinBarrierSession and no
// signal-efficient barrier, whatever the plugin reports.
ncclResult_t ncclDevCommGinSignalsPerBarrier_v22902(ncclComm_t comm, struct ncclGinBackendState const* backend,
                                                    int nRanks, int* outSlots) {
  (void)comm;
  (void)backend;
  *outSlots = nRanks;
  return ncclSuccess;
}

// Device code from 2.32.4 strides by the same function it uses here, keyed on the barrier preference the
// selected backend's plugin reported.
ncclResult_t ncclDevCommGinSignalsPerBarrier_v23204(ncclComm_t comm, struct ncclGinBackendState const* backend,
                                                    int nRanks, int* outSlots) {
  (void)comm;
  *outSlots = ncclGinBarrierSlots(backend->barrierOptions, nRanks);
  return ncclSuccess;
}

// Flags that restrict which window-registration capabilities are enabled. Keep this mask and
// ncclDevrRegisterMaskFromWinFlags in sync with all public NCCL_WIN_*_ONLY flags.
static constexpr int ncclDevrWinCapRestrictionMask = NCCL_WIN_GIN_ONLY;

static int ncclDevrRegisterMaskFromWinFlags(int winFlags) {
  int requested = winFlags & ncclDevrWinCapRestrictionMask;
  if (requested == 0) return ncclDevrRegisterAll;

  int registerMask = 0;
  if (requested & NCCL_WIN_GIN_ONLY) registerMask |= ncclDevrRegisterGin;
  return registerMask;
}

bool ncclDevrWinRegEnabled(int winFlags, enum ncclDevrRegisterCapability capability) {
  return (ncclDevrRegisterMaskFromWinFlags(winFlags) & capability) != 0;
}

// Returns ncclInvalidUsage if the compiled version is greater than the runtime version
// and NCCL_ENABLE_VERSION_CHECK=0 is not set
static ncclResult_t getNcclVersionCompat(int version, struct ncclDevCommCompat** devCompatPtr) {
  *devCompatPtr = nullptr;

  if (version > NCCL_VERSION_CODE && ncclParamEnableVersionCheck()) {
    char compiledBuf[16], runtimeBuf[16];
    WARN("NCCL library is too old. This application was compiled with NCCL version %s, but is running with NCCL "
         "library version %s.",
         ncclVersionToString(version, compiledBuf, sizeof(compiledBuf)),
         ncclVersionToString(NCCL_VERSION_CODE, runtimeBuf, sizeof(runtimeBuf)));
    return ncclInvalidUsage;
  }

  struct ncclDevCommCompat* devCompat = nullptr;
  for (int i = 0; devCommCompat[i]; i++) {
    if (version >= devCommCompat[i]->minVersion && version <= devCommCompat[i]->maxVersion) {
      devCompat = devCommCompat[i];
      break;
    }
  }
  if (devCompat == nullptr) {
    char compiledBuf[16], runtimeBuf[16];
    WARN("NCCL library is not backwards compatible. This application was compiled with NCCL version %s, but is running "
         "with NCCL library version %s.",
         ncclVersionToString(version, compiledBuf, sizeof(compiledBuf)),
         ncclVersionToString(NCCL_VERSION_CODE, runtimeBuf, sizeof(runtimeBuf)));
    return ncclInvalidUsage;
  }
  *devCompatPtr = devCompat;

  return ncclSuccess;
}

// Global window map using intrusive address map
// Uses ncclDevrWindow directly (vidmem as key, next pointer embedded in struct)
static std::mutex ncclWindowMapMutex;
static ncclIntruAddressMap<ncclDevrWindow, struct ncclWindow_vidmem*, &ncclDevrWindow::vidmem, &ncclDevrWindow::next>
  ncclWindowMap;
static ncclResult_t symWindowDestroy(struct ncclComm* comm, struct ncclWindow_vidmem* winDev, cudaStream_t stream);

struct ncclDevrWindowSorted {
  uintptr_t userAddr;
  size_t size;
  struct ncclDevrWindow* win;
};

////////////////////////////////////////////////////////////////////////////////
// Helpers at the bottom:

// Find least index such that `arg < sorted[i].key` (least upper bound)
template <typename Obj, typename Key>
static int listFindSortedLub(Key Obj::* key, Obj* sorted, int count, Key arg);

template <typename Obj>
static void listInsert(Obj** list, int* capacity, int* count, int index, Obj val);

template <typename Obj>
static void listRemove(Obj* list, int* count, int index);

////////////////////////////////////////////////////////////////////////////////

static ncclResult_t initLsaDomainData(struct ncclComm* comm) {
  struct ncclDevrState* devr = &comm->devrState;

  if (!comm->p2pCrossClique) {
    int* ranks;
    if (comm->MNNVL) {
      ranks = comm->clique.ranks;
      devr->lsaDomainSelf = comm->cliqueRank;
      devr->lsaDomainSize = comm->clique.size;
    } else {
      ranks = comm->localRankToRank;
      devr->lsaDomainSelf = comm->localRank;
      devr->lsaDomainSize = comm->localRanks;
    }

    NCCLCHECK(ncclCalloc(&devr->lsaDomainRankList, devr->lsaDomainSize));
    memcpy(devr->lsaDomainRankList, ranks, devr->lsaDomainSize * sizeof(devr->lsaDomainRankList[0]));
  } else {
    devr->lsaDomainSize = comm->nvlDomainSize;
    NCCLCHECK(ncclCalloc(&devr->lsaDomainRankList, devr->lsaDomainSize));
    int slot = 0;
    for (int peer = 0; peer < comm->nRanks; peer++) {
      if (memcmp(comm->peerInfo[comm->rank].fabricInfo.clusterUuid, comm->peerInfo[peer].fabricInfo.clusterUuid,
                 sizeof(comm->peerInfo[0].fabricInfo.clusterUuid)) != 0)
        continue;
      devr->lsaDomainRankList[slot] = peer;
      if (peer == comm->rank) devr->lsaDomainSelf = slot;
      slot++;
    }
  }
  return ncclSuccess;
}

NCCL_PARAM(LsaTeamSize, "LSA_TEAM_SIZE", 0)

// Compute the LSA team size from the comm topology without any side effects.
int computeLsaTeamSize(struct ncclComm* comm) {
  if (comm->devrState.lsaTeamSize != 0) return comm->devrState.lsaTeamSize;

  // LSA needs to be the same size for all ranks, and it needs to represent
  // a consecutive set of ranks.
  int lsaTeamSize = ncclParamLsaTeamSize();
  if (comm->p2pCrossClique && comm->nvlDomainSize == comm->nRanks) {
    // Single NVLD: all ranks share memory via fabric handles. Extend LSA to full domain.
    // Multi-NVLD (with potentially unequal domain sizes) is not yet supported for cross-clique LSA
    lsaTeamSize = comm->nRanks;
    INFO(NCCL_INIT, "LSA team extended to full NVL domain: lsaTeamSize=%d (cross-clique P2P)", lsaTeamSize);
  } else {
    // Standard node-based gcd LSA calculation
    int nodeSize = 1;
    for (int r = 1; r < comm->nRanks; r++) {
      if (comm->rankToNode[r] == comm->rankToNode[r - 1]) {
        nodeSize += 1;
      } else {
        lsaTeamSize = gcd(lsaTeamSize, nodeSize);
        nodeSize = 1;
      }
    }
    lsaTeamSize = gcd(lsaTeamSize, nodeSize);
  }

  return lsaTeamSize;
}

size_t computeBigSize(struct ncclComm* comm) {
  int64_t bigSize = ncclParamWinStride();
  if (bigSize <= 0) {
    bigSize = 1;
    for (int r = 0; r < comm->nRanks; ++r) {
      bigSize = std::max<int64_t>(bigSize, comm->peerInfo[r].totalGlobalMem);
    }
  }
  return alignUp((size_t)bigSize, size_t(1) << 32);
}

bool ncclDevrIsOneLsaTeam(struct ncclComm* comm) {
  int lsaTeamSize = computeLsaTeamSize(comm);
  return lsaTeamSize == comm->nRanks; // Same as comm->nRanks / comm->devrState.lsaTeamSize == 1
}

ncclResult_t ncclDevrInitOnce(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  if (devr->bigSize != 0) return ncclSuccess;

  NCCLCHECK(initLsaDomainData(comm));

  // LSA team needs to be the same size for all ranks, and it needs to represent
  // a consecutive set of ranks (unlike the just initialized LSA domain).
  int lsaTeamSize = computeLsaTeamSize(comm);
  int cftSize = 0, cftMcSize = 0;
  NCCLCHECK(computeCftSizes(comm, &cftSize, &cftMcSize));

  devr->lsaTeamSize = lsaTeamSize;
  devr->lsaTeamSelf = comm->rank % lsaTeamSize;

  devr->cftSize = cftSize;
  devr->cftSelf = comm->rank % devr->cftSize;

  devr->cftMcSize = cftMcSize;
  devr->cftMcSelf = comm->rank % devr->cftMcSize;

  devr->le[0].baseId = devr->le[1].baseId = NCCL_LE_ID_INVALID;

  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
  devr->lsaTeamRankList = devr->lsaDomainRankList + lsaDomainTeamRank0;

  CUmemAllocationProp memProp = {};
  memProp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  memProp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  memProp.requestedHandleTypes = ncclCuMemHandleType;
  memProp.location.id = comm->cudaDev;
  CUCHECKGOTO(cuMemGetAllocationGranularity(&devr->granularity, &memProp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED), ret,
              fail_lsaRankList);

  devr->bigSize = computeBigSize(comm);
  INFO(NCCL_INIT, "Symmetric VA size=%ldGB", (long)devr->bigSize >> 30);

  ncclSpaceConstruct(&devr->bigSpace);
  ncclShadowPoolConstruct(&devr->shadows);
  return ncclSuccess;

fail_lsaRankList:
  free(devr->lsaDomainRankList);
  devr->lsaDomainRankList = nullptr;
  return ret;
}

static ncclResult_t symTeamDestroyAll(struct ncclComm* comm); // Further down

static bool symHasCountedCftMemory(struct ncclDevrState* devr) {
  for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
    if (mem->winFlags & NCCL_WIN_CFT_COUNTED) return true;
  }
  return false;
}

ncclResult_t ncclDevrFinalize(struct ncclComm* comm) {
  struct ncclDevrState* devr = &comm->devrState;
  cudaStream_t stream;
  ncclResult_t ret = ncclSuccess;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;
  if (devr->bigSize == 0) return ncclSuccess;

  devErrorQueueDrain(comm);

  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));

  while (!ncclIntruQueueEmpty(&devr->regTaskQueue)) {
    struct ncclDevrRegTask* task = ncclIntruQueueDequeue(&devr->regTaskQueue);
    free(task);
  }

  // During abort or any other cases, users might not call deregister API for
  // symmetric window objects, we need to destroy all remaining window objects
  // that are not deregistered by user to avoid memory leaks here.
  CUDACHECKIGNORE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  while (devr->winSortedCount > 0) {
    struct ncclDevrWindow* win = devr->winSorted[0].win;
    NCCLCHECKIGNORE(symWindowDestroy(comm, win->vidmem, stream), ret);
  }
  CUDACHECKIGNORE(cudaStreamSynchronize(stream));

  NCCLCHECKIGNORE(symTeamDestroyAll(comm), ret);

  // delete windowTable
  struct ncclDevCommWindowTable* tableDev;
  tableDev = devr->windowTable;
  while (tableDev != nullptr) {
    struct ncclDevCommWindowTable* tableHost;
    if (ncclSuccess != ncclShadowPoolToHost(&devr->shadows, tableDev, &tableHost)) break;
    struct ncclDevCommWindowTable* next = tableHost->next;
    ncclShadowPoolFree(&devr->shadows, tableDev, stream);
    tableDev = next;
  }
  CUDACHECKIGNORE(cudaStreamSynchronize(stream));

  if (devr->lsaFlatBase != nullptr) {
    CUdeviceptr flatAddr = reinterpret_cast<CUdeviceptr>(devr->lsaFlatBase);
    CUCHECKIGNORE(cuMemUnmap(flatAddr, devr->lsaDomainSize * devr->bigSize));
    CUCHECKIGNORE(cuMemAddressFree(flatAddr, devr->lsaDomainSize * devr->bigSize));
  }
  ncclShadowPoolDestruct(&devr->shadows, stream);
  CUDACHECKIGNORE(cudaStreamDestroy(stream));
  CUDACHECKIGNORE(cudaThreadExchangeStreamCaptureMode(&captureMode));
  ncclSpaceDestruct(&devr->bigSpace);
  // devr->lsaTeamRankList is part of devr->lsaDomainRankList so we don't free it separately.
  free(devr->lsaDomainRankList);
  free(devr->winSorted);
  return ncclSuccess;
}

////////////////////////////////////////////////////////////////////////////////

// Message layout used for P2P-domain all-gather (one per rank per segment).
struct symLsaMessage {
  union {
    CUmemGenericAllocationHandle memHandle;
    CUmemFabricHandle fabricHandle;
  };
  CUmemLocationType type;
  size_t segmentSize;
};

static ncclResult_t symMemorySetAccessForVASegment(struct ncclComm* comm, symLsaMessage* message, CUdeviceptr addr) {
  CUmemAccessDesc accessDesc;
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = comm->cudaDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUCHECK(cuMemSetAccess(addr, message->segmentSize, &accessDesc, 1));
  return ncclSuccess;
}

static ncclResult_t symMemoryExportSegmentHandle(struct ncclComm* comm, symLsaMessage* msg,
                                                 CUmemGenericAllocationHandle memHandle, size_t segmentSize) {
  ncclResult_t ret = ncclSuccess;
  CUmemAllocationProp prop;
  CUCHECKGOTO(cuMemGetAllocationPropertiesFromHandle(&prop, memHandle), ret, fail);
  msg->type = prop.location.type;
  msg->segmentSize = segmentSize;
  if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    msg->memHandle = memHandle;
  } else {
    CUCHECKGOTO(cuMemExportToShareableHandle(&msg->fabricHandle, memHandle, ncclCuMemHandleType, 0), ret, fail);
  }
fail:
  return ret;
}

static ncclResult_t symMemoryUnmapLsa(struct ncclDevrMemory* mem) {
  ncclResult_t ret = ncclSuccess;
  for (int i = 0; i < mem->nLsaMappings; i++) {
    struct ncclDevrLsaMapping* mapping = &mem->lsaMappings[i];
    if (!mapping->mapped) continue;
    CUresult err = CUPFN(cuMemUnmap(mapping->addr, mapping->size));
    if (err == CUDA_SUCCESS) {
      mapping->mapped = false;
    } else {
      WARN("Failed to unmap LSA segment %p size %zu: CUDA result %d", (void*)mapping->addr, mapping->size, (int)err);
      ret = ncclUnhandledCudaError;
    }
  }
  return ret;
}

static ncclResult_t symMemoryImportAndMapSegmentHandle(struct ncclComm* comm, int r, CUdeviceptr addr,
                                                       symLsaMessage* msg, CUmemGenericAllocationHandle memHandle,
                                                       bool reuseLocal, struct ncclDevrLsaMapping* mapping) {
  ncclResult_t ret = ncclSuccess;
  CUmemGenericAllocationHandle impHandle = 0;
  bool imported = false;
  ncclIpcFd fd = NCCL_INVALID_IPC_FD;
  if (reuseLocal) {
    impHandle = memHandle;
  } else {
    if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      NCCLCHECKGOTO(ncclProxyClientGetFdBlocking(comm, comm->devrState.lsaDomainRankList[r], msg, &fd), ret, fail);
      CUCHECKGOTO(cuMemImportFromShareableHandle(&impHandle, reinterpret_cast<void*>((uintptr_t)fd),
                                                 ncclCuMemHandleType),
                  ret, fail);
      imported = true;
      ncclIpcFd importedFd = fd;
      fd = NCCL_INVALID_IPC_FD;
      SYSCHECKGOTO(ncclIpcFdClose(importedFd), "close", ret, fail);
    } else {
      CUCHECKGOTO(cuMemImportFromShareableHandle(&impHandle, (void*)&msg->fabricHandle, ncclCuMemHandleType), ret,
                  fail);
      imported = true;
    }
  }
  mapping->addr = addr;
  mapping->size = msg->segmentSize;
  CUCHECKGOTO(cuMemMap(addr, msg->segmentSize, 0, impHandle, 0), ret, fail);
  mapping->mapped = true;
  NCCLCHECKGOTO(symMemorySetAccessForVASegment(comm, msg, addr), ret, fail);
  if (imported) CUCHECKGOTO(cuMemRelease(impHandle), ret, fail);
  return ncclSuccess;
fail:
  if (fd != NCCL_INVALID_IPC_FD) ncclIpcFdClose(fd);
  if (imported) CUCHECKIGNORE(cuMemRelease(impHandle));
  return ret;
}

static ncclResult_t symMemoryImportAndMapSegmentsForRank(struct ncclComm* comm, int r, symLsaMessage* messages,
                                                         int maxSegments, int numSegments,
                                                         CUmemGenericAllocationHandle* memHandles, size_t bigOffset,
                                                         struct ncclDevrLsaMapping* mappings) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  CUdeviceptr addr = reinterpret_cast<uintptr_t>((char*)devr->lsaFlatBase + r * devr->bigSize + bigOffset);
  for (int segment = 0; segment < numSegments; segment++) {
    symLsaMessage* msg = messages + r * maxSegments + segment;
    bool reuseLocal =
      (r == devr->lsaDomainSelf) || (ncclParamSymReuseSysmemHandles() && msg->type == CU_MEM_LOCATION_TYPE_HOST_NUMA);
    CUmemGenericAllocationHandle handle = reuseLocal ? memHandles[segment] : (CUmemGenericAllocationHandle)0ULL;
    NCCLCHECKGOTO(symMemoryImportAndMapSegmentHandle(comm, r, addr, msg, handle, reuseLocal, mappings + segment), ret,
                  fail);
    addr += msg->segmentSize;
  }
fail:
  return ret;
}

// The flat VA space has one bigSize slot per P2P-domain rank. Slot r maps the memory exported by that rank at
// lsaFlatBase + r * bigSize.
//
// The regular LSA team occupies a contiguous subrange starting at lsaDomainSelf-lsaTeamSelf. Device windows bias their
// lsaFlatBase to the beginning of that subrange so ncclGetLsaPointer can use direct LSA-rank arithmetic, while
// ncclGetPeerPointer uses lsaPeerDelta4G to convert a world rank into an offset from the base.
static ncclResult_t symMemoryMapLsa(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  symLsaMessage* messages = nullptr;
  int* segmentCounts = mem->lsaNumSegments; // filled from global allgather in symMemoryObtain
  int maxSegments = 0;
  const int numSegments = mem->numSegments;
  size_t* segmentSizes = mem->segmentSizes;
  // When LSA registration is not requested, do not import or map peer handles.
  const bool registerLsa = ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa);
  int nMappings = 0;
  int mappingOffset = 0;

  for (int rank = 0; rank < devr->lsaDomainSize; rank++) {
    maxSegments = std::max(maxSegments, segmentCounts[rank]);
  }

  NCCLCHECKGOTO(ncclCalloc(&messages, (size_t)devr->lsaDomainSize * maxSegments), ret, fail);

  for (int segment = 0; segment < numSegments; segment++) {
    symLsaMessage* msg = messages + devr->lsaDomainSelf * maxSegments + segment;
    if (!registerLsa) {
      // The local handle is reused directly, so only its segment size is needed.
      msg->segmentSize = segmentSizes[segment];
    } else {
      NCCLCHECKGOTO(symMemoryExportSegmentHandle(comm, msg, mem->memHandles[segment], segmentSizes[segment]), ret,
                    fail);
      INFO(NCCL_REG, "[%d] Segment %d, Type : %d, numSegments : %d, Segment size : %ld, memHandle : %lld",
           devr->lsaDomainSelf, segment, msg->type, numSegments, msg->segmentSize, msg->memHandle);
    }
  }

  if (registerLsa) {
    NCCLCHECKGOTO(bootstrapIntraNodeAllGather(comm->bootstrap, devr->lsaDomainRankList, devr->lsaDomainSelf,
                                              devr->lsaDomainSize, messages, sizeof(symLsaMessage) * maxSegments),
                  ret, fail);
  }

  if (devr->lsaFlatBase == nullptr) {
    // Create on first need.
    CUdeviceptr addr;
    CUCHECKGOTO(cuMemAddressReserve(&addr, devr->lsaDomainSize * devr->bigSize, NCCL_MAX_PAGE_SIZE, 0, 0), ret, fail);
    devr->lsaFlatBase = reinterpret_cast<void*>(addr);
  }

  // Keep exact extents so suspend and abort can continue past a failed segment,
  // including a partial map or a partially completed earlier suspend.
  for (int r = 0; r < devr->lsaDomainSize; r++) {
    if (registerLsa || r == devr->lsaDomainSelf) nMappings += segmentCounts[r];
  }
  free(mem->lsaMappings);
  mem->lsaMappings = nullptr;
  mem->nLsaMappings = 0;
  NCCLCHECKGOTO(ncclCalloc(&mem->lsaMappings, nMappings), ret, fail);
  mem->nLsaMappings = nMappings;

  if (!registerLsa) {
    NCCLCHECKGOTO(symMemoryImportAndMapSegmentsForRank(comm, devr->lsaDomainSelf, messages, maxSegments, numSegments,
                                                       mem->memHandles, mem->bigOffset, mem->lsaMappings),
                  ret, fail);
  } else {
    for (int r = 0; r < devr->lsaDomainSize; r++) {
      NCCLCHECKGOTO(symMemoryImportAndMapSegmentsForRank(comm, r, messages, maxSegments, segmentCounts[r],
                                                         mem->memHandles, mem->bigOffset,
                                                         mem->lsaMappings + mappingOffset),
                    ret, fail);
      mappingOffset += segmentCounts[r];
    }
    // Ensure everyone has imported my mem handles.
    NCCLCHECKGOTO(bootstrapIntraNodeBarrier(comm->bootstrap, devr->lsaDomainRankList, devr->lsaDomainSelf,
                                            devr->lsaDomainSize, 0xbeef),
                  ret, fail);
  }
leave:
  free(messages);
  return ret;
fail:
  symMemoryUnmapLsa(mem);
  goto leave;
}

static ncclResult_t symBindTeamMemory(struct ncclComm* comm, struct ncclDevrTeam* tm, struct ncclDevrMemory* mem) {
  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa) && comm->nvlsSupport &&
      tm->mcPartition.ptr != nullptr) {
#if CUDART_VERSION >= 12010
    // Multimem teams are currently unsupported for memory containing CPU-backed physical segments
    if (mem->globalHasSysmemSegment) {
      INFO(NCCL_NVLS, "Skipping bind multicast for maxGlobalNumSegments = %d, big=%lx, team {%d x %d}",
           mem->maxGlobalNumSegments, mem->bigOffset, tm->team.nRanks, tm->team.stride);
    } else {
      INFO(NCCL_NVLS, "Binding multicast memory at big=%lx size=%zu to team {%d x %d}", mem->bigOffset, mem->lsaMinSize,
           tm->team.nRanks, tm->team.stride);
      enum ncclMcBindStatus status;
      NCCLCHECK(ncclMcPartitionTryBindAddr(&tm->mcPartition, mem->bigOffset,
                                           reinterpret_cast<CUdeviceptr>(mem->primaryAddr), mem->lsaMinSize, &status));
      // Symmetric memory has no unregistered fallback, so a rejected bind is fatal here.
      if (status != ncclMcBindStatusOk) {
        WARN("Failed to bind multicast memory at big=%lx size=%zu to team {%d x %d}", mem->bigOffset, mem->lsaMinSize,
             tm->team.nRanks, tm->team.stride);
        return status == ncclMcBindStatusNoSupport ? ncclInvalidUsage : ncclUnhandledCudaError;
      }
    }
#endif
  }
  return ncclSuccess;
}

static ncclResult_t symUnbindTeamMemory(struct ncclComm* comm, struct ncclDevrTeam* tm, struct ncclDevrMemory* mem) {
  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterLsa) && comm->nvlsSupport &&
      tm->mcPartition.ptr != nullptr && !mem->globalHasSysmemSegment) {
#if CUDART_VERSION >= 12010
    NCCLCHECK(ncclMcPartitionUnbind(&tm->mcPartition, mem->bigOffset, mem->lsaMinSize));
#endif
  }
  return ncclSuccess;
}

// Whether the team is exactly the comm's NVLS local ranks, and so can bind into the slice
// the NVLS transport reserved for it. Both lists are in ascending comm-rank order.
static bool symTeamIsNvlsDomain(struct ncclComm* comm, struct ncclDevrTeam* t) {
  return comm->devrState.nvlsMcPartition.ptr != nullptr && t->team.nRanks == comm->localRanks &&
         memcmp(t->worldRankList, comm->localRankToRank, t->team.nRanks * sizeof(int)) == 0;
}

// Caller must barrier the team afterward unless *needBarrier == false on return.
ncclResult_t symTeamObtain(struct ncclComm* comm, struct ncclTeam team, bool multimem, bool counted, bool cftUc,
                           bool cftMc, struct ncclDevrTeam** outTeam, bool* needBarrier) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevrTeam* t = devr->teamHead;
  if (needBarrier != nullptr) *needBarrier = false;
  bool teamIsNew = false;

  while (true) {
    if (t == nullptr) {
      teamIsNew = true;
      t = (struct ncclDevrTeam*)malloc(sizeof(struct ncclDevrTeam) + team.nRanks * sizeof(int));
      t->team = team;
      t->mcGroup = nullptr;
      t->mcPartition = {};
      t->ucLeId[0] = t->ucLeId[1] = NCCL_LE_ID_INVALID;
      t->mcLeId[0] = t->mcLeId[1] = NCCL_LE_ID_INVALID;
      for (int i = 0; i < team.nRanks; i++) {
        t->worldRankList[i] = comm->rank + (i - team.rank) * team.stride;
      }
      break;
    } else if (t->team.rank == team.rank && t->team.nRanks == team.nRanks && t->team.stride == team.stride) {
      bool needsMultimem = multimem && t->mcPartition.ptr == nullptr;
      bool needsCft =
        (cftUc && t->ucLeId[counted] == NCCL_LE_ID_INVALID) || (cftMc && t->mcLeId[counted] == NCCL_LE_ID_INVALID);
      if (!needsMultimem && !needsCft) {
        if (outTeam) *outTeam = t;
        return ncclSuccess;
      }
      break; // Need to enable multimem and/or LEs
    } else {
      t = t->next;
    }
  }

  if (multimem) {
    if (!comm->nvlsSupport) {
      WARN("Multicast support requested for team but none available on system.");
      ret = ncclInvalidArgument;
      goto fail;
    } else {
#if CUDART_VERSION >= 12010
      // Either way the team gets one bigSize partition, so a memory's bigOffset is also
      // its offset within the partition (see ncclDevrState::nvlsMcPartition).
      if (symTeamIsNvlsDomain(comm, t)) {
        t->mcPartition = devr->nvlsMcPartition;
        INFO(NCCL_NVLS, "Team {%d x %d} shares the NVLS transport's MC group %llx", team.nRanks, team.stride,
             t->mcPartition.mcHandle);
      } else {
        struct ncclMcRequest request = {devr->bigSize, NCCL_MAX_PAGE_SIZE};
        struct ncclMcRankSet ranks = {team.rank, team.nRanks, t->worldRankList};
        NCCLCHECKGOTO(ncclMcGroupBuildPartitions(comm, &ranks, &request, 1, &t->mcGroup, &t->mcPartition), ret, fail);
      }

      // Bind new team with all existing memories.
      for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
        NCCLCHECKGOTO(symBindTeamMemory(comm, t, mem), ret, fail_mcGroup_mems);
      }
      if (needBarrier != nullptr) *needBarrier = true;

      if (false) {
        // Error labels:
      fail_mcGroup_mems:
        for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
          symUnbindTeamMemory(comm, t, mem);
        }
        NCCLCHECKIGNORE(ncclMcGroupDestroy(&t->mcGroup), ret);
        t->mcPartition = {};
        goto fail; // silence unused label warning
      }
#else
      goto fail; // silence unused label warning
#endif
    }
  }

  if (cftUc && t->ucLeId[counted] == NCCL_LE_ID_INVALID) {
    NCCLCHECKGOTO(symTeamObtainUcLe(comm, t, devr, needBarrier, counted), ret, fail);
  }
  if (cftMc && t->mcLeId[counted] == NCCL_LE_ID_INVALID) {
    NCCLCHECKGOTO(symTeamObtainMcLe(comm, t, devr, needBarrier, counted), ret, fail);
  }

  if (teamIsNew) {
    // Add to list
    t->next = devr->teamHead;
    devr->teamHead = t;
  }
  if (outTeam) *outTeam = t;
  return ret;

fail:
  if (teamIsNew) free(t);
  return ret;
}

static ncclResult_t symTeamDestroyAll(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  while (devr->teamHead != nullptr) {
    struct ncclDevrTeam* t = devr->teamHead;
    devr->teamHead = t->next;
    bool hasLe = false;
    hasLe |= t->mcLeId[0] != NCCL_LE_ID_INVALID || t->mcLeId[1] != NCCL_LE_ID_INVALID;
    if (t->mcPartition.ptr != nullptr || hasLe) {
      for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
        symUnbindTeamMemory(comm, t, m);
        for (int i = 0; i <= 1; i++) {
          NCCLCHECKIGNORE(symUnbindTeamLe(comm, m, t->mcLeId[i]), ret);
        }
      }
    }
#if CUDART_VERSION >= 12010
    // No-op (mcGroup == NULL) for a team bound into the NVLS transport's group.
    NCCLCHECKIGNORE(ncclMcGroupDestroy(&t->mcGroup), ret);
#endif
    bool relMcLeIds = false;
    for (int i = 0; i <= 1; i++) {
      if (t->mcLeId[i] != NCCL_LE_ID_INVALID) {
        // Each rank owns its own local MC reference (created by rank 0, imported by others).
        CUCHECKIGNORE(cuLogicalEndpointDestroy(t->mcLeId[i]));
        relMcLeIds = true;
      }
    }
    if (relMcLeIds) {
      ncclCftLeId mcLeIdBase = t->mcLeId[0] != NCCL_LE_ID_INVALID ? t->mcLeId[0] : t->mcLeId[1] - 1;
      CUCHECKIGNORE(cuLogicalEndpointIdRelease(mcLeIdBase, 2));
    }
    free(t);
  }

  bool relUcLeIds = false;
  for (int i = 0; i <= 1; i++) {
    struct ncclDevrStateCftUc* cftUc = &devr->le[i];
    if (cftUc->baseId != NCCL_LE_ID_INVALID) {
      ncclCftLeId leUcSelf = cftUc->baseId + devr->cftSelf;
      for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
        NCCLCHECKIGNORE(symUnbindTeamLe(comm, m, leUcSelf), ret);
      }
      for (int flatRank = 0; flatRank < devr->cftSize; flatRank++) {
        CUCHECKIGNORE(cuLogicalEndpointDestroy(cftUc->baseId + flatRank));
      }
      relUcLeIds = true;
    }
  }
  if (relUcLeIds) {
    ncclCftLeId ucLeIdBase =
      devr->le[0].baseId != NCCL_LE_ID_INVALID ? devr->le[0].baseId : devr->le[1].baseId - devr->cftSize;
    CUCHECKIGNORE(cuLogicalEndpointIdRelease(ucLeIdBase, devr->cftSize * 2));
    devr->le[0].baseId = NCCL_LE_ID_INVALID;
    devr->le[1].baseId = NCCL_LE_ID_INVALID;
  }
  return ret;
}

static ncclResult_t symMemoryRegisterGin(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  ncclResult_t ret = ncclSuccess;
  int numSegmentsRegistered = 0;
  size_t offset = 0;

  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterGin)) {
    mem->numGinSegments = 1;
    return ncclSuccess;
  }

  NCCLCHECKGOTO(ncclDevrVerifySegmentLayouts(mem, comm), ret, fail);
  NCCLCHECKGOTO(ncclDevrBuildGinSegmentInfos(mem), ret, fail);

  for (int segment = 0; segment < mem->numGinSegments; segment++) {
    int cuMemLocType = mem->ginSegmentInfos[segment].memType;
    int ptrType = (cuMemLocType == CU_MEM_LOCATION_TYPE_HOST_NUMA) ? NCCL_PTR_HOST : NCCL_PTR_CUDA;
    NCCLCHECKGOTO(ncclGinRegister(comm, (char*)mem->primaryAddr + offset, mem->ginSegmentInfos[segment].segmentSize,
                                  mem->ginSegmentInfos[segment].ginHostWins, mem->ginSegmentInfos[segment].ginDevWins,
                                  mem->winFlags, mem->maxGlobalNumSegments > 1, ptrType),
                  ret, fail);
    numSegmentsRegistered++;
    offset += mem->ginSegmentInfos[segment].segmentSize;
  }

  // Cache ginWins for the single segment case to avoid additional pointer dereference on the device
  if (mem->numGinSegments == 1) {
    for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS; i++) {
      mem->ginDevWins[i] = mem->ginSegmentInfos[0].ginDevWins[i];
      mem->ginHostWins[i] = mem->ginSegmentInfos[0].ginHostWins[i];
    }
  }
exit:
  return ret;
fail:
  for (int i = 0; i < numSegmentsRegistered; i++) {
    ncclGinDeregister(comm, mem->ginSegmentInfos[i].ginHostWins);
  }
  free(mem->ginSegmentInfos);
  mem->ginSegmentInfos = nullptr;
  goto exit;
}

static ncclResult_t symMemoryRegisterRma(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterRma)) return ncclSuccess;
  NCCLCHECK(ncclRmaProxyConnectOnce(comm));
  if (mem->maxGlobalNumSegments == 1) {
    NCCLCHECK(ncclRmaProxyRegister(comm, mem->primaryAddr, mem->size, mem->rmaHostWins));
  }
  return ncclSuccess;
}

static void symMemoryDeregisterRma(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterRma)) return;
  if (mem->maxGlobalNumSegments == 1) ncclRmaProxyDeregister(comm, mem->rmaHostWins);
}

// On success we take caller's reference on memHandle.
// Due to multicast binds for each pre-exiting team, this function requires
// caller do a world barrier before returning to user.
static ncclResult_t symMemoryObtain(struct ncclComm* comm, CUmemGenericAllocationHandle* memHandles, int numSegments,
                                    void* memAddr, size_t size, int winFlags, struct ncclDevrMemory** outMem,
                                    bool hasSysmemSegment = false) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  int64_t bigOffset = 0;
  struct segmentInfo {
    int numSegments;
    bool hasSysmemSegment;
    int registerMask;
    size_t totalSize;
    int hostCftMode;
    uint64_t candidateRegistryId; // invalidRegistryId if this rank has no compatible registration
  };
  struct segmentInfo* globalSegmentInfo = nullptr;
  bool ucBound = false;
  bool counted = winFlags & NCCL_WIN_CFT_COUNTED;

  if (counted && size > ncclCftCountedMaxSize) {
    WARN("Window size exceeded limit of 256GB for CFT Counted.");
    return ncclInvalidUsage;
  }

  struct ncclDevrMemory* mem = nullptr;
  constexpr uint64_t invalidRegistryId = UINT64_MAX;
  uint64_t candidateRegistryId = invalidRegistryId;
  uint64_t registryId = invalidRegistryId;
  int maxGlobalNumSegments = 0;
  bool globalHasSysmemSegment = false;

  // Look for an existing registration of the same backing allocation with compatible flags. memHead
  // is head-pushed, so the first match is the most recent one, which is the choice most likely to be
  // shared by the other ranks. This is only a candidate: reuse requires all ranks to agree below.
  for (struct ncclDevrMemory* m = devr->memHead; m != nullptr; m = m->next) {
    if (m->primaryAddr != memAddr || m->size != size || m->numSegments != numSegments || m->winFlags != winFlags) {
      continue;
    }
    // Check if all memHandles that [memAddr, memAddr + size] spans also match
    if (std::equal(m->memHandles, m->memHandles + numSegments, memHandles)) {
      mem = m;
      candidateRegistryId = m->registryId;
      break;
    }
  }

  NCCLCHECKGOTO(ncclCalloc(&globalSegmentInfo, comm->nRanks), ret, fail);

  // We need max segments and global sysmem info to selectively disable some features
  globalSegmentInfo[comm->rank].numSegments = numSegments;
  globalSegmentInfo[comm->rank].hasSysmemSegment = hasSysmemSegment;
  globalSegmentInfo[comm->rank].registerMask = ncclDevrRegisterMaskFromWinFlags(winFlags);
  globalSegmentInfo[comm->rank].totalSize = size;
  globalSegmentInfo[comm->rank].hostCftMode = comm->config.hostCftMode;
  globalSegmentInfo[comm->rank].candidateRegistryId = candidateRegistryId;
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, globalSegmentInfo, sizeof(*globalSegmentInfo)), ret,
                fail_global_segment_info);
  for (int r = 0; r < comm->nRanks; r++) {
    if (globalSegmentInfo[r].registerMask != globalSegmentInfo[comm->rank].registerMask) {
      WARN("Window registration capabilities disagree between rank %d and rank %d", comm->rank, r);
      ret = ncclInvalidUsage;
      goto fail_global_segment_info;
    }
    if (maxGlobalNumSegments < globalSegmentInfo[r].numSegments) {
      maxGlobalNumSegments = globalSegmentInfo[r].numSegments;
    }
    if (globalSegmentInfo[r].hasSysmemSegment) globalHasSysmemSegment = true;
    // Reuse only if every rank found the same registration. A rank which found none has
    // mem == nullptr already, so its invalidRegistryId only has to veto reuse on the others.
    if (globalSegmentInfo[r].candidateRegistryId != candidateRegistryId) mem = nullptr;
    if (globalSegmentInfo[r].hostCftMode != comm->config.hostCftMode) {
      WARN("Communicator ranks have mismatched hostCftMode configuration.");
      ret = ncclInvalidArgument;
      goto fail_global_segment_info;
    }
  }

  if (mem != nullptr) {
    // The decision is unanimous, so all ranks skip the create path's LSA-team collectives.
    for (int segment = 0; segment < numSegments; segment++) {
      CUCHECKIGNORE(cuMemRelease(memHandles[segment]));
    }
    goto exit;
  }

  // Consumed before any fallible create work so that all ranks taking this branch consume the same
  // id, keeping the counter in lockstep even if a rank fails below.
  registryId = devr->nextRegistryId++;

  // New memory.
  NCCLCHECKGOTO(ncclCalloc(&mem, 1), ret, fail_mem);
  NCCLCHECKGOTO(ncclCalloc(&mem->memHandles, numSegments), ret, fail_mem);
  memcpy(mem->memHandles, memHandles, sizeof(*mem->memHandles) * numSegments);
  mem->registryId = registryId;
  mem->primaryAddr = memAddr;
  mem->size = size;
  mem->winFlags = winFlags;
  mem->hasSysmemSegment = hasSysmemSegment;
  mem->numSegments = numSegments;
  mem->maxGlobalNumSegments = maxGlobalNumSegments;
  mem->globalHasSysmemSegment = globalHasSysmemSegment;

  NCCLCHECKGOTO(ncclCalloc(&mem->segmentSizes, numSegments), ret, fail_mem);
  NCCLCHECKGOTO(ncclDevrPopulateSegmentSizes(mem, numSegments), ret, fail_mem);

  NCCLCHECKGOTO(ncclCalloc(&mem->lsaNumSegments, devr->lsaDomainSize), ret, fail_mem);
  mem->lsaMinSize = size;
  mem->cftMinSize = size;
  mem->maxSize = size;
  for (int r = 0; r < devr->lsaDomainSize; r++) {
    int rank = devr->lsaDomainRankList[r];
    mem->lsaNumSegments[r] = globalSegmentInfo[rank].numSegments;
    mem->lsaMinSize = std::min(mem->lsaMinSize, globalSegmentInfo[rank].totalSize);
    mem->maxSize = std::max(mem->maxSize, globalSegmentInfo[rank].totalSize);
  }
  // bigOffset must agree across the LSA domain (flat VA) and the CFT UC team (LE offsets).
  // The CFT UC team contains the LSA team, so this max is identical on every rank that shares either.
  // All windows share bigSpace, so reserve for the CFT team even when this window is not registered for CFT.
  if (comm->gpuCftSupport > 0) {
    ncclTeam_t ucTeam = ncclTeamCft(comm);
    bool cftWindow = ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterCft);
    for (int r = 0; r < ucTeam.nRanks; r++) {
      size_t peerSize = globalSegmentInfo[ncclTeamRankToWorld(comm, ucTeam, r)].totalSize;
      mem->maxSize = std::max(mem->maxSize, peerSize);
      if (cftWindow) mem->cftMinSize = std::min(mem->cftMinSize, peerSize);
    }
  }

  NCCLCHECKGOTO(ncclSpaceAlloc(&devr->bigSpace, devr->bigSize, mem->maxSize, devr->granularity, &bigOffset), ret,
                fail_mem);
  mem->bigOffset = bigOffset;

  // Map LSA-accessible unicast addresses into flat VA space.
  NCCLCHECKGOTO(symMemoryMapLsa(comm, mem), ret, fail_mem_space);

  // If our caller doesn't have a VA then use its LSA flat mapping.
  if (mem->primaryAddr == nullptr) {
    mem->primaryAddr = (char*)devr->lsaFlatBase + devr->lsaDomainSelf * devr->bigSize + mem->bigOffset;
  }

  if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterCft) && comm->gpuCftSupport > 0) {
    ncclTeam_t ucTeam = ncclTeamCft(comm), mcTeam = ncclTeamCftMultimem(comm);
    if (comm->config.hostCftMode != ncclHostCftDisable) {
      // Add the UC and MC team to the teamHead list, and create the corresponding LEs.
      // In case of failure, "enable" will report the error, fallback will skip it.
      NOWARN(ret = symTeamObtain(comm, ucTeam, /*multimem=*/false, counted, /*uc=*/true, /*mc=*/false,
                                 /*outTeam=*/nullptr, /*needBarrier=*/nullptr),
             NCCL_INIT);
      if (ret != ncclSuccess && comm->config.hostCftMode == ncclHostCftEnable) {
        WARN("Failed to obtain the UC team");
        goto fail_mem_space_teams;
      }
      ret = ncclSuccess;

      if (comm->nvlsSupport && comm->gpuCftMulticastSupport) {
        NOWARN(ret = symTeamObtain(comm, mcTeam, /*multimem=*/false, counted, /*uc=*/false, /*mc=*/true,
                                   /*outTeam=*/nullptr, /*needBarrier=*/nullptr),
               NCCL_INIT);
        if (ret != ncclSuccess && comm->config.hostCftMode == ncclHostCftEnable) {
          WARN("Failed to obtain the MC team");
          goto fail_mem_space_teams;
        }
        ret = ncclSuccess;
      }
    }
  }

  // Symmetric kernels may activate CFT before their first counted window is
  // registered. Activate counted counterparts before binding that memory.
  if (counted && ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterCft) &&
      devr->le[0].baseId != NCCL_LE_ID_INVALID) {
    NCCLCHECKGOTO(symTeamObtain(comm, ncclTeamCft(comm), /*multimem=*/false, /*counted=*/true, /*uc=*/true,
                                /*mc=*/false, /*outTeam=*/nullptr, /*needBarrier=*/nullptr),
                  ret, fail_mem_space_teams);
    for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
      if (t->mcLeId[0] == NCCL_LE_ID_INVALID) continue;
      NCCLCHECKGOTO(symTeamObtain(comm, t->team, /*multimem=*/false, /*counted=*/true, /*uc=*/false, /*mc=*/true,
                                  /*outTeam=*/nullptr, /*needBarrier=*/nullptr),
                    ret, fail_mem_space_teams);
    }
  }

  // Bind new memory with each existing team.
  for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
    NCCLCHECKGOTO(symBindTeamMemory(comm, t, mem), ret, fail_mem_space_teams);
    if (ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterCft) && comm->gpuCftSupport) {
      // Only bind to the UC once, all teams share the same UC LE.
      if (t->ucLeId[counted] != NCCL_LE_ID_INVALID && !ucBound) {
        ncclCftLeId_t le = t->ucLeId[counted] + t->team.rank * t->team.stride;
        NCCLCHECKGOTO(symBindTeamLe(comm, mem, le), ret, fail_mem_space_teams);
        ucBound = true;
      }
      // Each team has a different MC LE, bind to all of them.
      if (t->mcLeId[counted] != NCCL_LE_ID_INVALID) {
        NCCLCHECKGOTO(symBindTeamLe(comm, mem, t->mcLeId[counted]), ret, fail_mem_space_teams);
      }
    }
  }

  if (devr->ginEnabled) {
    NCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail_mem_space_teams);
  } else {
    // Default to single segment when GIN is not yet enabled.
    // This will be recomputed in ncclDevrCommCreateInternal when GIN is activated.
    mem->numGinSegments = 1;
  }

  // ginEnabled is set in ncclDevrCommCreateInternal, which might not be called for RMA proxy
  // so we introduce rmaProxyEnabled to track if RMA proxy is enabled
  devr->rmaProxyEnabled = ncclRmaProxyEnabled(comm);
  if (devr->rmaProxyEnabled) {
    NCCLCHECKGOTO(symMemoryRegisterRma(comm, mem), ret, fail_mem_space_teams);
  }

  // Add to list of mems.
  mem->next = devr->memHead;
  devr->memHead = mem;

exit:
  mem->refCount += 1;
  *outMem = mem;
  free(globalSegmentInfo);
  return ret;

fail_mem_space_teams:
  for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
    symUnbindTeamMemory(comm, t, mem);
    if (ucBound) {
      ncclCftLeId_t baseLe = t->ucLeId[counted];
      ncclCftLeId_t le = baseLe == NCCL_LE_ID_INVALID ? NCCL_LE_ID_INVALID : baseLe + t->team.rank * t->team.stride;
      symUnbindTeamLe(comm, mem, le);
      ucBound = false;
    }
    symUnbindTeamLe(comm, mem, t->mcLeId[counted]);
  }
fail_mem_space:
  symMemoryUnmapLsa(mem);
  ncclSpaceFree(&devr->bigSpace, bigOffset, mem->maxSize);
fail_mem:
  if (mem != nullptr) {
    free(mem->lsaMappings);
    free(mem->memHandles);
    free(mem->segmentSizes);
    free(mem->lsaNumSegments);
  }
  free(mem);
fail_global_segment_info:
  free(globalSegmentInfo);
fail:
  return ret;
}

ncclResult_t ncclDevrSuspendCheck(struct ncclComm* comm) {
  struct ncclDevrState* devr = &comm->devrState;
  if (devr->ginEnabled) {
    WARN("GPU suspend unsupported: device communicator has GIN enabled");
    return ncclInvalidUsage;
  }
  if (devr->rmaProxyEnabled) {
    WARN("GPU suspend unsupported: device communicator has Host-RMA enabled");
    return ncclInvalidUsage;
  }
  for (struct ncclDevrTeam* team = devr->teamHead; team; team = team->next) {
    if (team->mcPartition.ptr || team->mcGroup) {
      WARN("GPU suspend unsupported: device team has multicast resources");
      return ncclInvalidUsage;
    }
    for (int i = 0; i < 2; i++) {
      if (team->mcLeId[i] != NCCL_LE_ID_INVALID) {
        WARN("GPU suspend unsupported: device team has a multicast CFT logical endpoint");
        return ncclInvalidUsage;
      }
    }
  }
  if (devr->bigSize != 0) {
    for (int i = 0; i < 2; i++) {
      if (devr->le[i].baseId != NCCL_LE_ID_INVALID) {
        WARN("GPU suspend unsupported: device communicator has a CFT logical endpoint");
        return ncclInvalidUsage;
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclDevrSuspend(struct ncclComm* comm) {
  // The memory manager owns internal resource backing. Release LSA aliases
  // and retained references while CUDA Checkpoint preserves owned backing.
  for (struct ncclDevrMemory* mem = comm->devrState.memHead; mem; mem = mem->next) {
    NCCLCHECK(symMemoryUnmapLsa(mem));
    for (int segment = 0; segment < mem->numSegments; segment++) {
      CUCHECK(cuMemRelease(mem->memHandles[segment]));
      mem->memHandles[segment] = 0;
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclDevrResume(struct ncclComm* comm) {
  for (struct ncclDevrMemory* mem = comm->devrState.memHead; mem; mem = mem->next) {
    size_t offset = 0;
    for (int segment = 0; segment < mem->numSegments; segment++) {
      CUCHECK(cuMemRetainAllocationHandle(&mem->memHandles[segment], (char*)mem->primaryAddr + offset));
      offset += mem->segmentSizes[segment];
    }
    // Reuse the original peer exchange and mapping protocol at the retained VA.
    NCCLCHECK(symMemoryMapLsa(comm, mem));
  }
  return ncclSuccess;
}

static void symMemoryDropRef(struct ncclComm* comm, struct ncclDevrMemory* mem) {
  if (mem != nullptr && 0 == --mem->refCount) {
    struct ncclDevrState* devr = &comm->devrState;
    if (devr->ginEnabled && mem->ginSegmentInfos != nullptr) {
      for (int segment = 0; segment < mem->numGinSegments; segment++) {
        ncclGinDeregister(comm, mem->ginSegmentInfos[segment].ginHostWins);
      }
    }
    if (devr->rmaProxyEnabled) symMemoryDeregisterRma(comm, mem);
    bool counted = mem->winFlags & NCCL_WIN_CFT_COUNTED;
    ncclCftLeId leUcSelf =
      devr->le[counted].baseId == NCCL_LE_ID_INVALID ? NCCL_LE_ID_INVALID : devr->le[counted].baseId + devr->cftSelf;
    symUnbindTeamLe(comm, mem, leUcSelf);
    for (struct ncclDevrTeam* t = devr->teamHead; t != nullptr; t = t->next) {
      symUnbindTeamMemory(comm, t, mem);
      symUnbindTeamLe(comm, mem, t->mcLeId[counted]);
    }
    ncclResult_t unmapResult = symMemoryUnmapLsa(mem);
    if (unmapResult != ncclSuccess) WARN("Failed to unmap LSA memory during deregistration");

    ncclSpaceFree(&devr->bigSpace, mem->bigOffset, mem->maxSize);
    for (int segment = 0; segment < mem->numSegments; segment++) {
      if (mem->memHandles[segment]) CUCHECKIGNORE(cuMemRelease(mem->memHandles[segment]));
    }

    struct ncclDevrMemory** ptr = &devr->memHead;
    while (*ptr != mem) ptr = &(*ptr)->next;
    *ptr = mem->next; // Remove from list.

    if (mem->ownsBacking) NCCLCHECKIGNORE(ncclCudaFree(mem->primaryAddr, comm->memManager), unmapResult);
    free(mem->ginSegmentInfos);
    free(mem->lsaMappings);
    free(mem->lsaNumSegments);
    free(mem->segmentSizes);
    free(mem->memHandles);
    free(mem);
  }
}

static ncclResult_t devAsyncErrorInitOnce(struct ncclComm* comm, cudaStream_t stream) {
  struct ncclDevrState* devr = &comm->devrState;
  if (COMPILER_ATOMIC_LOAD(&devr->errorQueue, std::memory_order_relaxed) != nullptr) return ncclSuccess;
  ncclResult_t ret = ncclSuccess;
  struct ncclDevErrorQueue* queue;
  struct ncclDevAsyncError* asyncErrorHost;
  NCCLCHECK(ncclCudaHostCalloc(&queue, 1));
  NCCLCHECKGOTO(ncclShadowPoolAlloc(&devr->shadows, &devr->asyncError, &asyncErrorHost, stream), ret, fail);
  asyncErrorHost->queue = queue;
  asyncErrorHost->counter = 0;
  asyncErrorHost->blockOnFull = ncclParamDevErrorQueueBlock() != 0;
  CUDACHECKGOTO(cudaMemcpyAsync(devr->asyncError, asyncErrorHost, sizeof(*asyncErrorHost), cudaMemcpyHostToDevice,
                                stream),
                ret, fail);
  COMPILER_ATOMIC_STORE(&devr->errorQueue, queue, std::memory_order_release);
  return ncclSuccess;
fail:
  ncclCudaHostFree(queue);
  return ret;
}

ncclResult_t ncclDevrPollDeviceError(struct ncclComm* comm, ncclResult_t* deviceError, bool* fromQueue) {
  *deviceError = ncclSuccess;
  *fromQueue = false;
  struct ncclDevErrorQueue* queue = COMPILER_ATOMIC_LOAD(&comm->devrState.errorQueue, std::memory_order_acquire);
  if (queue == nullptr) return ncclSuccess;

  uint64_t consumed = COMPILER_ATOMIC_LOAD(&queue->consumed, std::memory_order_relaxed);
  while (COMPILER_ATOMIC_LOAD(&queue->slots[consumed % NCCL_DEV_ERROR_SLOTS].seq, std::memory_order_relaxed) !=
         consumed + 1) {
    uint64_t latest = COMPILER_ATOMIC_LOAD(&queue->consumed, std::memory_order_relaxed);
    if (latest == consumed) {
      *deviceError = consumed > 0 ? ncclInvalidUsage : ncclSuccess;
      return ncclSuccess;
    }
    consumed = latest;
  }
  std::lock_guard<std::mutex> lock(ncclDevErrorMutex);
  consumed = COMPILER_ATOMIC_LOAD(&queue->consumed, std::memory_order_relaxed);
  struct ncclDevErrorSlot* slot = &queue->slots[consumed % NCCL_DEV_ERROR_SLOTS];
  if (COMPILER_ATOMIC_LOAD(&slot->seq, std::memory_order_acquire) == consumed + 1) {
    char formatted[sizeof(slot->text)];
    nccl::utility::devErrorFormat(slot->text, sizeof(slot->text), formatted, sizeof(formatted));
    WARN("Device error on rank %d (block %u thread %u): %s", comm->rank, slot->block, slot->thread, formatted);
    *deviceError = (ncclResult_t)slot->ret;
    *fromQueue = true;
    COMPILER_ATOMIC_STORE(&queue->consumed, consumed + 1, std::memory_order_release);
  } else {
    *deviceError = consumed > 0 ? ncclInvalidUsage : ncclSuccess;
  }
  return ncclSuccess;
}

ncclResult_t ncclDevrReportedDeviceError(struct ncclComm* comm) {
  struct ncclDevErrorQueue* queue = COMPILER_ATOMIC_LOAD(&comm->devrState.errorQueue, std::memory_order_acquire);
  if (queue == nullptr) return ncclSuccess;
  return COMPILER_ATOMIC_LOAD(&queue->consumed, std::memory_order_relaxed) > 0 ? ncclInvalidUsage : ncclSuccess;
}

ncclResult_t ncclDevrErrorQueueFree(struct ncclComm* comm) {
  struct ncclDevErrorQueue* queue = COMPILER_ATOMIC_LOAD(&comm->devrState.errorQueue, std::memory_order_relaxed);
  if (queue == nullptr) return ncclSuccess;
  COMPILER_ATOMIC_STORE(&comm->devrState.errorQueue, (struct ncclDevErrorQueue*)nullptr, std::memory_order_release);
  NCCLCHECK(ncclCudaHostFree(queue));
  return ncclSuccess;
}

// Prints the device errors still queued when the communicator is torn down. In drop mode, prints up to one queue's
// worth of ready entries without waiting. In block mode, consuming entries also releases device threads blocked on a
// full queue, so draining continues until no new entry has arrived for the grace period.
static void devErrorQueueDrain(struct ncclComm* comm) {
  struct ncclDevErrorQueue* queue = COMPILER_ATOMIC_LOAD(&comm->devrState.errorQueue, std::memory_order_acquire);
  if (queue == nullptr) return;
  int drained = 0;
  ncclResult_t err;
  bool popped;
  if (ncclParamDevErrorQueueBlock()) {
    uint64_t consumed = COMPILER_ATOMIC_LOAD(&queue->consumed, std::memory_order_relaxed);
    if (COMPILER_ATOMIC_LOAD(&queue->slots[consumed % NCCL_DEV_ERROR_SLOTS].seq, std::memory_order_relaxed) ==
        consumed + 1) {
      const uint64_t graceNs = ncclParamDevErrorDrainGraceMs() * 1000000ULL;
      uint64_t lastEntry = clockNano();
      // Poll until graceNs elapses without a new entry.
      while (clockNano() - lastEntry < graceNs) {
        if (ncclDevrPollDeviceError(comm, &err, &popped) != ncclSuccess) break;
        if (popped) {
          drained++;
          lastEntry = clockNano();
        } else {
          std::this_thread::yield();
        }
      }
    }
  } else {
    while (drained < NCCL_DEV_ERROR_SLOTS) {
      if (ncclDevrPollDeviceError(comm, &err, &popped) != ncclSuccess || !popped) break;
      drained++;
    }
  }
  if (drained > 0) INFO(NCCL_DESTROY, "Drained %d device errors at communicator teardown", drained);
  uint64_t dropped = COMPILER_ATOMIC_LOAD(&queue->dropped, std::memory_order_relaxed);
  if (dropped > 0) {
    WARN("Dropped %lu device error reports on rank %d because the error queue was full", (unsigned long)dropped,
         comm->rank);
  }
}

static ncclResult_t symWindowTableInitOnce(struct ncclComm* comm, cudaStream_t stream) {
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevCommWindowTable* tableDev = devr->windowTable;
  if (tableDev == nullptr) {
    // Create on first need.
    NCCLCHECK(ncclShadowPoolAlloc<ncclDevCommWindowTable>(&devr->shadows, &tableDev, nullptr, stream));
    devr->windowTable = tableDev;
  }
  return ncclSuccess;
}

static ncclResult_t symWindowInitGin(struct ncclDevrState* devr, struct ncclDevrMemory* mem,
                                     struct ncclWindow_vidmem* winDevHost, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  if (!ncclDevrWinRegEnabled(mem->winFlags, ncclDevrRegisterGin)) return ret;
  struct ncclSegmentWindow* segmentWindowsDev;
  NCCLCHECK(ncclDevrAllocAndPopulateSegmentWindows(devr, mem, stream, &segmentWindowsDev));
  winDevHost->ginMultiSegmentWins = segmentWindowsDev;
  winDevHost->numSegments = mem->numGinSegments;
  for (int i = 0; i < NCCL_GIN_MAX_CONNECTIONS; i++) {
    winDevHost->ginWinsDefaultBackend[i] = mem->ginDevWins[i];
  }
  return ret;
}

// Initialize metadata for addressing all LSA-capable peers, including peers outside the regular LSA team.
// ncclGetLsaPointer uses lsaFlatBase + lsaTeamRank*stride4G, while ncclGetPeerPointer uses the more general
// world-rank-indexed lsaPeerDelta4G table, whose entries are signed 4-GiB offsets from lsaFlatBase. An invalid entry
// identifies a peer requiring GIN.
static ncclResult_t symLsaPeerDelta4GInitOnce(struct ncclComm* comm, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  int* peerDelta4GDev = nullptr;
  int* peerDelta4GHost = nullptr;
  if (devr->lsaPeerDelta4GDev != nullptr) return ncclSuccess;
  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
  int stride4G = devr->bigSize >> 32;

  NCCLCHECKGOTO(ncclShadowPoolAlloc(&devr->shadows, sizeof(int) * comm->nRanks, (void**)&peerDelta4GDev,
                                    (void**)&peerDelta4GHost, stream),
                ret, fail);
  for (int r = 0; r < comm->nRanks; r++) peerDelta4GHost[r] = NCCL_LSA_PEER_DELTA4G_INVALID;
  for (int r = 0; r < devr->lsaDomainSize; r++) {
    peerDelta4GHost[devr->lsaDomainRankList[r]] = (r - lsaDomainTeamRank0) * stride4G;
  }
  CUDACHECKGOTO(cudaMemcpyAsync(peerDelta4GDev, peerDelta4GHost, sizeof(int) * comm->nRanks, cudaMemcpyHostToDevice,
                                stream),
                ret, fail);

  devr->lsaPeerDelta4GDev = peerDelta4GDev;
  return ncclSuccess;

fail:
  if (peerDelta4GDev != nullptr) NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, peerDelta4GDev, stream), ret);
  return ret;
}

// On success we take callers reference on `mem`.
static ncclResult_t symWindowCreate(struct ncclComm* comm, struct ncclDevrMemory* mem, size_t memOffset, void* userPtr,
                                    size_t userSize, int winFlags, void* localReg, struct ncclWindow_vidmem** outWinDev,
                                    struct ncclDevrWindow** outWin, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclDevrWindow* win = nullptr;
  struct ncclWindow_vidmem* winDev = nullptr;
  struct ncclWindow_vidmem* winDevHost = nullptr;
  struct ncclDevCommWindowTable* tableDev = nullptr;
  struct ncclDevCommWindowTable::Entry* pendingEntryDev = nullptr;
  struct ncclDevCommWindowTable::Entry* pendingEntryHost = nullptr;
  struct ncclDevCommWindowTable** pendingNextHost = nullptr;
  struct ncclDevCommWindowTable* pendingNextDev = nullptr;
  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;

  NCCLCHECK(symLsaPeerDelta4GInitOnce(comm, stream));

  NCCLCHECKGOTO(ncclCalloc(&win, 1), ret, fail);
  win->memory = mem;
  win->size = userSize;
  win->bigOffset = mem->bigOffset + memOffset;
  win->winFlags = winFlags;
  win->localRegHandle = localReg;
  if (userPtr == nullptr) {
    // Null means caller has no VA and will use its P2P-domain slot.
    win->userPtr = userPtr = (char*)devr->lsaFlatBase + devr->lsaDomainSelf * devr->bigSize + mem->bigOffset;
    userAddr = reinterpret_cast<uintptr_t>(userPtr);
  } else {
    win->userPtr = userPtr;
  }

  NCCLCHECKGOTO(ncclShadowPoolAlloc(&devr->shadows, &winDev, &winDevHost, stream), ret, fail);
  win->vidmem = winDev;
  winDevHost->lsaFlatBase = (char*)devr->lsaFlatBase + lsaDomainTeamRank0 * devr->bigSize + win->bigOffset;
  winDevHost->mcOffset4K = win->bigOffset >> 12;
  winDevHost->stride4G = devr->bigSize >> 32;
  winDevHost->winFlags = winFlags;
  winDevHost->lsaRank = devr->lsaTeamSelf;
  winDevHost->cftFlatRank = devr->cftSelf;
  winDevHost->worldRank = comm->rank;
  winDevHost->lsaPeerDelta4G = devr->lsaPeerDelta4GDev;
  winDevHost->winHost = (void*)win;
  winDevHost->ginOffset4K = memOffset >> 12;
  winDevHost->ucLeIdBase = winFlags & NCCL_WIN_CFT_COUNTED ? devr->le[1].baseId : devr->le[0].baseId;
  if (devr->ginEnabled) {
    NCCLCHECKGOTO(symWindowInitGin(devr, mem, winDevHost, stream), ret, fail);
  }
  CUDACHECKGOTO(cudaMemcpyAsync(winDev, winDevHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice, stream),
                ret, fail);

  // Ensure devr->windowTable exists.
  NCCLCHECKGOTO(symWindowTableInitOnce(comm, stream), ret, fail);
  tableDev = devr->windowTable;
  while (true) {
    struct ncclDevCommWindowTable* tableHost;
    NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, tableDev, &tableHost), ret, fail);
    int i = 0;
    while (i < 32 && tableHost->entries[i].window != nullptr) i += 1;
    if (i < 32) {
      pendingEntryHost = &tableHost->entries[i];
      pendingEntryHost->base = userAddr;
      pendingEntryHost->size = userSize;
      pendingEntryHost->window = winDev;
      CUDACHECKGOTO(cudaMemcpyAsync(&tableDev->entries[i], pendingEntryHost, sizeof(*pendingEntryHost),
                                    cudaMemcpyHostToDevice, stream),
                    ret, fail);
      pendingEntryDev = &tableDev->entries[i];
      break;
    }
    if (tableHost->next == nullptr) {
      pendingNextHost = &tableHost->next;
      NCCLCHECKGOTO(ncclShadowPoolAlloc<ncclDevCommWindowTable>(&devr->shadows, &pendingNextDev, nullptr, stream), ret,
                    fail);
      *pendingNextHost = pendingNextDev;
      CUDACHECKGOTO(cudaMemcpyAsync(&tableDev->next, pendingNextHost, sizeof(*pendingNextHost), cudaMemcpyHostToDevice,
                                    stream),
                    ret, fail);
      pendingNextHost = nullptr;
      pendingNextDev = nullptr;
    }
    tableDev = tableHost->next;
  }

  { // insert into winSorted[]
    int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
    struct ncclDevrWindowSorted winSort;
    winSort.userAddr = userAddr;
    winSort.size = userSize;
    winSort.win = win;
    listInsert(&devr->winSorted, &devr->winSortedCapacity, &devr->winSortedCount, i, winSort);
  }

exit:
  if (outWinDev) *outWinDev = winDev;
  if (outWin) *outWin = win;
  return ret;

fail:
  if (pendingEntryHost != nullptr) {
    memset(pendingEntryHost, 0, sizeof(*pendingEntryHost));
    if (pendingEntryDev != nullptr) {
      CUDACHECKIGNORE(cudaMemsetAsync(pendingEntryDev, 0, sizeof(*pendingEntryDev), stream));
    }
  }
  if (pendingNextHost != nullptr) {
    *pendingNextHost = nullptr;
  }
  if (pendingNextDev != nullptr) {
    NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, pendingNextDev, stream), ret);
  }
  if (winDevHost != nullptr && winDevHost->ginMultiSegmentWins != nullptr) {
    NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, winDevHost->ginMultiSegmentWins, stream), ret);
  }
  NCCLCHECKIGNORE(ncclShadowPoolFree(&devr->shadows, winDev, stream), ret);
  winDev = nullptr;
  free(win);
  win = nullptr;
  goto exit;
}

static ncclResult_t symWindowDestroy(struct ncclComm* comm, struct ncclWindow_vidmem* winDev, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclWindow_vidmem* winDevHost;
  struct ncclDevrWindow* winHost;

  NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, winDev, &winDevHost), ret, fail);
  winHost = (struct ncclDevrWindow*)winDevHost->winHost;

  symMemoryDropRef(comm, winHost->memory);

  {
    struct ncclDevCommWindowTable* tableDev = devr->windowTable;
    while (true) {
      struct ncclDevCommWindowTable* tableHost;
      NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, tableDev, &tableHost), ret, remove_winSorted);
      int i = 0;
      while (i < 32 && tableHost->entries[i].window != winDev) i += 1;
      if (i < 32) {
        memset(&tableHost->entries[i], 0, sizeof(tableHost->entries[i]));
        CUDACHECKGOTO(cudaMemsetAsync(&tableDev->entries[i], 0, sizeof(tableDev->entries[i]), stream), ret,
                      remove_winSorted);
        break;
      }
      if (tableHost->next == nullptr) break; // Error didn't find window in table
      tableDev = tableHost->next;
    }
  }

  if (winDevHost->ginMultiSegmentWins != nullptr) {
    NCCLCHECKGOTO(ncclShadowPoolFree(&devr->shadows, winDevHost->ginMultiSegmentWins, stream), ret, remove_winSorted);
  }

  NCCLCHECKGOTO(ncclShadowPoolFree(&devr->shadows, winDev, stream), ret, remove_winSorted);

  NCCLCHECKGOTO(ncclCommDeregister(comm, winHost->localRegHandle), ret, remove_winSorted);

remove_winSorted:
  {
    uintptr_t userAddr = (uintptr_t)winHost->userPtr;
    int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
    i -= 1; // least upper bound is just after ours.

    // The same address may be registered by several windows, and their entries are contiguous
    // below the least upper bound, so scan that block for the window being destroyed.
    bool found = false;
    for (; i >= 0; --i) {
      if (devr->winSorted[i].userAddr != userAddr) break;
      if (devr->winSorted[i].win != winHost) continue;

      listRemove(devr->winSorted, &devr->winSortedCount, i);
      found = true;
      break;
    }

    if (!found) {
      WARN("Window %p not found in sorted window list.", winHost);
      if (ret == ncclSuccess) ret = ncclInternalError;
    }
  }
  // Remove the just deallocated window from the table storing the communicator pointer
  {
    std::lock_guard<std::mutex> lock(ncclWindowMapMutex);
    NCCLCHECKIGNORE(ncclIntruAddressMapRemove(&ncclWindowMap, winDev), ret);
  }

  free(winHost);
fail:
  return ret;
}

ncclResult_t ncclDevrWindowRegisterInGroup(struct ncclComm* comm, void* userPtr, size_t userSize, int winFlags,
                                           ncclWindow_t* outWinDev) {
  ncclResult_t ret = ncclSuccess;
  CUdeviceptr memAddr = 0;
  size_t memSize = 0;
  CUmemGenericAllocationHandle* memHandles = nullptr;
  size_t memOffset;
  struct ncclDevrMemory* mem = nullptr;
  cudaStream_t stream = nullptr;
  void* localRegHandle = nullptr;
  struct ncclDevrWindow* winHost = nullptr;
  int numSegments = 0;
  size_t offset = 0;
  bool hasSysmemSegment = false;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));

  if ((winFlags & NCCL_WIN_CFT_COUNTED) && !comm->gpuCftCountedSupport) {
    WARN("User requested COUNTED but the communicator does not support it");
    ret = ncclInvalidArgument;
    goto fail;
  }

  NCCLCHECKGOTO(ncclCommRegister(comm, userPtr, userSize, &localRegHandle), ret, fail);

  if (winFlags & NCCL_WIN_COLL_SYMMETRIC) {
    // Defer symmetric kernel init until at least one window with that flag exists.
    NCCLCHECKGOTO(ncclSymkInitOnce(comm), ret, fail_locReg);
  }

  // Get underlying cumem base address and number of mapped physical segments that userPtr spans
  NCCLCHECKGOTO(ncclCuMemGetAddressRange(reinterpret_cast<CUdeviceptr>(userPtr), userSize, &memAddr, &memSize,
                                         &numSegments, &hasSysmemSegment),
                ret, fail_locReg);
  NCCLCHECKGOTO(ncclCalloc(&memHandles, numSegments), ret, fail_locReg);

  NCCLCHECKGOTO(ncclDevrCheckRegistrationSupport(userPtr, userSize, comm, hasSysmemSegment, winFlags), ret,
                fail_locReg);

  memOffset = reinterpret_cast<CUdeviceptr>(userPtr) - memAddr;
  if (memOffset % NCCL_WIN_REQUIRED_ALIGNMENT != 0) {
    WARN("Window address must be suitably aligned.");
    ret = ncclInvalidArgument;
    goto fail_locReg;
  }

  // Retain all handles and validate segment location types
  for (int segment = 0; segment < numSegments; segment++) {
    size_t baseSendSize;
    CUCHECK(cuMemGetAddressRange(nullptr, &baseSendSize, memAddr + offset));
    CUCHECKGOTO(cuMemRetainAllocationHandle(&memHandles[segment], (void*)(reinterpret_cast<char*>(memAddr) + offset)),
                ret, fail_locReg);
    NCCLCHECKGOTO(ncclDevrValidateHandleLocationType(memHandles[segment], segment), ret, fail_locReg);
    offset += baseSendSize;
  }

  // Trade cumem handles for ncclDevrMemory*
  NCCLCHECKGOTO(symMemoryObtain(comm, memHandles, numSegments, (void*)memAddr, memSize, winFlags, &mem,
                                hasSysmemSegment),
                ret, fail_locReg_memHandle);
  memset(memHandles, 0, numSegments * sizeof(*memHandles)); // symMemoryObtain took our reference

  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ret, fail_locReg_memHandle_mem);

  NCCLCHECKGOTO(symWindowCreate(comm, mem, memOffset, userPtr, userSize, winFlags, localRegHandle, outWinDev, &winHost,
                                stream),
                ret, fail_locReg_memHandle_mem_stream);
  mem = nullptr; // symWindowCreate took our reference

  CUDACHECKGOTO(cudaStreamSynchronize(stream), ret, fail_locReg_memHandle_mem_stream_win);

  // symMemoryObtain and symWindowCreate need a barrier.
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xbeef), ret,
                fail_locReg_memHandle_mem_stream_win);

  {
    std::lock_guard<std::mutex> lock(ncclWindowMapMutex);
    // Set intrusive map fields directly on winHost
    winHost->comm = comm;
    winHost->next = nullptr; // Initialize next pointer
    // Since windows are unique and belong to a single communicator,
    // it is not necessary to check if the insert would overwrite existing entries
    NCCLCHECKGOTO(ncclIntruAddressMapInsert(&ncclWindowMap, *outWinDev, winHost), ret,
                  fail_locReg_memHandle_mem_stream_win);
    INFO(NCCL_ALLOC, "Inserted window %p into address map, ret=%d", *outWinDev, ret);
  }

  cudaStreamDestroy(stream);
  free(memHandles);
  cudaThreadExchangeStreamCaptureMode(&captureMode);
  return ret;

fail_locReg_memHandle_mem_stream_win:
  symWindowDestroy(comm, *outWinDev, stream);
  *outWinDev = nullptr;
  cudaStreamSynchronize(stream);
fail_locReg_memHandle_mem_stream:
  cudaStreamDestroy(stream);
fail_locReg_memHandle_mem:
  symMemoryDropRef(comm, mem);
fail_locReg_memHandle:
  for (int idx = 0; idx < numSegments; idx++) {
    if (memHandles[idx] != 0x0ULL) CUCHECKIGNORE(cuMemRelease(memHandles[idx]));
  }
  free(memHandles);
fail_locReg:
  ncclCommDeregister(comm, localRegHandle);
fail:
  cudaThreadExchangeStreamCaptureMode(&captureMode);
  *outWinDev = nullptr;
  return ret;
}

static ncclResult_t deepCopyDevCommRequirements(struct ncclDevCommRequirements const* src,
                                                struct ncclDevCommRequirements** dst) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevResourceRequirements** dstRes;
  struct ncclTeamRequirements** dstTeam;

  NCCLCHECK(ncclCalloc(dst, 1));
  **dst = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;

  // Copy the entire struct now and update linked lists later.  Because of backwards compatibility, the source may
  // actually be smaller than the type would imply.
  memcpy(*dst, src, src->size);
  (*dst)->resourceRequirementsList = nullptr;
  (*dst)->teamRequirementsList = nullptr;
  (*dst)->ginCustomArray = nullptr;

  // One-off backwards compat to handle the fact that prior to 2.33,
  // src->size included padding, so the above memcpy could erase some fields.
  if (src->version < NCCL_VERSION(2, 33, 0)) {
    (*dst)->ginSpecializations = NCCL_GIN_SPECIALIZATION_NONE;
    if (src->version < NCCL_VERSION(2, 30, 5)) {
      (*dst)->ginStrongSignalsRequired = true;
      (*dst)->ginVaSignalsRequired = true;
      if (src->version < NCCL_VERSION(2, 30, 1)) {
        (*dst)->ginTrafficClass = NCCL_CONFIG_UNDEF_INT;
      }
    }
  }

  dstRes = &(*dst)->resourceRequirementsList;
  for (struct ncclDevResourceRequirements* rr = src->resourceRequirementsList; rr != nullptr; rr = rr->next) {
    NCCLCHECKGOTO(ncclCalloc(dstRes, 1), ret, fail);
    memcpy(*dstRes, rr, sizeof(struct ncclDevResourceRequirements));
    (*dstRes)->next = nullptr;
    dstRes = &(*dstRes)->next;
  }

  dstTeam = &(*dst)->teamRequirementsList;
  for (struct ncclTeamRequirements* tr = src->teamRequirementsList; tr != nullptr; tr = tr->next) {
    NCCLCHECKGOTO(ncclCalloc(dstTeam, 1), ret, fail);
    memcpy(*dstTeam, tr, sizeof(struct ncclTeamRequirements));
    (*dstTeam)->next = nullptr;
    dstTeam = &(*dstTeam)->next;
  }

  if ((*dst)->ginCustomArrayCount > 0 && src->ginCustomArray != nullptr) {
    NCCLCHECKGOTO(ncclCalloc(&(*dst)->ginCustomArray, (*dst)->ginCustomArrayCount), ret, fail);
    memcpy((*dst)->ginCustomArray, src->ginCustomArray, (*dst)->ginCustomArrayCount * sizeof(int));
  }

exit:
  return ret;
fail:
  freeDevCommRequirements(*dst);
  *dst = nullptr;
  goto exit;
}

void freeDevCommRequirements(struct ncclDevCommRequirements* reqs) {
  if (reqs) {
    while (reqs->resourceRequirementsList) {
      struct ncclDevResourceRequirements* rr_next = reqs->resourceRequirementsList->next;
      free(reqs->resourceRequirementsList);
      reqs->resourceRequirementsList = rr_next;
    }

    while (reqs->teamRequirementsList) {
      struct ncclTeamRequirements* tr_next = reqs->teamRequirementsList->next;
      free(reqs->teamRequirementsList);
      reqs->teamRequirementsList = tr_next;
    }

    free(reqs->ginCustomArray);
    free(reqs);
  }
}

bool ncclGinResourcesRequested(struct ncclDevCommRequirements const* reqs) {
  bool requestedGinResources = reqs->ginSignalCount > 0 || reqs->ginCounterCount > 0 || reqs->barrierCount > 0 ||
                               reqs->railGinBarrierCount > 0 || reqs->worldGinBarrierCount > 0;

  struct ncclDevResourceRequirements* node = reqs->resourceRequirementsList;
  while (!requestedGinResources && node != nullptr) {
    requestedGinResources = node->ginSignalCount > 0 || node->ginCounterCount > 0;
    node = node->next;
  }

  return requestedGinResources;
}

#if defined(NCCL_OS_LINUX)
#include "nccl_device/gin/gdaki/gin_gdaki_device_host_common.h"
static void ncclDevCommGdakiDump(void* handle) {
  struct ncclGinGdakiGPUContext ctx;
  if (cudaMemcpy(&ctx, handle, sizeof(ctx), cudaMemcpyDeviceToHost) == cudaSuccess) {
    printf("    GDAKI qp %p companion qp %p sink buffer lkey %x\n", ctx.gdqp, ctx.companion_gdqp, ctx.sink_buffer_lkey);
    printf("    GDAKI counters %p rkeys %p lkey %x offset %d\n", ctx.counters_table.buffer, ctx.counters_table.rkeys,
           ctx.counters_table.lkey, ctx.counters_table.offset);
    printf("    GDAKI signals  %p rkeys %p lkey %x offset %d\n", ctx.signals_table.buffer, ctx.signals_table.rkeys,
           ctx.signals_table.lkey, ctx.signals_table.offset);
  }
}

static void ncclDevCommEfaGdaDump(void* handle) {
  printf("    EFA_GDA handle %p\n", handle);
}

#include "nccl_device/gin/mrc/gin_mrc_dev.h"
static void ncclDevCommMrcDump(void* handle) {
  struct ncclGinMrcGPUContext ctx;
  if (cudaMemcpy(&ctx, handle, sizeof(ctx), cudaMemcpyDeviceToHost) == cudaSuccess) {
    printf("    MRC qps %p peers %p self loop %s\n", ctx.qps, ctx.peers, ctx.self_loop_off ? "off" : "on");
    printf("    MRC signals %p base %p rdw ids %u counters %p\n", ctx.signals, ctx.signal_base, ctx.rdw_signal_base,
           ctx.counters);
  }
}

#include "nccl_device/gin/proxy/gin_proxy_device_host_common.h"
static void ncclDevCommProxyDump(void* handle) {
  ncclGinProxyGpuCtx_t ctx;
  if (cudaMemcpy(&ctx, handle, sizeof(ctx), cudaMemcpyDeviceToHost) == cudaSuccess) {
    printf("    PROXY nranks %d queue size %d queues %p\n", ctx.nranks, ctx.queueSize, ctx.queues);
    printf("    PROXY pis %p cis %p counters %p signals %p\n", ctx.pis, ctx.cis, ctx.counters, ctx.signals);
  }
}
#elif defined(NCCL_OS_WINDOWS)
static void ncclDevCommGdakiDump(void* handle) {
  printf("    GDAKI handle %p (detailed dump not available on Windows)\n", handle);
}
static void ncclDevCommEfaGdaDump(void* handle) {
  printf("    EFA_GDA handle %p (detailed dump not available on Windows)\n", handle);
}
static void ncclDevCommMrcDump(void* handle) {
  printf("    MRC handle %p (detailed dump not available on Windows)\n", handle);
}
static void ncclDevCommProxyDump(void* handle) {
  printf("    PROXY handle %p (detailed dump not available on Windows)\n", handle);
}
#endif /* !NCCL_OS_WINDOWS */

void ncclDevCommDump(struct ncclDevComm* devComm) {
  printf("**** Dev Comm Dump %p ****\n", devComm);
  printf(" Rank %d/%d CPC32 %d\n", devComm->rank, devComm->nRanks, devComm->nRanks_rcp32);
  printf(" LSA Rank %d/%d CPC32 %d\n", devComm->lsaRank, devComm->lsaSize, devComm->lsaSize_rcp32);
  printf(" CFT Rank %d/%d, CFT-MM Rank %d/%d\n", devComm->cftRank, devComm->cftSize, devComm->cftMultimemRank,
         devComm->cftMultimemSize);
  printf("\n");
  printf(" GIN\n");
  printf("  Connection stride %d\n", devComm->ginConnectionStride);
  printf("  Context stride %d\n", devComm->ginContextStride);
  printf("  Connections %d\n", devComm->ginConnectionCount);
  for (int c = 0; c < devComm->ginConnectionCount; c++) {
    printf("   [%d] %d %p\n", c, devComm->ginNetDeviceTypes[c], devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_GDAKI) ncclDevCommGdakiDump(devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_EFA_GDA) ncclDevCommEfaGdaDump(devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_MRC_GDA) ncclDevCommMrcDump(devComm->ginHandles[c]);
    if (devComm->ginNetDeviceTypes[c] == NCCL_GIN_TYPE_PROXY) ncclDevCommProxyDump(devComm->ginHandles[c]);
  }
  printf("  Signals  %d shadows %p\n", devComm->ginSignalCount, devComm->ginSignalShadows);
  printf("  Contexts %d\n", devComm->ginContextCount);
  printf("\n");
  printf(" Abort flag %p\n", devComm->abortFlag);
  printf(" LSA Barriers count %d handle %d\n", devComm->lsaBarrier.nBarriers, devComm->lsaBarrier.bufHandle);
  printf(" Hybrid Barriers count %d LSA handle %d GIN Rail Barrier signal0 %d GIN World Barrier signal0 %d\n",
         devComm->hybridLsaBarrier.nBarriers, devComm->hybridLsaBarrier.bufHandle,
         devComm->hybridRailGinBarrier.signal0, devComm->hybridDenseGinBarrier.signal0);
  printf(" GIN Rail Barrier signal0 %d\n", devComm->railGinBarrier.signal0);
  printf(" GIN World Barrier signal0 %d\n", devComm->worldGinBarrier.signal0);
}

ncclResult_t ncclDevrCommCreateInternal(struct ncclComm* comm, struct ncclDevCommRequirements* reqs,
                                        struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrState* devr = &comm->devrState;
  struct ncclTeam world = ncclTeamWorld(comm);
  struct ncclTeam lsa = ncclTeamInnerFactor(world, devr->lsaTeamSize);
  bool ginActivated = false;
  bool cftUcActivated = false;
  bool hasCountedCftMemory = symHasCountedCftMemory(devr);
  struct ncclDevrTeam* tmLsa;
  ncclTeam_t ucTeam, mcTeam;
  size_t bufSizeTotal;
  int nGinContexts = reqs->ginContextCount;
  int ginSignalTotal = 0, ginCounterTotal = 0;
  struct ncclDevResourceRequirements* resReqsHead = reqs->resourceRequirementsList;
  struct ncclDevResourceRequirements lsaBarReq;
  struct ncclDevResourceRequirements hybridLsaBarrierReq;
  cudaStream_t stream = nullptr;
  struct ncclDevResourceRequirements railGinBarrierReq;
  struct ncclDevResourceRequirements hybridRailGinBarrierReq;
  struct ncclDevResourceRequirements hybridDenseGinBarrierReq;
  int ginStride, denseBarrierCount;
  ncclTeam_t denseGinTeam;
  struct ncclDevResourceRequirements worldGinBarrierReq;
  struct ncclGinBarrierReq ginBarrierReqs[4];
  struct ncclDevResourceRequirements cftBarReq;
  struct ncclDevResourceRequirements cftMcBarReq;
  CUmemGenericAllocationHandle memHandle = 0x0;
  void* resourceBacking = nullptr;
  struct ncclDevrMemory* mem = nullptr;
  struct ncclDevrWindow* win = nullptr;
  struct ncclWindow_vidmem* winHost = nullptr;
  size_t ginSignalShadowsOffset = 0;
  void* outDevCommPreserve = nullptr;
  struct ncclDevComm outDevCommTmp;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;
  struct ncclDevCommCompat* devCompat;
  NCCLCHECK(getNcclVersionCompat(deviceCodeVersion, &devCompat));

  // This function always operates on the current version of the ncclDevResourceRequirements structure, thanks
  // to the deepCopyDevCommRequirements() function, so version checks are not needed.  The data in reqs can also
  // be changed by this function, which is again OK thanks to the fact that it's not a user-supplied structure.
  ncclGinConnectionType_t requestedConnectionType = reqs->ginConnectionType;

  if (reqs->ginForceEnable) {
    INFO(NCCL_INIT, "ginForceEnable set to true, defaulting ginConnectionType to NCCL_GIN_CONNECTION_FULL");
    INFO(NCCL_INIT, "ginForceEnable is being deprecated in favor of explicitly setting ginConnectionType!");
    requestedConnectionType = NCCL_GIN_CONNECTION_FULL;
  }

  bool requestedGinResources = ncclGinResourcesRequested(reqs);
  if (requestedGinResources && requestedConnectionType == NCCL_GIN_CONNECTION_NONE) {
    WARN("User requested GIN resources but did not request GIN to be enabled!");
    return ncclInvalidArgument;
  }

  if (requestedConnectionType != NCCL_GIN_CONNECTION_NONE) {
    if (comm->globalGinSupport == NCCL_GIN_CONNECTION_NONE) {
      WARN("User requested GIN but not all ranks in the communicator support GIN");
      return ncclInvalidArgument;
    }
    if (requestedConnectionType == NCCL_GIN_CONNECTION_FULL) {
      if (comm->globalGinSupport == NCCL_GIN_CONNECTION_RAIL) {
        WARN("User requested GIN connection type NCCL_GIN_CONNECTION_FULL but the communicator supports only "
             "NCCL_GIN_CONNECTION_RAIL");
        return ncclInvalidArgument;
      }
    }
    ginActivated = !devr->ginEnabled;
    devr->ginEnabled = true;
  }

  if (reqs->worldGinBarrierCount > 0 && requestedConnectionType == NCCL_GIN_CONNECTION_RAIL) {
    WARN("Cannot create worldGinBarrier with NCCL_GIN_CONNECTION_RAIL.");
    return ncclInvalidArgument;
  }

  if (requestedConnectionType == NCCL_GIN_CONNECTION_CUSTOM_STRIDE && reqs->ginCustomStride == 0) {
    WARN("Cannot create DevComm with a GIN rank stride of 0. To disable GIN, set reqs->ginConnectionType to "
         "NCCL_GIN_CONNECTION_NONE.");
    return ncclInvalidUsage;
  }

  if (requestedConnectionType == NCCL_GIN_CONNECTION_CUSTOM_ARRAY) {
    if (reqs->ginCustomArrayCount < 0 || (reqs->ginCustomArrayCount > 0 && reqs->ginCustomArray == nullptr)) {
      WARN(
        "Cannot create DevComm with NCCL_GIN_CONNECTION_CUSTOM_ARRAY and ginCustomArrayCount %d and ginCustomArray %p.",
        reqs->ginCustomArrayCount, reqs->ginCustomArray);
      return ncclInvalidUsage;
    }
    if (reqs->barrierCount > 0 || reqs->railGinBarrierCount > 0 || reqs->worldGinBarrierCount > 0) {
      WARN("Cannot create GIN barriers with NCCL_GIN_CONNECTION_CUSTOM_ARRAY.");
      return ncclInvalidArgument;
    }
  }

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));

  if (ginActivated) {
    NCCLCHECKGOTO(ncclGinConnectOnce(comm), ret, fail);
    // Register all preexisting memories with GIN. Update the windows later when
    // we have a stream.
    for (struct ncclDevrMemory* mem = devr->memHead; mem != nullptr; mem = mem->next) {
      NCCLCHECKGOTO(symMemoryRegisterGin(comm, mem), ret, fail);
    }
  }

  // If we have a copy callback for backwards compatibility, we use a temporary buffer for the devComm and, once we're
  // finished, we let the callback copy the data over.
  if (devCompat && devCompat->devCommCopyNewToOld) {
    outDevCommPreserve = outDevComm;
    outDevComm = &outDevCommTmp;
  }

  memset(outDevComm, 0, sizeof(*outDevComm));
  outDevComm->ucLeId = NCCL_LE_ID_INVALID;
  outDevComm->mcLeId = NCCL_LE_ID_INVALID;
  outDevComm->magic = NCCL_API_MAGIC;
  outDevComm->version = deviceCodeVersion;
  outDevComm->rank = comm->rank;
  outDevComm->nRanks = comm->nRanks;
  outDevComm->nRanks_rcp32 = idivRcp32(comm->nRanks);
  outDevComm->lsaRank = devr->lsaTeamSelf;
  outDevComm->lsaSize = devr->lsaTeamSize;
  outDevComm->lsaSize_rcp32 = idivRcp32(devr->lsaTeamSize);
  outDevComm->abortFlag = comm->abortFlagDev;

  // needBarrier is ignored, the bootstrapBarrier below will barrier regardless
  NCCLCHECKGOTO(symTeamObtain(comm, lsa, reqs->lsaMultimem, /*counted=*/false, /*uc=*/false, /*mc=*/false, &tmLsa,
                              /*needBarrier=*/nullptr),
                ret, fail);
  outDevComm->lsaMultimem.mcBasePtr = tmLsa->mcPartition.ptr;

  ucTeam = ncclTeamCft(comm);
  mcTeam = ncclTeamCftMultimem(comm);
  outDevComm->cftRank = ucTeam.rank;
  outDevComm->cftSize = ucTeam.nRanks;
  outDevComm->cftMultimemRank = mcTeam.rank;
  outDevComm->cftMultimemSize = mcTeam.nRanks;
  outDevComm->cftMultimemSize_rcp32 = idivRcp32(devr->cftMcSize);

  if (comm->gpuCftSupport && (reqs->cftCaps & NCCL_CFT)) {
    cftUcActivated = devr->le[0].baseId == NCCL_LE_ID_INVALID;
    // needBarrier = nullptr, the bootstrapBarrier below will barrier regardless
    struct ncclDevrTeam* tmCft = nullptr;
    NCCLCHECKGOTO(symTeamObtain(comm, ucTeam, /*multimem=*/false, /*counted=*/false, /*uc=*/true, /*mc=*/false, &tmCft,
                                /*needBarrier=*/nullptr),
                  ret, fail);
    if (tmCft != nullptr) outDevComm->ucLeId = tmCft->ucLeId[0];

    if (hasCountedCftMemory) {
      cftUcActivated |= devr->le[1].baseId == NCCL_LE_ID_INVALID;
      NCCLCHECKGOTO(symTeamObtain(comm, ucTeam, /*multimem=*/false, /*counted=*/true, /*uc=*/true, /*mc=*/false, &tmCft,
                                  /*needBarrier=*/nullptr),
                    ret, fail);
    }
  }

  if (comm->gpuCftSupport && comm->nvlsSupport && (reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
    // needBarrier = nullptr, the bootstrapBarrier below will barrier regardless
    struct ncclDevrTeam* tmCft = nullptr;
    NCCLCHECKGOTO(symTeamObtain(comm, mcTeam, /*multimem=*/false, /*counted=*/false, /*uc=*/false, /*mc=*/true, &tmCft,
                                /*needBarrier=*/nullptr),
                  ret, fail);
    if (tmCft != nullptr) outDevComm->mcLeId = tmCft->mcLeId[0];

    if (hasCountedCftMemory) {
      NCCLCHECKGOTO(symTeamObtain(comm, mcTeam, /*multimem=*/false, /*counted=*/true, /*uc=*/false, /*mc=*/true, &tmCft,
                                  /*needBarrier=*/nullptr),
                    ret, fail);
    }
  }

  {
    struct ncclTeamRequirements* tr = reqs->teamRequirementsList;
    while (tr != nullptr) {
      if (tr->multimem) {
        struct ncclDevrTeam* tm = nullptr;
        // needBarrier is ignored, the bootstrapBarrier below will barrier regardless
        NCCLCHECKGOTO(symTeamObtain(comm, tr->team, tr->multimem, /*counted=*/false, /*uc=*/false, /*mc=*/false, &tm,
                                    /*needBarrier=*/nullptr),
                      ret, fail);
        if (tr->outMultimemHandle != nullptr) tr->outMultimemHandle->mcBasePtr = tm->mcPartition.ptr;
      }
      tr = tr->next;
    }
  }

  resReqsHead = reqs->resourceRequirementsList;

  // Initialize resources for the hybrid barrier
  ncclLsaBarrierCreateRequirement(lsa, reqs->barrierCount, &outDevComm->hybridLsaBarrier, &hybridLsaBarrierReq);
  hybridLsaBarrierReq.next = resReqsHead;
  ncclGinBarrierCreateRequirement(comm, ncclTeamRail(comm), reqs->barrierCount, &outDevComm->hybridRailGinBarrier,
                                  &hybridRailGinBarrierReq);
  hybridRailGinBarrierReq.next = &hybridLsaBarrierReq;

  ginStride = requestedConnectionType == NCCL_GIN_CONNECTION_CUSTOM_STRIDE ? reqs->ginCustomStride : 1;
  denseGinTeam = {comm->nRanks / ginStride, comm->rank / ginStride, ginStride};
  // For RAIL, hybridRailGinBarrier is equivalent to hybridDenseGinBarrier and we don't need to allocate a dense barrier.
  denseBarrierCount = requestedConnectionType == NCCL_GIN_CONNECTION_RAIL ? 0 : reqs->barrierCount;
  ncclGinBarrierCreateRequirement(comm, denseGinTeam, denseBarrierCount, &outDevComm->hybridDenseGinBarrier,
                                  &hybridDenseGinBarrierReq);
  hybridDenseGinBarrierReq.next = &hybridRailGinBarrierReq;
  resReqsHead = &hybridDenseGinBarrierReq;

  ncclLsaBarrierCreateRequirement(lsa, reqs->lsaBarrierCount, &outDevComm->lsaBarrier, &lsaBarReq);
  lsaBarReq.next = resReqsHead;
  resReqsHead = &lsaBarReq;

  ncclGinBarrierCreateRequirement(comm, ncclTeamRail(comm), reqs->railGinBarrierCount, &outDevComm->railGinBarrier,
                                  &railGinBarrierReq);
  railGinBarrierReq.next = resReqsHead;
  resReqsHead = &railGinBarrierReq;

  ncclGinBarrierCreateRequirement(comm, ncclTeamWorld(comm), reqs->worldGinBarrierCount, &outDevComm->worldGinBarrier,
                                  &worldGinBarrierReq);
  worldGinBarrierReq.next = resReqsHead;
  resReqsHead = &worldGinBarrierReq;

  ginBarrierReqs[0] = {&hybridRailGinBarrierReq, ncclTeamRail(comm), reqs->barrierCount};
  ginBarrierReqs[1] = {&hybridDenseGinBarrierReq, denseGinTeam, denseBarrierCount};
  ginBarrierReqs[2] = {&railGinBarrierReq, ncclTeamRail(comm), reqs->railGinBarrierCount};
  ginBarrierReqs[3] = {&worldGinBarrierReq, ncclTeamWorld(comm), reqs->worldGinBarrierCount};

  if (reqs->cftBarrierCount && (reqs->cftCaps & NCCL_CFT)) {
    ncclCftBarrierCreateRequirement(ucTeam, reqs->cftBarrierCount, &outDevComm->cftBarrier, &cftBarReq);
    cftBarReq.next = resReqsHead;
    resReqsHead = &cftBarReq;
  }

  if (reqs->cftBarrierCount && (reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
    ncclCftBarrierCreateRequirement(mcTeam, reqs->cftBarrierCount, &outDevComm->cftMultimemBarrier, &cftMcBarReq);
    cftMcBarReq.next = resReqsHead;
    resReqsHead = &cftMcBarReq;
  }

  {
    struct ncclDevResourceRequirements* rr = resReqsHead;
    bufSizeTotal = 0;
    ginSignalTotal = reqs->ginSignalCount;
    ginCounterTotal = reqs->ginCounterCount;
    while (rr != nullptr) {
      bufSizeTotal = alignUp(bufSizeTotal, std::max<size_t>(128, rr->bufferAlign));
      if (rr->outBufferHandle != nullptr) *rr->outBufferHandle = bufSizeTotal / 128;
      // outGinSignalStart is provisional when GIN is enabled: ncclGinDevCommSetup below re-sizes the barrier
      // requirements for the selected backend, which might shift the start of every subsequent requirement.
      if (rr->outGinSignalStart != nullptr) *rr->outGinSignalStart = ginSignalTotal;
      if (rr->outGinCounterStart != nullptr) *rr->outGinCounterStart = ginCounterTotal;
      bufSizeTotal += rr->bufferSize;
      ginSignalTotal += rr->ginSignalCount;
      ginCounterTotal += rr->ginCounterCount;
      rr = rr->next;
    }
    bufSizeTotal = alignUp(bufSizeTotal, 128);
  }

  if (requestedConnectionType != NCCL_GIN_CONNECTION_NONE) {
    reqs->ginCounterCount = ginCounterTotal;
    NCCLCHECKGOTO(ncclGinDevCommSetup(comm, reqs, resReqsHead, ginBarrierReqs, 4, outDevComm, deviceCodeVersion,
                                      devCompat),
                  ret, fail);
    ginSignalTotal = outDevComm->ginSignalCount;
    // GIN rounds the context count up to a multiple of its connection count, and the device
    // indexes the signal shadows by that rounded count.
    nGinContexts = outDevComm->ginContextCount;
  }

  ginSignalShadowsOffset = bufSizeTotal;
  bufSizeTotal += nGinContexts * ginSignalTotal * sizeof(uint64_t); // include signal shadows
  bufSizeTotal = alignUp(bufSizeTotal, devr->granularity);

  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ret, fail);
  NCCLCHECKGOTO(symLsaPeerDelta4GInitOnce(comm, stream), ret, fail_stream);

  if (cftUcActivated) {
    for (int i = 0; i < devr->winSortedCount; i++) {
      struct ncclDevrWindow* win = devr->winSorted[i].win;
      if (!ncclDevrWinRegEnabled(win->winFlags, ncclDevrRegisterCft)) continue;
      struct ncclWindow_vidmem* winHost;
      NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream);
      bool counted = win->winFlags & NCCL_WIN_CFT_COUNTED;
      winHost->ucLeIdBase = devr->le[counted].baseId;
      CUDACHECKGOTO(cudaMemcpyAsync(win->vidmem, winHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice,
                                    stream),
                    ret, fail_stream);
    }
  }

  if (ginActivated) {
    // Now update the GIN handles in all existing windows. Registration of memories happened above.
    for (int i = 0; i < devr->winSortedCount; i++) {
      struct ncclDevrWindow* win = devr->winSorted[i].win;
      struct ncclWindow_vidmem* winHost;
      NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream);
      winHost->ginOffset4K = (win->bigOffset - win->memory->bigOffset) >> 12;
      NCCLCHECKGOTO(symWindowInitGin(devr, win->memory, winHost, stream), ret, fail_stream);
      CUDACHECKGOTO(cudaMemcpyAsync(win->vidmem, winHost, sizeof(struct ncclWindow_vidmem), cudaMemcpyHostToDevice,
                                    stream),
                    ret, fail_stream);
    }
  }

  NCCLCHECKGOTO(symWindowTableInitOnce(comm, stream), ret, fail_stream); // ensure devr->windowTable exists
  outDevComm->windowTable = devr->windowTable;

  NCCLCHECKGOTO(devAsyncErrorInitOnce(comm, stream), ret, fail_stream);
  outDevComm->asyncError = devr->asyncError;

  if (bufSizeTotal == 0) {
    outDevComm->resourceWindow = nullptr;
    outDevComm->resourceWindow_inlined = {};
  } else {
    // Give the memory manager a primary mapping independent of the LSA aliases.
    // Owned device resources remain in place for MEM and CUDA Checkpoint.
    NCCLCHECKGOTO(ncclCuMemAlloc(&resourceBacking, nullptr, ncclCuMemHandleType, bufSizeTotal, comm->memManager,
                                 ncclMemOffload, ncclMemPersistHint),
                  ret, fail_stream_mem);
    CUCHECKGOTO(cuMemRetainAllocationHandle(&memHandle, resourceBacking), ret, fail_stream_mem);

    NCCLCHECKGOTO(symMemoryObtain(comm, &memHandle, 1, resourceBacking, bufSizeTotal, /*winFlags=*/0, &mem), ret,
                  fail_stream_mem);
    memHandle = 0x0; // Reference given to symMemoryObtain
    mem->ownsBacking = true;
    resourceBacking = nullptr; // Allocation now owned by mem.

    NCCLCHECKGOTO(symWindowCreate( // Requires world barrier afterward.
                    comm, mem, /*memOffset=*/0, nullptr, bufSizeTotal, /*winFlags=*/0,
                    /*localReg=*/nullptr, &outDevComm->resourceWindow, &win, stream),
                  ret, fail_stream_mem);
    mem = nullptr; // Reference given to symWindowCreate
    NCCLCHECKGOTO(ncclShadowPoolToHost(&devr->shadows, win->vidmem, &winHost), ret, fail_stream_mem_win);
    outDevComm->resourceWindow_inlined.lsaFlatBase = winHost->lsaFlatBase;
    outDevComm->resourceWindow_inlined.stride4G = winHost->stride4G;
    outDevComm->resourceWindow_inlined.mcOffset4K = winHost->mcOffset4K;
    outDevComm->ginSignalShadows =
      (uint64_t*)add4G((char*)winHost->lsaFlatBase + ginSignalShadowsOffset, winHost->lsaRank * winHost->stride4G);

    CUDACHECKGOTO(cudaMemsetAsync(win->userPtr, 0, bufSizeTotal, stream), ret, fail_stream_mem_win);
  }

  CUDACHECKGOTO(cudaStreamSynchronize(stream), ret, fail_stream_mem_win);

  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xbeef), ret, fail_stream_mem_win);
  CUDACHECKGOTO(cudaStreamDestroy(stream), ret, fail_stream_mem_win);

  // ncclDevCommDump(outDevComm);
  if (outDevCommPreserve) {
    NCCLCHECKGOTO(devCompat->devCommCopyNewToOld(comm, outDevCommPreserve, outDevComm), ret, fail_stream_mem_win);
  }
  cudaThreadExchangeStreamCaptureMode(&captureMode);
  return ret;

fail_stream_mem_win:
  symWindowDestroy(comm, win->vidmem, stream);
  cudaStreamSynchronize(stream);
fail_stream_mem:
  if (resourceBacking) ncclCudaFree(resourceBacking, comm->memManager);
  if (memHandle != 0x0) CUCHECKIGNORE(cuMemRelease(memHandle));
  symMemoryDropRef(comm, mem);
fail_stream:
  cudaStreamDestroy(stream);
fail:
  cudaThreadExchangeStreamCaptureMode(&captureMode);
  return ret;
}

////////////////////////////////////////////////////////////////////////////////

struct ncclDevrRegAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  void* userPtr;
  size_t userSize;
  int winFlags;
  ncclWindow_t* outWinDev;
};

static void ncclDevrRegAsyncJobFree(void* _job) {
  delete (struct ncclDevrRegAsyncJob*)_job;
}

static ncclResult_t ncclDevrWindowRegisterJob(struct ncclAsyncJob* job_) {
  struct ncclDevrRegAsyncJob* job = (struct ncclDevrRegAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  if (job->comm->hostRmaSupport && !job->comm->rmaState.rmaCeState.initialized) {
    NCCLCHECKGOTO(ncclRmaCeInit(job->comm), ret, fail);
  }
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(job->comm, job->userPtr, job->userSize, job->winFlags, job->outWinDev),
                ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

struct ncclDevrCommCreateAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  struct ncclDevCommRequirements* reqs;
  struct ncclDevComm* outDevComm;
  uint32_t deviceCodeVersion;
  bool isInternal;
};

static void ncclDevrCommCreateAsyncJobFree(void* _job) {
  struct ncclDevrCommCreateAsyncJob* job = (struct ncclDevrCommCreateAsyncJob*)_job;
  freeDevCommRequirements(job->reqs);
  delete job;
}

static ncclResult_t ncclDevrCommCreateJob(struct ncclAsyncJob* job_) {
  struct ncclDevrCommCreateAsyncJob* job = (struct ncclDevrCommCreateAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclDevrCommCreateInternal(job->comm, job->reqs, job->outDevComm, job->isInternal,
                                           job->deviceCodeVersion),
                ret, fail);

exit:
  freeDevCommRequirements(job->reqs);
  job->reqs = nullptr;
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommWindowRegister, ncclComm_t comm, void* buff, size_t size, ncclWindow_t* win,
         int winFlags);
ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void* buff, size_t size, ncclWindow_t* win, int winFlags) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(win, __func__, "win"));
  *win = nullptr;
  if (buff == nullptr || size <= 0) {
    WARN("invalid pointer %p / size %zu", buff, size);
    return ncclInvalidArgument;
  }
  if ((winFlags & NCCL_WIN_COLL_SYMMETRIC) && (winFlags & ncclDevrWinCapRestrictionMask)) {
    WARN("NCCL_WIN_COLL_SYMMETRIC cannot be combined with window capability-restriction flags");
    return ncclInvalidArgument;
  }

  if (!comm->symmetricSupport) {
    return ncclSuccess;
  }

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  struct ncclDevrRegTask* task = nullptr;
  struct ncclRmaCeInitTask* ceTask = nullptr;
  struct ncclDevrRegAsyncJob* regJob = nullptr;
  bool isLocalized = false;

  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());

  NCCLCHECKGOTO(ncclCommEnsureReady(comm), ret, fail);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);

  NCCLCHECKGOTO(ncclRegBufferIsLocalized(comm, buff, size, &isLocalized), ret, fail);
  if (isLocalized) {
    WARN("Localized memory is not supported with NCCL window registration.");
    ret = ncclInvalidUsage;
    goto fail;
  }

  if (ncclCommEnqueueRearch(comm)) {
    NEW_NOTHROW_GOTO(regJob, ncclDevrRegAsyncJob, ret, fail);
    regJob->comm = comm;
    regJob->userPtr = buff;
    regJob->userSize = size;
    regJob->winFlags = winFlags;
    regJob->outWinDev = win;
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)regJob, ncclDevrWindowRegisterJob, ncclDevrRegAsyncJobFree,
                                      comm),
                  ret, fail);
  } else {
    NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
    task->userPtr = buff;
    task->userSize = size;
    task->winFlags = winFlags;
    task->outWinDev = win;
    ncclIntruQueueEnqueue(&comm->devrState.regTaskQueue, task);
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);

    // Initialize RMA CE alongside the first window registration
    if (ncclDevrWinRegEnabled(winFlags, ncclDevrRegisterRma) && comm->hostRmaSupport &&
        !comm->rmaState.rmaCeState.initialized && ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
      NCCLCHECKGOTO(ncclCalloc(&ceTask, 1), ret, fail);
      ceTask->comm = comm;
      ncclIntruQueueEnqueue(&comm->rmaCeInitTaskQueue, ceTask);
      ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
    }
  }

exit:
  cudaSetDevice(saveDev);
  ncclGroupErrCheck(ret);
  NCCLCHECKUPDATE(ncclGroupEndInternal(), ret);
  return ret;
fail:
  ncclDevrRegAsyncJobFree(regJob);
  free(ceTask);
  free(task);
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommWindowDeregister, ncclComm_t comm, ncclWindow_t win);
ncclResult_t ncclCommWindowDeregister(struct ncclComm* comm, struct ncclWindow_vidmem* winDev) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  ncclResult_t ret = ncclSuccess;
  int saveDev;
  cudaStream_t stream;
  cudaStreamCaptureMode captureMode = cudaStreamCaptureModeRelaxed;

  if (winDev == nullptr) goto exit;

  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&captureMode));
  CUDACHECKGOTO(cudaGetDevice(&saveDev), ret, fail);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);
  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), ret, fail_dev);
  NCCLCHECKGOTO(symWindowDestroy(comm, winDev, stream), ret, fail_dev_stream);
fail_dev_stream:
  cudaStreamSynchronize(stream);
  cudaStreamDestroy(stream);
fail_dev:
  cudaSetDevice(saveDev);
fail:
  cudaThreadExchangeStreamCaptureMode(&captureMode);
exit:
  return ret;
}

ncclResult_t ncclDevrFindWindow(struct ncclComm* comm, void const* userPtr, struct ncclDevrWindow** outWin) {
  struct ncclDevrState* devr = &comm->devrState;
  uintptr_t userAddr = reinterpret_cast<uintptr_t>(userPtr);
  int i = listFindSortedLub(&ncclDevrWindowSorted::userAddr, devr->winSorted, devr->winSortedCount, userAddr);
  if (0 < i && (userAddr - devr->winSorted[i - 1].userAddr < devr->winSorted[i - 1].size)) {
    *outWin = devr->winSorted[i - 1].win;
  } else {
    *outWin = nullptr;
  }
  return ncclSuccess;
}

bool ncclDevrWindowIsMultiSegment(struct ncclDevrWindow* win) {
  return win != NULL && win->memory->maxGlobalNumSegments > 1;
}

bool ncclDevrWindowHasSysmemSegment(struct ncclDevrWindow* win) {
  return win != NULL && win->memory->globalHasSysmemSegment;
}

NCCL_API(ncclResult_t, ncclCommQueryProperties, ncclComm_t, ncclCommProperties_t*);
ncclResult_t ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t* props) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(props, __func__, "props"));

  NCCLCHECK(ncclCommEnsureReady(comm));

  if (props->magic != NCCL_API_MAGIC) {
    WARN("Cannot get communicator properties: ncclCommProperties_t argument must be initialized via "
         "NCCL_COMM_PROPERTIES_INITIALIZER");
    return ncclInvalidUsage;
  }

  struct ncclDevCommCompat* devCompat = nullptr;
  NCCLCHECK(getNcclVersionCompat(props->version, &devCompat));

  props->rank = comm->rank;
  props->nRanks = comm->nRanks;
  props->cudaDev = comm->cudaDev;
  props->nvmlDev = comm->nvmlDev;
  props->deviceApiSupport = comm->symmetricSupport;
  // NVLS multicast isn't available across cliques
  props->multimemSupport = comm->nvlsSupport && !comm->p2pCrossClique;

  if (props->version > NCCL_VERSION(2, 29, 3)) {
    props->hostRmaSupport = comm->hostRmaSupport;
    NCCLCHECK(ncclGetGinType(comm, &props->ginType));
    NCCLCHECK(ncclGetRailedGinType(comm, &props->railedGinType));

    props->nLsaTeams = comm->nRanks / computeLsaTeamSize(comm);
  }

  if (props->version >= NCCL_VERSION(2, 31, 0)) {
    props->commHash = comm->commHash;
    props->ginMinStride = (comm->globalGinSupport == NCCL_GIN_CONNECTION_FULL) ? 1 : comm->contiguousRanksPerHost;
    props->ginConnectionType = comm->globalGinSupport;
    memset(props->ginSupport, 0, sizeof(props->ginSupport));
    if (comm->globalGinSupport != NCCL_GIN_CONNECTION_NONE) {
      struct ncclGinState* ginState = &comm->ginState;
      for (int i = 0; i < ginState->numActiveBackends; i++) {
        int t = (int)ginState->backends[i].ginType;
        if (t >= 0 && t < NCCL_GIN_MAX_TYPES) props->ginSupport[t] = true;
      }
    }
    props->devCommRuntimeVersionSize = sizeof(ncclDevComm_t);
  }

  if (devCompat->commPropertiesFilter) {
    NCCLCHECK(devCompat->commPropertiesFilter(comm, props));
  }

  if (props->version >= NCCL_VERSION(2, 32, 0)) {
    props->cftSupport = comm->gpuCftSupport >= 13030;
    props->cftMulticastSupport = comm->gpuCftMulticastSupport;
    props->cftCountedSupport = comm->gpuCftCountedSupport;
  }
  return ncclSuccess;
}

ncclResult_t ncclDevrCommCreateAsync(ncclComm_t comm, struct ncclDevCommRequirements const* reqs,
                                     struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion,
                                     bool enqueueRearch) {
  ncclResult_t ret = ncclSuccess;
  struct ncclDevrCommCreateTask* task = nullptr;
  struct ncclDevrCommCreateAsyncJob* createJob = nullptr;

  // Use compile-time compat for the reqs filter, regardless of device code version.
  struct ncclDevCommCompat* reqsCompat = nullptr;
  NCCLCHECKGOTO(getNcclVersionCompat(reqs->version, &reqsCompat), ret, fail);

  if (enqueueRearch) {
    NEW_NOTHROW_GOTO(createJob, ncclDevrCommCreateAsyncJob, ret, fail);
    createJob->comm = comm;
    createJob->outDevComm = outDevComm;
    createJob->deviceCodeVersion = deviceCodeVersion;
    createJob->reqs = nullptr;
    createJob->isInternal = isInternal;
    NCCLCHECKGOTO(deepCopyDevCommRequirements(reqs, &createJob->reqs), ret, fail);
    if (reqsCompat && reqsCompat->devCommRequirementsFilter) {
      NCCLCHECKGOTO(reqsCompat->devCommRequirementsFilter(comm, createJob->reqs), ret, fail);
    }
    if (comm->gpuCftSupport == 0 && createJob->reqs->cftCaps != NCCL_CFT_NONE) {
      WARN("User requested CFT capabilities (cftCaps=0x%x), but not all ranks in the communicator support CFT.",
           createJob->reqs->cftCaps);
      ret = ncclInvalidArgument;
      goto fail;
    }
    if (!comm->nvlsSupport && (createJob->reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
      WARN("User requested CFT multicast capability, but NVLS is disabled or unsupported.");
      ret = ncclInvalidArgument;
      goto fail;
    }
    // ncclMgmtTaskEnqueue takes ownership of createJob (enqueues on success, frees on
    // failure), so drop our reference before checking the result to avoid a double free.
    ret =
      ncclMgmtTaskEnqueue((struct ncclAsyncJob*)createJob, ncclDevrCommCreateJob, ncclDevrCommCreateAsyncJobFree, comm);
    createJob = nullptr;
    NCCLCHECKGOTO(ret, ret, fail);
  } else {
    NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
    // reqs must be deep copied to the task so background threads can safely access it
    NCCLCHECKGOTO(deepCopyDevCommRequirements(reqs, &task->reqs), ret, fail);
    if (reqsCompat && reqsCompat->devCommRequirementsFilter) {
      NCCLCHECKGOTO(reqsCompat->devCommRequirementsFilter(comm, task->reqs), ret, fail);
    }
    if (comm->gpuCftSupport == 0 && task->reqs->cftCaps != NCCL_CFT_NONE) {
      WARN("User requested CFT capabilities (cftCaps=0x%x), but not all ranks in the communicator support CFT.",
           task->reqs->cftCaps);
      ret = ncclInvalidArgument;
      goto fail;
    }
    if (!comm->nvlsSupport && (task->reqs->cftCaps & NCCL_CFT_MULTIMEM)) {
      WARN("User requested CFT multicast capability, but NVLS is disabled or unsupported.");
      ret = ncclInvalidArgument;
      goto fail;
    }
    task->outDevComm = outDevComm;
    task->deviceCodeVersion = deviceCodeVersion;
    task->isInternal = isInternal;
    ncclIntruQueueEnqueue(&comm->devrState.commCreateTaskQueue, task);
  }

exit:
  return ret;
fail:
  if (createJob) {
    freeDevCommRequirements(createJob->reqs);
    delete createJob;
  }
  if (task) {
    freeDevCommRequirements(task->reqs);
    free(task);
  }
  goto exit;
}

NCCL_API(ncclResult_t, ncclDevCommCreate, ncclComm_t comm, ncclDevCommRequirements_t const* reqs,
         ncclDevComm_t* outDevComm);
ncclResult_t ncclDevCommCreate(ncclComm_t comm, struct ncclDevCommRequirements const* reqs,
                               struct ncclDevComm* outDevComm) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(reqs, __func__, "reqs"));
  if (reqs->magic != NCCL_API_MAGIC) {
    WARN("Cannot create device communicator: ncclDevCommRequirements_t argument must be initialized via "
         "NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER");
    return ncclInvalidUsage;
  }

  uint32_t deviceCodeVersion = reqs->version;
  if (ncclParamDevApiJit() == 1 || (reqs->version >= NCCL_VERSION(2, 31, 0) && reqs->useRuntimeVersion)) {
    deviceCodeVersion = NCCL_VERSION_CODE;
  }

  ncclResult_t ret = ncclSuccess;
  int saveDev;

  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());

  if (!comm->symmetricSupport) {
    WARN("Communicator does not support symmetric memory!");
    ret = ncclInvalidUsage;
    goto fail;
  }

  NCCLCHECKGOTO(ncclCommEnsureReady(comm), ret, fail);
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);

  NCCLCHECKGOTO(ncclDevrCommCreateAsync(comm, reqs, outDevComm, /*isInternal=*/false, deviceCodeVersion,
                                        ncclCommEnqueueRearch(comm)),
                ret, fail);

  if (!ncclParamEnqueueRearchEnable()) {
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECKUPDATE(ncclGroupEndInternal(), ret);
  cudaSetDevice(saveDev);
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclDevCommDestroy, ncclComm_t comm, ncclDevComm_t const* devComm);
ncclResult_t ncclDevCommDestroy(struct ncclComm* comm, struct ncclDevComm const* devComm) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(devComm, __func__, "devComm"));
  int saveDev;
  ncclResult_t ret = ncclSuccess;
  struct ncclDevCommCompat* devCompat = nullptr;
  ncclDevComm_t devCommTmp;

  if (devComm->magic == NCCL_API_MAGIC) {
    NCCLCHECK(getNcclVersionCompat(devComm->version, &devCompat));
  } else {
    // Unversioned devComm -- must be v22902 or v22907.  v22902 handles devCommDestroy for both.
    devCompat = &ncclDevCommCompat_v22902;
  }
  if (devCompat->devCommCopyOldToNew) {
    memset(&devCommTmp, 0, sizeof(devCommTmp));
    devCommTmp.magic = NCCL_API_MAGIC;
    devCommTmp.version = NCCL_VERSION_CODE;
    NCCLCHECK(devCompat->devCommCopyOldToNew(comm, &devCommTmp, devComm));
    devComm = &devCommTmp;
  }

  CUDACHECK(cudaGetDevice(&saveDev));
  CUDACHECK(cudaSetDevice(comm->cudaDev)); // This is needed at least for cuMem memory freeing in GDAKI

  if (devComm->resourceWindow != nullptr) {
    NCCLCHECKGOTO(ncclCommWindowDeregister(comm, devComm->resourceWindow), ret, end);
  }
  if (devComm->ginContextCount) {
    NCCLCHECKGOTO(ncclGinDevCommFree(comm, devComm), ret, end);
  }

end:
  cudaSetDevice(saveDev);
  return ret;
}

NCCL_API(ncclResult_t, ncclWinGetUserPtr, ncclComm_t comm, ncclWindow_t win, void** outUserPtr);
ncclResult_t ncclWinGetUserPtr(struct ncclComm* comm, struct ncclWindow_vidmem* win, void** outUserPtr) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(outUserPtr, __func__, "outUserPtr"));

  if (!comm->symmetricSupport) {
    INFO(NCCL_INIT, "Symmetric registration is not supported in this communicator.");
    *outUserPtr = nullptr;
    return ncclSuccess;
  }

  NCCLCHECK(PtrCheck(win, __func__, "win"));

  struct ncclDevrWindow* winHost = nullptr;
  struct ncclWindow_vidmem* winDevHost = nullptr;
  NCCLCHECK(ncclShadowPoolToHost(&comm->devrState.shadows, win, &winDevHost));

  winHost = (struct ncclDevrWindow*)winDevHost->winHost;
  if (winHost == nullptr) {
    WARN("window has a NULL user pointer");
    return ncclInternalError;
  }

  *outUserPtr = winHost->userPtr;
  return ncclSuccess;
}

ncclResult_t ncclDevrWorldToLsaRank(struct ncclComm* comm, int peerWorldRank, int* peerLsaRank) {
  ncclTeam_t worldTeam = ncclTeamWorld(comm);
  ncclTeam_t lsaTeam = ncclTeamLsa(comm);
  if (!ncclTeamRankIsMember(lsaTeam, worldTeam, peerWorldRank)) {
    WARN("ncclDevrWorldToLsaRank: world rank %d is not a member of the LSA team", peerWorldRank);
    return ncclInternalError;
  }
  *peerLsaRank = ncclTeamRankToTeam(lsaTeam, worldTeam, peerWorldRank);
  return ncclSuccess;
}

// Get the corresponding pointer in another lsa rank's symmetric memory window
ncclResult_t ncclDevrGetLsaRankPtr(struct ncclComm* comm, struct ncclDevrWindow* winHost, size_t offset, int lsaRank,
                                   void** outPtr) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("LSA pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }

  struct ncclDevrState* devr = &comm->devrState;

  // Validate lsaRank is within bounds
  if (lsaRank < 0 || lsaRank >= devr->lsaTeamSize) {
    return ncclInvalidArgument;
  }

  // Validate offset is within bounds
  if (offset >= winHost->size) {
    return ncclInvalidArgument;
  }

  // Calculate the address with offset for the specified lsa team rank
  int lsaDomainTeamRank0 = devr->lsaDomainSelf - devr->lsaTeamSelf;
  *outPtr = (void*)((uintptr_t)devr->lsaFlatBase + (lsaDomainTeamRank0 + lsaRank) * devr->bigSize + winHost->bigOffset +
                    offset);
  return ncclSuccess;
}

// Get the RMA device window handle for a specific context
void* ncclDevrGetRmaWin(struct ncclDevrWindow* winHost, int ctx) {
  if (winHost == nullptr || winHost->memory == nullptr) {
    return nullptr;
  }
  if (ctx < 0 || ctx >= NCCL_GIN_MAX_CONNECTIONS) {
    return nullptr;
  }
  return winHost->memory->rmaHostWins[ctx];
}

// Get the byte offset of a window within its backing memory allocation.
size_t ncclDevrGetWinOffset(struct ncclDevrWindow* winHost) {
  if (winHost == nullptr || winHost->memory == nullptr) {
    return 0;
  }
  return winHost->bigOffset - winHost->memory->bigOffset;
}

// Get the multicast address for a given team
ncclResult_t ncclDevrGetLsaTeamPtrMC(struct ncclComm* comm, struct ncclDevrWindow* winHost, size_t offset,
                                     struct ncclTeam lsaTeam, void** outPtr) {
  if (winHost == nullptr || outPtr == nullptr) return ncclInternalError;
  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("Multimem pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }

  if (!comm->nvlsSupport) {
    WARN("Multimem pointer requested but system does not support multimem.");
    return ncclInvalidUsage;
  }

  bool needBarrier = false;
  struct ncclDevrTeam* tm;
  NCCLCHECK(symTeamObtain(comm, lsaTeam, /*multimem=*/true, /*counted=*/false, /*uc=*/false, /*mc=*/false, &tm,
                          &needBarrier));
  if (needBarrier) {
    struct ncclDevrState* devr = &comm->devrState;
    NCCLCHECK(bootstrapIntraNodeBarrier(comm->bootstrap, devr->lsaTeamRankList, devr->lsaTeamSelf, devr->lsaTeamSize,
                                        0xbeef));
  }

  // Return the base multicast address for this team with offset
  *outPtr = (void*)((uintptr_t)tm->mcPartition.ptr + winHost->bigOffset + offset);
  return ncclSuccess;
}

ncclResult_t findCommAndHostWindowFromDeviceWindow(ncclWindow_t devWindow, ncclComm_t* foundComm,
                                                   ncclDevrWindow** hostWindow) {
  struct ncclDevrWindow* winHost = nullptr;
  std::lock_guard<std::mutex> lock(ncclWindowMapMutex);
  NCCLCHECK(ncclIntruAddressMapFind(&ncclWindowMap, devWindow, &winHost));
  if (winHost == nullptr) {
    WARN("Could not find communicator matching window %p (map hbits=%d count=%d)", devWindow, ncclWindowMap.base.hbits,
         ncclWindowMap.base.count);
    return ncclInvalidArgument;
  }

  *foundComm = winHost->comm;
  *hostWindow = winHost;

  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetMultimemDevicePointer, ncclWindow_t window, size_t offset, ncclMultimemHandle multimem,
         void** outPtr);
ncclResult_t ncclGetMultimemDevicePointer(ncclWindow_t window, size_t offset, ncclMultimemHandle multimem,
                                          void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));
  if (multimem.mcBasePtr == nullptr) {
    WARN("MCBasePtr %p needs to be valid.", multimem.mcBasePtr);
    return ncclInvalidArgument;
  }

  ncclComm_t comm = nullptr;
  struct ncclDevrWindow* winHost = nullptr;

  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));
  if (!ncclDevrWinRegEnabled(winHost->winFlags, ncclDevrRegisterLsa)) {
    WARN("Multimem pointer access is disabled because the window was not registered for LSA");
    return ncclInvalidUsage;
  }

  if (!comm->nvlsSupport) {
    *outPtr = nullptr;
    return ncclSuccess;
  }
  *outPtr = (void*)((uintptr_t)multimem.mcBasePtr + winHost->bigOffset + offset);
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetLsaMultimemDevicePointer, ncclWindow_t window, size_t offset, void** outPtr);
ncclResult_t ncclGetLsaMultimemDevicePointer(ncclWindow_t window, size_t offset, void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  ncclComm_t comm = nullptr;
  struct ncclDevrWindow* winHost = nullptr;

  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));

  if (comm->nvlsSupport == 0) {
    *outPtr = nullptr;
    return ncclSuccess;
  }

  NCCLCHECK(ncclDevrGetLsaTeamPtrMC(comm, winHost, offset, ncclTeamLsa(comm), outPtr));
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetLsaDevicePointer, ncclWindow_t window, size_t offset, int lsaRank, void** outPtr);
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t window, size_t offset, int lsaRank, void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  ncclComm_t comm = nullptr;
  struct ncclDevrState* devr;
  struct ncclDevrWindow* winHost = nullptr;

  // Get the host version of the device window
  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));

  devr = &comm->devrState;
  if (lsaRank < 0 || lsaRank >= devr->lsaTeamSize) {
    WARN("The provided lsaRank %d is not in the valid lsaTeamSize of [0,%d) for the provided window %p.", lsaRank,
         devr->lsaTeamSize, window);
    return ncclInvalidArgument; // In this case the user should know what the lsa size is.
  }

  NCCLCHECK(ncclDevrGetLsaRankPtr(comm, winHost, offset, lsaRank, outPtr));

  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclGetPeerDevicePointer, ncclWindow_t window, size_t offset, int peer, void** outPtr);
ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t window, size_t offset, int peer, void** outPtr) {
  NCCLCHECK(PtrCheck(window, __func__, "window"));
  NCCLCHECK(PtrCheck(outPtr, __func__, "outPtr"));

  ncclComm_t comm = nullptr;
  struct ncclDevrState* devr;
  struct ncclDevrWindow* winHost = nullptr;

  // Get the host version of the device window
  NCCLCHECK(findCommAndHostWindowFromDeviceWindow(window, &comm, &winHost));
  // Validate peer rank is within bounds
  if (peer < 0 || peer >= comm->nRanks) {
    WARN("peer %d is not within valid range of ranks %d.", peer, comm->nRanks);
    return ncclInvalidArgument;
  }

  devr = &comm->devrState;
  int* peerDelta4GHost;
  NCCLCHECK(ncclShadowPoolToHost(&devr->shadows, devr->lsaPeerDelta4GDev, &peerDelta4GHost));
  if (peerDelta4GHost[peer] == NCCL_LSA_PEER_DELTA4G_INVALID) {
    // Return nullptr when peer is not LSA-accessible.
    *outPtr = nullptr;
    return ncclSuccess;
  }

  if (offset >= winHost->size) return ncclInvalidArgument;
  *outPtr = (void*)(add4G((uintptr_t)devr->lsaFlatBase + winHost->bigOffset, peerDelta4GHost[peer]) + offset);

  return ncclSuccess;
}

////////////////////////////////////////////////////////////////////////////////

// Find the least index strictly greater than arg.
template <typename Obj, typename Key>
static int listFindSortedLub(Key Obj::* key, Obj* sorted, int count, Key arg) {
  int lo = 0, hi = count;
  while (lo + 16 < hi) {
    int i = (lo + hi) / 2;
    if (sorted[i].*key <= arg) lo = i + 1;
    else hi = i;
  }
  int i = lo;
  while (i < hi && sorted[i].*key <= arg) i++;
  return i;
}

template <typename Obj>
static void listInsert(Obj** list, int* capacity, int* count, int index, Obj val) {
  if (*capacity < *count + 1) {
    *capacity *= 2;
    if (*capacity == 0) *capacity = 16;
    *list = (Obj*)realloc(*list, (*capacity) * sizeof(Obj));
  }
  for (int j = *count; j != index; j--) {
    (*list)[j] = (*list)[j - 1];
  }
  (*list)[index] = val;
  *count += 1;
}

template <typename Obj>
static void listRemove(Obj* list, int* count, int index) {
  for (int i = index; i + 1 < *count; i++) {
    list[i] = list[i + 1];
  }
  *count -= 1;
}
