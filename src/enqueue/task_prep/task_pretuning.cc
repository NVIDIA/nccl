/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "enqueue.h"
#include "ce_coll.h"
#include "checks.h"
#include "debug.h"
#include "dev_runtime.h"
#include "enqueue/task_pretuning.h"
#include "register.h"
#include "register_inline.h"
#include <algorithm>

int64_t ncclParamMinCTAs();
int64_t ncclParamMaxCTAs();

static ncclResult_t prepareTaskTuningInfo(struct ncclComm* comm, struct ncclRawTask* raw,
                                          struct ncclTaskTuningInfoQueue* tiq);

static ncclResult_t fillCollTuningInput(struct ncclComm* comm, struct ncclRawTaskColl* raw,
                                        const ncclCollConfig_t* collConfig, ncclTuningInput_t* in) {
  size_t userElementSize;
  size_t sendbuffSize;
  size_t recvbuffSize;
  struct ncclDevrWindow* sendWin;
  struct ncclDevrWindow* recvWin;
  struct ncclReg* regSendBuf;
  struct ncclReg* regRecvBuf;
  bool isSendValid;
  bool isRecvValid;

  in->comm = comm;
  in->tuningMask = ncclCommDefaultAlgoMask(comm);
  in->algSelection = raw->algMask;
  in->forceAlgSelection = raw->algMask != 0 ? collConfig->forceAlgSelection : 0;
  // AllGather and Broadcast are counted in bytes from here on, matching the legacy enqueue
  // path: their device kernels are type agnostic and read the work count as a byte count.
  // AlltoAll is counted in bytes starting from the new enqueue.
  // Normalizing the raw task keeps every consumer downstream of pre-tuning in those units.
  if (raw->func == ncclFuncAllGather || raw->func == ncclFuncBroadcast || raw->func == ncclFuncAlltoAll) {
    raw->count *= ncclTypeSize(raw->datatype);
    raw->datatype = ncclInt8;
  }
  in->func = raw->func;
  in->redOp = raw->opHost;
  in->devRedOp = raw->opDev.op;
  in->datatype = raw->datatype;
  in->count = raw->count;
  in->countMax = raw->count;
  in->chunkSteps = ncclDefaultChunkStep(raw->func);
  in->sliceSteps = ncclDefaultSliceStep(raw->func);
  in->nWorks = 1;
  in->numPipeOps = 1;
  userElementSize = ncclTypeSize(raw->datatype);
  // Treat an AllGather as in-place when each rank sends from its own receive slice.
  in->inPlace = in->func == ncclFuncAllGather &&
                ncclAllGatherIsInPlace(raw->sendbuff, raw->recvbuff, comm->rank, raw->count * userElementSize);
  if (in->func == ncclFuncAllGather || in->func == ncclFuncBroadcast || in->func == ncclFuncAlltoAll) {
    in->count *= userElementSize;
    in->datatype = ncclInt8;
    in->countMax = in->count;
  }
  in->nBytes = ncclTypeSize(in->datatype) * in->count;

  NCCLCHECK(ncclGetCollNetSupport(comm, raw, &in->collNetSupport));

  NCCLCHECK(ncclDevrFindWindow(comm, raw->sendbuff, &sendWin));
  NCCLCHECK(ncclDevrFindWindow(comm, raw->recvbuff, &recvWin));
  in->winRegType = ncclSymSendNonregRecvNonreg;
  in->symHasSysmemSegment = ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin);
  in->symRecvWin = recvWin;
  in->symRecvOffset = recvWin ? (uintptr_t)raw->recvbuff - (uintptr_t)recvWin->userPtr : 0;
  if (sendWin != nullptr || recvWin != nullptr) {
    NCCLCHECK(ncclGetSymRegType(sendWin, recvWin, &in->winRegType));
  }
  // Symmetric kernels do not support windows that contain host-backed segments.
  if (ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin)) {
    in->tuningMask &= ~NCCL_TUNING_MASK_SYM_KERNELS;
  } else if (comm->p2pCrossClique) {
    // Communicators that span NVLink cliques cannot use the LSA-based symmetric kernels. The CFT kernels
    // (AllGather and AlltoAll) use their own teams, so they stay eligible.
    ncclTuningMask const cftMask = ncclTuningMask(ncclSymkCftKernelMask()) << NCCL_TUNING_SYM_KERNEL_ID_OFFSET;
    in->tuningMask &= ~(NCCL_TUNING_MASK_SYM_KERNELS & ~cftMask);
  }
  // The copy-engine models do not check availability themselves, so keep their entries out of the
  // selection when no copy-engine route can run this collective.
  if (!ncclCeAvailable(comm, raw->func, raw->opDev.op, raw->datatype, in->winRegType, sendWin, recvWin) &&
      !ncclHierCeAvailable(comm, raw->func, raw->opDev.op, raw->datatype, in->winRegType, sendWin, recvWin)) {
    in->tuningMask &= ~NCCL_TUNING_MASK_CE;
  }
  in->nvlsSupport = ncclNvlsTransportEnabled(comm) &&
                    (ncclNvlsSupported(raw->opDev.op, raw->datatype) || raw->func == ncclFuncAllGather);
  {
    size_t inputOff = sendWin ? (uintptr_t)raw->sendbuff - (uintptr_t)sendWin->userPtr : (uintptr_t)raw->sendbuff;
    size_t outputOff = recvWin ? (uintptr_t)raw->recvbuff - (uintptr_t)recvWin->userPtr : (uintptr_t)raw->recvbuff;
    in->symAligned16B = (uint32_t(inputOff - outputOff) % 16 == 0);
    in->symInputAligned16B = inputOff % 16 == 0;
  }

  // Registration covers the user buffers, whose element type is unchanged by
  // the byte normalization above.
  sendbuffSize = userElementSize * ncclFuncSendCount(raw->func, comm->nRanks, raw->count);
  recvbuffSize = userElementSize * ncclFuncRecvCount(raw->func, comm->nRanks, raw->count);
  NCCLCHECK(ncclRegFind(comm, raw->sendbuff, sendbuffSize, &regSendBuf));
  NCCLCHECK(ncclRegFind(comm, raw->recvbuff, recvbuffSize, &regRecvBuf));
  NCCLCHECK(ncclRegLocalIsValid(regSendBuf, &isSendValid));
  NCCLCHECK(ncclRegLocalIsValid(regRecvBuf, &isRecvValid));
  in->captured = ncclCudaGraphValid(comm->planner.capturingGraph);
  in->regBuff = (regSendBuf && regRecvBuf && isSendValid && isRecvValid) || (in->captured && ncclParamGraphRegister());
  {
    bool ctaPolicyEnvOverridden = ncclGetEnvCtaPolicy() != NCCL_CONFIG_UNDEF_INT;
    NCCL_CONFIG_SET(in, minCTAs, ncclParamMinCTAs(), collConfig->minCTAs, comm->config.minCTAs, 1, MAXCHANNELS);
    NCCL_CONFIG_SET(in, maxCTAs, ncclParamMaxCTAs(), std::min(collConfig->maxCTAs, comm->config.maxCTAs),
                    comm->config.maxCTAs, 1, MAXCHANNELS);
    if (in->minCTAs > in->maxCTAs) in->minCTAs = 1;
    in->CTAPolicy =
      ncclCollConfigResolveCTAPolicy(collConfig->CTAPolicy, comm->config.CTAPolicy, ctaPolicyEnvOverridden);
  }
  return ncclSuccess;
}

static ncclResult_t fillSendRecvTuningInput(struct ncclComm* comm, struct ncclRawTaskSendRecv* raw,
                                            ncclTuningInput_t* in) {
  struct ncclReg* regBuf;
  bool isValid;

  in->comm = comm;
  in->tuningMask = ncclCommDefaultAlgoMask(comm);
  in->forceAlgSelection = 0;
  in->func = raw->func;
  in->datatype = raw->datatype;
  in->count = raw->count;
  in->countMax = raw->count;
  in->nWorks = 1;
  in->numPipeOps = 1;
  in->nBytes = raw->bytes;

  NCCLCHECK(ncclRegFind(comm, raw->buff, raw->bytes, &regBuf));
  NCCLCHECK(ncclRegLocalIsValid(regBuf, &isValid));
  in->regBuff = (regBuf && isValid) || (ncclCudaGraphValid(comm->planner.capturingGraph) && ncclParamGraphRegister());
  return ncclSuccess;
}

static ncclResult_t fillRmaTuningInput(struct ncclComm* comm, struct ncclRawTaskRma* raw, ncclTuningInput_t* in) {
  in->comm = comm;
  in->tuningMask = ncclCommDefaultAlgoMask(comm);
  in->forceAlgSelection = 0;
  in->func = raw->func;
  in->nWorks = 1;
  in->numPipeOps = 1;

  if (raw->func == ncclFuncPutSignal) {
    in->datatype = raw->rmaOp.putSignal.datatype;
    in->count = raw->rmaOp.putSignal.count;
    in->countMax = raw->rmaOp.putSignal.count;
    in->nBytes = raw->rmaOp.putSignal.count * ncclTypeSize(raw->rmaOp.putSignal.datatype);
  } else if (raw->func == ncclFuncSignal || raw->func == ncclFuncWaitSignal) {
    in->datatype = ncclInt8;
    in->count = 0;
    in->countMax = 0;
    in->nBytes = 0;
  }
  return ncclSuccess;
}

static ncclResult_t fillAllGatherVTuningInput(struct ncclComm* comm, struct ncclRawTaskAllGatherV* raw,
                                              const ncclCollConfig_t* collConfig, ncclTuningInput_t* in) {
  in->comm = comm;
  // Only general kernels run an AllGatherV.
  in->tuningMask = ncclCommDefaultAlgoMask(comm) & NCCL_TUNING_MASK_GENERAL_KERNELS;
  in->algSelection = raw->algMask;
  in->forceAlgSelection = raw->algMask != 0 ? collConfig->forceAlgSelection : 0;
  // AllGatherV uses same tuning as AllGather
  in->func = ncclFuncAllGather;
  in->datatype = ncclInt8;
  in->nWorks = 1;
  in->numPipeOps = 1;
  in->count = raw->maxCount;
  in->countMax = raw->maxCount;
  in->nBytes = raw->maxCount;
  // The AllGatherV scheduler sizes its chunks from a single step.
  in->chunkSteps = in->sliceSteps = 1;
  {
    bool ctaPolicyEnvOverridden = ncclGetEnvCtaPolicy() != NCCL_CONFIG_UNDEF_INT;
    NCCL_CONFIG_SET(in, minCTAs, ncclParamMinCTAs(), collConfig->minCTAs, comm->config.minCTAs, 1, MAXCHANNELS);
    NCCL_CONFIG_SET(in, maxCTAs, ncclParamMaxCTAs(), std::min(collConfig->maxCTAs, comm->config.maxCTAs),
                    comm->config.maxCTAs, 1, MAXCHANNELS);
    if (in->minCTAs > in->maxCTAs) in->minCTAs = 1;
    in->CTAPolicy =
      ncclCollConfigResolveCTAPolicy(collConfig->CTAPolicy, comm->config.CTAPolicy, ctaPolicyEnvOverridden);
  }
  return ncclSuccess;
}

static ncclResult_t initAllGatherVRaw(struct ncclRawTask* raw) {
  struct ncclRawTaskAllGatherV* agv = &raw->allGatherV;

  raw->kind = ncclTaskKindAllGatherV;
  raw->collConfig = NCCL_COLLCONFIG_INITIALIZER;
  raw->collConfig.size = 0;
  agv->maxCount = 0;
  agv->stream = (cudaStream_t)-1; // invalid stream
  agv->algMask = 0;
  NEW_NOTHROW(agv->bcastTasks, ncclRawTaskAllGatherVBcastMap);
  return ncclSuccess;
}

static ncclResult_t addBcastToAllGatherV(struct ncclComm* comm, struct ncclRawTask* agvRaw,
                                         struct ncclRawTask* bcastRaw) {
  struct ncclRawTaskAllGatherV* agv = &agvRaw->allGatherV;
  struct ncclRawTaskColl* bcast = &bcastRaw->coll;
  size_t count = bcast->count * ncclTypeSize(bcast->datatype);
  ncclRawTaskAllGatherVBcast contrib;

  if (agv->stream == (cudaStream_t)-1) {
    agv->stream = bcast->stream;
    agvRaw->profiler = bcastRaw->profiler;
  }
  // Simply use the first bcast's collConfig for now
  if (bcastRaw->collConfig.size != 0 && agvRaw->collConfig.size == 0) {
    agvRaw->collConfig = bcastRaw->collConfig;
    agv->algMask = bcast->algMask != 0 ? bcast->algMask : NCCL_TUNING_MASK_ALL;
  }
  if (count > agv->maxCount) agv->maxCount = count;
  contrib.sendbuff = (void*)bcast->sendbuff;
  contrib.recvbuff = bcast->recvbuff;
  contrib.count = count;
  contrib.launchCompletionEvent = ncclCollConfigGetLaunchCompletionEvent(&bcastRaw->collConfig);
  contrib.profiler = bcastRaw->profiler;
  (*agv->bcastTasks)[bcast->root] = contrib;
  ncclMemoryPoolFree(&comm->memPool_ncclRawTask, bcastRaw);
  return ncclSuccess;
}

static ncclResult_t mergeBcastTasks(struct ncclComm* comm, ncclRawTaskBcastQueueMap* bcastQueue,
                                    struct ncclTaskTuningInfoQueue* tiq) {
  if (bcastQueue == nullptr) return ncclSuccess;

  // Broadcasts from a single root gain nothing from an AllGatherV. As on the legacy enqueue
  // path, tune them as regular collectives so they stay eligible for the general (GENK)
  // broadcast kernels and for NCCL_SYM_KERNEL forcing.
  int nRoots = 0;
  for (auto& kv : *bcastQueue) {
    if (!ncclIntruQueueEmpty(&kv.second)) nRoots++;
  }
  if (nRoots <= 1) {
    for (auto& kv : *bcastQueue) {
      while (!ncclIntruQueueEmpty(&kv.second)) {
        NCCLCHECK(prepareTaskTuningInfo(comm, ncclIntruQueueDequeue(&kv.second), tiq));
      }
    }
    bcastQueue->clear();
    return ncclSuccess;
  }

  // Each pass builds one AllGatherV by taking a single broadcast from every non-empty root
  // bucket. Repeat until every bucket is empty.
  while (!bcastQueue->empty()) {
    struct ncclRawTask* agvRaw =
      ncclMemoryPoolAlloc<struct ncclRawTask>(&comm->memPool_ncclRawTask, &comm->memPermanent);
    NCCLCHECK(initAllGatherVRaw(agvRaw));

    for (auto it = bcastQueue->begin(); it != bcastQueue->end();) {
      if (ncclIntruQueueEmpty(&it->second)) {
        it = bcastQueue->erase(it);
        continue;
      }
      struct ncclRawTask* bcastRaw = ncclIntruQueueDequeue(&it->second);
      NCCLCHECK(addBcastToAllGatherV(comm, agvRaw, bcastRaw));
      if (ncclIntruQueueEmpty(&it->second)) it = bcastQueue->erase(it);
      else ++it;
    }

    NCCLCHECK(prepareTaskTuningInfo(comm, agvRaw, tiq));
  }
  return ncclSuccess;
}

static ncclResult_t prepareTaskTuningInfo(struct ncclComm* comm, struct ncclRawTask* raw,
                                          struct ncclTaskTuningInfoQueue* tiq) {
  struct ncclTaskTuningInfo* pt = ncclMemoryStackAlloc<struct ncclTaskTuningInfo>(&comm->memScoped);
  pt->raw = raw;
  pt->tuningOut = NCCL_TUNING_RESULT_INIT;
  switch (raw->kind) {
  case ncclTaskKindColl:
    NCCLCHECK(fillCollTuningInput(comm, &raw->coll, &raw->collConfig, &pt->tuningIn));
    break;
  case ncclTaskKindSendRecv:
    NCCLCHECK(fillSendRecvTuningInput(comm, &raw->sendRecv, &pt->tuningIn));
    break;
  case ncclTaskKindRma:
    NCCLCHECK(fillRmaTuningInput(comm, &raw->rma, &pt->tuningIn));
    break;
  case ncclTaskKindAllGatherV:
    NCCLCHECK(fillAllGatherVTuningInput(comm, &raw->allGatherV, &raw->collConfig, &pt->tuningIn));
    break;
  default:
    return ncclInternalError;
  }
  ncclIntruQueueEnqueue(&tiq->queue, pt);
  return ncclSuccess;
}

bool ncclTaskTuningIsolated(const struct ncclComm* comm, const struct ncclTaskTuningInfo* tInfo) {
  return tInfo->raw->coll.aggIsolate || tInfo->tuningIn.CTAPolicy != comm->config.CTAPolicy;
}

bool ncclTaskTuningAggregateCompLess(const struct ncclTaskTuningInfo* a, const struct ncclTaskTuningInfo* b) {
  const ncclTuningInput_t& x = a->tuningIn;
  const ncclTuningInput_t& y = b->tuningIn;
  if (x.func != y.func) return x.func < y.func;
  if (x.devRedOp != y.devRedOp) return x.devRedOp < y.devRedOp;
  if (x.datatype != y.datatype) return x.datatype < y.datatype;
  return x.nBytes < y.nBytes;
}

size_t ncclTaskTuningAggregate(const struct ncclTaskTuningInfo* const* tasks, size_t nTasks,
                               ncclTuningInput_t* aggregate) {
  const ncclTuningInput_t& head = tasks[0]->tuningIn;
  size_t n = 1;

  // The fields that are not combined below come from the smallest collective.
  *aggregate = head;
  while (n < nTasks) {
    const ncclTuningInput_t& in = tasks[n]->tuningIn;
    if (in.func != head.func || in.devRedOp != head.devRedOp || in.datatype != head.datatype ||
        in.nBytes >= 4 * head.nBytes) {
      break;
    }
    aggregate->count += in.count;
    aggregate->nBytes += in.nBytes;
    aggregate->countMax = std::max(aggregate->countMax, in.countMax);
    // The tuning of the aggregate goes to all its collectives, so each of them has to allow it, and
    // it may rely on registered buffers and on CollNet only when all of them have them. CollNet
    // support depends on the host reduction, and several of them share a device reduction.
    aggregate->tuningMask &= in.tuningMask;
    aggregate->regBuff = aggregate->regBuff && in.regBuff;
    aggregate->collNetSupport = aggregate->collNetSupport && in.collNetSupport;
    n++;
  }
  aggregate->nWorks = (int)n;
  // inPlace describes the buffers of a single collective.
  if (n > 1) aggregate->inPlace = 0;
  return n;
}

ncclResult_t ncclTaskPreTuning(struct ncclComm* comm, struct ncclRawTaskQueue* rtq,
                               struct ncclTaskTuningInfoQueue* tiq) {
  struct ncclRawTask* raw;

  if (comm == nullptr || rtq == nullptr || tiq == nullptr) return ncclInvalidArgument;

  while (!ncclIntruQueueEmpty(&rtq->genericQueue)) {
    raw = ncclIntruQueueDequeue(&rtq->genericQueue);
    NCCLCHECK(prepareTaskTuningInfo(comm, raw, tiq));
  }
  NCCLCHECK(mergeBcastTasks(comm, rtq->bcastQueue, tiq));
  return ncclSuccess;
}
