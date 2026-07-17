/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "enqueue.h"
#include "enqueue/task_classify.h"

static ncclResult_t classifyEnqueueP2pTask(
  struct ncclComm* comm, struct ncclIntruQueue<struct ncclTaskTuningInfo, &ncclTaskTuningInfo::next>* p2pTaskQueue,
  ncclFunc_t func, ncclFunc_t collAPI, void* buff, size_t count, ncclDataType_t datatype, int peer, cudaStream_t stream,
  cudaEvent_t launchCompletionEvent, const struct ncclProfilerApiCtx& profiler,
  struct ncclProfilerEventRef p2pApiEventHandle) {
  struct ncclRawTask* raw = ncclMemoryPoolAlloc<struct ncclRawTask>(&comm->memPool_ncclRawTask, &comm->memPermanent);
  raw->kind = ncclTaskKindSendRecv;
  // Same group and mask as the originating call; parented to the P2pApi event emitted for this
  // lowered task at API time (see rawTaskP2pApiEvents), like the legacy path.
  raw->profiler = profiler;
  raw->profiler.apiEventHandle = p2pApiEventHandle;
  raw->sendRecv.func = func;
  raw->sendRecv.collAPI = collAPI;
  raw->sendRecv.buff = buff;
  raw->sendRecv.count = count;
  raw->sendRecv.datatype = datatype;
  raw->sendRecv.peer = peer;
  raw->sendRecv.bytes = count * ncclTypeSize(datatype);
  raw->sendRecv.stream = stream;
  raw->sendRecv.launchCompletionEvent = launchCompletionEvent;
  raw->sendRecv.maxCTAs = maxCTAs;
  raw->sendRecv.collOpCount = comm->planner.p2pCollOpCount;

  struct ncclTaskTuningInfo* pt = ncclMemoryStackAlloc<struct ncclTaskTuningInfo>(&comm->memScoped);
  pt->raw = raw;
  ncclIntruQueueEnqueue(p2pTaskQueue, pt);
  return ncclSuccess;
}

// Next P2pApi handle for a collective lowered to p2p tasks, in lowering order; nullptr once the
// handles run out (or when no profiler plugin is loaded and none were emitted).
static struct ncclProfilerEventRef classifyNextP2pApi(const struct ncclRawTaskColl* coll, int* idx) {
  if (*idx >= coll->nP2pApiEvents) return {};
  return coll->p2pApiEventHandles[(*idx)++];
}

static ncclResult_t classifyCollToP2pTasks(
  struct ncclComm* comm, struct ncclTaskTuningInfo* tInfo,
  struct ncclIntruQueue<struct ncclTaskTuningInfo, &ncclTaskTuningInfo::next>* p2pTaskQueue) {
  struct ncclRawTaskColl* coll = &tInfo->raw->coll;
  ncclFunc_t collAPI = coll->func;
  size_t elemSize = ncclTypeSize(coll->datatype);
  cudaStream_t stream = coll->stream;
  cudaEvent_t launchCompletionEvent = ncclCollConfigGetLaunchCompletionEvent(&tInfo->raw->collConfig);
  // P2pApi handles were emitted in this lowering order; nullptr past the end or with no plugin.
  int p2pApiIdx = 0;

  if (coll->func == ncclFuncAlltoAll) {
    for (int r = 0; r < comm->nRanks; r++) {
      void* sendBuff = (void*)((char*)coll->sendbuff + r * coll->count * elemSize);
      void* recvBuff = (void*)((char*)coll->recvbuff + r * coll->count * elemSize);
      NCCLCHECK(classifyEnqueueP2pTask(comm, p2pTaskQueue, ncclFuncSend, collAPI, sendBuff, coll->count, coll->datatype,
                                       r, stream, launchCompletionEvent, tInfo->raw->profiler,
                                       classifyNextP2pApi(coll, &p2pApiIdx)));
      NCCLCHECK(classifyEnqueueP2pTask(comm, p2pTaskQueue, ncclFuncRecv, collAPI, recvBuff, coll->count, coll->datatype,
                                       r, stream, launchCompletionEvent, tInfo->raw->profiler,
                                       classifyNextP2pApi(coll, &p2pApiIdx)));
    }
  } else if (coll->func == ncclFuncGather) {
    NCCLCHECK(classifyEnqueueP2pTask(comm, p2pTaskQueue, ncclFuncSend, collAPI, (void*)coll->sendbuff, coll->count,
                                     coll->datatype, coll->root, stream, launchCompletionEvent, tInfo->raw->profiler,
                                     classifyNextP2pApi(coll, &p2pApiIdx)));
    if (comm->rank == coll->root) {
      size_t offset = 0;
      for (int r = 0; r < comm->nRanks; r++) {
        void* buff = (void*)((char*)coll->recvbuff + offset);
        NCCLCHECK(classifyEnqueueP2pTask(comm, p2pTaskQueue, ncclFuncRecv, collAPI, buff, coll->count, coll->datatype,
                                         r, stream, launchCompletionEvent, tInfo->raw->profiler,
                                         classifyNextP2pApi(coll, &p2pApiIdx)));
        offset += coll->count * elemSize;
      }
    }
  } else if (coll->func == ncclFuncScatter) {
    if (comm->rank == coll->root) {
      size_t offset = 0;
      for (int r = 0; r < comm->nRanks; r++) {
        void* buff = (void*)((char*)coll->sendbuff + offset);
        NCCLCHECK(classifyEnqueueP2pTask(comm, p2pTaskQueue, ncclFuncSend, collAPI, buff, coll->count, coll->datatype,
                                         r, stream, launchCompletionEvent, tInfo->raw->profiler,
                                         classifyNextP2pApi(coll, &p2pApiIdx)));
        offset += coll->count * elemSize;
      }
    }
    NCCLCHECK(classifyEnqueueP2pTask(comm, p2pTaskQueue, ncclFuncRecv, collAPI, coll->recvbuff, coll->count,
                                     coll->datatype, coll->root, stream, launchCompletionEvent, tInfo->raw->profiler,
                                     classifyNextP2pApi(coll, &p2pApiIdx)));
  } else {
    return ncclInternalError;
  }

  ncclMemoryPoolFree(&comm->memPool_ncclRawTask, tInfo->raw);
  tInfo->raw = nullptr;
  return ncclSuccess;
}

static bool taskUsesSymKernel(struct ncclTaskTuningInfo* tInfo) {
  return tInfo->tuningOut.valid && tInfo->tuningOut.symKernelId >= 0 &&
         tInfo->tuningOut.symKernelId < ncclSymkKernelId_Count;
}

static bool taskUsesCe(struct ncclTaskTuningInfo* tInfo) {
  return tInfo->tuningOut.valid && tInfo->tuningOut.ceMethodId >= 0 &&
         tInfo->tuningOut.ceMethodId < ncclCeMethodId_Count;
}

static bool taskUsesAllGatherV(struct ncclTaskTuningInfo* tInfo) {
  return tInfo->raw->kind == ncclTaskKindAllGatherV;
}

ncclResult_t ncclTaskClassification(struct ncclComm* comm, struct ncclTaskTuningInfoQueue* tiq,
                                    struct ncclClassifiedTaskQueues* ctq) {
  struct ncclTaskTuningInfo* tInfo;
  struct ncclIntruQueue<struct ncclTaskTuningInfo, &ncclTaskTuningInfo::next>* outQueue;

  if (comm == nullptr || tiq == nullptr || ctq == nullptr) return ncclInvalidArgument;

  ncclIntruQueueConstruct(&ctq->symTaskQueue);
  ncclIntruQueueConstruct(&ctq->legacyTaskQueue);
  ncclIntruQueueConstruct(&ctq->allgathervTaskQueue);
  ncclIntruQueueConstruct(&ctq->p2pTaskQueue);
  ncclIntruQueueConstruct(&ctq->rmaTaskQueue);
  ncclIntruQueueConstruct(&ctq->ceTaskQueue);

  while (!ncclIntruQueueEmpty(&tiq->queue)) {
    tInfo = ncclIntruQueueDequeue(&tiq->queue);
    if (tInfo->raw == nullptr) return ncclInternalError;

    if (tInfo->raw->kind == ncclTaskKindColl &&
        (tInfo->raw->coll.func == ncclFuncAlltoAll || tInfo->raw->coll.func == ncclFuncScatter ||
         tInfo->raw->coll.func == ncclFuncGather) &&
        !taskUsesCe(tInfo) && !taskUsesSymKernel(tInfo)) {
      NCCLCHECK(classifyCollToP2pTasks(comm, tInfo, &ctq->p2pTaskQueue));
      continue;
    }

    if (tInfo->raw->kind == ncclTaskKindSendRecv) {
      outQueue = &ctq->p2pTaskQueue;
    } else if (tInfo->raw->kind == ncclTaskKindRma) {
      outQueue = &ctq->rmaTaskQueue;
    } else if (taskUsesCe(tInfo)) {
      outQueue = &ctq->ceTaskQueue;
    } else if (taskUsesSymKernel(tInfo)) {
      outQueue = &ctq->symTaskQueue;
    } else if (taskUsesAllGatherV(tInfo)) {
      outQueue = &ctq->allgathervTaskQueue;
    } else {
      outQueue = &ctq->legacyTaskQueue;
    }
    ncclIntruQueueEnqueue(outQueue, tInfo);
  }
  return ncclSuccess;
}
