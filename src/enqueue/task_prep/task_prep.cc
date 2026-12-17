/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "enqueue.h"
#include "bootstrap.h"
#include "group.h"
#include "ce_coll.h"
#include "sym_kernels.h"
#include <algorithm>

// Every rank takes part in a collective, so the exchange below can only pair up in a group that
// holds one; send/recv and put/signal groups may involve a subset of the ranks.
static bool rawTaskQueueHasCollective(struct ncclRawTaskQueue* rtq) {
  if (rtq->bcastQueue != nullptr && !rtq->bcastQueue->empty()) return true;
  for (struct ncclRawTask* task = ncclIntruQueueHead(&rtq->genericQueue); task != nullptr; task = task->next) {
    if (task->kind == ncclTaskKindColl || task->kind == ncclTaskKindAllGatherV) return true;
  }
  return false;
}

// One-time check at the communicator's first group end holding a collective. When one thread
// drives several ranks of the communicator in some process, every rank switches to the legacy
// enqueue path, whose group end does not spawn a thread per rank. The ranks exchange their answer
// so they all pick the same path; the switch takes effect from the next group on.
static ncclResult_t enqueuePathDecide(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  int* shared = nullptr;

  if (comm->enqueuePath != ncclEnqueuePathPending || !rawTaskQueueHasCollective(&comm->rawTaskQueue)) {
    return ncclSuccess;
  }
  // The group list keeps the ranks of one communicator that this thread drives consecutive, so
  // the first of them is followed by another one whenever there are several.
  struct ncclComm* next = comm->groupNext[ncclGroupTaskTypeRawTask];
  NCCLCHECK(ncclCalloc(&shared, comm->nRanks));
  shared[comm->rank] = next != nullptr && next != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID) &&
                       next->intraComm0 == comm->intraComm0;
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, shared, sizeof(int)), ret, exit);
  comm->enqueuePath = ncclEnqueuePathRearch;
  for (int r = 0; r < comm->nRanks; r++) {
    if (shared[r]) comm->enqueuePath = ncclEnqueuePathLegacy;
  }
  if (comm->enqueuePath == ncclEnqueuePathLegacy) {
    INFO(NCCL_INIT, "One thread drives several ranks of this communicator; using the legacy enqueue path");
  }
exit:
  free(shared);
  return ret;
}

// Whether the tuning is a general algorithm or a GenK kernel. The collectives of a group with
// such tunings share the channels of a kernel launch.
static bool tuningSharesLaunch(const ncclTuningResult_t& tuning) {
  if (tuning.ceMethodId != ncclCeMethodId_Count) return false;
  if (tuning.symKernelId != ncclSymkKernelId_Count) return ((ncclGenkKernelMask() >> tuning.symKernelId) & 1) != 0;
  return tuning.algo != NCCL_ALGO_UNDEF && tuning.proto != NCCL_PROTO_UNDEF;
}

// Replaces the tunings of the collectives of a group that share kernel launches with tunings for
// the group: each aggregate of them (see ncclTaskTuningAggregate) is tuned as one collective, among
// the general algorithms and the GenK kernels. Collectives tuned to the copy engine or to another
// symmetric kernel are left alone.
static ncclResult_t tuneCollAggregates(struct ncclComm* comm, struct ncclTaskTuningInfoQueue* tiq,
                                       bool tunerOobAllowed) {
  // There is nothing to aggregate for one collective, and nothing to tune for one rank.
  if (tiq->queue.nElems < 2 || comm->nRanks <= 1) return ncclSuccess;

  struct ncclTaskTuningInfo** colls =
    ncclMemoryStackAlloc<struct ncclTaskTuningInfo*>(&comm->memScoped, tiq->queue.nElems);
  size_t nAggregated = 0;
  bool ordered = true;
  for (struct ncclTaskTuningInfo* t = ncclIntruQueueHead(&tiq->queue); t != nullptr; t = t->next) {
    if (t->raw->kind != ncclTaskKindColl || !tuningSharesLaunch(t->tuningOut)) continue;
    // An isolated collective runs in a launch of its own.
    if (ncclTaskTuningIsolated(comm, t)) continue;
    if (nAggregated > 0 && ncclTaskTuningAggregateCompLess(t, colls[nAggregated - 1])) ordered = false;
    colls[nAggregated++] = t;
  }
  if (!ordered) std::stable_sort(colls, colls + nAggregated, ncclTaskTuningAggregateCompLess);

  int const numPipeOps = DIVUP(nAggregated, comm->nChannels);
  ncclTuningMask const sharedLaunchMask =
    NCCL_TUNING_MASK_GENERAL_KERNELS | (ncclTuningMask(ncclGenkKernelMask()) << NCCL_TUNING_SYM_KERNEL_ID_OFFSET);
  for (size_t beg = 0, n; beg < nAggregated; beg += n) {
    struct ncclTuningInput_t aggregate;
    struct ncclTuningResult_t tuning = NCCL_TUNING_RESULT_INIT;

    n = ncclTaskTuningAggregate(colls + beg, nAggregated - beg, &aggregate);
    // An aggregate of one collective has that collective's tuning input, apart from numPipeOps.
    if (n == 1 && numPipeOps == 1) continue;
    aggregate.numPipeOps = numPipeOps;
    aggregate.tuningMask &= sharedLaunchMask;
    // All ranks form the same aggregates in the same order, so the tuner may synchronize.
    aggregate.tunerOobAllowed = tunerOobAllowed;
    NCCLCHECK(ncclTuningCompute(&aggregate, &tuning));
    for (size_t i = beg; i < beg + n; i++) {
      // Split the aggregate's estimated time by size, so that the estimates of the collectives
      // add up to it.
      float const share = aggregate.nBytes == 0 ? 1.0f / n : (float)colls[i]->tuningIn.nBytes / (float)aggregate.nBytes;
      colls[i]->tuningOut = tuning;
      colls[i]->tuningOut.timeUs = tuning.timeUs * share;
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclTaskPrepare(struct ncclComm* comm, ncclSimInfo_t* simInfo) {
  struct ncclTaskTuningInfo* tInfo;
  struct ncclTaskTuningInfoQueue taskTuningInfoQueue;

  // A simulation only estimates tuner cost, so it does not decide the enqueue path.
  if (simInfo == nullptr) NCCLCHECK(enqueuePathDecide(comm));
  ncclIntruQueueConstruct(&taskTuningInfoQueue.queue);
  NCCLCHECK(ncclTaskPreTuning(comm, &comm->rawTaskQueue, &taskTuningInfoQueue));

  tInfo = ncclIntruQueueHead(&taskTuningInfoQueue.queue);
  for (; tInfo != nullptr; tInfo = tInfo->next) {
    // All ranks tune the same tasks in the same order, so the tuner may synchronize, unless simulating:
    // ncclGroupSimulateEnd is local to this rank.
    tInfo->tuningIn.tunerOobAllowed = (simInfo == nullptr);
    NCCLCHECK(ncclTuningCompute(&tInfo->tuningIn, &tInfo->tuningOut));
  }
  NCCLCHECK(tuneCollAggregates(comm, &taskTuningInfoQueue, /*tunerOobAllowed=*/simInfo == nullptr));

  NCCLCHECK(ncclTaskClassification(comm, &taskTuningInfoQueue, &comm->classifiedTaskQueues));

  NCCLCHECK(ncclTaskPostTuning(comm, &comm->classifiedTaskQueues, simInfo));

  return ncclSuccess;
}
