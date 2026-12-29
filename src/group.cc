/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "group.h"
#include "debug.h"
#include "enqueue.h"
#include "enqueue/task_sched.h"
#include "transport.h"
#include "channel.h"
#include "bootstrap.h"
#include "ce_coll.h"
#include "profiler.h"
#include "nvtx.h"
#include "compiler.h"
#include "rma/rma.h"
#include "argcheck.h"
#include <assert.h>
#include <chrono>
#include <thread>
#include "os.h"

#define GROUP_MAX_RECLAIM_STEPS 10

thread_local int ncclGroupDepth = 0; // depth of ncclGroupStart nesting
thread_local ncclResult_t ncclGroupError = ncclSuccess;
thread_local struct ncclComm* ncclGroupCommHead[ncclGroupTaskTypeNum] = {nullptr};
thread_local struct ncclComm* ncclGroupCommPreconnectHead = nullptr;
thread_local struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> ncclAsyncJobs;
thread_local int ncclGroupBlocking = -1; /* default mode */
void* ncclAsyncJobMain(void* arg);

ncclResult_t ncclAsyncLaunch(struct ncclAsyncJob* job, ncclResult_t (*func)(struct ncclAsyncJob*),
                             void (*undo)(struct ncclAsyncJob*), void (*destructor)(void*), ncclComm_t comm) {
  ncclResult_t ret = ncclSuccess;

  job->destroyFlag = comm->destroyFlag;
  if (ncclGroupDepth == 0) {
    ret = func(job);
    if (ret != ncclSuccess && undo) undo(job);
    if (destructor) destructor(job);
  } else {
    job->func = func;
    job->undo = undo;
    job->destructor = destructor;
    job->abortFlag = comm->abortFlag;
    job->abortFlagDev = comm->abortFlagDev;
    job->childAbortFlag = comm->childAbortFlag;
    job->childAbortFlagDev = comm->childAbortFlagDev;
    job->state = ncclGroupJobRunning;
    job->comm = comm;
    /* check if there are blocking and nonblocking comms at the same time in group. */
    if (comm->destroyFlag) {
      ncclGroupBlocking = 1;
    } else if (ncclGroupBlocking == -1) {
      /* first met communicator */
      ncclGroupBlocking = comm->config.blocking;
    } else if (ncclGroupBlocking != comm->config.blocking) {
      WARN("Blocking and nonblocking communicators are not allowed in the same group.");
      ret = ncclInvalidArgument;
    }
    if (ret == ncclSuccess) {
      ncclIntruQueueEnqueue(&ncclAsyncJobs, job);
    } else {
      // no need to undo, the job hasn't run
      if (destructor) destructor(job);
    }
  }

  return ret;
}

// Start one thread per job. If a creation fails after the first thread, mark the remaining
// jobs as failed and tell the caller to abort and join the started ones.
static ncclResult_t asyncJobThreadsStart(struct ncclAsyncJob* head, bool* abortJobs) {
  ncclResult_t ret = ncclSuccess;
  struct ncclAsyncJob* job = head;
  for (; job != nullptr; job = job->next) {
    STDTHREADCREATE_GOTO(job->thread, ncclAsyncJobMain, ret, fail, job);
  }
  return ret;
fail:
  if (job == head) return ret;
  *abortJobs = true;
  for (; job != nullptr; job = job->next) {
    job->result = ret;
    job->state = ncclGroupJobJoined;
  }
  return ret;
}

ncclResult_t ncclGroupJobLaunch(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain,
                                volatile bool* groupAbortFlag) {
  ncclResult_t ret = ncclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;

  if (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueHead(asyncJobsMain);
    if (job->next == nullptr) {
      job->isThreadMain = true;
      ncclAsyncJobMain(job);
      job->state = ncclGroupJobJoined;
      return job->result;
    }
    ret = asyncJobThreadsStart(job, &errorJobAbortFlag);
    // No thread runs, so there is nothing to wait for.
    if (ret != ncclSuccess && !errorJobAbortFlag) return ret;

    do {
      jobsDone = true;
      job = ncclIntruQueueHead(asyncJobsMain);
      do {
        ncclGroupJobState_t state = COMPILER_ATOMIC_LOAD(&job->state, std::memory_order_acquire);
        if (state == ncclGroupJobRunning) {
          jobsDone = false;
        } else if (state == ncclGroupJobDone) {
          int err;
          if ((err = ncclThreadJoin(job->thread)) != ncclSuccess) {
            WARN("ncclGroupJobLaunch: failed to join thread for job");
            ret = ncclSystemError;
          }
          job->state = ncclGroupJobJoined;
          if (job->result != ncclSuccess && ret == ncclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          assert(state == ncclGroupJobJoined);
        }

        if (!job->destroyFlag &&
            (COMPILER_ATOMIC_LOAD(groupAbortFlag, std::memory_order_acquire) || errorJobAbortFlag == true)) {
          COMPILER_ATOMIC_STORE(job->abortFlag, uint32_t(1), std::memory_order_release);
          COMPILER_ATOMIC_STORE(job->abortFlagDev, uint32_t(1), std::memory_order_release);
          if (job->childAbortFlag) {
            COMPILER_ATOMIC_STORE(job->childAbortFlag, uint32_t(1), std::memory_order_release);
            COMPILER_ATOMIC_STORE(job->childAbortFlagDev, uint32_t(1), std::memory_order_release);
          }
        }

        job = job->next;
      } while (job != nullptr);
      // Let preconnect threads progress.
      if (jobsDone == false) std::this_thread::sleep_for(std::chrono::microseconds(1));
    } while (jobsDone == false);

    if (ret != ncclSuccess) goto fail;
  }

exit:
  return ret;
fail:
  goto exit;
}

void* ncclAsyncJobMain(void* arg) {
  struct ncclAsyncJob* job = (struct ncclAsyncJob*)arg;
  job->result = job->func(job);
  if (job->result != ncclSuccess) {
    INFO_LOC(NCCL_INIT, "-> %d [Async thread]", job->result);
  }
  COMPILER_ATOMIC_STORE(&job->state, static_cast<ncclGroupJobState_t>(ncclGroupJobDone), std::memory_order_release);
  return arg;
}

ncclResult_t ncclAsyncJobComplete(struct ncclAsyncJob* job) {
  ncclResult_t ret;
  NCCLCHECK(ncclThreadJoin(job->thread));
  if (job->result != ncclSuccess) {
    WARN("ncclAsyncJobComplete: job %p failed, job error %d", job, job->result);
  }
  ret = job->result;
  if (job->destructor) job->destructor((void*)job);
  return ret;
}

NCCL_API(ncclResult_t, ncclGroupStart);
ncclResult_t ncclGroupStart() {
  ncclResult_t ret = ncclSuccess;
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(ncclGroupStartInternal());
  TRACE_CALL("ncclGroupStart()");
  return ret;
}

NCCL_API(ncclResult_t, ncclGroupEnd);
ncclResult_t ncclGroupEnd() {
  ncclResult_t ret = ncclSuccess;
  NCCL_NVTX3_FUNC_RANGE;
  NCCLCHECKGOTO(ncclGroupEndInternal(), ret, exit);
  TRACE_CALL("ncclGroupEnd()");
exit:
  return ret;
}

NCCL_API(ncclResult_t, ncclGroupSimulateEnd, ncclSimInfo_t* simInfo);
ncclResult_t ncclGroupSimulateEnd(ncclSimInfo_t* simInfo) {
  ncclResult_t ret = ncclSuccess;
  NCCL_NVTX3_FUNC_RANGE;
  NCCLCHECKGOTO(ncclGroupEndInternal(simInfo), ret, exit);
  TRACE_CALL("ncclGroupSimulateEnd()");
exit:
  return ret;
}

struct ncclPreconnectJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  bool* algoNeedConnect;
};

struct ncclPrepareTasksAndCollPreconnectJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  ncclSimInfo_t* simInfo;
};

struct ncclTaskPrepareSchedJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  ncclSimInfo_t* simInfo;
};

struct ncclMgmtTaskJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

ncclResult_t ncclP2PPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  struct ncclComm* comm = job->comm;
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECK(ncclTransportP2pSetup(comm, NULL, 1));
  return ncclSuccess;
}

ncclResult_t ncclCollPreconnect(struct ncclComm* comm, bool* algoNeedConnect) {
  for (int i = 0; i < NCCL_NUM_ALGORITHMS; ++i) {
    if (algoNeedConnect[i]) {
      switch (i) {
      case NCCL_ALGO_RING:
        {
          NCCLCHECK(ncclTransportRingConnect(comm));
          break;
        }
      case NCCL_ALGO_TREE:
        {
          NCCLCHECK(ncclTransportTreeConnect(comm));
          break;
        }
      case NCCL_ALGO_NVLS:
        {
          /* If we are using NVLS_TREE algo, we must mark NVLS algo to set up
           * NVLS intra-node buffer */
          NCCLCHECK(ncclNvlsBufferSetup(comm));
          break;
        }
      case NCCL_ALGO_NVLS_TREE:
        {
          NCCLCHECK(ncclNvlsTreeConnect(comm));
          break;
        }
      case NCCL_ALGO_COLLNET_CHAIN:
        {
          NCCLCHECK(ncclCollNetChainBufferSetup(comm));
          break;
        }
      case NCCL_ALGO_COLLNET_DIRECT:
        {
          NCCLCHECK(ncclCollNetDirectBufferSetup(comm));
          break;
        }
      case NCCL_ALGO_PAT:
        {
          NCCLCHECK(ncclTransportPatConnect(comm));
          if (comm->localRanks > 1 && ncclNvlsTransportEnabled(comm)) {
            NCCLCHECK(ncclNvlsBufferSetup(comm));
          }
          break;
        }
        // Yes, it's a dead code.  That's fine...
        // coverity[dead_error_begin]
      default:
        {
          NCCLCHECK(ncclInternalError);
        }
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclPrepareTasksAndCollPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPrepareTasksAndCollPreconnectJob* job = (ncclPrepareTasksAndCollPreconnectJob*)job_;
  struct ncclComm* comm = job->comm;
  bool needConnect;
  bool algoNeedConnect[NCCL_NUM_ALGORITHMS];
  memset(algoNeedConnect, 0, sizeof(bool) * NCCL_NUM_ALGORITHMS);
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECK(ncclPrepareTasks(comm, algoNeedConnect, &needConnect, /*needGenkDevComm=*/nullptr, job->simInfo));
  if (comm->cuMemSupport && needConnect) NCCLCHECK(ncclCollPreconnect(comm, algoNeedConnect));
  return ncclSuccess;
}

static ncclResult_t ncclTaskPrepareSchedJobFunc(struct ncclAsyncJob* job_) {
  struct ncclTaskPrepareSchedJob* job = (struct ncclTaskPrepareSchedJob*)job_;
  struct ncclComm* comm = job->comm;
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECK(ncclTaskPrepare(comm, job->simInfo));
  // A simulation only estimates tuner cost, so nothing is scheduled or launched.
  if (job->simInfo == nullptr) NCCLCHECK(ncclTaskSchedLaunch(comm, &comm->classifiedTaskQueues));
  return ncclSuccess;
}

static ncclResult_t ncclMgmtTaskJobFunc(struct ncclAsyncJob* job_) {
  struct ncclMgmtTaskJob* job = (struct ncclMgmtTaskJob*)job_;
  struct ncclComm* comm = job->comm;
  struct ncclAsyncJob* task = nullptr;
  ncclResult_t ret = ncclSuccess;

  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  if (comm->destroyFlag) {
    task = ncclIntruQueueDequeue(&job->comm->mgmtTaskQueue);
    NCCLCHECKGOTO(task->func(task), ret, fail);
    if (task->destructor) task->destructor((void*)task);
  } else {
    while (!ncclIntruQueueEmpty(&job->comm->mgmtTaskQueue)) {
      task = ncclIntruQueueDequeue(&job->comm->mgmtTaskQueue);
      NCCLCHECKGOTO(task->func(task), ret, fail);
      if (task->destructor) task->destructor((void*)task);
    }
  }
exit:
  return ret;
fail:
  if (task && task->destructor) task->destructor((void*)task);
  goto exit;
}

ncclResult_t ncclCollPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  struct ncclComm* comm = job->comm;
  ncclResult_t ret = ncclSuccess;

  if (!job_->isThreadMain) CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (!job_->isThreadMain && ncclOsCpuCount(comm->cpuAffinity)) ncclOsSetAffinity(comm->cpuAffinity);
  NCCLCHECKGOTO(ncclCollPreconnect(comm, job->algoNeedConnect), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

struct ncclGroupSymmetricJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

struct ncclGroupDebugJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

ncclResult_t ncclCommGroupArgsGlobalCheck(struct ncclAsyncJob* job_) {
  struct ncclGroupDebugJob* job = (struct ncclGroupDebugJob*)job_;
  struct ncclComm* comm = job->comm;
  ncclResult_t ret = ncclSuccess;
  while (!ncclIntruQueueEmpty(&comm->argsInfoQueue)) {
    struct ncclArgsInfo* argsInfo = ncclIntruQueueDequeue(&comm->argsInfoQueue);
    NCCLCHECKGOTO(ncclArgsGlobalCheck(argsInfo), ret, fail);
    free(argsInfo);
  }

exit:
  return ret;
fail:
  goto exit;
}

static ncclResult_t groupRegisterSymmetric(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  while (!ncclIntruQueueEmpty(&comm->devrState.regTaskQueue)) {
    struct ncclDevrRegTask* task = ncclIntruQueueDequeue(&comm->devrState.regTaskQueue);
    NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(comm, task->userPtr, task->userSize, task->winFlags, task->outWinDev),
                  ret, fail);
    free(task);
  }

  while (!ncclIntruQueueEmpty(&comm->devrState.commCreateTaskQueue)) {
    struct ncclDevrCommCreateTask* task = ncclIntruQueueDequeue(&comm->devrState.commCreateTaskQueue);
    NCCLCHECKGOTO(ncclDevrCommCreateInternal(comm, task->reqs, task->outDevComm, task->isInternal,
                                             task->deviceCodeVersion),
                  ret, fail);
    freeDevCommRequirements(task->reqs); // free additional task memory for reqs
    free(task);
  }

  while (!ncclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct ncclCeInitTask* task = ncclIntruQueueDequeue(&comm->ceInitTaskQueue);
    NCCLCHECKGOTO(ncclCeInit(task->comm), ret, fail);
    free(task);
  }

  while (!ncclIntruQueueEmpty(&comm->rmaCeInitTaskQueue)) {
    struct ncclRmaCeInitTask* task = ncclIntruQueueDequeue(&comm->rmaCeInitTaskQueue);
    NCCLCHECKGOTO(ncclRmaCeInit(task->comm), ret, fail);
    free(task);
  }

  while (!ncclIntruQueueEmpty(&comm->suspendTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->suspendTaskQueue);
    struct ncclComm* taskComm = task->comm;
    int suspendMode = task->suspendMode;
    free(task);
    NCCLCHECKGOTO(ncclCommMemSuspend(taskComm, suspendMode), ret, fail);
  }

  while (!ncclIntruQueueEmpty(&comm->resumeTaskQueue)) {
    struct ncclMemManagerTask* task = ncclIntruQueueDequeue(&comm->resumeTaskQueue);
    struct ncclComm* taskComm = task->comm;
    free(task);
    NCCLCHECKGOTO(ncclCommMemResume(taskComm), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCommGroupRegisterSymmetric(struct ncclAsyncJob* job_) {
  struct ncclGroupSymmetricJob* job = (struct ncclGroupSymmetricJob*)job_;
  return groupRegisterSymmetric(job->comm);
}

// comm->bootstrap supports one receiver at a time, so GenK device communicator creation and transport
// preconnect share a job. Other ranks may run ncclPrepareTasksAndCollPreconnectFunc: keep its order.
static ncclResult_t ncclCollRegisterSymmetricAndPreconnectFunc(struct ncclAsyncJob* job_) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)job_;
  NCCLCHECK(groupRegisterSymmetric(job->comm));
  return ncclCollPreconnectFunc(job_);
}

ncclResult_t doLaunches(struct ncclComm* head, int taskType) {
  ncclResult_t result = ncclSuccess;
  struct ncclComm* cliqueHead = head;
  struct ncclComm* cliqueNextHead;
  bool useBarrier = ncclParamLaunchMode == ncclLaunchModeGroup;
  // This outer loop iterates over cliques of comms which are siblings of the
  // same global entity. We calculate a clique as all comms which have the same
  // `intraComm0` value.
  do {
    struct ncclComm* comm = cliqueHead;
    bool capturingYes = false, capturingNo = false;
    do {
      (ncclCudaGraphValid(comm->planner.capturingGraph) ? capturingYes : capturingNo) = true;
      CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), result, failure);
      NCCLCHECKGOTO(ncclLaunchPrepare(comm), result, failure);
      if (useBarrier) ncclCommIntraBarrierIn(comm, 1);
      comm = comm->groupNext[taskType];
    } while (comm != nullptr && comm != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID) &&
             comm->intraComm0 == cliqueHead->intraComm0);
    cliqueNextHead = comm;

    if (capturingYes && capturingNo) {
      // We have entered barriers but are aborting without leaving them. Thus
      // these comms are permanently trashed. We need a good mechanism for
      // tracking and reporting that.
      WARN("Either none or all communicators in a ncclGroup() can be CUDA graph captured.");
      result = ncclInvalidUsage;
      goto failure;
    }

    while (true) {
      // Iterate rounds of launches for clique.
      bool moreRounds = false;
      comm = cliqueHead;
      do {
        // Iterate clique members.
        struct ncclComm* next = comm->groupNext[taskType];
        if (useBarrier) {
          // Barrier reduction result tells us if this was the final round.
          moreRounds = 0 != ncclCommIntraBarrierOut(comm);
        } else {
          moreRounds |= comm->planner.unlaunchedPlansHead != nullptr;
        }
        if (moreRounds) {
          // Pop next unlaunched kernel
          struct ncclKernelPlan* plan = comm->planner.unlaunchedPlansHead;
          if (plan != nullptr) {
            comm->planner.unlaunchedPlansHead = plan->next;
            CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), result, failure);
            NCCLCHECKGOTO(ncclLaunchKernelBefore_NoUncapturedCuda(comm, plan), result, failure);
            if (plan->isCeColl) {
              NCCLCHECKGOTO(ncclLaunchCeColl(comm, plan), result, failure);
            } else if (plan->isRma) {
              NCCLCHECKGOTO(ncclLaunchRma(comm, plan), result, failure);
            } else {
              NCCLCHECKGOTO(ncclLaunchKernel(comm, plan), result, failure);
            }
          }
          // Barrier reduction input indicates if we require further rounds.
          if (useBarrier) ncclCommIntraBarrierIn(comm, comm->planner.unlaunchedPlansHead != nullptr ? 1 : 0);
          if (plan != nullptr) {
            NCCLCHECKGOTO(ncclLaunchKernelAfter_NoCuda(comm, plan), result, failure);
          }
        } else {
          // Final round.
          CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), result, failure);
          NCCLCHECKGOTO(ncclLaunchFinish(comm), result, failure);
        }
        comm = next;
      } while (comm != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID) && comm != cliqueNextHead);
      if (!moreRounds) break;
    }
    cliqueHead = cliqueNextHead;
  } while (cliqueHead != nullptr && cliqueHead != reinterpret_cast<struct ncclComm*>(NCCL_COMM_GROUP_INVALID));
failure:
  return result;
}

static inline void groupLocalResetJobState() {
  ncclGroupError = ncclSuccess;
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) ncclGroupCommHead[type] = NULL;
  ncclGroupCommPreconnectHead = NULL;
  ncclGroupBlocking = -1;
  ncclIntruQueueConstruct(&ncclAsyncJobs);
  return;
}

static void groupCleanup(struct ncclComm** groupCommHeadPtr,
                         struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsPtr,
                         ncclResult_t error) {
  struct ncclComm* comm;
  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    comm = groupCommHeadPtr[type];
    // reset groupCommHeadPtr[type]
    groupCommHeadPtr[type] = nullptr;
    while (comm != nullptr) {
      struct ncclComm* next = comm->groupNext[type];
      (void)ncclGroupCommLeave(comm, type); // overwrites comm->groupNext
      // We don't know if preconnect succeeded or happened at all, so clear
      // the flags that let `taskAppend()` skip over checking if preconnect
      // is needed.
      if (type == ncclGroupTaskTypeCollective || type == ncclGroupTaskTypeRawTask) {
        comm->preconnectNext = reinterpret_cast<struct ncclComm*>(0x1);
        for (int i = 0; i < comm->nRanks; i++) {
          comm->connectSend[i] = 0UL;
          comm->connectRecv[i] = 0UL;
        }
        // Reclaim abandoned kernel plan memory. Note ncclWork structs were already
        // reclaimed by a `ncclMemoryStackPop(&comm->memScoped)` during `ncclGroupCommLeave()`.
        while (!ncclIntruQueueEmpty(&comm->planner.planQueue)) {
          struct ncclKernelPlan* plan = ncclIntruQueueDequeue(&comm->planner.planQueue);
          // Persistent plans will be reclaimed via the callbackQueue when the
          // graph drops its UserObject reference.
          if (!plan->persistent) {
            while (!ncclIntruQueueEmpty(&plan->proxyOpQueue)) {
              struct ncclProxyOp* pxop = ncclIntruQueueDequeue(&plan->proxyOpQueue);
              ncclMemoryPoolFree(&comm->memPool_ncclProxyOp, pxop);
            }
            ncclMemoryPoolFree(&comm->memPool_ncclKernelPlan, plan);
          }
        }

        { // Reset comm->planner to empty.
          ncclKernelPlanner::Peer* tmp = comm->planner.peers;
          ncclIntruQueue<ncclTaskRma, &ncclTaskRma::next>* tmpRmaQueues = comm->planner.rmaTaskQueues;
          int numRmaCtx = comm->config.numRmaCtx;

          memset(&comm->planner, 0, sizeof(comm->planner));

          comm->planner.peers = tmp;
          if (comm->planner.peers != NULL) {
            memset(comm->planner.peers, 0, comm->nRanks * sizeof(comm->planner.peers[0]));
          }
          comm->planner.bcast_info.minBcastPeer = INT_MAX;
          comm->planner.bcast_info.maxBcastPeer = INT_MIN;

          comm->planner.rmaTaskQueues = tmpRmaQueues;
          if (comm->planner.rmaTaskQueues != NULL) {
            for (int i = 0; i < numRmaCtx; i++) {
              ncclIntruQueueConstruct(&comm->planner.rmaTaskQueues[i]);
            }
          }
        }

        if (type == ncclGroupTaskTypeRawTask) {
          while (!ncclIntruQueueEmpty(&comm->rawTaskQueue.genericQueue)) {
            struct ncclRawTask* task = ncclIntruQueueDequeue(&comm->rawTaskQueue.genericQueue);
            ncclMemoryPoolFree(&comm->memPool_ncclRawTask, task);
          }
          if (comm->rawTaskQueue.bcastQueue != nullptr) {
            for (auto& kv : *comm->rawTaskQueue.bcastQueue) {
              while (!ncclIntruQueueEmpty(&kv.second)) {
                struct ncclRawTask* task = ncclIntruQueueDequeue(&kv.second);
                ncclMemoryPoolFree(&comm->memPool_ncclRawTask, task);
              }
            }
            comm->rawTaskQueue.bcastQueue->clear();
          }
          ncclClassifiedTaskQueuesConstruct(&comm->classifiedTaskQueues);
        }
      } else if (type == ncclGroupTaskTypeMgmtTask || type == ncclGroupTaskTypeDestroyTask) {
        while (!ncclIntruQueueEmpty(&comm->mgmtTaskQueue)) {
          struct ncclAsyncJob* task = ncclIntruQueueDequeue(&comm->mgmtTaskQueue);
          if (task->destructor) task->destructor((void*)task);
        }
      }

      if (!comm->config.blocking) (void)ncclCommSetAsyncError(comm, error);
      comm = next;
    }
  }

  /* reset everything */
  while (!ncclIntruQueueEmpty(asyncJobsPtr)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(asyncJobsPtr);
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking) (void)ncclCommSetAsyncError(job->comm, error);
    if (job->destructor) job->destructor((void*)job);
  }

  return;
}

static ncclResult_t asyncJobLaunch(struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain,
                                   volatile bool* groupAbortFlag) {
  ncclResult_t ret = ncclSuccess;
  bool jobsDone = false;
  bool errorJobAbortFlag = false;

  if (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueHead(asyncJobsMain);
    if (job->next == nullptr) {
      job->isThreadMain = true;
      ncclAsyncJobMain(job);
      job->state = ncclGroupJobJoined;
      return job->result;
    }
    ret = asyncJobThreadsStart(job, &errorJobAbortFlag);
    // No thread runs, so there is nothing to wait for.
    if (ret != ncclSuccess && !errorJobAbortFlag) return ret;

    do {
      jobsDone = true;
      job = ncclIntruQueueHead(asyncJobsMain);
      do {
        ncclGroupJobState_t state = COMPILER_ATOMIC_LOAD(&job->state, std::memory_order_acquire);
        if (state == ncclGroupJobRunning) {
          jobsDone = false;
        } else if (state == ncclGroupJobDone) {
          int err;
          if ((err = ncclThreadJoin(job->thread)) != ncclSuccess) {
            WARN("asyncJobLaunch: failed to join thread for job");
            ret = ncclSystemError;
          }
          job->state = ncclGroupJobJoined;
          if (job->result != ncclSuccess && ret == ncclSuccess) {
            ret = job->result;
            errorJobAbortFlag = true;
          }
        } else {
          /* safety check */
          if (state != ncclGroupJobJoined) {
            WARN("Async job state is %d, expected %d", state, ncclGroupJobJoined);
            if (ret == ncclSuccess) ret = ncclInternalError;
            errorJobAbortFlag = true;
          }
        }

        if (!job->destroyFlag &&
            (COMPILER_ATOMIC_LOAD(groupAbortFlag, std::memory_order_acquire) || errorJobAbortFlag == true)) {
          COMPILER_ATOMIC_STORE(job->abortFlag, uint32_t(1), std::memory_order_release);
          COMPILER_ATOMIC_STORE(job->abortFlagDev, uint32_t(1), std::memory_order_release);
          if (job->childAbortFlag) {
            COMPILER_ATOMIC_STORE(job->childAbortFlag, uint32_t(1), std::memory_order_release);
            COMPILER_ATOMIC_STORE(job->childAbortFlagDev, uint32_t(1), std::memory_order_release);
          }
        }

        job = job->next;
      } while (job != nullptr);
      // Let preconnect threads progress.
      if (jobsDone == false) std::this_thread::sleep_for(std::chrono::microseconds(1));
    } while (jobsDone == false);

    if (ret != ncclSuccess) goto fail;
  }

exit:
  return ret;
fail:
  goto exit;
}

NCCL_PARAM(SingleProcMemRegEnable, "SINGLE_PROC_MEM_REG_ENABLE", 0);

static void ncclPrepareTasksAndCollPreconnectJobFree(void* _job) {
  struct ncclPrepareTasksAndCollPreconnectJob* job = (struct ncclPrepareTasksAndCollPreconnectJob*)_job;
  delete job;
}

static void ncclTaskPrepareSchedJobFree(void* _job) {
  delete (struct ncclTaskPrepareSchedJob*)_job;
}

static void ncclMgmtTaskJobFree(void* _job) {
  delete (struct ncclMgmtTaskJob*)_job;
}

static void ncclPreconnectJobFree(void* _job) {
  struct ncclPreconnectJob* job = (struct ncclPreconnectJob*)_job;
  free(job->algoNeedConnect);
  delete job;
}

static void ncclGroupSymmetricJobFree(void* _job) {
  struct ncclGroupSymmetricJob* job = (struct ncclGroupSymmetricJob*)_job;
  delete job;
}

// A tuner with OOB collectives can block in getCollInfo until the other ranks of the communicator reach the same
// call. When this thread drives several ranks of the clique, they must be prepared concurrently.
static bool cliqueNeedsConcurrentPrepare(struct ncclComm* cliqueHead) {
  if (!cliqueHead->tunerOobCapable) return false;
  struct ncclComm* next = cliqueHead->groupNext[ncclGroupTaskTypeCollective];
  return next != nullptr && next->intraComm0 == cliqueHead->intraComm0;
}

static ncclResult_t ncclPrepareTasksAndCollPreconnect(
  struct ncclComm* comm, ncclSimInfo_t* simInfo, bool concurrentPrepare,
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncCollJobs) {
  if (concurrentPrepare || ncclParamSingleProcMemRegEnable()) {
    struct ncclPrepareTasksAndCollPreconnectJob* job;
    NEW_NOTHROW(job, ncclPrepareTasksAndCollPreconnectJob);
    job->base.func = ncclPrepareTasksAndCollPreconnectFunc;
    job->base.destructor = ncclPrepareTasksAndCollPreconnectJobFree;
    job->base.state = ncclGroupJobRunning;
    job->base.abortFlag = comm->abortFlag;
    job->base.abortFlagDev = comm->abortFlagDev;
    job->comm = comm;
    job->simInfo = simInfo;
    ncclIntruQueueEnqueue(asyncCollJobs, &job->base);
  } else {
    bool needConnect = false, needGenkDevComm = false;
    bool algoNeedConnect[NCCL_NUM_ALGORITHMS];
    memset(algoNeedConnect, 0, sizeof(bool) * NCCL_NUM_ALGORITHMS);

    CUDACHECK(cudaSetDevice(comm->cudaDev));
    NCCLCHECK(ncclPrepareTasks(comm, algoNeedConnect, &needConnect, &needGenkDevComm, simInfo));

    if (comm->cuMemSupport && needConnect) {
      ncclResult_t ret;
      struct ncclPreconnectJob* job;
      NEW_NOTHROW(job, ncclPreconnectJob);
      job->base.func = needGenkDevComm ? ncclCollRegisterSymmetricAndPreconnectFunc : ncclCollPreconnectFunc;
      job->base.destructor = ncclPreconnectJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      if ((ret = ncclCalloc(&job->algoNeedConnect, NCCL_NUM_ALGORITHMS))) {
        delete job;
        NCCLCHECK(ret);
      }
      memcpy(job->algoNeedConnect, algoNeedConnect, sizeof(bool) * NCCL_NUM_ALGORITHMS);
      ncclIntruQueueEnqueue(asyncCollJobs, &job->base);
    } else if (needGenkDevComm) {
      struct ncclGroupSymmetricJob* job;
      NEW_NOTHROW(job, ncclGroupSymmetricJob);
      job->base.func = ncclCommGroupRegisterSymmetric;
      job->base.undo = nullptr;
      job->base.destructor = ncclGroupSymmetricJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      ncclIntruQueueEnqueue(asyncCollJobs, &job->base);
    }
  }
  return ncclSuccess;
}

static ncclResult_t groupLaunchLegacy(struct ncclAsyncJob* job_, ncclSimInfo_t* simInfo = NULL) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGroupJob* gjob = (struct ncclGroupJob*)job_;
  struct ncclComm** groupCommHeadMain = gjob->groupCommHead;
  struct ncclComm* groupCommPreconnectHeadMain = gjob->groupCommPreconnectHead;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next>* asyncJobsMain = &gjob->asyncJobs;
  bool* groupAbortFlag = &gjob->abortFlag;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncCollJobs;
  ncclIntruQueueConstruct(&asyncCollJobs);

  if (!simInfo && groupCommPreconnectHeadMain != nullptr) {
    struct ncclComm* comm = groupCommPreconnectHeadMain;
    do {
      struct ncclPreconnectJob* job;
      NEW_NOTHROW_GOTO(job, ncclPreconnectJob, ret, fail);
      job->base.func = ncclP2PPreconnectFunc;
      job->base.undo = nullptr;
      job->base.destructor = ncclPreconnectJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      ncclIntruQueueEnqueue(asyncJobsMain, (struct ncclAsyncJob*)job);

      struct ncclComm* next = comm->preconnectNext;
      comm->preconnectNext = reinterpret_cast<struct ncclComm*>(0x1);
      comm = next;
    } while (comm != nullptr);
  }

  NCCLCHECKGOTO(asyncJobLaunch(asyncJobsMain, groupAbortFlag), ret, fail);

  // only loop through sym alloc and register tasks
  for (int type = ncclGroupTaskTypeSymRegister; type <= ncclGroupTaskTypeSymRegister; ++type) {
    if (groupCommHeadMain[type]) {
      struct ncclComm* cliqueHead = groupCommHeadMain[type];
      struct ncclComm* comm = NULL;
      struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncSymJobs;
      ncclIntruQueueConstruct(&asyncSymJobs);
      do {
        comm = cliqueHead;
        do {
          struct ncclGroupSymmetricJob* job;
          NEW_NOTHROW_GOTO(job, ncclGroupSymmetricJob, ret, fail);
          job->base.func = ncclCommGroupRegisterSymmetric;
          job->base.undo = nullptr;
          job->base.destructor = ncclGroupSymmetricJobFree;
          job->base.state = ncclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          ncclIntruQueueEnqueue(&asyncSymJobs, (struct ncclAsyncJob*)job);
          comm = comm->groupNext[type];
        } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
        NCCLCHECKGOTO(asyncJobLaunch(&asyncSymJobs, groupAbortFlag), ret, fail);
        while (!ncclIntruQueueEmpty(&asyncSymJobs)) {
          struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncSymJobs);
          if (job->destructor) job->destructor((void*)job);
        }
        cliqueHead = comm;
      } while (cliqueHead != nullptr);
    }
  }

  /* Connect channels at runtime if cumem is supported */
  if (groupCommHeadMain[ncclGroupTaskTypeCollective] != nullptr) {
    struct ncclComm* cliqueHead = groupCommHeadMain[ncclGroupTaskTypeCollective];
    struct ncclComm* comm = NULL;
    struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncDebugJobs;
    ncclIntruQueueConstruct(&asyncDebugJobs);
    do {
      // We need to preconnect connections for collectives clique by clique to avoid
      // race condition for split shared comms which can connect the same connections
      // at the same time.
      comm = cliqueHead;
      bool concurrentPrepare = cliqueNeedsConcurrentPrepare(cliqueHead);
      do {
        NCCLCHECKGOTO(ncclPrepareTasksAndCollPreconnect(comm, simInfo, concurrentPrepare, &asyncCollJobs), ret, fail);
        comm = comm->groupNext[ncclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      // connect
      NCCLCHECKGOTO(asyncJobLaunch(&asyncCollJobs, groupAbortFlag), ret, fail);
      while (!ncclIntruQueueEmpty(&asyncCollJobs)) {
        struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncCollJobs);
        if (job->destructor) job->destructor((void*)job);
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);

    // done with all buffer allocation, start registration and enqueue
    comm = groupCommHeadMain[ncclGroupTaskTypeCollective];
    do {
      CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);
      NCCLCHECKGOTO(ncclTasksRegAndEnqueue(comm), ret, fail);
      comm = comm->groupNext[ncclGroupTaskTypeCollective];
    } while (comm);

    // debug check
    cliqueHead = groupCommHeadMain[ncclGroupTaskTypeCollective];
    do {
      comm = cliqueHead;
      do {
        if (comm->checkMode == ncclCheckModeDebugGlobal) {
          struct ncclGroupSymmetricJob* job;
          NCCLCHECK(ncclCalloc(&job, 1));
          job->base.func = ncclCommGroupArgsGlobalCheck;
          job->base.undo = nullptr;
          job->base.destructor = free;
          job->base.state = ncclGroupJobRunning;
          job->base.abortFlag = comm->abortFlag;
          job->base.abortFlagDev = comm->abortFlagDev;
          job->comm = comm;
          ncclIntruQueueEnqueue(&asyncDebugJobs, (struct ncclAsyncJob*)job);
        }
        comm = comm->groupNext[ncclGroupTaskTypeCollective];
      } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
      NCCLCHECKGOTO(asyncJobLaunch(&asyncDebugJobs, groupAbortFlag), ret, fail);
      while (!ncclIntruQueueEmpty(&asyncDebugJobs)) {
        struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncDebugJobs);
        if (job->destructor) job->destructor((void*)job);
      }
      cliqueHead = comm;
    } while (cliqueHead != nullptr);
  }

  if ((!simInfo) && (groupCommHeadMain[ncclGroupTaskTypeCollective] != nullptr)) {
    NCCLCHECKGOTO(doLaunches(groupCommHeadMain[ncclGroupTaskTypeCollective], ncclGroupTaskTypeCollective), ret, fail);
  }

  while (!ncclIntruQueueEmpty(asyncJobsMain)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(asyncJobsMain);
    if (!job->destroyFlag && job->comm && !job->comm->config.blocking &&
        groupCommHeadMain[ncclGroupTaskTypeCollective] == nullptr) {
      (void)ncclCommSetAsyncError(job->comm, ret);
    }
    if (job->destructor) job->destructor((void*)job);
  }

  for (int type = ncclGroupTaskTypeCollective; type <= ncclGroupTaskTypeSymRegister; ++type) {
    while (groupCommHeadMain[type] != nullptr) {
      struct ncclComm* comm = groupCommHeadMain[type];
      struct ncclComm* next = comm->groupNext[type];
      // Poll for callbacks sent to us from other threads. Typically these free
      // resources from to our memory pools and UB
      if (comm->reclaimSteps == GROUP_MAX_RECLAIM_STEPS) {
        NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/false), ret, fail);
        comm->reclaimSteps = 0;
      } else {
        comm->reclaimSteps++;
      }
      (void)ncclGroupCommLeave(comm, type);
      if (!comm->config.blocking) {
        (void)ncclCommSetAsyncError(comm, ret);
      }
      groupCommHeadMain[type] = next;
    }
  }

exit:
  return ret;
fail:
  // Thread creation may fail after some jobs have started. Abort all jobs
  // before joining any of them, then release their storage before comm cleanup.
  for (struct ncclAsyncJob* job = ncclIntruQueueHead(&asyncCollJobs); job != nullptr; job = job->next) {
    COMPILER_ATOMIC_STORE(job->abortFlag, uint32_t(1), std::memory_order_release);
    COMPILER_ATOMIC_STORE(job->abortFlagDev, uint32_t(1), std::memory_order_release);
  }
  while (!ncclIntruQueueEmpty(&asyncCollJobs)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(&asyncCollJobs);
    if (job->thread.joinable()) NCCLCHECKIGNORE(ncclThreadJoin(job->thread), ret);
    if (job->destructor) job->destructor((void*)job);
  }
  groupCleanup(gjob->groupCommHead, &gjob->asyncJobs, ret);
  goto exit;
}

// Preparation-job errors abort communicators. Validate launch-completion-event
// usage first so invalid usage is returned without aborting the communicator.
static ncclResult_t groupValidateLaunchCompletionEvents(struct ncclComm* comm) {
  while (comm != nullptr) {
    NCCLCHECK(ncclValidateCollConfigLaunchCompletionEvents(comm));
    comm = comm->groupNext[ncclGroupTaskTypeRawTask];
  }
  return ncclSuccess;
}

// Runs the management jobs of the communicators on one group list, clique by clique: one job
// per communicator, and the jobs of a clique launched together.
static ncclResult_t groupLaunchMgmtTasks(struct ncclComm* head, int type, volatile bool* groupAbortFlag) {
  ncclResult_t ret = ncclSuccess;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> jobs;

  ncclIntruQueueConstruct(&jobs);
  for (struct ncclComm* cliqueHead = head; cliqueHead != nullptr;) {
    struct ncclComm* comm = cliqueHead;
    do {
      struct ncclMgmtTaskJob* job;
      NEW_NOTHROW_GOTO(job, ncclMgmtTaskJob, ret, fail);
      job->base.func = ncclMgmtTaskJobFunc;
      job->base.destructor = ncclMgmtTaskJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->base.childAbortFlag = comm->childAbortFlag;
      job->base.childAbortFlagDev = comm->childAbortFlagDev;
      job->base.destroyFlag = comm->destroyFlag;
      job->comm = comm;
      ncclIntruQueueEnqueue(&jobs, &job->base);
      comm = comm->groupNext[type];
    } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
    NCCLCHECKGOTO(ncclGroupJobLaunch(&jobs, groupAbortFlag), ret, fail);
    while (!ncclIntruQueueEmpty(&jobs)) {
      struct ncclAsyncJob* job = ncclIntruQueueDequeue(&jobs);
      if (job->destructor) job->destructor((void*)job);
    }
    cliqueHead = comm;
  }
exit:
  return ret;
fail:
  while (!ncclIntruQueueEmpty(&jobs)) {
    struct ncclAsyncJob* job = ncclIntruQueueDequeue(&jobs);
    if (job->destructor) job->destructor((void*)job);
  }
  goto exit;
}

static ncclResult_t groupLaunchEnqueueRearch(struct ncclAsyncJob* job_, ncclSimInfo_t* simInfo = NULL) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGroupJob* gjob = (struct ncclGroupJob*)job_;
  struct ncclComm** groupCommHeadMain = gjob->groupCommHead;
  bool* groupAbortFlag = &gjob->abortFlag;

  struct ncclComm* comm = nullptr;
  struct ncclComm* cliqueHead = nullptr;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncPrepareJobs;
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> asyncScheduleJobs;
  ncclIntruQueueConstruct(&asyncPrepareJobs);
  ncclIntruQueueConstruct(&asyncScheduleJobs);
  INFO(NCCL_COLL, "groupLaunchEnqueueRearch");

  NCCLCHECKGOTO(groupValidateLaunchCompletionEvents(groupCommHeadMain[ncclGroupTaskTypeRawTask]), ret, fail);

  // launch management tasks, then the destroy jobs
  NCCLCHECKGOTO(groupLaunchMgmtTasks(groupCommHeadMain[ncclGroupTaskTypeMgmtTask], ncclGroupTaskTypeMgmtTask,
                                     groupAbortFlag),
                ret, fail);
  // A destroy job frees its communicator, so the destroy list is dropped rather than walked once
  // its jobs have been launched, whatever their result. The other lists leave the group below.
  ret =
    groupLaunchMgmtTasks(groupCommHeadMain[ncclGroupTaskTypeDestroyTask], ncclGroupTaskTypeDestroyTask, groupAbortFlag);
  groupCommHeadMain[ncclGroupTaskTypeDestroyTask] = nullptr;
  if (ret != ncclSuccess) goto fail;
  // prepare tasks clique by clique
  cliqueHead = groupCommHeadMain[ncclGroupTaskTypeRawTask];
  while (cliqueHead) {
    comm = cliqueHead;
    do {
      struct ncclTaskPrepareSchedJob* job;
      NEW_NOTHROW_GOTO(job, ncclTaskPrepareSchedJob, ret, fail);
      job->base.func = ncclTaskPrepareSchedJobFunc;
      job->base.destructor = ncclTaskPrepareSchedJobFree;
      job->base.state = ncclGroupJobRunning;
      job->base.abortFlag = comm->abortFlag;
      job->base.abortFlagDev = comm->abortFlagDev;
      job->comm = comm;
      if (simInfo != nullptr) {
        job->simInfo = (comm == cliqueHead) ? simInfo : reinterpret_cast<ncclSimInfo_t*>(NCCL_COMM_SIMULATION_SKIP);
      } else {
        job->simInfo = nullptr;
      }
      ncclIntruQueueEnqueue(&asyncPrepareJobs, &job->base);
      comm = comm->groupNext[ncclGroupTaskTypeRawTask];
    } while (comm != nullptr && comm->intraComm0 == cliqueHead->intraComm0);
    NCCLCHECKGOTO(ncclGroupJobLaunch(&asyncPrepareJobs, groupAbortFlag), ret, fail);
    while (!ncclIntruQueueEmpty(&asyncPrepareJobs)) {
      struct ncclAsyncJob* prepareJob = ncclIntruQueueDequeue(&asyncPrepareJobs);
      if (prepareJob->destructor) prepareJob->destructor((void*)prepareJob);
    }
    cliqueHead = comm;
  }

  // The destroy list was dropped above; every other list leaves the group.
  for (int type = ncclGroupTaskTypeRawTask; type <= ncclGroupTaskTypeMgmtTask; ++type) {
    while (groupCommHeadMain[type] != nullptr) {
      struct ncclComm* comm = groupCommHeadMain[type];
      struct ncclComm* next = comm->groupNext[type];
      // Poll for callbacks sent to us from other threads. Typically these free
      // resources from our memory pools and UB
      if (comm->reclaimSteps == GROUP_MAX_RECLAIM_STEPS) {
        NCCLCHECKGOTO(ncclCommPollCallbacks(comm, /*waitSome=*/false), ret, fail);
        comm->reclaimSteps = 0;
      } else {
        comm->reclaimSteps++;
      }
      (void)ncclGroupCommLeave(comm, type);
      if (!comm->config.blocking) {
        (void)ncclCommSetAsyncError(comm, ret);
      }
      groupCommHeadMain[type] = next;
    }
  }

exit:
  return ret;
fail:
  groupCleanup(gjob->groupCommHead, &gjob->asyncJobs, ret);
  goto exit;
}

static ncclResult_t groupLaunch(struct ncclAsyncJob* job_, ncclSimInfo_t* simInfo = NULL) {
  struct ncclGroupJob* gjob = (struct ncclGroupJob*)job_;
  if (ncclParamEnqueueRearchEnable()) {
    if (gjob->hasLegacyColl) NCCLCHECK(groupLaunchLegacy(job_, simInfo));
    NCCLCHECK(groupLaunchEnqueueRearch(job_, simInfo));
    return ncclSuccess;
  } else {
    return groupLaunchLegacy(job_, simInfo);
  }
}

static ncclResult_t groupLaunchNonBlocking(struct ncclAsyncJob* job_) {
  return groupLaunch(job_ /* estimatedTime = NULL */);
}

ncclResult_t ncclGroupEndInternal(ncclSimInfo_t* simInfo) {
  ncclResult_t ret = ncclSuccess;
  ncclSimInfo_t internalSimInfo = NCCL_SIM_INFO_INITIALIZER;
  ncclSimInfo_t* internalSimInfoPtr = NULL;
  size_t realSize = 0;
  bool hasCommHead = false;
  ncclGroupJob* groupJob = NULL;
  internalSimInfo.magic = 0;

  if (ncclGroupDepth == 0) {
    WARN("ncclGroupEnd: not in a group call.");
    ret = ncclInvalidUsage;
    goto exit;
  }

  if (ncclProfilerApiState.profilerGroupDepth > 0) {
    ncclProfilerApiState.profilerGroupDepth--;
  }
  if (ncclProfilerApiState.profilerGroupDepth == 0) {
    NCCLCHECK(ncclProfilerRecordGroupApiEventState(ncclProfilerGroupEndApiStart));
  }

  if ((--ncclGroupDepth) > 0) goto exit;

  if ((ret = ncclGroupError) != ncclSuccess) goto fail;

  if (simInfo) {
    memcpy((void*)&realSize, (void*)&simInfo->size, sizeof(size_t));
    realSize = realSize > sizeof(ncclSimInfo_t) ? sizeof(ncclSimInfo_t) : realSize;
    memcpy((void*)&internalSimInfo, (void*)simInfo, realSize);
    if (internalSimInfo.magic != 0x74685283) {
      WARN("ncclSimInfo_t argument not initialized via NCCL_SIM_INFO_INITIALIZER");
      ret = ncclInvalidArgument;
      goto fail;
    }
    internalSimInfoPtr = &internalSimInfo;
  }

  for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
    if (ncclGroupCommHead[type]) {
      hasCommHead = true;
      break;
    }
  }

  NEW_NOTHROW_GOTO(groupJob, ncclGroupJob, ret, fail);
  ncclIntruQueueConstruct(&groupJob->asyncJobs);
  groupJob->groupRefCount = 0;
  groupJob->nonBlockingInit = false;
  memcpy(groupJob->groupCommHead, ncclGroupCommHead, sizeof(ncclGroupCommHead));
  groupJob->groupCommPreconnectHead = ncclGroupCommPreconnectHead;
  groupJob->groupError = ncclSuccess;
  groupJob->hasLegacyColl = ncclGroupCommHead[ncclGroupTaskTypeCollective] != nullptr ||
                            ncclGroupCommHead[ncclGroupTaskTypeSymRegister] != nullptr;
  groupJob->abortFlag = false;
  groupJob->joined = false;
  ncclIntruQueueTransfer(&groupJob->asyncJobs, &ncclAsyncJobs);

  if (hasCommHead || !ncclIntruQueueEmpty(&groupJob->asyncJobs) || ncclGroupCommPreconnectHead != nullptr) {
    /* make sure ncclGroupBlocking has been set. */
    if (ncclGroupBlocking != 0 && ncclGroupBlocking != 1) {
      WARN("Invalid group blocking state %d", ncclGroupBlocking);
      ret = ncclInternalError;
      goto fail;
    }
    // Simulation must finish synchronously to return its estimate without launching work.
    if (ncclGroupBlocking == 0 && simInfo == nullptr) {
      /* nonblocking group */
      if (!ncclIntruQueueEmpty(&groupJob->asyncJobs)) {
        ncclAsyncJob* job = ncclIntruQueueHead(&groupJob->asyncJobs);
        do {
          NCCLCHECKGOTO(ncclCommSetAsyncError(job->comm, ncclInProgress), ret, fail);
          if (job->comm->groupJob == NULL) {
            job->comm->groupJob = groupJob;
            groupJob->groupRefCount++;
          }
          job = job->next;
        } while (job);
      }

      for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
        if (ncclGroupCommHead[type]) {
          ncclComm_t comm = ncclGroupCommHead[type];
          do {
            NCCLCHECKGOTO(ncclCommSetAsyncError(comm, ncclInProgress), ret, fail);
            /* link group job to communicators. */
            if (comm->groupJob == NULL) {
              comm->groupJob = groupJob;
              groupJob->groupRefCount++;
            }
            comm = comm->groupNext[type];
          } while (comm);
        }
      }

      groupJob->base.func = groupLaunchNonBlocking;
      STDTHREADCREATE_GOTO(groupJob->base.thread, ncclAsyncJobMain, ret, fail, &groupJob->base);
      groupJob->nonBlockingInit = true;
      ret = ncclInProgress;
    } else {
      /* blocking group */
      int savedDev;
      CUDACHECKGOTO(cudaGetDevice(&savedDev), ret, fail);
      NCCLCHECKGOTO(groupLaunch(&groupJob->base, internalSimInfoPtr), ret, fail);
      CUDACHECKGOTO(cudaSetDevice(savedDev), ret, fail);
      if (simInfo) memcpy((void*)simInfo, (void*)internalSimInfoPtr, realSize);
      delete groupJob;
    }
  } else {
    // Free when not needed (single rank case)
    delete groupJob;
  }
  /* Reset the job state for the next group call. */
  groupLocalResetJobState();

exit:
  // Profiler group API start is called inside taskAppend to get graph capture information for the event
  NCCLCHECK(ncclProfilerStopGroupApiEvent());
  return ret;
fail:
  if (groupJob) {
    // Unlink the communicators of a non-blocking group from the job deleted below.
    if (groupJob->groupRefCount > 0) {
      for (struct ncclAsyncJob* job = ncclIntruQueueHead(&groupJob->asyncJobs); job != nullptr; job = job->next) {
        if (job->comm && job->comm->groupJob == groupJob) job->comm->groupJob = NULL;
      }
      for (int type = 0; type < ncclGroupTaskTypeNum; ++type) {
        for (ncclComm_t comm = groupJob->groupCommHead[type]; comm != nullptr; comm = comm->groupNext[type]) {
          if (comm->groupJob == groupJob) comm->groupJob = NULL;
        }
      }
    }
    groupCleanup(groupJob->groupCommHead, &groupJob->asyncJobs, ret);
    delete groupJob;
  } else {
    groupCleanup(ncclGroupCommHead, &ncclAsyncJobs, ret);
  }
  groupLocalResetJobState();
  goto exit;
}

ncclResult_t ncclGroupJobComplete(struct ncclGroupJob* groupJob) {
  ncclResult_t ret = ncclSuccess;
  if (groupJob && groupJob->nonBlockingInit) {
    if (!COMPILER_ATOMIC_EXCHANGE(&groupJob->joined, true, std::memory_order_acq_rel)) {
      ret = ncclAsyncJobComplete(&groupJob->base);
    }
    if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      delete groupJob;
    }
  }
  return ret;
}

ncclResult_t ncclGroupJobAbort(struct ncclGroupJob* groupJob) {
  if (groupJob && groupJob->nonBlockingInit) {
    if (!COMPILER_ATOMIC_EXCHANGE(&groupJob->joined, true, std::memory_order_acq_rel)) {
      COMPILER_ATOMIC_STORE(&groupJob->abortFlag, true, std::memory_order_relaxed);
      ncclAsyncJobComplete(&groupJob->base);
    }
    if (ncclAtomicRefCountDecrement(&groupJob->groupRefCount) == 0) {
      delete groupJob;
    }
  }
  return ncclSuccess;
}
