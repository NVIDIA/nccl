/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <assert.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include "nccl.h"
#include "alloc.h"
#include "checks.h"
#include "gdrwrap.h"
#include "comm.h"
#include "bootstrap.h"
#include "compiler.h"
#include "rma/rma.h"
#include "rma/rma_proxy.h"
#include "dev_runtime.h"
#include "os.h"

extern int64_t ncclParamDmaBufEnable();
extern int64_t ncclParamIbDataDirect();

NCCL_PARAM(RmaProxyDumpSignal, "RMA_PROXY_DUMP_SIGNAL", -1);
NCCL_PARAM(RmaProxyQueueSize, "RMA_PROXY_QUEUE_SIZE", -1);

// world / rail-peer indexing conversion
ncclResult_t ncclRmaProxyWorldToPeer(const struct ncclRmaProxyCtx* ctx, int worldRank, int* peer) {
  struct ncclComm* comm = ctx->comm;
  if (worldRank < 0 || worldRank >= comm->nRanks) {
    WARN("Rank %d cannot map world rank %d to RMA rail peer (nRanks=%d)", comm->rank, worldRank, comm->nRanks);
    return ncclInvalidArgument;
  }
  if (ctx->ctxStride <= 0 || (worldRank - comm->rank) % ctx->ctxStride != 0) {
    WARN("Rank %d cannot reach world rank %d on this RMA context: addresses world ranks at stride %d only", comm->rank,
         worldRank, ctx->ctxStride);
    return ncclInvalidArgument;
  }
  int railPeer = (int)idivFast32((uint32_t)worldRank, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
  int nPeers = (int)idivFast32((uint32_t)comm->nRanks, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
  if (railPeer >= nPeers) {
    WARN("Rank %d mapped world rank %d to rail peer %d, which is out of range (nPeers=%d)", comm->rank, worldRank,
         railPeer, nPeers);
    return ncclInternalError;
  }
  *peer = railPeer;
  return ncclSuccess;
}

int ncclRmaProxyPeerToWorld(struct ncclComm* comm, int peer) {
  return peer * comm->rmaBaseStride +
         (int)imodFast32((uint32_t)comm->rank, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
}

// Default total number of internal RMA contexts provisioned for hierarchical CE
// collectives. The contexts are distributed round-robin across the available
// physical RMA communicators.
static constexpr int NCCL_NUM_RMA_INT_CTX_DEFAULT = 4;
// NCCL_NUM_RMA_INT_CTX overrides the total internal RMA context pool (positive
// value); -1/unset keeps the built-in total. Must be identical on all ranks.
NCCL_PARAM(NumRmaIntCtx, "NUM_RMA_INT_CTX", -1);

// Total internal contexts to provision, honoring the NCCL_NUM_RMA_INT_CTX override.
static int ncclNumRmaIntCtx() {
  int64_t v = ncclParamNumRmaIntCtx();
  return v > 0 ? (int)v : NCCL_NUM_RMA_INT_CTX_DEFAULT;
}

#include <signal.h>
static ncclRmaProxyState* ncclLastRmaProxyState;

ncclResult_t dumpRmaProxyState(struct ncclRmaProxyState* rmaProxyState);
void ncclDumpRmaProxyState(int signal);

// ---- Internal helpers ----

static ncclResult_t getDmaBufFd(void* addr, size_t length, int* fd, bool forceNonDataDirect = false) {
  if (ncclParamDmaBufEnable() == 0) return ncclInvalidUsage;

#if CUDA_VERSION >= 11070
  static size_t hostPageSize = ncclOsGetPageSize();
  size_t alignedSize = length;
  ALIGN_SIZE(alignedSize, hostPageSize);

#if CUDA_VERSION >= 12080
  if (ncclParamIbDataDirect() && !forceNonDataDirect) {
    CUresult status =
      pfn_cuMemGetHandleForAddressRange((void*)fd, (CUdeviceptr)addr, alignedSize, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                        CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE);
    if (status == CUDA_SUCCESS) return ncclSuccess;
  }
#endif
  CUresult status = pfn_cuMemGetHandleForAddressRange((void*)fd, (CUdeviceptr)addr, alignedSize,
                                                      CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (status == CUDA_SUCCESS) return ncclSuccess;
#endif

  return ncclInvalidUsage;
}

// Check if the RMA plugin supports DMA-BUF, if so we can try to get the DMA-BUF handle from CUDA,
// if that fails we fallback to non-DMA-BUF
static ncclResult_t ncclRmaProxyRegMrSym(ncclRma_t* rmaComm, void* rmaCollComm, ncclNetProperties_t props, void* addr,
                                         size_t size, int type, int mr_flags, void** mhandle) {
  if (type == NCCL_PTR_HOST) {
    NCCLCHECK(rmaComm->regMrSym(rmaCollComm, addr, size, type, mr_flags, mhandle));
  } else if (type == NCCL_PTR_CUDA) {
    ncclResult_t dmabufResult = ncclInvalidUsage;
    if (ncclParamDmaBufEnable() && (props.ptrSupport & NCCL_PTR_DMABUF)) {
      ncclResult_t registrationResult = ncclSuccess;
      int dmabufFd = -1;
      dmabufResult = getDmaBufFd(addr, size, &dmabufFd);
      if (dmabufResult == ncclSuccess) {
        registrationResult = rmaComm->regMrSymDmaBuf(rmaCollComm, addr, size, type, 0, dmabufFd, mr_flags, mhandle);
        close(dmabufFd);
      }
      if (registrationResult != ncclSuccess) {
        dmabufFd = -1;
        dmabufResult = getDmaBufFd(addr, size, &dmabufFd, true);
        if (dmabufResult == ncclSuccess) {
          NCCLCHECK(rmaComm->regMrSymDmaBuf(rmaCollComm, addr, size, type, 0, dmabufFd, mr_flags, mhandle));
          close(dmabufFd);
        }
      }
    }
    // Fallback to non-DMA-BUF if the DMA-BUF handle is not supported
    if (dmabufResult != ncclSuccess) {
      NCCLCHECK(rmaComm->regMrSym(rmaCollComm, addr, size, type, mr_flags, mhandle));
    }
  } else {
    return ncclInvalidUsage;
  }

  return ncclSuccess;
}
static uint64_t isPowerOfTwo(uint64_t n) {
  return (n > 0) && ((n & (n - 1)) == 0);
}

// ---- Context lifecycle ----

static ncclResult_t ncclRmaProxyCtxAlloc(struct ncclComm* comm, ncclRma_t* rmaComm,
                                         struct ncclRmaProxyCtx* rmaProxyCtx) {
  // The clean up in case of failure will be done by the ncclRmaProxyDestroyContext function invoked by the caller.
  // Allocate the signals on the GPU and then register the memory region with the RMA plugin.
  // Enforcing strong ordering on the signals mr is vital to ensure ordering between puts and signals.
  // The host- and kernel-consumed tables share one allocation and one
  // registration: a producer picks between them with the signal offset it hands
  // the plugin.
  size_t signalSlots = (size_t)comm->nRanks * comm->config.numRmaSig;
  size_t signalsBufSize = 2 * signalSlots * sizeof(uint64_t);
  NCCLCHECK(ncclCuMemAlloc((void**)&rmaProxyCtx->signalsDev, &rmaProxyCtx->signalsCumemhandle, CU_MEM_HANDLE_TYPE_NONE,
                           signalsBufSize, comm->memManager, ncclMemOffload,
                           ncclMemPersistHint | ncclMemNicRegistered));
  CUDACHECK(cudaMemset(rmaProxyCtx->signalsDev, 0, signalsBufSize));
  NCCLCHECK(ncclRmaProxyRegMrSym(
    rmaComm, rmaProxyCtx->rmaCollComm, rmaProxyCtx->props, rmaProxyCtx->signalsDev, signalsBufSize, NCCL_PTR_CUDA,
    NCCL_NET_MR_FLAG_FORCE_SO | NCCL_NET_MR_FLAG_SIGNAL_NEVER_RESET, &rmaProxyCtx->signalsMhandle));
  rmaProxyCtx->kernelSignalsDev = rmaProxyCtx->signalsDev + signalSlots;
  rmaProxyCtx->kernelSignalsOffset = signalSlots * sizeof(uint64_t);
  // Allocate the host buffer to track the expected values of the signals. Only
  // the host table has expected values to track.
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->signalsHost, signalSlots));
  // Allocate the sequence numbers for the per-rank network function descriptors
  // These are allocated as CPU-accessible memory (either GDR or host memory)
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->opSeqs, &rmaProxyCtx->opSeqsDev, comm->nRanks, 0,
                                  &rmaProxyCtx->opSeqsGdrHandle, comm->memManager));
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->readySeqs, &rmaProxyCtx->readySeqsDev, comm->nRanks, 0,
                                  &rmaProxyCtx->readySeqsGdrHandle, comm->memManager));
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->doneSeqs, &rmaProxyCtx->doneSeqsDev, comm->nRanks, 0,
                                  &rmaProxyCtx->doneSeqsGdrHandle, comm->memManager));
  // Sanitize and set up the lock-free circular buffer queue size
  uint64_t queueSize = ncclParamRmaProxyQueueSize();
  uint32_t maxRequests = NCCL_NET_MAX_REQUESTS * rmaProxyCtx->props.maxRecvs;
  rmaProxyCtx->maxInflightRequests = maxRequests;
  if (queueSize == -1) {
    queueSize = maxRequests;
  }
  if (queueSize > maxRequests) {
    INFO(NCCL_NET,
         "NCCL_RMA_PROXY_QUEUE_SIZE is greater than the maximum outstanding requests (%d), using the default/maximum "
         "value instead",
         maxRequests);
    queueSize = maxRequests;
  }
  if (queueSize < 1) {
    INFO(NCCL_NET, "NCCL_RMA_PROXY_QUEUE_SIZE is less than 1, using the default/maximum value instead");
    queueSize = maxRequests;
  }
  if (!isPowerOfTwo(queueSize)) {
    INFO(NCCL_NET, "NCCL_RMA_PROXY_QUEUE_SIZE is not a power of two, using the default/maximum value instead");
    queueSize = maxRequests;
  }
  rmaProxyCtx->queueSize = queueSize;

  // Allocate lock-free circular buffer for pending Descs
  size_t circularBufLength = comm->nRanks * queueSize;
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->circularBuffers, circularBufLength));
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->pis, comm->nRanks));
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->cis, comm->nRanks));
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->inflightRequests, comm->nRanks));

  // Allocate per-peer InProgress queues (kept as linked list, single consumer)
  rmaProxyCtx->inProgressQueues =
    ncclMemoryStackAlloc<struct ncclIntruQueue<struct ncclRmaProxyDesc, &ncclRmaProxyDesc::next>>(&comm->memPermanent,
                                                                                                  comm->nRanks);
  for (int i = 0; i < comm->nRanks; i++) {
    ncclIntruQueueConstruct(&rmaProxyCtx->inProgressQueues[i]);
  }
  return ncclSuccess;
}

static ncclResult_t ncclRmaProxyCtxAllocGraph(struct ncclComm* comm, ncclRma_t* rmaComm,
                                              struct ncclRmaProxyCtx* rmaProxyCtx) {
  // The clean up in case of failure will be done by the ncclRmaProxyDestroyContext function invoked by the caller.
  size_t signalSlots = (size_t)comm->nRanks * comm->config.numRmaSig;
  size_t signalsBufSize = signalSlots * sizeof(uint64_t);
  // Allocate the CPU-accessible signal for graph capture and then register the memory region with the RMA plugin.
  NCCLCHECK(allocMemCPUAccessible(&rmaProxyCtx->cpuAccessSignals, &rmaProxyCtx->cpuAccessSignalsDev, signalSlots, 0,
                                  &rmaProxyCtx->cpuAccessSignalsGdrHandle, comm->memManager));
  int cpuAccessSignalsType = (rmaProxyCtx->cpuAccessSignalsGdrHandle != NULL) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
  NCCLCHECK(ncclRmaProxyRegMrSym(rmaComm, rmaProxyCtx->rmaCollComm, rmaProxyCtx->props,
                                 rmaProxyCtx->cpuAccessSignalsDev, signalsBufSize, cpuAccessSignalsType,
                                 NCCL_NET_MR_FLAG_FORCE_SO, &rmaProxyCtx->cpuAccessSignalsMhandle));
  // Allocate the host buffer to track the expected values of the signals
  NCCLCHECK(ncclCalloc(&rmaProxyCtx->cpuAccessSignalsHost, signalSlots));

  // Allocate the flush buffer on the GPU and then register the memory region with the RMA plugin.
  size_t flushBufSize = comm->nRanks * sizeof(uint64_t);
  NCCLCHECK(ncclCuMemAlloc((void**)&rmaProxyCtx->flushBufDev, &rmaProxyCtx->flushBufCumemhandle,
                           CU_MEM_HANDLE_TYPE_NONE, flushBufSize, comm->memManager, ncclMemOffload,
                           ncclMemPersistHint | ncclMemNicRegistered));
  CUDACHECK(cudaMemset(rmaProxyCtx->flushBufDev, 0, flushBufSize));
  NCCLCHECK(ncclRmaProxyRegMrSym(rmaComm, rmaProxyCtx->rmaCollComm, rmaProxyCtx->props, rmaProxyCtx->flushBufDev,
                                 flushBufSize, NCCL_PTR_CUDA, NCCL_NET_MR_FLAG_FORCE_SO,
                                 &rmaProxyCtx->flushBufMhandle));
  // Allocate and initialize persistent descriptor queue
  rmaProxyCtx->persistentQueues =
    ncclMemoryStackAlloc<struct ncclIntruQueue<struct ncclRmaProxyDesc, &ncclRmaProxyDesc::next>>(&comm->memPermanent,
                                                                                                  comm->nRanks);
  for (int i = 0; i < comm->nRanks; i++) {
    ncclIntruQueueConstruct(&rmaProxyCtx->persistentQueues[i]);
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaProxyCreateContext(struct ncclComm* comm, void* collComm, int rankStride, ncclNetProperties_t props,
                                       int collCommIdx, void** outRmaProxyCtx) {
  ncclResult_t ret = ncclSuccess;
  // Get the RMA plugin interface
  ncclRma_t* rmaComm = (ncclRma_t*)comm->rmaState.rmaProxyState.ncclRma;
  int* peerArray = nullptr;
  int peerArrayCount = 0;
  ncclRmaConfig_t config;
  struct ncclRmaProxyCtx* rmaProxyCtx = nullptr;

  int nPeers = (int)idivFast32((uint32_t)comm->nRanks, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
  int myPeer = (int)idivFast32((uint32_t)comm->rank, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
  NCCLCHECKGOTO(ncclCalloc(&peerArray, DIVUP(nPeers, rankStride)), ret, fail);
  for (int peer = myPeer % rankStride; peer < nPeers; peer += rankStride) {
    peerArray[peerArrayCount++] = peer;
  }
  config = {1, comm->config.trafficClass, peerArray, peerArrayCount};

  // Allocate the RMA proxy context
  NCCLCHECKGOTO(ncclCalloc(&rmaProxyCtx, 1), ret, fail);

  rmaProxyCtx->comm = comm;
  rmaProxyCtx->rmaCollComm = collComm;
  rmaProxyCtx->props = props;
  // rmaComm (NIC) this context uses for its data-window MR handle lookups.
  rmaProxyCtx->collCommIdx = collCommIdx;
  rmaProxyCtx->ctxStride = comm->rmaBaseStride * rankStride;

  NCCLCHECKGOTO(rmaComm->createContext(collComm, &config, &rmaProxyCtx->rmaCtx), ret, fail);

  NCCLCHECKGOTO(ncclRmaProxyCtxAlloc(comm, rmaComm, rmaProxyCtx), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyCtxAllocGraph(comm, rmaComm, rmaProxyCtx), ret, fail);

  *outRmaProxyCtx = rmaProxyCtx;
  goto exit;
fail:
  ncclRmaProxyDestroyContext(rmaComm, rmaProxyCtx);
exit:
  free(peerArray);
  return ret;
}

ncclResult_t ncclRmaProxyDestroyContext(ncclRma_t* rmaComm, void* rmaProxyCtx) {
  if (!rmaProxyCtx) return ncclSuccess;
  struct ncclRmaProxyCtx* ctx = (struct ncclRmaProxyCtx*)rmaProxyCtx;

  NCCLCHECK(rmaComm->destroyContext(ctx->rmaCtx));

  // Free descriptors remaining in circular buffers
  if (ctx->circularBuffers) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      uint32_t ci = COMPILER_ATOMIC_LOAD_32(&ctx->cis[i], std::memory_order_relaxed);
      uint32_t pi = COMPILER_ATOMIC_LOAD_32(&ctx->pis[i], std::memory_order_relaxed);
      // Free any remaining pending descriptors
      for (uint32_t j = ci; j < pi; j++) {
        uint32_t idx = j & (ctx->queueSize - 1);
        struct ncclRmaProxyDesc* desc = ctx->circularBuffers[i * ctx->queueSize + idx];
        if (desc != NULL) {
          NCCLCHECK(ncclRmaProxyDestroyDesc(ctx->comm, &desc));
        }
      }
    }
    free(ctx->circularBuffers);
  }

  // Free PI/CI arrays
  free(ctx->pis);
  free(ctx->cis);
  free(ctx->inflightRequests);

  // Free InProgress queues and their Descs
  if (ctx->inProgressQueues) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      struct ncclRmaProxyDesc* desc = ncclIntruQueueHead(&ctx->inProgressQueues[i]);
      while (desc != NULL) {
        struct ncclRmaProxyDesc* nextDesc = desc->next;
        ncclIntruQueueDequeue(&ctx->inProgressQueues[i]);
        NCCLCHECK(ncclRmaProxyDestroyDesc(ctx->comm, &desc));
        desc = nextDesc;
      }
    }
  }

  // Free persistent descriptor queue and their Descs
  if (ctx->persistentQueues) {
    for (int i = 0; i < ctx->comm->nRanks; i++) {
      struct ncclRmaProxyDesc* desc = ncclIntruQueueHead(&ctx->persistentQueues[i]);
      while (desc != NULL) {
        struct ncclRmaProxyDesc* nextDesc = desc->next;
        ncclIntruQueueDequeue(&ctx->persistentQueues[i]);
        NCCLCHECK(ncclRmaProxyDestroyDesc(ctx->comm, &desc));
        desc = nextDesc;
      }
    }
  }

  // Free counters (using GDR-aware deallocation)
  if (ctx->opSeqs) NCCLCHECK(freeMemCPUAccessible(ctx->opSeqs, ctx->opSeqsGdrHandle, ctx->comm->memManager));
  if (ctx->readySeqs) NCCLCHECK(freeMemCPUAccessible(ctx->readySeqs, ctx->readySeqsGdrHandle, ctx->comm->memManager));
  if (ctx->doneSeqs) NCCLCHECK(freeMemCPUAccessible(ctx->doneSeqs, ctx->doneSeqsGdrHandle, ctx->comm->memManager));

  // Free signals
  if (rmaComm && ctx->rmaCollComm && ctx->signalsMhandle) {
    NCCLCHECK(rmaComm->deregMrSym(ctx->rmaCollComm, ctx->signalsMhandle));
  }
  if (ctx->signalsDev) NCCLCHECK(ncclCudaFree(ctx->signalsDev, ctx->comm->memManager));

  // Free flush buffer
  if (rmaComm && ctx->rmaCollComm && ctx->flushBufMhandle) rmaComm->deregMrSym(ctx->rmaCollComm, ctx->flushBufMhandle);
  if (ctx->flushBufDev) ncclCudaFree(ctx->flushBufDev, ctx->comm->memManager);

  // Free CPU-accessible signals
  if (rmaComm && ctx->rmaCollComm && ctx->cpuAccessSignalsMhandle) {
    rmaComm->deregMrSym(ctx->rmaCollComm, ctx->cpuAccessSignalsMhandle);
  }
  if (ctx->cpuAccessSignals) {
    freeMemCPUAccessible(ctx->cpuAccessSignals, ctx->cpuAccessSignalsGdrHandle, ctx->comm->memManager);
  }

  // Free host signals buffers
  free(ctx->signalsHost);
  free(ctx->cpuAccessSignalsHost);

  free(ctx);

  return ncclSuccess;
}

// ---- Memory registration ----

ncclResult_t ncclRmaProxyRegister(struct ncclComm* comm, void* address, size_t size,
                                  void* rmaHostWins[NCCL_RMA_MAX_CONNECTIONS]) {
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  for (int n = 0; n < rmaProxyState->rmaCommCount; n++) {
    NCCLCHECK(ncclRmaProxyRegMrSym(rmaProxyState->ncclRma, rmaProxyState->rmaComms[n], rmaProxyState->props[n], address,
                                   size, NCCL_PTR_CUDA, 0, &rmaHostWins[n]));
    if (rmaHostWins[n] == NULL) {
      WARN("rank %d - RMA Symmetric register failed: buff %p, size %ld", comm->rank, address, size);
      return ncclSystemError;
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaProxyDeregister(struct ncclComm* comm, void* rmaHostWins[NCCL_RMA_MAX_CONNECTIONS]) {
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  for (int n = 0; n < rmaProxyState->rmaCommCount; n++) {
    NCCLCHECK(rmaProxyState->ncclRma->deregMrSym(rmaProxyState->rmaComms[n], rmaHostWins[n]));
  }
  return ncclSuccess;
}

// ---- Progress thread and global lifecycle ----

void* ncclRmaProxyProgressThread(struct ncclRmaProxyState* rmaProxyState_) {
  struct ncclRmaProxyState* rmaProxyState = (struct ncclRmaProxyState*)rmaProxyState_;
  const int sig = ncclParamRmaProxyDumpSignal();
  if (sig != -1) signal(sig, ncclDumpRmaProxyState);
  ncclLastRmaProxyState = rmaProxyState;
  while (1) {
    std::unique_lock<std::mutex> lock(rmaProxyState->mutex);
    if (rmaProxyState->rmaProgress == 1) {
      lock.unlock();
      for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
        ncclResult_t ret = ncclRmaProxyProgress(rmaProxyState->ncclRma, rmaProxyState->rmaProxyCtxs[n]);
        if (ret != ncclSuccess) {
          COMPILER_ATOMIC_STORE_32(&rmaProxyState->asyncResult, ret, std::memory_order_release);
          INFO_LOC(NCCL_ALL, "-> %d [RMA Proxy Progress Thread]", ret);
          rmaProxyState->rmaProgress = -2;
          return NULL;
        }
      }
      std::this_thread::yield();
    } else if (rmaProxyState->rmaProgress == 2) {
      // Pause requested for reclaim: acknowledge and sleep.
      // Main thread will do the actual freeing while we're paused.
      rmaProxyState->rmaProgress = 0;
      rmaProxyState->cond.notify_one();
      rmaProxyState->cond.wait(lock);
    } else if (rmaProxyState->rmaProgress == -1) {
      return NULL;
    } else if (rmaProxyState->rmaProgress == 0) {
      rmaProxyState->cond.wait(lock);
    } else {
      INFO_LOC(NCCL_ALL, "[RMA Proxy Progress Thread] state unknown %d", rmaProxyState->rmaProgress);
      rmaProxyState->rmaProgress = -2;
      return NULL;
    }
  }
}

// Internal RMA contexts back the hierarchical CE collectives' inter-node rail.
// Provision them only on the path that actually uses them: the zero-CTA policy,
// a multi-clique comm (LSA does not span the comm), and more than one node --
// the same conditions under which the hierarchical CE collective is selected.
bool ncclRmaWantInternalCtx(struct ncclComm* comm) {
  return (comm->config.CTAPolicy & NCCL_CTA_POLICY_ZERO) && !ncclDevrIsOneLsaTeam(comm) && comm->nNodes > 1;
}

// Releases the proxy contexts and the physical RMA communicators. The progress thread must not be running.
static ncclResult_t ncclRmaProxyFreeResources(struct ncclRmaProxyState* rmaProxyState) {
  // Destroy all virtual RMA proxy contexts
  if (rmaProxyState->rmaProxyCtxs) {
    for (int n = 0; n < rmaProxyState->rmaProxyCtxCount; n++) {
      if (rmaProxyState->rmaProxyCtxs[n] != NULL) {
        NCCLCHECK(ncclRmaProxyDestroyContext(rmaProxyState->ncclRma, rmaProxyState->rmaProxyCtxs[n]));
        rmaProxyState->rmaProxyCtxs[n] = NULL;
      }
    }
    // Free the dynamically allocated context array
    free(rmaProxyState->rmaProxyCtxs);
    rmaProxyState->rmaProxyCtxs = NULL;
  }

  // Close all physical RMA communicators
  for (int n = 0; n < rmaProxyState->rmaCommCount; n++) {
    if (rmaProxyState->rmaComms[n] != NULL) {
      NCCLCHECK(rmaProxyState->ncclRma->closeColl(rmaProxyState->rmaComms[n]));
      rmaProxyState->rmaComms[n] = NULL;
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaProxyConnectOnce(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  rmaProxyState->comm = comm;
  if (rmaProxyState->ncclRma == NULL) {
    WARN("RMA not supported.");
    return ncclInvalidUsage;
  }
  if (rmaProxyState->connected) return ncclSuccess;

  rmaProxyState->rmaInstance = comm->rmaContext;

  int ndev = 0;
  NCCLCHECK(rmaProxyState->ncclRma->devices(&ndev));
  if (ndev <= 0) {
    WARN("No RMA-capable devices found.");
    return ncclInternalError;
  }

  int rmaCommCount;
  int localRmaDevs[NCCL_TOPO_MAX_NODES];
  NCCLCHECK(ncclTopoGetLocalRmaDevs(comm, localRmaDevs, &rmaProxyState->rmaCommCount));
  rmaCommCount = std::min<int>(rmaProxyState->rmaCommCount, NCCL_RMA_MAX_CONNECTIONS);
  rmaCommCount = std::min<int>(rmaCommCount, ndev);

  int* allCommCounts = NULL;
  void** handles = NULL;
  char* allHandles = NULL;

  // Get the min local net count from all ranks
  NCCLCHECK(ncclCalloc(&allCommCounts, comm->nRanks));
  allCommCounts[comm->rank] = rmaCommCount;
  NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allCommCounts, sizeof(int)), ret, fail);
  for (int i = 0; i < comm->nRanks; i++) {
    rmaCommCount = std::min<int>(rmaCommCount, allCommCounts[i]);
  }
  free(allCommCounts);
  allCommCounts = NULL;

  if (rmaCommCount == 0) {
    WARN("Rma connect : min local net count is zero");
    ret = ncclSystemError;
    goto fail;
  }
  rmaProxyState->rmaCommCount = rmaCommCount;

  NCCLCHECKGOTO(ncclCalloc(&allHandles, (size_t)comm->nRanks * NCCL_NET_HANDLE_MAXSIZE), ret, fail);
  // Loop over peers (rail-mates) only: we only connect to the specified rail's subset of handles, not every NIC (allHandles)
  int nPeers, myPeer;
  nPeers = (int)idivFast32((uint32_t)comm->nRanks, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
  myPeer = (int)idivFast32((uint32_t)comm->rank, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32);
  NCCLCHECKGOTO(ncclCalloc(&handles, nPeers), ret, fail);
  for (int peer = 0; peer < nPeers; peer++) {
    // Select each railmate's handle by its WORLD rank; handles[] points into allHandles[].
    handles[peer] = allHandles + (size_t)ncclRmaProxyPeerToWorld(comm, peer) * NCCL_NET_HANDLE_MAXSIZE;
  }

  for (int n = 0; n < rmaCommCount; n++) {
    void* listenComm;
    NCCLCHECKGOTO(rmaProxyState->ncclRma->listen(rmaProxyState->rmaInstance, localRmaDevs[n],
                                                 allHandles + NCCL_NET_HANDLE_MAXSIZE * comm->rank, &listenComm),
                  ret, fail);
    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allHandles, NCCL_NET_HANDLE_MAXSIZE), ret, fail);
    NCCLCHECKGOTO(rmaProxyState->ncclRma->connect(comm->netContext, handles, nPeers, myPeer, listenComm,
                                                  rmaProxyState->rmaComms + n, comm->abortFlag),
                  ret, fail);
    NCCLCHECKGOTO(rmaProxyState->ncclRma->getProperties(localRmaDevs[n], &rmaProxyState->props[n]), ret, fail);
    NCCLCHECKGOTO(rmaProxyState->ncclRma->closeListen(listenComm), ret, fail);
  }
  free(handles);
  handles = NULL;
  free(allHandles);
  allHandles = NULL;

  // Create virtual RMA proxy contexts. The array is laid out as the
  // user-addressable contexts [0, numRmaCtx) followed by NCCL-internal contexts
  // [numRmaCtx, numRmaCtx + numIntCtx) for the hierarchical CE collectives. The
  // internal range is provisioned only when needed (NCCL_RMA_INT_CTX_PER_NIC
  // contexts per physical RMA communicator), so it stays empty on paths that
  // don't use it.
  rmaProxyState->numIntCtx = ncclRmaWantInternalCtx(comm) ? ncclNumRmaIntCtx() : 0;
  rmaProxyState->rmaProxyCtxCount = comm->config.numRmaCtx + rmaProxyState->numIntCtx;
  NCCLCHECK(ncclCalloc(&rmaProxyState->rmaProxyCtxs, rmaProxyState->rmaProxyCtxCount));

  int userRankStride;
  userRankStride =
    comm->config.numRmaCtx > 0 ?
      (int)idivFast32((uint32_t)comm->rmaUserCtxStride, (uint32_t)comm->rmaBaseStride, comm->rmaBaseStride_rcp32) :
      1;
  // USER CONTEXTS: use rankStride=(userStride / baseStride)
  for (int n = 0; n < comm->config.numRmaCtx; n++) {
    int collCommIdx = n % rmaProxyState->rmaCommCount;
    NCCLCHECKGOTO(ncclRmaProxyCreateContext(comm, rmaProxyState->rmaComms[collCommIdx], userRankStride,
                                            rmaProxyState->props[collCommIdx], collCommIdx,
                                            &rmaProxyState->rmaProxyCtxs[n]),
                  ret, fail);
  }

  // INTERNAL CONTEXTS: use rankStride=1 (full rail); don't want NCCL_RMA_RANK_STRIDE affecting NCCL's own algorithms
  for (int n = 0; n < rmaProxyState->numIntCtx; n++) {
    int collCommIdx = n % rmaProxyState->rmaCommCount;
    NCCLCHECKGOTO(ncclRmaProxyCreateContext(comm, rmaProxyState->rmaComms[collCommIdx], /*rankStride=*/1,
                                            rmaProxyState->props[collCommIdx], collCommIdx,
                                            &rmaProxyState->rmaProxyCtxs[comm->config.numRmaCtx + n]),
                  ret, fail);
  }

  // Start / wake up the progress thread.
  rmaProxyState->rmaProgress = 1;
  STDTHREADCREATE_GOTO(rmaProxyState->thread, ncclRmaProxyProgressThread, ret, failThread, rmaProxyState);
  ncclSetThreadName(rmaProxyState->thread, "NCCL RMA PPrg%2d", comm->cudaDev);

  INFO(NCCL_INIT,
       "Rank %d ncclRmaProxyConnectOnce: rmaCommCount %d rmaProxyCtxCount:%d baseStride %d rail(nPeers %d myPeer %d) "
       "userCtxStride %d userRankStride %d",
       comm->rank, rmaCommCount, rmaProxyState->rmaProxyCtxCount, comm->rmaBaseStride, nPeers, myPeer,
       comm->rmaUserCtxStride, userRankStride);

exit:
  if (ret == ncclSuccess) {
    rmaProxyState->connected = true;
    ret = ncclRmaDevStatePublish(comm);
  }
  return ret;
failThread:
  // ncclRmaProxyFinalize does nothing while not connected: release the contexts and communicators here.
  rmaProxyState->rmaProgress = 0;
  (void)ncclRmaProxyFreeResources(rmaProxyState);
  rmaProxyState->rmaCommCount = 0;
  rmaProxyState->rmaProxyCtxCount = 0;
  rmaProxyState->numIntCtx = 0;
fail:
  free(allCommCounts);
  free(allHandles);
  free(handles);
  goto exit;
}

ncclResult_t ncclRmaProxyFinalize(struct ncclComm* comm) {
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  if (!rmaProxyState->connected) return ncclSuccess;

  {
    std::lock_guard<std::mutex> lock(rmaProxyState->mutex);
    rmaProxyState->rmaProgress = -1;
    rmaProxyState->cond.notify_one();
  }
  rmaProxyState->thread.join();

  NCCLCHECK(ncclRmaProxyFreeResources(rmaProxyState));

  memset((void*)rmaProxyState, 0, sizeof(*rmaProxyState));
  return ncclSuccess;
}

// ---- Debug ----

ncclResult_t dumpRmaProxyState(struct ncclRmaProxyState* rmaProxyState) {
  ncclLastRmaProxyState = rmaProxyState;
  if (rmaProxyState->comm) {
    printf("Rank %d RMA Proxy State:\n", rmaProxyState->comm->rank);
    printf("  rmaProgress: %d\n", rmaProxyState->rmaProgress);
    printf("  rmaCommCount: %d\n", rmaProxyState->rmaCommCount);
    printf("  rmaProxyCtxCount:%d\n", rmaProxyState->rmaProxyCtxCount);
    printf("  connected: %d\n", rmaProxyState->connected);

    // dump per-context information
    for (int i = 0; i < rmaProxyState->rmaProxyCtxCount; i++) {
      struct ncclRmaProxyCtx* ctx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[i];
      printf("  rmaCtx[%d]: %p\n", i, ctx);
      if (ctx && ctx->comm) {
        printf("    rmaCollComms: %p\n", ctx->rmaCollComm);
        printf("    nRanks: %d, myRank: %d\n", ctx->comm->nRanks, ctx->comm->rank);
        printf("    rail: num_ranks_on_rail %d, my_index_on_rail %d, baseStride %d, ctxStride %d\n",
               (int)idivFast32((uint32_t)ctx->comm->nRanks, (uint32_t)ctx->comm->rmaBaseStride,
                               ctx->comm->rmaBaseStride_rcp32),
               (int)idivFast32((uint32_t)ctx->comm->rank, (uint32_t)ctx->comm->rmaBaseStride,
                               ctx->comm->rmaBaseStride_rcp32),
               ctx->comm->rmaBaseStride, ctx->ctxStride);
        printf("    queueSize: %zu\n", ctx->queueSize);
        // dump per-peer information
        for (int peer = 0; peer < ctx->comm->nRanks; peer++) {
          uint64_t readySeq = COMPILER_ATOMIC_LOAD(&ctx->readySeqs[peer], std::memory_order_acquire);
          uint64_t doneSeq = COMPILER_ATOMIC_LOAD(&ctx->doneSeqs[peer], std::memory_order_acquire);
          uint64_t opSeq = COMPILER_ATOMIC_LOAD(&ctx->opSeqs[peer], std::memory_order_acquire);
          uint32_t pi = COMPILER_ATOMIC_LOAD_32(&ctx->pis[peer], std::memory_order_acquire);
          uint32_t ci = COMPILER_ATOMIC_LOAD_32(&ctx->cis[peer], std::memory_order_acquire);
          printf("      Peer %d: readySeq: %lu, doneSeq: %lu, opSeq: %lu, PI: %u, CI: %u\n", peer, readySeq, doneSeq,
                 opSeq, pi, ci);

          // Count and print pending Descs from circular buffer
          int pendingCount = pi - ci;
          printf("        Pending Descs: %d\n", pendingCount);
          for (uint32_t j = ci; j < pi; j++) {
            uint32_t idx = j & (ctx->queueSize - 1);
            struct ncclRmaProxyDesc* desc = ctx->circularBuffers[peer * ctx->queueSize + idx];
            if (desc != NULL) {
              printf("          Desc: seq=%lu targetRank=%d size=%zu\n", desc->opSeq, desc->putSignal.targetRank,
                     desc->putSignal.size);
            }
          }

          // Count in-progress Descs
          int inProgressCount = 0;
          struct ncclRmaProxyDesc* desc = ncclIntruQueueHead(&ctx->inProgressQueues[peer]);
          while (desc != NULL) {
            inProgressCount++;
            desc = desc->next;
          }
          printf("        In-progress Descs: %d\n", inProgressCount);
          // print all in-progress Descs
          desc = ncclIntruQueueHead(&ctx->inProgressQueues[peer]);
          while (desc != NULL) {
            printf("          Desc: seq=%lu targetRank=%d size=%zu\n", desc->opSeq, desc->putSignal.targetRank,
                   desc->putSignal.size);
            desc = desc->next;
          }
        }
      } else {
        printf("    rmaCtx[%d]: NULL\n", i);
      }
    }
  }
  return ncclSuccess;
}

void ncclDumpRmaProxyState(int signal) {
  dumpRmaProxyState(ncclLastRmaProxyState);
}
