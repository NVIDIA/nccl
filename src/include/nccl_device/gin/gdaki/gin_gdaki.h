/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_GIN_GDAKI_H_
#define _NCCL_DEVICE_GIN_GDAKI_H_

#include "nccl_device/utility.h"
#include <cstdint>
#ifndef DOCA_GPUNETIO_USE_CUDA_WRAPPER
#define DOCA_GPUNETIO_USE_CUDA_WRAPPER
#endif

#ifndef DOCA_VERBS_USE_NET_WRAPPER
#define DOCA_VERBS_USE_NET_WRAPPER
#endif

#ifdef NCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
#define DOCA_GPUNETIO_VERBS_ENABLE_DEBUG 1
#endif

#include "../gin_device_common.h"
#include "gin_gdaki_device_host_common.h"
#include "doca_gpunetio/doca_gpunetio_device.h"

struct ncclGinGdakiRequest {
  int peer;
  uint32_t companion_sq_rsvd_index; // low 32 bits of the companion QP's SQ index at flushAsync
  uint64_t sq_rsvd_index;
};
static_assert(sizeof(ncclGinGdakiRequest) <= sizeof(ncclGinRequest_t),
              "ncclGinGdakiRequest must fit in ncclGinRequest_t");

#ifdef NCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
#include <stdio.h>
#endif

namespace nccl {
namespace gin {
namespace gdaki {

NCCL_DEVICE_INLINE uint32_t docaOptFlagsFromGinOptFlags(uint32_t ginOptFlags) {
  return DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT |
         (!!(ginOptFlags & ncclGinOptFlagsMaySkipCreditCheck) *
          DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK) |
         (!!(ginOptFlags & ncclGinOptFlagsAggregateRequests) * DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_DB_RINGING);
}

// SignalAddSmall uses Write with Immediate when enabled and its indexed signal ID fits in the immediate.
// Other signal actions use NIC atomics. An application may switch mechanisms for an ID only across resetSignal.
constexpr uint32_t kImmSignalNone = UINT32_MAX;
static_assert(DOCA_GPUNETIO_VERBS_SIGNAL_IMM_VAL_MASK >= UINT16_MAX,
              "SignalAddSmall values must fit in the signal immediate");

NCCL_DEVICE_INLINE uint32_t immSignalIdOf(ncclGinCtx ctx, ncclGinSignalDescriptor signal) {
  using nccl::utility::loadConst;
  if (signal.type != NCCL_GIN_SIGNAL_TYPE_INDEXED || !signal.isSmall) return kImmSignalNone;
  ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
  if (!loadConst(&gdaki->enable_signal_small)) return kImmSignalNone;
  const uint32_t signalId = (uint32_t)signal.indexedSignal.signalId;
  return signalId <= DOCA_GPUNETIO_VERBS_SIGNAL_IMM_ID_MASK ? signalId : kImmSignalNone;
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop>
NCCL_DEVICE_INLINE static void putImplMode(
  ncclGinCtx ctx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin, size_t dstOff, ncclGinWindow_t srcWin,
  size_t srcOff, size_t bytes, bool hasAtomicSignal, size_t signalOffset, __be32 signalKey, uint32_t immSignalId,
  ncclGinSignalOp_t signalOp, uint64_t signalOpArg, bool hasCounter, ncclGinCounter_t counterId, bool hasDescriptor,
  ncclGinDescriptorSmem* descriptor, cuda::thread_scope required, cuda::thread_scope given, uint32_t optFlags) {
  using nccl::utility::loadConst;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    doca_gpu_dev_verbs_qp* companion_qp;
    ncclGinGdakiMemHandle* dstMh = (ncclGinGdakiMemHandle*)dstWin;
    ncclGinGdakiMemHandle* srcMh = (ncclGinGdakiMemHandle*)srcWin;
    // A counter is posted as a WAIT + atomic pair on the companion QP, so deferring the doorbell
    // of such a put loses the counter ticks of the deferred requests (the WAIT never observes the
    // main QP completion). AggregateRequests is only a hint: drop it when a counter is attached.
    if (hasCounter) optFlags &= ~uint32_t(ncclGinOptFlagsAggregateRequests);
    uint32_t codeOpt = nccl::gin::gdaki::docaOptFlagsFromGinOptFlags(optFlags);

    doca_gpu_dev_verbs_addr raddr{}, laddr{};
    if (hasWins) {
      raddr.addr = dstOff;
      raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);
      laddr.addr = srcOff, laddr.key = loadConst(&srcMh->lkey);
    }

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasAtomicSignal) {
      if (signalOp == ncclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    doca_gpu_dev_verbs_addr counter_raddr, counter_laddr;
    if (hasCounter) {
      companion_qp = loadConst(&gdaki->companion_gdqp) + peer;
      counter_raddr.addr = sizeof(uint64_t) * (counterId + loadConst(&gdaki->counters_table.offset));
      counter_raddr.key = loadConst(loadConst(&gdaki->counters_table.rkeys) + ctx.rank);
      counter_laddr.addr = 0;
      counter_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    // cuda::thread_scope_system has the lowest value
    // DOCA guarantees SCOPE_GPU. Only add another release if SCOPE_SYSTEM is required.
    if ((required == cuda::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    const bool warpPut = (optFlags & ncclGinOptFlagWarp) && hasWins && !hasAtomicSignal &&
                         immSignalId == kImmSignalNone && !hasCounter &&
                         __all_sync(~0u, bytes <= DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE);

    if (immSignalId != kImmSignalNone) {
      const uint16_t immVal = (uint16_t)signalOpArg;
      const size_t immBytes = hasWins ? bytes : 0;
      if (hasCounter) {
        doca_gpu_dev_verbs_put_immediate_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, raddr, laddr, immBytes, immSignalId, immVal, companion_qp, counter_raddr, counter_laddr, 1, codeOpt);
      } else {
        doca_gpu_dev_verbs_put_immediate<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, raddr, laddr, immBytes, immSignalId, immVal, codeOpt);
      }
    } else if (warpPut) {
      doca_gpu_dev_verbs_ticket_t ticket;
      doca_gpu_dev_verbs_put_warp<resource_sharing_mode>(qp, raddr, laddr, bytes, &ticket, codeOpt);
    } else if (hasWins) {
      if (hasAtomicSignal && hasCounter) {
        doca_gpu_dev_verbs_put_signal_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg, companion_qp, counter_raddr, counter_laddr, 1,
          codeOpt);
      } else if (hasAtomicSignal) {
        doca_gpu_dev_verbs_put_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, raddr, laddr, bytes, sig_raddr, sig_laddr, signalOpArg, codeOpt);
      } else if (hasCounter) {
        doca_gpu_dev_verbs_put_counter<resource_sharing_mode>(qp, raddr, laddr, bytes, companion_qp, counter_raddr,
                                                              counter_laddr, 1, codeOpt);
      } else {
        doca_gpu_dev_verbs_put<resource_sharing_mode>(qp, raddr, laddr, bytes, codeOpt);
      }
    } else {
      if (hasCounter) {
        doca_gpu_dev_verbs_signal_counter<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
          qp, sig_raddr, sig_laddr, signalOpArg, companion_qp, counter_raddr, counter_laddr, 1, codeOpt);
      } else {
        doca_gpu_dev_verbs_signal<DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(qp, sig_raddr, sig_laddr,
                                                                                            signalOpArg, codeOpt);
      }
    }

#ifdef NCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
    if (hasCounter) doca_gpu_dev_verbs_wait(companion_qp);
#endif
  }
  coop.sync();
}

template <typename Coop>
NCCL_DEVICE_INLINE static void putImpl(
  ncclGinCtx ctx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin, size_t dstOff, ncclGinWindow_t srcWin,
  size_t srcOff, size_t bytes, bool hasAtomicSignal, size_t signalOffset, __be32 signalKey, uint32_t immSignalId,
  ncclGinSignalOp_t signalOp, uint64_t signalOpArg, bool hasCounter, ncclGinCounter_t counterId, bool hasDescriptor,
  ncclGinDescriptorSmem* descriptor, cuda::thread_scope required, cuda::thread_scope given, uint32_t optFlags) {
  switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    putImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
      ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasAtomicSignal, signalOffset, signalKey,
      immSignalId, signalOp, signalOpArg, hasCounter, counterId, hasDescriptor, descriptor, required, given, optFlags);
    break;
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    putImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
      ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasAtomicSignal, signalOffset, signalKey,
      immSignalId, signalOp, signalOpArg, hasCounter, counterId, hasDescriptor, descriptor, required, given, optFlags);
    break;
  default:
    putImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
      ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasAtomicSignal, signalOffset, signalKey,
      immSignalId, signalOp, signalOpArg, hasCounter, counterId, hasDescriptor, descriptor, required, given, optFlags);
    break;
  }
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop, typename T>
NCCL_DEVICE_INLINE static void putValueImplMode(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin,
                                                size_t dstOff, T srcData, bool hasAtomicSignal, size_t signalOffset,
                                                __be32 signalKey, uint32_t immSignalId, ncclGinSignalOp_t signalOp,
                                                uint64_t signalOpArg, bool hasDescriptor,
                                                ncclGinDescriptorSmem* descriptor, cuda::thread_scope required,
                                                cuda::thread_scope given, uint32_t optFlags) {
  using nccl::utility::loadConst;

  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    ncclGinGdakiMemHandle* dstMh = (ncclGinGdakiMemHandle*)dstWin;
    uint32_t codeOpt = nccl::gin::gdaki::docaOptFlagsFromGinOptFlags(optFlags);

    doca_gpu_dev_verbs_addr raddr;
    raddr.addr = dstOff;
    raddr.key = loadConst(loadConst(&dstMh->rkeys) + peer);

    doca_gpu_dev_verbs_addr sig_raddr, sig_laddr;
    if (hasAtomicSignal) {
      if (signalOp == ncclGinSignalInc) signalOpArg = 1;
      sig_raddr.addr = signalOffset;
      sig_raddr.key = signalKey;
      sig_laddr.addr = 0;
      sig_laddr.key = loadConst(&gdaki->sink_buffer_lkey);
    }

    // cuda::thread_scope_system has the lowest value
    // DOCA guarantees SCOPE_GPU. Only add another release if SCOPE_SYSTEM is required.
    if ((required == cuda::thread_scope_system) && (given > required)) {
      doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    }

    if (immSignalId != kImmSignalNone) {
      doca_gpu_dev_verbs_p_immediate<T, DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
        qp, raddr, srcData, immSignalId, (uint16_t)signalOpArg, codeOpt);
    } else if (hasAtomicSignal) {
      doca_gpu_dev_verbs_p_signal<T, DOCA_GPUNETIO_VERBS_SIGNAL_OP_ADD, resource_sharing_mode>(
        qp, raddr, srcData, sig_raddr, sig_laddr, signalOpArg, codeOpt);
    } else {
      doca_gpu_dev_verbs_p<T, resource_sharing_mode>(qp, raddr, srcData, codeOpt);
    }

#ifdef NCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG
    doca_gpu_dev_verbs_wait(qp);
#endif
  }
  coop.sync();
}

template <typename Coop, typename T>
NCCL_DEVICE_INLINE static void putValueImpl(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                            T srcData, bool hasAtomicSignal, size_t signalOffset, __be32 signalKey,
                                            uint32_t immSignalId, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                            bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                            cuda::thread_scope required, cuda::thread_scope given, uint32_t optFlags) {
  switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    putValueImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
      ctx, coop, peer, dstWin, dstOff, srcData, hasAtomicSignal, signalOffset, signalKey, immSignalId, signalOp,
      signalOpArg, hasDescriptor, descriptor, required, given, optFlags);
    break;
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    putValueImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(ctx, coop, peer, dstWin, dstOff, srcData,
                                                                    hasAtomicSignal, signalOffset, signalKey,
                                                                    immSignalId, signalOp, signalOpArg, hasDescriptor,
                                                                    descriptor, required, given, optFlags);
    break;
  default:
    putValueImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(ctx, coop, peer, dstWin, dstOff, srcData,
                                                                    hasAtomicSignal, signalOffset, signalKey,
                                                                    immSignalId, signalOp, signalOpArg, hasDescriptor,
                                                                    descriptor, required, given, optFlags);
    break;
  }
}

template <enum ncclGinResourceSharingMode resource_sharing_mode>
NCCL_DEVICE_INLINE static void atomicMaxAtIndex(uint64_t* arr, int index, uint64_t val) {
  switch (resource_sharing_mode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    if (arr[index] < val) arr[index] = val;
    break;
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    cuda::atomic_ref<uint64_t, cuda::thread_scope_block>(arr[index]).fetch_max(val, cuda::memory_order_relaxed);
    break;
  default:
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(arr[index]).fetch_max(val, cuda::memory_order_relaxed);
    break;
  }
}

template <enum ncclGinResourceSharingMode resource_sharing_mode>
NCCL_DEVICE_INLINE static uint64_t loadAtIndex(uint64_t* arr, int index) {
  switch (resource_sharing_mode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    return arr[index];
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    return cuda::atomic_ref<uint64_t, cuda::thread_scope_block>(arr[index]).load(cuda::memory_order_relaxed);
  default:
    return cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(arr[index]).load(cuda::memory_order_relaxed);
  }
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode doca_sharing_mode,
          enum ncclGinResourceSharingMode gin_sharing_mode, typename Coop>
NCCL_DEVICE_INLINE static void getImplMode(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin,
                                           size_t remoteOff, ncclGinWindow_t localWin, size_t localOff, size_t bytes,
                                           bool hasDescriptor, ncclGinDescriptorSmem* descriptor, uint32_t optFlags) {
  using nccl::utility::loadConst;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
    ncclGinGdakiMemHandle* remoteMh = (ncclGinGdakiMemHandle*)remoteWin;
    ncclGinGdakiMemHandle* localMh = (ncclGinGdakiMemHandle*)localWin;
    doca_gpu_dev_verbs_addr raddr, laddr;
    raddr.addr = remoteOff;
    raddr.key = loadConst(loadConst(&remoteMh->rkeys) + peer);
    laddr.addr = localOff;
    laddr.key = loadConst(&localMh->lkey);
    doca_gpu_dev_verbs_addr uninitialized_daddr{};
    doca_gpu_dev_verbs_ticket_t out_ticket;
    uint32_t codeOpt = nccl::gin::gdaki::docaOptFlagsFromGinOptFlags(optFlags);
    if ((optFlags & ncclGinOptFlagWarp) && __all_sync(~0u, bytes <= DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE)) {
      doca_gpu_dev_verbs_get_warp<doca_sharing_mode>(qp, raddr, laddr, bytes, uninitialized_daddr, &out_ticket,
                                                     codeOpt);
      if (doca_gpu_dev_verbs_get_lane_id() == DOCA_GPUNETIO_VERBS_WARP_SIZE - 1)
        atomicMaxAtIndex<gin_sharing_mode>(loadConst(&gdaki->last_issued_get), peer, out_ticket + 1);
      __syncwarp();
    } else {
      doca_gpu_dev_verbs_get<doca_sharing_mode>(qp, raddr, laddr, bytes, uninitialized_daddr, &out_ticket, codeOpt);
      // +1 so 0 means no gets; must be after get to avoid race with concurrent flushes
      atomicMaxAtIndex<gin_sharing_mode>(loadConst(&gdaki->last_issued_get), peer, out_ticket + 1);
    }
  }
  coop.sync();
}

template <typename Coop>
NCCL_DEVICE_INLINE static void getImpl(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin, size_t remoteOff,
                                       ncclGinWindow_t localWin, size_t localOff, size_t bytes, bool hasDescriptor,
                                       ncclGinDescriptorSmem* descriptor, uint32_t optFlags) {
  switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    getImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, NCCL_GIN_RESOURCE_SHARING_THREAD>(
      ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, bytes, hasDescriptor, descriptor, optFlags);
    break;
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    getImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA, NCCL_GIN_RESOURCE_SHARING_CTA>(
      ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, bytes, hasDescriptor, descriptor, optFlags);
    break;
  default:
    getImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU, NCCL_GIN_RESOURCE_SHARING_GPU>(
      ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, bytes, hasDescriptor, descriptor, optFlags);
    break;
  }
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode doca_sharing_mode,
          enum ncclGinResourceSharingMode gin_sharing_mode>
NCCL_DEVICE_INLINE static void flushAsyncImpl(ncclGinCtx ctx, int peer, ncclGinRequest_t* outRequest) {
  using nccl::utility::loadConst;
  ncclGinGdakiRequest* req = reinterpret_cast<ncclGinGdakiRequest*>(outRequest);
  req->peer = peer;
  ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
  doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + peer;
  doca_gpu_dev_verbs_qp* companionQps = loadConst(&gdaki->companion_gdqp);
  req->companion_sq_rsvd_index = 0;
  if (companionQps != nullptr) {
    req->companion_sq_rsvd_index = static_cast<uint32_t>(
      doca_gpu_dev_verbs_atomic_read<uint64_t, doca_sharing_mode>(&companionQps[peer].sq_rsvd_index));
  }

  if (loadConst(&gdaki->use_mcst)) {
    uint64_t* lastIssuedGetArr = loadConst(&gdaki->last_issued_get);
    uint64_t* lastVisibleGetArr = loadConst(&gdaki->last_visible_get);
    const uint64_t lastIssuedGet = loadAtIndex<gin_sharing_mode>(lastIssuedGetArr, peer);
    const uint64_t lastVisibleGet = loadAtIndex<gin_sharing_mode>(lastVisibleGetArr, peer);
    if (lastIssuedGet > lastVisibleGet) {
      doca_gpu_dev_verbs_addr daddr;
      daddr.addr = 0;
      daddr.key = loadConst(&gdaki->sink_buffer_lkey);
      doca_gpu_dev_verbs_ticket_t mcstWqeIdx;
      doca_gpu_dev_verbs_mcst<doca_sharing_mode, DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>(qp, daddr, &mcstWqeIdx);
      req->sq_rsvd_index = mcstWqeIdx + 1;
       // Must be after mcst to avoid race with concurrent flushes
      atomicMaxAtIndex<gin_sharing_mode>(lastVisibleGetArr, peer, mcstWqeIdx + 1);
      return;
    }
  }

  const uint64_t n = doca_gpu_dev_verbs_atomic_read<uint64_t, doca_sharing_mode>(&qp->sq_rsvd_index);
  req->sq_rsvd_index = n;
}

// Wait for the completion of every work request of qp below the SQ index sqIndex.
template <bool HasTimeout, enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode>
NCCL_DEVICE_INLINE static ncclResult_t pollQpTo(doca_gpu_dev_verbs_qp* qp, uint64_t sqIndex, uint32_t* abortFlag,
                                                uint32_t& steps, uint64_t startCycle, uint64_t timeoutCycles,
                                                bool& stop) {
  using nccl::utility::testAbort;
  (void)startCycle;    // referenced only when HasTimeout is true
  (void)timeoutCycles; // referenced only when HasTimeout is true

  if (sqIndex == 0) return ncclSuccess; // No need to poll if there are no outstanding operations
  const uint64_t ticket = sqIndex - 1;

  // doca_gpu_dev_verbs_wait blocks indefinitely; only usable when there's
  // no deadline AND no abort flag to honor.
  if NCCL_IF_CONSTEXPR (!HasTimeout) {
    if (abortFlag == nullptr) {
      doca_gpu_dev_verbs_wait<resource_sharing_mode>(qp, ticket);
      return ncclSuccess;
    }
  }

  NVCC_PRAGMA_UNROLL_DISABLED
  while (true) {
    int status = doca_gpu_dev_verbs_poll_one_cq_at<resource_sharing_mode>(qp, ticket);
    if (status == 0) break;
    if NCCL_IF_CONSTEXPR (HasTimeout) {
      if (clock64() - startCycle >= timeoutCycles) return ncclTimeout;
    }
    if (testAbort(abortFlag, steps)) {
      if NCCL_IF_CONSTEXPR (HasTimeout) {
        stop = true;
        return ncclSuccess;
      } else break; // Original non-timeout path advances to the next QP on abort.
    }
  }
  return ncclSuccess;
}

template <bool HasTimeout, enum doca_gpu_dev_verbs_resource_sharing_mode doca_sharing_mode>
NCCL_DEVICE_INLINE static ncclResult_t waitImplCore(ncclGinCtx ctx, ncclGinRequest_t& request, cuda::memory_order ord,
                                                    uint32_t* abortFlag, uint64_t timeoutCycles) {
  using nccl::utility::loadConst;
  ncclGinGdakiRequest& req = reinterpret_cast<ncclGinGdakiRequest&>(request);
  ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
  doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + req.peer;
  // Loaded here, next to gdqp: a load after the poll would be another round trip to global memory.
  doca_gpu_dev_verbs_qp* companionQps = loadConst(&gdaki->companion_gdqp);
  if (req.sq_rsvd_index == 0) return ncclSuccess;

  uint32_t steps = 0;
  uint64_t startCycle = 0;
  (void)startCycle; // referenced only when HasTimeout is true
  if NCCL_IF_CONSTEXPR (HasTimeout) startCycle = clock64();

  bool stop = false;
  ncclResult_t res =
    pollQpTo<HasTimeout, doca_sharing_mode>(qp, req.sq_rsvd_index, abortFlag, steps, startCycle, timeoutCycles, stop);
  if (res != ncclSuccess) return res;

  // A put with ncclGin_WeakCounterInc posts the counter update (WAIT + atomic) on the peer's companion QP, behind the
  // put's completion on the main QP, so the main QP alone does not cover it.
  if (!stop && companionQps != nullptr) {
    doca_gpu_dev_verbs_qp* companionQp = &companionQps[req.peer];
    // The request holds the low 32 bits of the index at flushAsync; take the upper bits from the current index.
    const uint64_t now = doca_gpu_dev_verbs_atomic_read<uint64_t, doca_sharing_mode>(&companionQp->sq_rsvd_index);
    const uint64_t companionIndex = now - static_cast<uint32_t>(now - req.companion_sq_rsvd_index);
    res = pollQpTo<HasTimeout, doca_sharing_mode>(companionQp, companionIndex, abortFlag, steps, startCycle,
                                                  timeoutCycles, stop);
    if (res != ncclSuccess) return res;
  }
  cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
  return ncclSuccess;
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode doca_sharing_mode>
NCCL_DEVICE_INLINE static void waitImpl(ncclGinCtx ctx, ncclGinRequest_t& request, cuda::memory_order ord,
                                        uint32_t* abortFlag) {
  (void)waitImplCore</*HasTimeout=*/false, doca_sharing_mode>(ctx, request, ord, abortFlag, 0);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode doca_sharing_mode>
NCCL_DEVICE_INLINE static ncclResult_t waitImpl(ncclGinCtx ctx, ncclGinRequest_t& request, cuda::memory_order ord,
                                                uint32_t* abortFlag, uint64_t timeoutCycles) {
  return waitImplCore</*HasTimeout=*/true, doca_sharing_mode>(ctx, request, ord, abortFlag, timeoutCycles);
}

template <bool HasTimeout, enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode>
NCCL_DEVICE_INLINE static ncclResult_t flushOneQp(doca_gpu_dev_verbs_qp* qp, uint32_t* abortFlag, uint32_t& steps,
                                                  uint64_t startCycle, uint64_t timeoutCycles, bool& stop) {
  const uint64_t sqIndex = doca_gpu_dev_verbs_atomic_read<uint64_t, resource_sharing_mode>(&qp->sq_rsvd_index);
  return pollQpTo<HasTimeout, resource_sharing_mode>(qp, sqIndex, abortFlag, steps, startCycle, timeoutCycles, stop);
}

template <bool HasTimeout, enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop>
NCCL_DEVICE_INLINE static ncclResult_t flushImplModeCore(ncclGinCtx ctx, Coop coop, cuda::memory_order ord,
                                                         uint32_t* abortFlag, uint64_t timeoutCycles) {
  (void)timeoutCycles; // referenced only when HasTimeout is true
  using nccl::utility::loadConst;

  ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
  doca_gpu_dev_verbs_qp* qps = loadConst(&gdaki->gdqp);
  doca_gpu_dev_verbs_qp* companionQps = loadConst(&gdaki->companion_gdqp);
  uint32_t steps = 0;
  uint64_t startCycle = 0;
  (void)startCycle; // referenced only when HasTimeout is true
  if NCCL_IF_CONSTEXPR (HasTimeout) startCycle = clock64();

  NVCC_PRAGMA_UNROLL_DISABLED
  for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size()) {
    bool stop = false;
    ncclResult_t res =
      flushOneQp<HasTimeout, resource_sharing_mode>(&qps[peer], abortFlag, steps, startCycle, timeoutCycles, stop);
    if (res != ncclSuccess) return res;
    if (!stop && companionQps != nullptr) {
      res = flushOneQp<HasTimeout, resource_sharing_mode>(&companionQps[peer], abortFlag, steps, startCycle,
                                                          timeoutCycles, stop);
      if (res != ncclSuccess) return res;
    }
    if (stop) break;
  }
  cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
  return ncclSuccess;
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop>
NCCL_DEVICE_INLINE static void flushImplMode(ncclGinCtx ctx, Coop coop, cuda::memory_order ord, uint32_t* abortFlag) {
  (void)flushImplModeCore</*HasTimeout=*/false, resource_sharing_mode>(ctx, coop, ord, abortFlag, 0);
}

template <enum doca_gpu_dev_verbs_resource_sharing_mode resource_sharing_mode, typename Coop>
NCCL_DEVICE_INLINE static ncclResult_t flushImplMode(ncclGinCtx ctx, Coop coop, cuda::memory_order ord,
                                                     uint32_t* abortFlag, uint64_t timeoutCycles) {
  return flushImplModeCore</*HasTimeout=*/true, resource_sharing_mode>(ctx, coop, ord, abortFlag, timeoutCycles);
}

template <typename Coop>
NCCL_DEVICE_INLINE static void flushImpl(ncclGinCtx ctx, Coop coop, cuda::memory_order ord, uint32_t* abortFlag) {
  switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    flushImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(ctx, coop, ord, abortFlag);
    break;
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    flushImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(ctx, coop, ord, abortFlag);
    break;
  default:
    flushImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(ctx, coop, ord, abortFlag);
    break;
  }
}

template <typename Coop>
NCCL_DEVICE_INLINE static ncclResult_t flushImpl(ncclGinCtx ctx, Coop coop, cuda::memory_order ord, uint32_t* abortFlag,
                                                 uint64_t timeoutCycles) {
  switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
  case NCCL_GIN_RESOURCE_SHARING_THREAD:
    return flushImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(ctx, coop, ord, abortFlag, timeoutCycles);
  case NCCL_GIN_RESOURCE_SHARING_CTA:
    return flushImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(ctx, coop, ord, abortFlag, timeoutCycles);
  default:
    return flushImplMode<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(ctx, coop, ord, abortFlag, timeoutCycles);
  }
}

} // namespace gdaki
} // namespace gin
} // namespace nccl

template <>
struct ncclGinApi_Get<NCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t remoteWin, size_t remoteOff,
                                      ncclGinWindow_t localWin, size_t localOff, size_t bytes, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags = ncclGinOptFlagsDefault) {
    nccl::gin::gdaki::getImpl(ctx, coop, peer, remoteWin, remoteOff, localWin, localOff, bytes, hasDescriptor,
                              descriptor, optFlags);
  }
};

template <>
struct ncclGinApi_FlushAsync<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, int peer, ncclGinRequest_t* outRequest, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, uint32_t optFlags) {
    switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
    case NCCL_GIN_RESOURCE_SHARING_THREAD:
      nccl::gin::gdaki::flushAsyncImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                       NCCL_GIN_RESOURCE_SHARING_THREAD>(ctx, peer, outRequest);
      break;
    case NCCL_GIN_RESOURCE_SHARING_CTA:
      nccl::gin::gdaki::flushAsyncImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA, NCCL_GIN_RESOURCE_SHARING_CTA>(
        ctx, peer, outRequest);
      break;
    default:
      nccl::gin::gdaki::flushAsyncImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU, NCCL_GIN_RESOURCE_SHARING_GPU>(
        ctx, peer, outRequest);
      break;
    }
  }
};

template <>
struct ncclGinApi_Wait<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinRequest_t& request, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::memory_order ord, uint32_t* abortFlag) {
    switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
    case NCCL_GIN_RESOURCE_SHARING_THREAD:
      nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(ctx, request, ord, abortFlag);
      break;
    case NCCL_GIN_RESOURCE_SHARING_CTA:
      nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(ctx, request, ord, abortFlag);
      break;
    default:
      nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(ctx, request, ord, abortFlag);
      break;
    }
  }

  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx ctx, ncclGinRequest_t& request, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
    case NCCL_GIN_RESOURCE_SHARING_THREAD:
      return nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(ctx, request, ord,
                                                                                             abortFlag, timeoutCycles);
    case NCCL_GIN_RESOURCE_SHARING_CTA:
      return nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(ctx, request, ord, abortFlag,
                                                                                       timeoutCycles);
    default:
      return nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(ctx, request, ord, abortFlag,
                                                                                       timeoutCycles);
    }
  }
};

template <>
struct ncclGinApi_Put<NCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, bool hasWins, ncclGinWindow_t dstWin,
                                      size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasCounter, ncclGinCounter_t counterId, bool hasDescriptor,
                                      ncclGinDescriptorSmem* descriptor, cuda::thread_scope required,
                                      cuda::thread_scope given, uint32_t optFlags = ncclGinOptFlagsDefault) {
    using nccl::utility::loadConst;
    size_t signalOffset = 0;
    __be32 signalKey = 0;
    const uint32_t immSignalId = nccl::gin::gdaki::immSignalIdOf(ctx, signal);
    const bool hasAtomicSignal =
      signal.type != NCCL_GIN_SIGNAL_TYPE_NONE && immSignalId == nccl::gin::gdaki::kImmSignalNone;
    if (hasAtomicSignal && signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED) {
      ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      signalOffset = sizeof(uint64_t) * (signal.indexedSignal.signalId + loadConst(&gdaki->signals_table.offset));
      signalKey = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
    } else if (signal.type == NCCL_GIN_SIGNAL_TYPE_VA) {
      ncclGinGdakiMemHandle* signalMh = (ncclGinGdakiMemHandle*)signal.vaSignal.signalWindow;
      signalKey = loadConst(loadConst(&signalMh->rkeys) + peer);
      signalOffset = signal.vaSignal.signalOffset;
    }
    nccl::gin::gdaki::putImpl(ctx, coop, peer, hasWins, dstWin, dstOff, srcWin, srcOff, bytes, hasAtomicSignal,
                              signalOffset, signalKey, immSignalId, signalOp, signalOpArg, hasCounter, counterId,
                              hasDescriptor, descriptor, required, given, optFlags);
  }
};

template <>
struct ncclGinApi_Multicast<NCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, bool valid, int peer, ncclGinWindow_t dstWin,
                                      size_t dstOff, ncclGinWindow_t srcWin, size_t srcOff, size_t bytes,
                                      ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp, uint64_t signalOpArg,
                                      bool hasCounter, ncclGinCounter_t counterId, cuda::thread_scope required,
                                      cuda::thread_scope given, uint32_t optFlags = ncclGinOptFlagsDefault) {
    // Each thread with a destination posts it as its own put.
    if (valid) {
      ncclGinApi_Put<NCCL_NET_DEVICE_GIN_GDAKI>::call(ctx, ncclCoopThread(), peer, /*hasWins=*/true, dstWin, dstOff,
                                                      srcWin, srcOff, bytes, signal, signalOp, signalOpArg, hasCounter,
                                                      counterId, /*hasDescriptor=*/false, nullptr, required, given,
                                                      optFlags);
    }
  }
};

template <>
struct ncclGinApi_PutValue<NCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop, typename T>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, int peer, ncclGinWindow_t dstWin, size_t dstOff,
                                      T srcVal, ncclGinSignalDescriptor signal, ncclGinSignalOp_t signalOp,
                                      uint64_t signalOpArg, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::thread_scope required, cuda::thread_scope given,
                                      uint32_t optFlags = ncclGinOptFlagsDefault) {
    using nccl::utility::loadConst;
    size_t signalOffset = 0;
    __be32 signalKey = 0;
    const uint32_t immSignalId = nccl::gin::gdaki::immSignalIdOf(ctx, signal);
    const bool hasAtomicSignal =
      signal.type != NCCL_GIN_SIGNAL_TYPE_NONE && immSignalId == nccl::gin::gdaki::kImmSignalNone;
    if (signal.type == NCCL_GIN_SIGNAL_TYPE_VA) {
      ncclGinGdakiMemHandle* signalMh = (ncclGinGdakiMemHandle*)signal.vaSignal.signalWindow;
      signalKey = loadConst(loadConst(&signalMh->rkeys) + peer);
      signalOffset = signal.vaSignal.signalOffset;
    } else if (hasAtomicSignal && signal.type == NCCL_GIN_SIGNAL_TYPE_INDEXED) {
      ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      signalOffset = sizeof(uint64_t) * (signal.indexedSignal.signalId + loadConst(&gdaki->signals_table.offset));
      signalKey = loadConst(loadConst(&gdaki->signals_table.rkeys) + peer);
    }
    nccl::gin::gdaki::putValueImpl(ctx, coop, peer, dstWin, dstOff, srcVal, hasAtomicSignal, signalOffset, signalKey,
                                   immSignalId, signalOp, signalOpArg, hasDescriptor, descriptor, required, given,
                                   optFlags);
  }
};

template <>
struct ncclGinApi_SupportsStrongSignal<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx) {
    return true;
  }
};

template <>
struct ncclGinApi_ResetCounter<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinCounter_t counterId) {
    using nccl::utility::loadConst;
    ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    loadConst(&gdaki->counters_table.buffer)[counterId] = 0;
  }
};

template <>
struct ncclGinApi_ResetSignal<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, ncclGinSignalDescriptor signal) {
    using nccl::utility::loadConst;
    if (signal.type == NCCL_GIN_SIGNAL_TYPE_VA) {
      uint64_t* signalPtr = (uint64_t*)ncclGetLocalPointer(signal.vaSignal.ncclWindow, signal.vaSignal.signalOffset);
      *signalPtr = 0;
    } else {
      ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
      const uint32_t signalId = signal.indexedSignal.signalId;
      uint64_t* slot = loadConst(&gdaki->signals_table.buffer) + signalId;
      if (loadConst(&gdaki->enable_signal_small) && signalId <= DOCA_GPUNETIO_VERBS_SIGNAL_IMM_ID_MASK) {
        doca_gpu_dev_verbs_signal_reset(slot, signalId, loadConst(&gdaki->signal_reset_queue));
      } else {
        *slot = 0;
      }
    }
  }
};

template <>
struct ncclGinApi_GetCounterPtr<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinCounter_t counterId) {
    using nccl::utility::loadConst;
    ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    return {loadConst(&gdaki->counters_table.buffer) + counterId, 0};
  }
};

template <>
struct ncclGinApi_GetSignalPtr<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static ncclGinOffsetPtr call(ncclGinCtx ctx, ncclGinSignal_t signalId) {
    using nccl::utility::loadConst;
    ncclGinGdakiGPUContext* gdaki = &((struct ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    return {loadConst(&gdaki->signals_table.buffer) + signalId, 0};
  }
};

template <>
struct ncclGinApi_FlushesAllPutsOnAnySignal<NCCL_NET_DEVICE_GIN_GDAKI> {
  // GDAKI runs over MLX5 NICs, which flush every previously-received put when any signal arrives, so
  // the capability is unconditional. Returning a compile-time constant lets a GDAKI-only kernel elide
  // the world-barrier fence path.
  NCCL_DEVICE_INLINE static bool call(ncclGinCtx) {
    return true;
  }
};

template <>
struct ncclGinApi_BarrierOptions<NCCL_NET_DEVICE_GIN_GDAKI> {
  NCCL_DEVICE_INLINE static ncclGinBarrierOptions_t call(ncclGinCtx) {
    return NCCL_GIN_BARRIER_DEFAULT;
  }
};

template <>
struct ncclGinApi_Flush<NCCL_NET_DEVICE_GIN_GDAKI> {
  template <typename Coop>
  NCCL_DEVICE_INLINE static void call(ncclGinCtx ctx, Coop coop, bool hasDescriptor, ncclGinDescriptorSmem* descriptor,
                                      cuda::memory_order ord, uint32_t* abortFlag) {
    for (int peer = coop.thread_rank(); peer < ctx.nRanks; peer += coop.size()) {
      ncclGinRequest_t outRequest;
      switch ((ncclGinResourceSharingMode)ctx.resourceSharingMode) {
      case NCCL_GIN_RESOURCE_SHARING_THREAD:
        nccl::gin::gdaki::flushAsyncImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                         NCCL_GIN_RESOURCE_SHARING_THREAD>(ctx, peer, &outRequest);
        nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
          ctx, outRequest, cuda::memory_order_relaxed, abortFlag);
        break;
      case NCCL_GIN_RESOURCE_SHARING_CTA:
        nccl::gin::gdaki::flushAsyncImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA, NCCL_GIN_RESOURCE_SHARING_CTA>(
          ctx, peer, &outRequest);
        nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA>(
          ctx, outRequest, cuda::memory_order_relaxed, abortFlag);
        break;
      default:
        nccl::gin::gdaki::flushAsyncImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU, NCCL_GIN_RESOURCE_SHARING_GPU>(
          ctx, peer, &outRequest);
        nccl::gin::gdaki::waitImpl<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(
          ctx, outRequest, cuda::memory_order_relaxed, abortFlag);
        break;
      }
    }
    cuda::atomic_thread_fence(ord, cuda::thread_scope_system);
  }

  template <typename Coop>
  NCCL_DEVICE_INLINE static ncclResult_t call(ncclGinCtx ctx, Coop coop, bool hasDescriptor,
                                              ncclGinDescriptorSmem* descriptor, cuda::memory_order ord,
                                              uint32_t* abortFlag, uint64_t timeoutCycles) {
    (void)hasDescriptor;
    (void)descriptor;
    return nccl::gin::gdaki::flushImpl(ctx, coop, ord, abortFlag, timeoutCycles);
  }
};

#endif /* _NCCL_DEVICE_GIN_GDAKI_H_ */
