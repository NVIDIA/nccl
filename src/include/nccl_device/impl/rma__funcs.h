/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_RMA__FUNCS_H_
#define _NCCL_DEVICE_RMA__FUNCS_H_
#include "rma__types.h"
#ifdef __CUDACC__
#include "core__funcs.h"
#include <cuda/atomic>
#include <stddef.h>

NCCL_DEVICE_INLINE ncclRma::ncclRma(ncclRmaDevHandle_t rma, int ctx) {
  using nccl::utility::loadConst;

  rank = 0;
  nRanks = 0;
  lsaRank = 0;
  lsaSize = 0;
  sigCount = 0;
  netSignals = nullptr;
  netSignalShadows = nullptr;
  nvlSignals = nullptr;
  nvlSignalShadows = nullptr;
  nvlGraphSignals = nullptr;
  nvlAckWindow = nullptr;
  nvlAckOffset = 0;
  abortFlag = nullptr;
  isValid = false;

  if (rma == nullptr) return;
  // The library zeroes the state at allocation and stamps it once RMA is up,
  // so this rejects a handle cached before initialization as well as a pointer
  // that was never a device state at all.
  if (loadConst(&rma->magic) != NCCL_API_MAGIC) return;
  if (loadConst(&rma->version) != NCCL_RMA_DEV_STATE_VERSION) return;

  // The state is append-only, so a mismatched size is only a problem if it cuts
  // off a field read below. Extend these when reading something newer.
  constexpr unsigned int stateNeeded = offsetof(struct ncclRmaDevState, abortFlag) + sizeof(uint32_t*);
  constexpr unsigned int ctxNeeded = offsetof(struct ncclRmaDevCtxState, nvlAckOffset) + sizeof(size_t);
  unsigned int ctxStateSize = loadConst(&rma->ctxStateSize);
  if (loadConst(&rma->size) < stateNeeded || ctxStateSize < ctxNeeded) return;

  if (ctx < 0 || ctx >= loadConst(&rma->rmaCtxCount)) return;
  struct ncclRmaDevCtxState const* ctxState =
    (struct ncclRmaDevCtxState const*)((char const*)loadConst(&rma->contexts) + (size_t)ctx * ctxStateSize);

  rank = loadConst(&rma->rank);
  nRanks = loadConst(&rma->nRanks);
  lsaRank = loadConst(&rma->lsaRank);
  lsaSize = loadConst(&rma->lsaSize);
  sigCount = loadConst(&rma->rmaSignalCount);
  abortFlag = loadConst(&rma->abortFlag);
  netSignals = loadConst(&ctxState->netSignals);
  netSignalShadows = loadConst(&ctxState->netSignalShadows);
  nvlSignals = loadConst(&ctxState->nvlSignals);
  nvlSignalShadows = loadConst(&ctxState->nvlSignalShadows);
  nvlGraphSignals = loadConst(&ctxState->nvlGraphSignals);
  nvlAckWindow = loadConst(&ctxState->nvlAckWindow);
  nvlAckOffset = loadConst(&ctxState->nvlAckOffset);
  isValid = true;
}

NCCL_DEVICE_INLINE ncclResult_t ncclRma::waitSignalImpl(int peer, int sigIdx, uint64_t opCnt) const {
  if (!isValid) return ncclInvalidArgument;
  if (opCnt == 0) return ncclSuccess;
  if (peer < 0 || nRanks <= peer || sigIdx < 0 || sigCount <= sigIdx) return ncclInvalidArgument;

  ncclTeam world = {nRanks, rank, 1};
  ncclTeam lsa = {lsaSize, lsaRank, 1};
  if (ncclTeamRankIsMember(lsa, world, peer)) {
    int lsaPeer = ncclTeamRankToTeam(lsa, world, peer);
    // A copy engine publishes non-captured sequence counters or captured
    // flags. Keep polling both: the producer can switch protocols between
    // signals, and a single relative wait can consume either kind.
    size_t slot = ncclRmaSignalSlot(lsaSize, sigIdx, lsaPeer);
    uint64_t* signal = nvlSignals + slot;
    uint64_t* graphSignal = nvlGraphSignals + slot;
    uint64_t* shadow = nvlSignalShadows + slot;
    uint64_t consumed = *shadow;
    uint64_t remaining = opCnt;
    size_t ackOffset = nvlAckOffset + ncclRmaSignalOffset(lsaSize, sigIdx, lsaRank);
    uint64_t* peerAck = (uint64_t*)ncclGetLsaPointer(nvlAckWindow, ackOffset, lsaPeer);
    uint32_t steps = 0;
    NVCC_PRAGMA_UNROLL_DISABLED
    while (remaining != 0) {
      // Consume graph flags first
      if (cuda::atomic_ref<uint64_t>{*graphSignal}.load(cuda::memory_order_acquire) == 1) {
        cuda::atomic_ref<uint64_t>{*graphSignal}.store(0, cuda::memory_order_relaxed);
        cuda::atomic_ref<uint64_t>{*peerAck}.store(1, cuda::memory_order_release);
        --remaining;
      }
      if (remaining == 0) break;

      uint64_t got = cuda::atomic_ref<uint64_t>{*signal}.load(cuda::memory_order_acquire);
      if (nccl::utility::rollingLessEq(consumed + 1, got)) {
        uint64_t available = got - consumed;
        uint64_t take = available < remaining ? available : remaining;
        consumed += take;
        // Preserve excess arrivals for the next wait, and record only
        // consumed progress if this wait is aborted.
        *shadow = consumed;
        remaining -= take;
      }
      if (remaining == 0) break;

      if (nccl::utility::testAbort(abortFlag, steps)) return ncclSuccess;
    }
    return ncclSuccess;
  }

  if (netSignals == nullptr) return ncclInvalidArgument;
  // Reached by a NIC
  size_t slot = ncclRmaSignalSlot(nRanks, sigIdx, peer);
  uint64_t consumed = netSignalShadows[slot];
  uint64_t target = consumed + opCnt;
  uint32_t steps = 0;
  NVCC_PRAGMA_UNROLL_DISABLED
  while (true) {
    uint64_t got = cuda::atomic_ref<uint64_t>{netSignals[slot]}.load(cuda::memory_order_acquire);
    if (nccl::utility::rollingLessEq(target, got)) {
      netSignalShadows[slot] = target;
      return ncclSuccess;
    }
    if (nccl::utility::testAbort(abortFlag, steps)) {
      // Match NVLink partial consumption on abort without moving the shadow
      // backwards if the observed signal value is stale.
      if (nccl::utility::rollingLessEq(consumed, got)) netSignalShadows[slot] = got;
      return ncclSuccess;
    }
  }
}

template <typename Coop>
NCCL_DEVICE_INLINE ncclResult_t ncclRma::waitSignal(Coop coop, int peer, int sigIdx, uint64_t opCnt) const {
  // One thread polls
  ncclResult_t ret = ncclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) ret = waitSignalImpl(peer, sigIdx, opCnt);
  coop.sync();
  return ret;
}

#endif // __CUDACC__
#endif // _NCCL_DEVICE_RMA__FUNCS_H_
