/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_LSA_FLOW__FUNCS_H_
#define NCCL_DEVICE_LSA_FLOW__FUNCS_H_

#include "lsa_flow__types.h"
#include "core__funcs.h"
#include "flow__types.h"
#include "ptr__funcs.h"
#include "../utility.h"

#ifdef __CUDACC__
template <typename T>
NCCL_DEVICE_INLINE T* ncclLsaFlowLocalPtr(ncclDevComm const& comm, ncclSymPtr<T> ptr) {
  if (ptr.window == comm.resourceWindow) {
    char* const base = (char*)comm.resourceWindow_inlined.lsaFlatBase;
    uint32_t const stride4G = comm.resourceWindow_inlined.stride4G;
    return (T*)(nccl::utility::add4G(base, comm.lsaRank * stride4G) + ptr.offset);
  }
  return ptr.localPtr();
}

template <typename T>
NCCL_DEVICE_INLINE T* ncclLsaFlowPeerPtr(ncclDevComm const& comm, ncclSymPtr<T> ptr, int peer) {
  int const lsaPeer = peer - (comm.rank - comm.lsaRank);
  if (ptr.window == comm.resourceWindow && (unsigned)lsaPeer < (unsigned)comm.lsaSize) {
    char* const base = (char*)comm.resourceWindow_inlined.lsaFlatBase;
    uint32_t const stride4G = comm.resourceWindow_inlined.stride4G;
    return (T*)(nccl::utility::add4G(base, lsaPeer * stride4G) + ptr.offset);
  }
  return ptr.peerPtr(peer);
}

NCCL_DEVICE_INLINE uint64_t ncclLsaFlowLoadSignal(uint64_t* ptr) {
  uint64_t value;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(value) : "l"(__cvta_generic_to_global(ptr)) : "memory");
  return value;
}

NCCL_DEVICE_INLINE void ncclLsaFlowStoreSignal(uint64_t* ptr, uint64_t value) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(__cvta_generic_to_global(ptr)), "l"(value) : "memory");
#else
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(__cvta_generic_to_global(ptr)), "l"(value) : "memory");
#endif
}

NCCL_DEVICE_INLINE void ncclLsaFlowFence() {
#if __CUDA_ARCH__ >= 700
  asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
  asm volatile("membar.sys;" ::: "memory");
#endif
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE ncclLsaFlowConn<Protocol>::ncclLsaFlowConn(ncclDevComm const& comm, ncclSymPtr<char> localFifo,
                                                              ncclSymPtr<char> peerFifo,
                                                              ncclSymPtr<ncclFlowConnState> localState,
                                                              ncclSymPtr<ncclFlowConnState> peerState, int peer,
                                                              int nSlices, size_t stepSize, int type, bool recvPost)
  : nSlices(nSlices), sliceSteps(ncclFlowFifoSlots / nSlices), stepSize(stepSize), type(type),
    abortFlag(comm.abortFlag), state(ncclLsaFlowLocalPtr(comm, localState)), fifo(nullptr), step(0), llStep(0),
    signalValue(0), cache(0), localSignal(nullptr), peerSignal(nullptr) {
  if (type != ncclFlowTypeNone) {
    fifo = type == ncclFlowTypeSend ? ncclLsaFlowPeerPtr(comm, peerFifo, peer) : ncclLsaFlowLocalPtr(comm, localFifo);

    // Recv -> Local tail, Send -> Local head
    localSignal = &state->signal[type];

    // Recv -> Remote head, Send -> Remote tail
    peerSignal = &ncclLsaFlowPeerPtr(comm, peerState, peer)->signal[1 - type];

    // Resume on a slice boundary if the preceding protocol used a different FIFO depth.
    uint64_t const savedStep = state->step[type];
    step = nccl::utility::alignUp(savedStep, (uint64_t)sliceSteps);
    if (Protocol == ncclFlowProtocolLL) llStep = state->llStep[type];
    signalValue = state->signalValue[type];

    // Publish skipped credits even when below the usual batch size.
    if (recvPost) postRecv(step != savedStep);
  }
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE ncclLsaFlowConn<Protocol>::ncclLsaFlowConn(
  ncclDevComm const& comm, ncclSymPtr<char> localFifo, ncclSymPtr<char> peerFifo,
  ncclSymPtr<ncclFlowConnState> localState, ncclSymPtr<ncclFlowConnState> peerState, int peer, int nSlices,
  size_t stepSize, int type, bool recvPost, bool waitRole)
  : nSlices(nSlices), sliceSteps(ncclFlowFifoSlots / nSlices), stepSize(stepSize), type(type),
    abortFlag(comm.abortFlag), state(ncclLsaFlowLocalPtr(comm, localState)), fifo(nullptr), step(0), llStep(0),
    signalValue(0), cache(0), localSignal(nullptr), peerSignal(nullptr) {
  if (type != ncclFlowTypeNone) {
    if (waitRole) {
      fifo = type == ncclFlowTypeSend ? ncclLsaFlowPeerPtr(comm, peerFifo, peer) : ncclLsaFlowLocalPtr(comm, localFifo);
      // Recv -> Local tail, Send -> Local head
      if (Protocol == ncclFlowProtocolSimple || type == ncclFlowTypeSend) localSignal = &state->signal[type];
    } else if (Protocol == ncclFlowProtocolSimple || recvPost) {
      // Recv -> Remote head, Send -> Remote tail
      peerSignal = &ncclLsaFlowPeerPtr(comm, peerState, peer)->signal[1 - type];
    }

    // Resume on a slice boundary if the preceding protocol used a different FIFO depth.
    uint64_t const savedStep = state->step[type];
    step = nccl::utility::alignUp(savedStep, (uint64_t)sliceSteps);
    if (Protocol == ncclFlowProtocolLL) llStep = state->llStep[type];

    // Publish skipped credits even when below the usual batch size.
    if (recvPost) {
      signalValue = state->signalValue[type];
      postRecv(step != savedStep);
    }
  }
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclLsaFlowConn<Protocol>::close() {
  state->step[type] = step;
  if (Protocol == ncclFlowProtocolLL) state->llStep[type] = llStep;
  if (type == ncclFlowTypeRecv) state->signalValue[type] = signalValue;
}

// Wait for credit and return the next writable slice in the peer's FIFO.
template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclLsaFlowConn<Protocol>::waitSend() {
  void* const ptr = advanceSlice();

  // Wait for credit to send
  uint32_t spins = 0;
  while (cache < step) {
    cache = ncclLsaFlowLoadSignal(localSignal);
    if (nccl::utility::testAbort(abortFlag, spins)) break;
  }
  return ptr;
}

// Simple publishes readiness through the tail counter. LL and LL128 carry readiness in their data flags, and their
// workers have already written directly into the peer's FIFO.
template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclLsaFlowConn<Protocol>::postSend(size_t /*bytes*/) {
  if (Protocol == ncclFlowProtocolSimple) {
    ncclLsaFlowFence();
    ncclLsaFlowStoreSignal(peerSignal, step);
  }
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclLsaFlowConn<Protocol>::advanceStep() {
  if (Protocol == ncclFlowProtocolLL) llStep++;
  step += sliceSteps;
}

// Return a pointer to the next local receive slice; call postRecv() after reading.
template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclLsaFlowConn<Protocol>::waitRecv() {
  void* const ptr = advanceSlice();

  // Wait until this slice is ready.
  uint32_t spins = 0;
  while (cache < step) {
    cache = ncclLsaFlowLoadSignal(localSignal);
    if (nccl::utility::testAbort(abortFlag, spins)) break;
  }
  return ptr;
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclLsaFlowConn<Protocol>::advanceSlice() {
  size_t const offset =
    Protocol == ncclFlowProtocolLL ? (llStep % nSlices) * sliceSteps * stepSize : (step % ncclFlowFifoSlots) * stepSize;
  advanceStep();
  return fifo + offset;
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE uint64_t ncclLsaFlowConn<Protocol>::stepFlag() const {
  return Protocol == ncclFlowProtocolLL ? NCCL_LL_FLAG(llStep) : step;
}

// Publish accumulated receive progress after half of the FIFO has been consumed.
template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclLsaFlowConn<Protocol>::postRecv(bool force) {
  uint64_t const value = step + ncclFlowFifoSlots;
  uint64_t const batch = sliceSteps * ((nSlices + 1) / 2);
  if (signalValue == 0 || (value > signalValue && (force || value - signalValue >= batch))) {
    ncclLsaFlowStoreSignal(peerSignal, value);
    signalValue = value;
  }
}

#endif
#endif // NCCL_DEVICE_LSA_FLOW__FUNCS_H_
