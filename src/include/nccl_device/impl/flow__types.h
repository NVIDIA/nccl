/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef NCCL_DEVICE_FLOW__TYPES_H_
#define NCCL_DEVICE_FLOW__TYPES_H_

#include "core__types.h"
#include "ll__types.h"
#include "ll128__types.h"

// Maximum number of simultaneous peers in either direction. A direction uses either a warp or half of a shared warp.
#define NCCL_FLOW_MAX_PEERS 4
// Maximum number of independently synchronized parts in one Flow processor.
#define NCCL_FLOW_MAX_PARTS 4
// Most protocols use separate send and receive signaling warps. LL128, and LL with several parts, share
// one warp between the two directions to leave more threads for processing.
#define NCCL_FLOW_SIGNAL_WARPS_PER_PART 2
#define NCCL_FLOW_LL128_SIGNAL_WARPS_PER_PART 1

#if __cplusplus
// Each connection FIFO has ncclFlowFifoSlots fixed slots. Steps count those slots across FIFO wraps;
// nSlices groups them into slices of sliceSteps = ncclFlowFifoSlots/nSlices slots for processing and publication.
constexpr int ncclFlowFifoSlots = 8;

// Persistent state shared by the protocols and send/receive directions of one Flow connection index. step tracks
// shared transport credits and signals. LL uses a separate 32-bit slice sequence for FIFO selection and flags so
// Simple operations cannot skip an LL cleanup epoch. signalValue tracks the last readiness or credit value published,
// allowing additive GIN signals and batched receive credits to resume across operations.
// The Flow API is experimental. API signatures are not stable and may change.
struct alignas(64) ncclFlowConnState {
  uint64_t signal[2];
  uint64_t step[2];
  uint64_t signalValue[2];
  uint32_t ginContextId_plus_1[2];
  uint32_t llStep[2];
};
static_assert(sizeof(ncclFlowConnState) == 64, "ncclFlowConnState must occupy one cache line");
#endif

#ifdef __CUDACC__

constexpr int ncclFlowTypeRecv = 0;
constexpr int ncclFlowTypeSend = 1;
constexpr int ncclFlowTypeNone = -1;

enum ncclFlowProtocol {
  ncclFlowProtocolSimple,
  ncclFlowProtocolLL,
  ncclFlowProtocolLL128,
  ncclFlowProtocolCount
};

// Properties of a protocol that the shared processor code and its callers read instead of testing for the protocol.
template <ncclFlowProtocol Protocol>
struct ncclFlowTrait;

template <>
struct ncclFlowTrait<ncclFlowProtocolSimple> {
  // The processor clears the part's shared memory and takes a barrier before the first process() call.
  static constexpr bool InitShmem = true;
  // process() has shorter code for a call that promises fewer peers with ncclFlowAtMost, so a caller gains from
  // giving such a call its own call site.
  static constexpr bool UsesPeerBounds = false;
};

template <>
struct ncclFlowTrait<ncclFlowProtocolLL> {
  // LL writes its shared-memory slots before it reads them.
  static constexpr bool InitShmem = false;
  static constexpr bool UsesPeerBounds = true;
};

template <>
struct ncclFlowTrait<ncclFlowProtocolLL128> {
  static constexpr bool InitShmem = true;
  static constexpr bool UsesPeerBounds = false;
};

constexpr NCCL_DEVICE_INLINE int ncclFlowGetSignalWarpsPerPart(ncclFlowProtocol protocol, int nParts = 1) {
  switch (protocol) {
  case ncclFlowProtocolLL128:
    return NCCL_FLOW_LL128_SIGNAL_WARPS_PER_PART;
  case ncclFlowProtocolLL:
    return nParts > 1 ? NCCL_FLOW_LL128_SIGNAL_WARPS_PER_PART : NCCL_FLOW_SIGNAL_WARPS_PER_PART;
  case ncclFlowProtocolSimple:
  default:
    return NCCL_FLOW_SIGNAL_WARPS_PER_PART;
  }
}

NCCL_DEVICE_INLINE int ncclFlowPartWorkerWarps(int nWorkerWarps, int nParts, int part, int const* partWorkerWarps) {
  return partWorkerWarps == nullptr ? (part + 1) * nWorkerWarps / nParts - part * nWorkerWarps / nParts :
                                      partWorkerWarps[part];
}

NCCL_DEVICE_INLINE int ncclFlowPartWorkerWarp0(int nWorkerWarps, int nParts, int part, int const* partWorkerWarps,
                                               int signalWarpsPerPart = NCCL_FLOW_SIGNAL_WARPS_PER_PART) {
  int warp0 = part * signalWarpsPerPart;
  if (partWorkerWarps == nullptr) return warp0 + part * nWorkerWarps / nParts;
  for (int p = 0; p < part; p++) warp0 += partWorkerWarps[p];
  return warp0;
}

struct ncclFlowPartShmem {
  void* sendBuf[NCCL_FLOW_MAX_PEERS];
  void* recvBuf[NCCL_FLOW_MAX_PEERS];
  uint64_t sendFlag[NCCL_FLOW_MAX_PEERS];
  uint64_t recvFlag[NCCL_FLOW_MAX_PEERS];
  bool sendUsesFifo[NCCL_FLOW_MAX_PEERS];
  bool recvUsesFifo[NCCL_FLOW_MAX_PEERS];
};

struct ncclFlowShmem {
  ncclFlowPartShmem parts[NCCL_FLOW_MAX_PARTS];
};

static_assert(2 * NCCL_FLOW_MAX_PARTS < 16, "ncclFlowProcessor needs two CUDA named barriers per part");

#endif

#endif // NCCL_DEVICE_FLOW__TYPES_H_
