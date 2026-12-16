/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_GENERAL_GENK_H_
#define NCCL_DEVICE_GENERAL_GENK_H_

#include "sym_kernels.h"
#include "bitops.h"
#include "flow_reduce.cuh"
#include "../work.cuh"
#include "../common_kernel.h"
#include <type_traits>

// Ring Broadcast and Reduce keep a Simple chunk below this size in one slice. They pass a chunk down the whole
// ring, and below this size the barrier of a second slice costs more than the overlap of the hops gains.
constexpr size_t ncclGenkRingChainTwoSliceMinBytes = 768 << 10;

template <ncclFlowProtocol Protocol>
struct ncclGenkProtocolTraits;

template <>
struct ncclGenkProtocolTraits<ncclFlowProtocolSimple> {
  static constexpr bool SupportsDirect = false; // Temporarily disabled until the synchronization is sorted out.
  using DirectSend = ncclFlowDirectSend;
  using DirectRecv = ncclFlowDirectRecv;
  using FlowTrait = ncclFlowTrait<ncclFlowProtocolSimple>;
  // The round loop of AllGather and ReduceScatter divides by the block count with a 32-bit division, not with a
  // shift or a reciprocal.
  static constexpr bool DividesInRoundLoop = false;
  static constexpr int SlicesPerRingChunk = ncclGenkRingSlicesPerChunk;
  static constexpr int RingFifoSlices = ncclGenkRingSimpleFifoSlices;
  static constexpr size_t RingChannelWireBytes = ncclGenkRingSimpleChannelSize;
  static constexpr size_t TreePairWireBytes = ncclGenkTreeSimplePairSize;
  static constexpr size_t RingChunkPayloadBytes = ncclGenkRingSimpleChannelSize / RingFifoSlices * SlicesPerRingChunk;
  static constexpr size_t RingChainChunkPayloadBytes = RingChunkPayloadBytes;
  static constexpr size_t TreeChunkPayloadBytes =
    ncclGenkTreeSimplePairSize / (ncclGenkTreeFifoSlices * ncclGenkTreeConnectionsPerPair);

  NCCL_DEVICE_INLINE static int treeReduceWorkerWarps(int nWorkerWarps) {
    int reduceWorkerWarps = nWorkerWarps / 2;
    if (reduceWorkerWarps >= 8) reduceWorkerWarps += 2;
    return max(2, min(reduceWorkerWarps, nWorkerWarps - 2));
  }

  NCCL_DEVICE_INLINE static ncclDevResourceHandle ringBuffer(ncclGenkDevComm const& genk) {
    return genk.ringBuffer;
  }
  NCCL_DEVICE_INLINE static ncclDevResourceHandle treeBuffer(ncclGenkDevComm const& genk) {
    return genk.treeBuffer;
  }
};

template <>
struct ncclGenkProtocolTraits<ncclFlowProtocolLL> {
  static constexpr bool SupportsDirect = false;
  using DirectSend = ncclFlowSend;
  using DirectRecv = ncclFlowRecv;
  using FlowTrait = ncclFlowTrait<ncclFlowProtocolLL>;
  static constexpr bool DividesInRoundLoop = false;
  static constexpr int SlicesPerRingChunk = 1;
  static constexpr int RingFifoSlices = ncclGenkRingLLFifoSlices;
  static constexpr size_t RingChannelWireBytes = ncclGenkRingLLChannelWireBytes;
  static constexpr size_t TreePairWireBytes = ncclGenkTreeLLPairWireBytes;
  static constexpr size_t RingChunkPayloadBytes = ncclGenkRingLLChunkPayloadBytes;
  static constexpr size_t RingChainChunkPayloadBytes = RingChunkPayloadBytes;
  static constexpr size_t TreeChunkPayloadBytes = ncclGenkTreeLLChunkPayloadBytes;

  NCCL_DEVICE_INLINE static int treeReduceWorkerWarps(int nWorkerWarps) {
    return max(2, min(nWorkerWarps * 7 / 10, nWorkerWarps - 2));
  }

  NCCL_DEVICE_INLINE static ncclDevResourceHandle ringBuffer(ncclGenkDevComm const& genk) {
    return genk.ringLLBuffer;
  }
  NCCL_DEVICE_INLINE static ncclDevResourceHandle treeBuffer(ncclGenkDevComm const& genk) {
    return genk.treeLLBuffer;
  }
};

template <>
struct ncclGenkProtocolTraits<ncclFlowProtocolLL128> {
  static constexpr bool SupportsDirect = false;
  using DirectSend = ncclFlowSend;
  using DirectRecv = ncclFlowRecv;
  using FlowTrait = ncclFlowTrait<ncclFlowProtocolLL128>;
  // The shift and reciprocal grow the stack frame of the LL128 kernels, which costs more than the division.
  static constexpr bool DividesInRoundLoop = true;
  static constexpr int SlicesPerRingChunk = 1;
  static constexpr int RingFifoSlices = ncclGenkRingLL128FifoSlices;
  static constexpr size_t RingChannelWireBytes = ncclGenkRingLL128ChannelWireBytes;
  static constexpr size_t TreePairWireBytes = ncclGenkTreeLL128PairWireBytes;
  static constexpr size_t RingChunkPayloadBytes = ncclGenkRingLL128ChunkPayloadBytes;
  // Broadcast and Reduce pass a chunk down the whole ring, so the time of a message grows with the chunk size
  // times the number of hops: they keep the payload of a 256 KiB slot.
  static constexpr size_t RingChainChunkPayloadBytes = ncclGenkTreeLL128ChunkPayloadBytes;
  static constexpr size_t TreeChunkPayloadBytes = ncclGenkTreeLL128ChunkPayloadBytes;

  NCCL_DEVICE_INLINE static int treeReduceWorkerWarps(int nWorkerWarps) {
    return max(2, min(nWorkerWarps * 7 / 10, nWorkerWarps - 2));
  }

  NCCL_DEVICE_INLINE static ncclDevResourceHandle ringBuffer(ncclGenkDevComm const& genk) {
    return genk.ringLL128Buffer;
  }
  NCCL_DEVICE_INLINE static ncclDevResourceHandle treeBuffer(ncclGenkDevComm const& genk) {
    return genk.treeLL128Buffer;
  }
};

// Selects the Flow configuration overload for a GIN backend mask; mask 0 is load/store only.
template <unsigned GinMask>
struct ncclGenkGinMaskTag {};

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE ncclFlowConfig<0> ncclGenkRingConfig(ncclGenkDevComm const& genk, int /*channelId*/,
                                                        ncclGenkGinMaskTag<0>) {
  using Traits = ncclGenkProtocolTraits<Protocol>;
  return {ncclGetResourceBuffer(genk.devComm, Traits::ringBuffer(genk)),
          ncclGetResourceBuffer(genk.devComm, genk.connState), Traits::RingChannelWireBytes, Traits::RingFifoSlices,
          ncclGenkRingConnections};
}

NCCL_DEVICE_INLINE ncclSymPtr<ncclFlowConnState> ncclGenkTreeConnState(ncclGenkDevComm const& genk) {
  ncclSymPtr<ncclFlowConnState> state = ncclGetResourceBuffer(genk.devComm, genk.connState);
  return state + genk.nResourceChannels * ncclGenkRingConnections;
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE ncclFlowConfig<0> ncclGenkTreeConfig(ncclGenkDevComm const& genk, int /*channelId*/,
                                                        ncclGenkGinMaskTag<0>) {
  using Traits = ncclGenkProtocolTraits<Protocol>;
  return {ncclGetResourceBuffer(genk.devComm, Traits::treeBuffer(genk)), ncclGenkTreeConnState(genk),
          Traits::TreePairWireBytes, ncclGenkTreeFifoSlices, ncclGenkTreeConnectionsPerPair};
}

#if !defined(NCCL_OS_WINDOWS)
template <ncclFlowProtocol Protocol, unsigned GinBackendMask>
NCCL_DEVICE_INLINE ncclFlowConfig<GinBackendMask> ncclGenkRingConfig(ncclGenkDevComm const& genk, int channelId,
                                                                     ncclGenkGinMaskTag<GinBackendMask>) {
  using Traits = ncclGenkProtocolTraits<Protocol>;
  ncclDevComm const& comm = genk.devComm;
  int const contextIndex = channelId / genk.nRingChannels;
  ncclSymPtr<char> ginBuffer;
  if (genk.ringGinChannelMask & (1UL << channelId)) {
    size_t constexpr ringGinChannelStride = alignUp(ncclGenkRingSimpleChannelSize, (size_t)128);
    uint64_t lowerBits = genk.ringGinChannelMask & ((1UL << channelId) - 1);
    ginBuffer = ncclGetResourceBuffer(comm, genk.ginFlowBuffer) + __popcll(lowerBits) * ringGinChannelStride;
  }
  return {ncclGetResourceBuffer(comm, Traits::ringBuffer(genk)),
          ncclGetResourceBuffer(comm, genk.connState),
          Traits::RingChannelWireBytes,
          Traits::RingFifoSlices,
          ncclGenkRingConnections,
          ncclTeamWorld(comm),
          genk.ginSignal0,
          ginBuffer,
          contextIndex};
}

template <ncclFlowProtocol Protocol, unsigned GinBackendMask>
NCCL_DEVICE_INLINE ncclFlowConfig<GinBackendMask> ncclGenkTreeConfig(ncclGenkDevComm const& genk, int channelId,
                                                                     ncclGenkGinMaskTag<GinBackendMask>) {
  using Traits = ncclGenkProtocolTraits<Protocol>;
  ncclDevComm const& comm = genk.devComm;
  int const contextIndex = channelId / genk.nTreeSearchChannels;
  int const pairChannelId = ncclGenkTreePairChannel(channelId, genk.nTreeChannels, genk.nTreeSearchChannels);
  ncclSymPtr<char> ginBuffer;
  if (genk.treeGinPairMask & (1UL << pairChannelId)) {
    size_t constexpr ringGinChannelStride = alignUp(ncclGenkRingSimpleChannelSize, (size_t)128);
    size_t constexpr treeGinPairStride = alignUp(ncclGenkTreeSimplePairSize, (size_t)128);
    uint64_t lowerBits = genk.treeGinPairMask & ((1UL << pairChannelId) - 1);
    ginBuffer = ncclGetResourceBuffer(comm, genk.ginFlowBuffer) +
                __popcll(genk.ringGinChannelMask) * ringGinChannelStride + __popcll(lowerBits) * treeGinPairStride;
  }
  return {ncclGetResourceBuffer(comm, Traits::treeBuffer(genk)),
          ncclGenkTreeConnState(genk),
          Traits::TreePairWireBytes,
          ncclGenkTreeFifoSlices,
          ncclGenkTreeConnectionsPerPair,
          ncclTeamWorld(comm),
          genk.ginSignal0 + 2 * genk.nResourceChannels * ncclGenkRingConnections,
          ginBuffer,
          contextIndex};
}
#endif

static_assert(ncclSymkMaxBlocks <= 64, "nccl::utility::idivRcp64_upto64 requires nBlocks <= 64");
static_assert(ncclGenkRingSimpleChannelSize < (1ULL << 26), "64 * maxChunkElts must fit in uint32_t");
static_assert(ncclGenkTreeSimpleSliceBytes < (1ULL << 26), "64 * maxChunkElts must fit in uint32_t");

// ceil(x / y) with yrcp = idivRcp64(y). Unlike idivFast64, it keeps a 64-bit quotient.
NCCL_DEVICE_INLINE uint64_t ncclGenkDivUpFast64(uint64_t x, uint64_t y, uint64_t yrcp) {
  uint64_t q, r;
  nccl::utility::idivmodFast64(&q, &r, x, y, yrcp);
  return q + (r != 0);
}

// ceil(x / y) for 1 <= y <= 64 without dividing. A power-of-two y takes a shift and no reciprocal table load.
NCCL_DEVICE_INLINE uint64_t ncclGenkDivUpUpto64(uint64_t x, int y) {
  if ((y & (y - 1)) == 0) return (x + (uint64_t)(y - 1)) >> (31 - __clz(y));
  if (x <= 0xffffffffULL) {
    uint32_t q, r;
    nccl::utility::idivmodFast32(&q, &r, (uint32_t)x, (uint32_t)y, nccl::utility::idivRcp32_upto64(y));
    return (uint64_t)q + (r != 0);
  }
  return ncclGenkDivUpFast64(x, (uint64_t)y, nccl::utility::idivRcp64_upto64(y));
}

// ceil(x / nBlocks) in the round loop of AllGather and ReduceScatter, for a caller that limits the result to
// maxChunkElts. From nBlocks * maxChunkElts on, the result is at least maxChunkElts and is returned as that,
// without dividing; below it, x fits in 32 bits.
template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE size_t ncclGenkDivUpBlocksInLoop(size_t x, int nBlocks, size_t maxChunkElts) {
  if (x >= (size_t)nBlocks * maxChunkElts) return maxChunkElts;
  uint32_t const x32 = (uint32_t)x;
  uint32_t const y = (uint32_t)nBlocks;
  if NCCL_IF_CONSTEXPR (ncclGenkProtocolTraits<Protocol>::DividesInRoundLoop) return (size_t)(x32 / y) + (x32 % y != 0);
  if ((y & (y - 1)) == 0) return (x32 >> (31 - __clz((int)y))) + ((x32 & (y - 1)) != 0);
  uint32_t q, r;
  nccl::utility::idivmodFast32(&q, &r, x32, y, nccl::utility::idivRcp32_upto64(nBlocks));
  return (size_t)q + (r != 0);
}

// ceil(shareElts / nRounds) without dividing, for nRounds = ceil(shareElts / maxChunkElts) >= 2. Up to 64 rounds,
// shareElts <= 64 * maxChunkElts fits in 32 bits (see the static_asserts above); beyond, search for the quotient.
NCCL_DEVICE_INLINE size_t ncclGenkDivUpRounds(size_t shareElts, size_t nRounds, size_t maxChunkElts) {
  if (nRounds <= 64) {
    uint32_t const r = (uint32_t)nRounds;
    uint32_t const p = (uint32_t)shareElts;
    if ((r & (r - 1)) == 0) return (size_t)((p + (r - 1)) >> (31 - __clz((int)r)));
    uint32_t q, rem;
    nccl::utility::idivmodFast32(&q, &rem, p, r, nccl::utility::idivRcp32_upto64((int)r));
    return (size_t)(q + (rem != 0));
  }
  // (nRounds - 1) * maxChunkElts < shareElts <= nRounds * maxChunkElts and nRounds > 64 bound the quotient to
  // [maxChunkElts - (maxChunkElts >> 6), maxChunkElts].
  size_t lo = maxChunkElts - (maxChunkElts >> 6);
  size_t hi = maxChunkElts;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (mid * nRounds >= shareElts) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

NCCL_DEVICE_INLINE int ncclGenkRingIndex(ncclGenkDevComm const& genk, int channelId) {
  return (int)nccl::utility::imodFast32((uint32_t)channelId, (uint32_t)genk.nRingChannels, genk.nRingChannels_rcp32);
}

// Runs a kernel body, a function template whose first parameter is its GIN backend mask. generate.py compiles each
// kernel twice: with the GIN path, and without it (NCCL_GENK_KERNEL_LSA) for communicators whose ranks all reach
// each other with load/store. The host launches the one that matches the communicator.
#if defined(NCCL_OS_WINDOWS) || defined(NCCL_GENK_KERNEL_LSA)
#define NCCL_GENK_RUN_BODY(body, args, ...) body<0, __VA_ARGS__>(args)
#else
#define NCCL_GENK_RUN_BODY(body, args, ...) body<ncclGenkGinBackendMask, __VA_ARGS__>(args)
#endif

namespace {
struct ncclGenkArgsHandler : ncclSymkWorkArgsHandler {
  __device__ ncclGenkArgsHandler(ncclGenkDevWorkArgs const* args)
    : ncclSymkWorkArgsHandler(args->kcomm.devComm, ncclSymkGetWorkRange(args),
                              ncclSymkGetWorks(args, args->nMaxChannels)) {}
};
} // namespace

// LL128 kernels with a second body for misaligned buffers.
//
// The Flow code that is fast on buffers that are not 16-byte aligned slows some LL128 kernels down on aligned
// buffers when it is inlined into them, although the aligned path itself is the same source. Such a kernel is
// split. Its path for aligned buffers is built with ncclGenkFlowOpsAligned, which leaves that code out, and stays
// inlined in the kernel. Every other launch runs a second body with the general code, a function the kernel calls
// once.
//
// The split costs a test per launch and a second body per kernel, and a kernel that does not need it is faster
// without it. The members below say which kernels are split, by element type: those where the general code,
// inlined, measured slower than the previous code on aligned buffers. Broadcast is always split and AllGather
// never.
template <typename T>
struct ncclGenkLL128Split {
  static constexpr bool AllReduceRing = sizeof(T) >= 4 && !std::is_same<T, float>::value;
  static constexpr bool AllReduceTree = sizeof(T) > 2;
  static constexpr bool Reduce = sizeof(T) > 1;
  static constexpr bool ReduceScatter = sizeof(T) > 1;
};

// True when every work of this block has 16-byte aligned buffers. The kernels cut a work at multiples of 16
// elements, so every piece is then aligned as well, whatever the size of the work. A collective that places each
// rank's piece at a multiple of the work's byte count (ReduceScatter) sets PerRankPieces: the byte count has to be
// a multiple of 16 too.
template <typename T, bool PerRankPieces>
__device__ __forceinline__ bool ncclGenkLL128BuffersAligned(ncclGenkDevWorkArgs const* args) {
  ncclGenkArgsHandler handler{args};
  uintptr_t bits = 0;
  handler.forEachWork<T>([&] __device__(int /*block*/, int /*nBlocks*/, size_t /*nElts*/, size_t nAllElts,
                                        ncclSymPtr<T> input, ncclSymPtr<T> output, uint64_t /*redOpArg*/) {
    bits |= reinterpret_cast<uintptr_t>(input.localPtr()) | reinterpret_cast<uintptr_t>(output.localPtr());
    if NCCL_IF_CONSTEXPR (PerRankPieces) bits |= (uintptr_t)(nAllElts * sizeof(T));
  });
  return bits % 16 == 0;
}

#endif // NCCL_DEVICE_GENERAL_GENK_H_
