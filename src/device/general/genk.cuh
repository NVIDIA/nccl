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

template <ncclFlowProtocol Protocol>
struct ncclGenkProtocolTraits;

template <>
struct ncclGenkProtocolTraits<ncclFlowProtocolSimple> {
  static constexpr bool SupportsDirect = false; // Temporarily disabled until the synchronization is sorted out.
  using DirectSend = ncclFlowDirectSend;
  using DirectRecv = ncclFlowDirectRecv;
  static constexpr int SlicesPerRingChunk = ncclGenkRingSlicesPerChunk;
  static constexpr int RingFifoSlices = ncclGenkRingSimpleFifoSlices;
  static constexpr size_t RingChannelWireBytes = ncclGenkRingSimpleChannelSize;
  static constexpr size_t TreePairWireBytes = ncclGenkTreeSimplePairSize;
  static constexpr size_t RingChunkPayloadBytes = ncclGenkRingSimpleChannelSize / RingFifoSlices * SlicesPerRingChunk;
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
  static constexpr int SlicesPerRingChunk = 1;
  static constexpr int RingFifoSlices = ncclGenkRingLLFifoSlices;
  static constexpr size_t RingChannelWireBytes = ncclGenkRingLLChannelWireBytes;
  static constexpr size_t TreePairWireBytes = ncclGenkTreeLLPairWireBytes;
  static constexpr size_t RingChunkPayloadBytes = ncclGenkRingLLChunkPayloadBytes;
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
  static constexpr int SlicesPerRingChunk = 1;
  static constexpr int RingFifoSlices = ncclGenkRingLL128FifoSlices;
  static constexpr size_t RingChannelWireBytes = ncclGenkRingLL128ChannelWireBytes;
  static constexpr size_t TreePairWireBytes = ncclGenkTreeLL128PairWireBytes;
  static constexpr size_t RingChunkPayloadBytes = ncclGenkRingLL128ChunkPayloadBytes;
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

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE ncclFlowConfig<0> ncclGenkRingLsaConfig(ncclGenkDevComm const& genk) {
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
NCCL_DEVICE_INLINE ncclFlowConfig<0> ncclGenkTreeLsaConfig(ncclGenkDevComm const& genk) {
  using Traits = ncclGenkProtocolTraits<Protocol>;
  return {ncclGetResourceBuffer(genk.devComm, Traits::treeBuffer(genk)), ncclGenkTreeConnState(genk),
          Traits::TreePairWireBytes, ncclGenkTreeFifoSlices, ncclGenkTreeConnectionsPerPair};
}

#if !defined(NCCL_OS_WINDOWS)
template <ncclFlowProtocol Protocol, unsigned GinBackendMask>
NCCL_DEVICE_INLINE ncclFlowConfig<GinBackendMask> ncclGenkRingGinConfig(ncclGenkDevComm const& genk, int channelId) {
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
NCCL_DEVICE_INLINE ncclFlowConfig<GinBackendMask> ncclGenkTreeGinConfig(ncclGenkDevComm const& genk, int channelId) {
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

namespace {
struct ncclGenkArgsHandler : ncclSymkWorkArgsHandler {
  __device__ ncclGenkArgsHandler(ncclGenkDevWorkArgs const* args)
    : ncclSymkWorkArgsHandler(args->kcomm.devComm, ncclSymkGetWorkRange(args),
                              ncclSymkGetWorks(args, args->nMaxChannels)) {}
};
} // namespace

#endif // NCCL_DEVICE_GENERAL_GENK_H_
