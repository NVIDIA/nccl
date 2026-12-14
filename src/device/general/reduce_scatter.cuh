/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "kernel.cuh"
#include "genk.cuh"

template <unsigned GinMask, ncclFlowProtocol Protocol, bool EnableProfiler, template <typename> typename Red,
          typename T, typename FlowOps = ncclGenkFlowOps>
__device__ __forceinline__ void ncclGenkRun_ReduceScatter_Ring_Body(ncclGenkDevWorkArgs const* args) {
  using ProtocolTraits = ncclGenkProtocolTraits<Protocol>;
  ncclGenkArgsHandler handler{args};
  ncclDevComm const& comm = handler.comm;
  ncclTeam const world = ncclTeamWorld(comm);
  int const nRanks = world.nRanks;
  int const channelId = blockIdx.x;
  ncclGenkRing const& ring = args->kcomm.rings[ncclGenkRingIndex(args->kcomm, channelId)];
  int const* ringRanks = ring.userRanks;
  assert(ringRanks != nullptr && ringRanks[0] == world.rank);

  constexpr int maxPeers = 1;
  int const nPeers = nRanks == 1 ? 0 : 1;
  int const sendPeers[maxPeers] = {ring.next};
  int const recvPeers[maxPeers] = {ring.prev};
  constexpr int nSlicesPerChunk = ProtocolTraits::SlicesPerRingChunk;
  constexpr int signalWarpsPerPart = ncclFlowGetSignalWarpsPerPart(Protocol);
  int const nWorkerWarps = blockDim.x / WARP_SIZE - signalWarpsPerPart;
  __shared__ ncclFlowShmem flowShmem;
  auto const flowConfig = ncclGenkRingConfig<Protocol>(args->kcomm, channelId, ncclGenkGinMaskTag<GinMask>{});
  ncclFlowProcessor<GinMask, nSlicesPerChunk, maxPeers, Protocol, FlowOps> flow(
    FlowOps{}, comm, flowConfig, sendPeers, nPeers, recvPeers, nPeers, channelId, nWorkerWarps, flowShmem);
  int const minChunkElts = args->minChunkPayloadBytes / sizeof(T);
  constexpr int maxChunkElts = ProtocolTraits::RingChunkPayloadBytes / sizeof(T);

  static_assert((uint64_t)ncclSymkMaxBlocks * maxChunkElts <= 0xffffffffull,
                "ncclGenkDivUpBlocksInLoop divides 32-bit values");
  handler.forEachWork<T>([&] __device__(int block, int nBlocks, size_t nElts, size_t nAllElts, ncclSymPtr<T> input,
                                        ncclSymPtr<T> output, uint64_t redOpArg) {
    Red<T> red(redOpArg);
    T* const localIn = input.localPtr();
    T* const localOut = output.localPtr();
    ncclFlowNullPtrFn<T> nullPtr;
    size_t gridOffset = 0;

    while (gridOffset < nElts) {
      // Rebalance the final revolution across CTAs instead of leaving full
      // chunks followed by partial or empty chunks.
      size_t const remainingElts = nElts - gridOffset;
      size_t chunkElts = alignUp(ncclGenkDivUpBlocksInLoop<Protocol>(remainingElts, nBlocks, maxChunkElts), 16);
      if (chunkElts < minChunkElts) chunkElts = minChunkElts;
      if (chunkElts > maxChunkElts) chunkElts = maxChunkElts;
      size_t const loopOffset = gridOffset + block * chunkElts;
      if (loopOffset >= nElts) return;
      size_t const elts = min(chunkElts, nElts - loopOffset);
      size_t segOffset = ringRanks[nRanks - 1] * nAllElts + loopOffset;
      ncclSymPtr<T> sourceInput = input + segOffset;
      T* src = localIn + segOffset;

      if (nRanks == 1) {
        flow.process(
          ncclFlowNoSend{}, ncclFlowNoRecv{}, sourceInput, output + loopOffset,
          [=] __device__(int) -> T* { return src; }, 1, [=] __device__(int) -> T* { return localOut + loopOffset; }, 1,
          red, elts);
        gridOffset += nBlocks * chunkElts;
        continue;
      }

      // Start the reduction of the segment owned by the previous rank in the ring.
      flow.process(
        ncclFlowSend{}, ncclFlowNoRecv{}, sourceInput, output + loopOffset, [=] __device__(int) -> T* { return src; },
        1, nullPtr, 0, red, elts);

      // Reduce every in-flight segment with this rank's corresponding input and forward it.
      for (int step = 2; step < nRanks; step++) {
        segOffset = ringRanks[nRanks - step] * nAllElts + loopOffset;
        sourceInput = input + segOffset;
        src = localIn + segOffset;
        flow.process(
          ncclFlowSend{}, ncclFlowRecv{}, sourceInput, output + loopOffset, [=] __device__(int) -> T* { return src; },
          1, nullPtr, 0, red, elts);
      }

      // Finish the segment owned by this rank and write it in recv-buffer order.
      segOffset = ringRanks[0] * nAllElts + loopOffset;
      sourceInput = input + segOffset;
      src = localIn + segOffset;
      flow.process(
        ncclFlowNoSend{}, ncclFlowRecv{}, sourceInput, output + loopOffset, [=] __device__(int) -> T* { return src; },
        1, [=] __device__(int) -> T* { return localOut + loopOffset; }, 1, red, elts);

      gridOffset += nBlocks * chunkElts;
    }
  });

  flow.close();
}

template <ncclFlowProtocol Protocol, bool EnableProfiler, template <typename> typename Red, typename T,
          typename FlowOps = ncclGenkFlowOps>
__device__ __forceinline__ void ncclGenkRun_ReduceScatter_Ring_Flow(ncclGenkDevWorkArgs const* args) {
  NCCL_GENK_RUN_BODY(ncclGenkRun_ReduceScatter_Ring_Body, args, Protocol, EnableProfiler, Red, T, FlowOps);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_ReduceScatter_Ring_Simple(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_ReduceScatter_Ring_Flow<ncclFlowProtocolSimple, EnableProfiler, Red, T, ncclGenkFlowOpsExact>(args);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_ReduceScatter_Ring_LL(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_ReduceScatter_Ring_Flow<ncclFlowProtocolLL, EnableProfiler, Red, T>(args);
}

// Every launch with a buffer that is not 16-byte aligned; see ncclGenkLL128Split.
template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __noinline__ void ncclGenkRunMisaligned_ReduceScatter_Ring_LL128(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_ReduceScatter_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, Red, T, ncclGenkFlowOps>(args);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_ReduceScatter_Ring_LL128(ncclGenkDevWorkArgs const* args) {
  if NCCL_IF_CONSTEXPR (ncclGenkLL128Split<T>::ReduceScatter) {
    if (!ncclGenkLL128BuffersAligned<T, /*PerRankPieces=*/true>(args)) {
      ncclGenkRunMisaligned_ReduceScatter_Ring_LL128<EnableProfiler, Red, T>(args);
      return;
    }
    ncclGenkRun_ReduceScatter_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, Red, T, ncclGenkFlowOpsAligned>(args);
  } else {
    ncclGenkRun_ReduceScatter_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, Red, T, ncclGenkFlowOps>(args);
  }
}
