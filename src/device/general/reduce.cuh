/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#include "sym_kernels.h"
#include "kernel.cuh"
#include "genk.cuh"

template <unsigned GinMask, ncclFlowProtocol Protocol, bool EnableProfiler, template <typename> typename Red,
          typename T, typename FlowOps = ncclGenkFlowOps>
__device__ __forceinline__ void ncclGenkRun_Reduce_Ring_Body(ncclGenkDevWorkArgs const* args) {
  using ProtocolTraits = ncclGenkProtocolTraits<Protocol>;
  ncclGenkArgsHandler handler{args};
  ncclDevComm const& comm = handler.comm;
  ncclTeam const world = ncclTeamWorld(comm);
  int const nRanks = world.nRanks;
  int const channelId = blockIdx.x;
  ncclGenkRing const& ring = args->kcomm.rings[ncclGenkRingIndex(channelId, args->kcomm.nRingChannels)];

  // Keep both directions available because fused works may use different roots.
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
  flow.setSimpleTwoSliceMinBytes(ncclGenkRingChainTwoSliceMinBytes);
  int const minChunkElts = args->minChunkPayloadBytes / sizeof(T);
  constexpr int maxChunkElts = ProtocolTraits::RingChunkPayloadBytes / sizeof(T);

  handler.forEachWorkWithRoot<T>([&] __device__(int root, int block, int nBlocks, size_t nElts, size_t /*nAllElts*/,
                                                ncclSymPtr<T> input, ncclSymPtr<T> output, uint64_t redOpArg) {
    Red<T> red(redOpArg);
    T* const localIn = input.localPtr();
    T* const localOut = output.localPtr();
    ncclFlowNullPtrFn<T> nullPtr;
    bool const commIsLsa = (comm.ginContextCount == 0 || comm.lsaSize == comm.nRanks);
    // Size the chunks evenly over all rounds instead of leaving a thin last round.
    size_t chunkElts;
    if (nBlocks == 1) {
      chunkElts = alignUp(nElts, 16);
    } else if (!commIsLsa) {
      chunkElts = alignUp(divUp(nElts, (size_t)nBlocks), 16);
    } else {
      size_t const maxRoundElts = (size_t)nBlocks * maxChunkElts;
      if (nElts <= maxRoundElts) {
        chunkElts = alignUp(divUp(nElts, (size_t)nBlocks), 16);
      } else {
        size_t const nRounds = divUp(nElts, maxRoundElts);
        chunkElts = alignUp(divUp(nElts, (size_t)nBlocks * nRounds), 16);
      }
    }
    if (chunkElts < minChunkElts) chunkElts = minChunkElts;
    if (chunkElts > maxChunkElts) chunkElts = maxChunkElts;

    for (size_t loopOffset = block * chunkElts; loopOffset < nElts; loopOffset += nBlocks * chunkElts) {
      size_t const elts = min(chunkElts, nElts - loopOffset);
      T* const src = localIn + loopOffset;
      T* const dst = world.rank == root ? localOut + loopOffset : nullptr;

      // The root's ring successor injects, the root terminates, and every other rank reduces and forwards.
      if (nRanks == 1) {
        flow.process(
          ncclFlowNoSend{}, ncclFlowNoRecv{}, input + loopOffset, output + loopOffset,
          [=] __device__(int) -> T* { return src; }, 1, [=] __device__(int) -> T* { return dst; }, 1, red, elts);
      } else if (ring.prev == root) {
        flow.process(
          ncclFlowSend{}, ncclFlowNoRecv{}, input + loopOffset, output + loopOffset,
          [=] __device__(int) -> T* { return src; }, 1, nullPtr, 0, red, elts);
      } else if (world.rank == root) {
        flow.process(
          ncclFlowNoSend{}, ncclFlowRecv{}, input + loopOffset, output + loopOffset,
          [=] __device__(int) -> T* { return src; }, 1, [=] __device__(int) -> T* { return dst; }, 1, red, elts);
      } else {
        flow.process(
          ncclFlowSend{}, ncclFlowRecv{}, input + loopOffset, output + loopOffset,
          [=] __device__(int) -> T* { return src; }, 1, nullPtr, 0, red, elts);
      }
    }
  });

  flow.close();
}

template <ncclFlowProtocol Protocol, bool EnableProfiler, template <typename> typename Red, typename T,
          typename FlowOps = ncclGenkFlowOps>
__device__ __forceinline__ void ncclGenkRun_Reduce_Ring_Flow(ncclGenkDevWorkArgs const* args) {
  NCCL_GENK_RUN_BODY(ncclGenkRun_Reduce_Ring_Body, args, Protocol, EnableProfiler, Red, T, FlowOps);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_Reduce_Ring_Simple(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_Reduce_Ring_Flow<ncclFlowProtocolSimple, EnableProfiler, Red, T, ncclGenkFlowOpsExact>(args);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_Reduce_Ring_LL(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_Reduce_Ring_Flow<ncclFlowProtocolLL, EnableProfiler, Red, T>(args);
}

// Every launch with a buffer that is not 16-byte aligned; see ncclGenkLL128Split.
template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __noinline__ void ncclGenkRunMisaligned_Reduce_Ring_LL128(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_Reduce_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, Red, T, ncclGenkFlowOps>(args);
}

template <bool EnableProfiler, template <typename> typename Red, typename T>
__device__ __forceinline__ void ncclGenkRun_Reduce_Ring_LL128(ncclGenkDevWorkArgs const* args) {
  if NCCL_IF_CONSTEXPR (ncclGenkLL128Split<T>::Reduce) {
    if (!ncclGenkLL128BuffersAligned<T, /*PerRankPieces=*/false>(args)) {
      ncclGenkRunMisaligned_Reduce_Ring_LL128<EnableProfiler, Red, T>(args);
      return;
    }
    ncclGenkRun_Reduce_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, Red, T, ncclGenkFlowOpsAligned>(args);
  } else {
    ncclGenkRun_Reduce_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, Red, T, ncclGenkFlowOps>(args);
  }
}
