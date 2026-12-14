/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#include "sym_kernels.h"
#include "kernel.cuh"
#include "genk.cuh"

template <unsigned GinMask, ncclFlowProtocol Protocol, bool EnableProfiler, typename FlowOps = ncclGenkFlowOps>
__device__ __forceinline__ void ncclGenkRun_Broadcast_Ring_Body(ncclGenkDevWorkArgs const* args) {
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
  int const minChunkElts = args->minChunkPayloadBytes;
  constexpr int maxChunkElts = ProtocolTraits::RingChunkPayloadBytes;
  using DirectSend = typename ProtocolTraits::DirectSend;
  using DirectRecv = typename ProtocolTraits::DirectRecv;
  FuncCopy<uint8_t> copyOp;

  handler.forEachWorkWithRoot<uint8_t>([&] __device__(int root, int block, int nBlocks, size_t nElts,
                                                      size_t /*nAllElts*/, ncclSymPtr<uint8_t> input,
                                                      ncclSymPtr<uint8_t> output, uint64_t /*redOpArg*/) {
    uint8_t* const localIn = input.localPtr();
    ncclFlowNullPtrFn<uint8_t> nullPtr;
    bool const direct = ProtocolTraits::SupportsDirect && output.window != nullptr;
    bool const sendLsa = nRanks > 1 && ncclDevCommCanGetPeerPointer(comm, ring.next);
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
      uint8_t* const src = world.rank == root ? localIn + loopOffset : nullptr;
      ncclSymPtr<uint8_t> const directOutput = output + loopOffset;
      uint8_t* const dst = directOutput.localPtr();
      bool inPlace = (src == dst);

      // The root injects, its ring predecessor terminates, and every other rank forwards.
      if (nRanks == 1) {
        if (!inPlace) {
          flow.process(
            ncclFlowNoSend{}, ncclFlowNoRecv{}, input + loopOffset, directOutput,
            [=] __device__(int) -> uint8_t* { return src; }, 1, [=] __device__(int) -> uint8_t* { return dst; }, 1,
            copyOp, elts);
        }
      } else if (world.rank == root) {
        int const nLocalDsts = !inPlace;
        int const nDirectDsts = direct && sendLsa;
        uint8_t* const peerDst = nDirectDsts != 0 ? directOutput.peerPtr(ring.next) : nullptr;
        flow.process(
          DirectSend{direct}, ncclFlowNoRecv{}, input + loopOffset, directOutput,
          [=] __device__(int) -> uint8_t* { return src; }, 1,
          [=] __device__(int i) -> uint8_t* { return i < nLocalDsts ? dst : peerDst; }, nLocalDsts + nDirectDsts,
          copyOp, elts);
      } else if (ring.next == root) {
        bool const directRecv = direct;
        flow.process(
          ncclFlowNoSend{}, DirectRecv{direct}, input + loopOffset, directOutput, nullPtr, 0,
          [=] __device__(int) -> uint8_t* { return dst; }, !directRecv, copyOp, elts);
      } else {
        bool const directRecv = direct;
        bool const directSend = direct && sendLsa;
        uint8_t* const peerDst = directSend ? directOutput.peerPtr(ring.next) : nullptr;
        flow.process(
          DirectSend{direct}, DirectRecv{direct}, input + loopOffset, directOutput,
          [=] __device__(int) -> uint8_t* { return dst; }, directRecv,
          [=] __device__(int i) -> uint8_t* { return !directRecv && i == 0 ? dst : peerDst; }, !directRecv + directSend,
          copyOp, elts);
      }
    }
  });

  flow.close();
}

template <ncclFlowProtocol Protocol, bool EnableProfiler, typename FlowOps = ncclGenkFlowOps>
__device__ __forceinline__ void ncclGenkRun_Broadcast_Ring_Flow(ncclGenkDevWorkArgs const* args) {
  NCCL_GENK_RUN_BODY(ncclGenkRun_Broadcast_Ring_Body, args, Protocol, EnableProfiler, FlowOps);
}

template <bool EnableProfiler>
__device__ __forceinline__ void ncclGenkRun_Broadcast_Ring_Simple(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_Broadcast_Ring_Flow<ncclFlowProtocolSimple, EnableProfiler, ncclGenkFlowOpsExact>(args);
}

template <bool EnableProfiler>
__device__ __forceinline__ void ncclGenkRun_Broadcast_Ring_LL(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_Broadcast_Ring_Flow<ncclFlowProtocolLL, EnableProfiler>(args);
}

// Every launch with a buffer that is not 16-byte aligned; see ncclGenkLL128Split.
template <bool EnableProfiler>
__device__ __noinline__ void ncclGenkRunMisaligned_Broadcast_Ring_LL128(ncclGenkDevWorkArgs const* args) {
  ncclGenkRun_Broadcast_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, ncclGenkFlowOps>(args);
}

template <bool EnableProfiler>
__device__ __forceinline__ void ncclGenkRun_Broadcast_Ring_LL128(ncclGenkDevWorkArgs const* args) {
  if (!ncclGenkLL128BuffersAligned<uint8_t, /*PerRankPieces=*/false>(args)) {
    ncclGenkRunMisaligned_Broadcast_Ring_LL128<EnableProfiler>(args);
    return;
  }
  ncclGenkRun_Broadcast_Ring_Flow<ncclFlowProtocolLL128, EnableProfiler, ncclGenkFlowOpsAligned>(args);
}
