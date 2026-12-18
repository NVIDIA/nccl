/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "kernel.cuh"
#include "symk.cuh"

#if CUDART_VERSION >= 13030 && __CUDA_ARCH__ >= 1000
#include "tma.cuh"

// Maps MC-team ranks to their contiguous rank slices and identifies the UC peer team.
struct ncclSymkCftTeams {
  ncclTeam mcTeam;
  ncclTeam ucTeam;

  NCCL_DEVICE_INLINE ncclSymkCftTeams(ncclDevComm const& comm)
    : mcTeam(ncclTeamCftMultimem(comm)), ucTeam(ncclTeamCft(comm, NCCL_CFT_TEAM_HIER_MULTIMEM)) {}

  NCCL_DEVICE_INLINE size_t recvByteOffset(int ucRank, int mcRank, size_t count, size_t byteOffset) const {
    return size_t(ucRank * mcTeam.nRanks + mcRank) * count + byteOffset;
  }
};

// Counter storage follows the receive payload; counted CFT requires every counter to be 256-byte aligned.
struct ncclSymkCftCounterLayout {
  size_t baseOffset;
  size_t railCount;

  NCCL_DEVICE_INLINE ncclSymkCftCounterLayout(size_t outputEndOffset, size_t railCount)
    : baseOffset(nccl::utility::alignUp(outputEndOffset, ncclSymkAllGatherCftCounterAlign)), railCount(railCount) {}

  NCCL_DEVICE_INLINE size_t sliceOffset(size_t chunkIndex, size_t sourceRail) const {
    return baseOffset + (chunkIndex * railCount + sourceRail) * ncclSymkAllGatherCftCounterAlign;
  }
};

template <typename CftCoop>
static NCCL_DEVICE_INLINE void ncclSymkCftPutUcPeers(
  ncclCft<CftCoop>& ucCft, ncclCoopThread coop, ncclSymkCftTeams const& teams, ncclWindow_t recvwin, size_t recvOffset,
  size_t counterOffset, ncclDevComm const& comm, void* smemBuffer, uint32_t bytes, bool counted, size_t& ucTxBytes) {
  int step = 1;
  while (step < teams.ucTeam.nRanks) {
    if (ucTxBytes != 0 && bytes > ncclSymkAllGatherCftMBarrierMaxBytes - ucTxBytes) {
      ucCft.flush(coop);
      ucTxBytes = 0;
    }
    const size_t availableBytes = ncclSymkAllGatherCftMBarrierMaxBytes - ucTxBytes;
    const int batchPeers = min(teams.ucTeam.nRanks - step, int(availableBytes / bytes));

    // Visit every other same-position GPU in ring order and batch puts within one mbarrier phase.
    for (int peerIndex = 0; peerIndex < batchPeers; peerIndex++) {
      int peer = teams.ucTeam.rank + step + peerIndex;
      if (peer >= teams.ucTeam.nRanks) peer -= teams.ucTeam.nRanks;
      ncclCftLeId leId;
      size_t leOffset;
      ncclGetCftLeInfo(recvwin, recvOffset, peer, teams.ucTeam, comm, &leId, &leOffset);
      if (counted) {
        size_t counterLeOffset;
        ncclGetCftLeInfo(recvwin, counterOffset, peer, teams.ucTeam, comm, &leId, &counterLeOffset);
        ucCft.putCounted(coop, leId, leOffset, counterLeOffset, smemBuffer, bytes);
      } else {
        ucCft.put(coop, leId, leOffset, smemBuffer, bytes);
      }
    }
    ucCft.submit(coop);
    ucTxBytes += size_t(batchPeers) * bytes;
    step += batchPeers;
  }
}

template <bool EnableProfiler>
__device__ __forceinline__ void ncclSymkRun_AllGather_RailA2A_Cft(ncclSymkDevWorkArgs const* args) {
  ncclCoopCta ctaCoop;
  ncclSymkArgsHandler handler{args};
  ncclDevComm const& devComm = handler.comm;
  ncclSymkCftTeams teams(devComm);
  ncclCftBarrierSession<ncclCoopCta> cftBarrier{ctaCoop, devComm, blockIdx.x};
  cftBarrier.sync(ctaCoop, cuda::memory_order_acquire, ncclMemProxyType::Generic, ncclMemProxyType::Generic);
  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);

  extern __shared__ __align__(16) uint4 ctaSmem[];
  __shared__ ncclCftSmem mcCftSmem;
  __shared__ ncclCftSmem ucCftSmem;
  __shared__ ncclTmaSmem copyState[ncclSymkAllGatherCftHierBufferCount];

  handler.forEachWork<uint8_t>([&] __device__(int block, int nBlocks, size_t count, size_t nAllBytes,
                                              ncclSymPtr<uint8_t> input, ncclSymPtr<uint8_t> output,
                                              uint64_t /*redOpArg*/) {
    const bool hasMcPeers = teams.mcTeam.nRanks != 1;
    const bool hasUcPeers = teams.ucTeam.nRanks != 1;
    const int bufferCount =
      hasMcPeers && hasUcPeers ? ncclSymkAllGatherCftHierBufferCount : ncclSymkAllGatherCftHierBufferCount / 2;
    const size_t chunkBytes = ncclSymkAllGatherCftHierSmemBytes / bufferCount;
    const size_t chunkCount = divUp(count, chunkBytes);
    static_assert(ncclSymkMcPerRankOffsetBytes % (2 * ncclSymkAllGatherCftChunkBytes) == 0);
    const size_t fullChunkCount = count / chunkBytes;
    const uint32_t mcRank = teams.mcTeam.rank;
    // Rotate by MC-team rank with pattern 0 1 3 2 4 5 7 6 to diversify addresses.
    const uint32_t startOffsetMultiplier = mcRank ^ ((mcRank >> 1) & 1);
    const size_t startChunk = fullChunkCount != 0 ? size_t(startOffsetMultiplier) *
                                                      (ncclSymkMcPerRankOffsetBytes / chunkBytes) % fullChunkCount :
                                                    0;
    // Spread MC accesses as in bcastMultimem. UC peers share the MC-team rank and therefore the counter order.
    // Rotate only full chunks so the partial tail retains its byte count and CTA assignment.
    const auto chunkIndex = [=] __device__(size_t chunk) {
      if (chunk < fullChunkCount) {
        chunk += startChunk;
        if (chunk >= fullChunkCount) chunk -= fullChunkCount;
      }
      return chunk;
    };
    const size_t outputEndOffset = output.offset + size_t(devComm.nRanks) * nAllBytes;
    const size_t ucRailCount = teams.ucTeam.nRanks;
    const ncclSymkCftCounterLayout counters(outputEndOffset, ucRailCount);
    uint8_t* send = input.localPtr();
    uint8_t* recv = output.localPtr();
    uint8_t* recvWindowBase = (uint8_t*)ncclGetLocalPointer(output.window, 0);
    const bool inPlace = send == recv + teams.recvByteOffset(teams.ucTeam.rank, teams.mcTeam.rank, nAllBytes, 0);

    if (hasMcPeers && hasUcPeers) {
      // Each source slice has its own completion counter.
      if (ctaCoop.thread_rank() == 0) {
        for (size_t chunk = block; chunk < chunkCount; chunk += nBlocks) {
          for (size_t rail = 0; rail < ucRailCount; rail++) {
            *reinterpret_cast<uint64_t*>(recvWindowBase + counters.sliceOffset(chunkIndex(chunk), rail)) = 0;
          }
        }
      }
      cftBarrier.sync(ctaCoop, cuda::memory_order_release, ncclMemProxyType::Generic, ncclMemProxyType::Fabric);
    }

    uint8_t* smemBuffer[ncclSymkAllGatherCftHierBufferCount];
    // Single-stage paths reuse the full SMEM allocation for their two active buffers.
    for (int slot = 0; slot < ncclSymkAllGatherCftHierBufferCount; slot++) {
      smemBuffer[slot] = reinterpret_cast<uint8_t*>(ctaSmem) + (slot % bufferCount) * chunkBytes;
    }
    const size_t ucChunkCount = chunkCount <= block ? 0 : divUp(chunkCount - block, size_t(nBlocks));
    const bool isUcIssuer = ctaCoop.thread_rank() == 0;
    const bool isMcIssuer = ctaCoop.thread_rank() == (hasUcPeers ? WARP_SIZE : 0);

    if (isUcIssuer && hasUcPeers) {
      ncclCoopThread threadCoop;
      ncclCft<ncclCoopThread> ucCft{threadCoop, ucCftSmem};
      ncclTmaInit(threadCoop, copyState[0]);
      ncclTmaInit(threadCoop, copyState[1]);

      size_t ucTxBytes = 0;
      size_t ucCpCount = 0;
      size_t ucTxCount = 0;
      int ucSlot = 0;

      // Load the next local chunk while sending the previous one to the UC peers, then wait before rotating slots 0-1.
      while (ucTxCount < ucChunkCount) {
        if (ucCpCount < ucChunkCount) {
          const size_t ucCpChunk = chunkIndex(block + ucCpCount * nBlocks);
          const size_t ucCpByteOffset = ucCpChunk * chunkBytes;
          const uint32_t ucCpBytes = uint32_t(min(count - ucCpByteOffset, chunkBytes));
          ncclTmaLoadAsync(threadCoop, copyState[ucSlot], smemBuffer[ucSlot], send + ucCpByteOffset, ucCpBytes);
        }

        if (ucTxCount < ucCpCount) {
          const size_t ucTxChunk = chunkIndex(block + ucTxCount * nBlocks);
          const size_t ucByteOffset = ucTxChunk * chunkBytes;
          const uint32_t ucBytes = uint32_t(min(count - ucByteOffset, chunkBytes));
          const size_t recvByteOffset =
            teams.recvByteOffset(teams.ucTeam.rank, teams.mcTeam.rank, nAllBytes, ucByteOffset);

          if (!inPlace) {
            ncclTmaStoreAsync(threadCoop, recv + recvByteOffset, smemBuffer[ucSlot ^ 1], ucBytes);
          }
          const size_t counterOffset = counters.sliceOffset(ucTxChunk, teams.ucTeam.rank);
          ncclSymkCftPutUcPeers(ucCft, threadCoop, teams, output.window, output.offset + recvByteOffset, counterOffset,
                                devComm, smemBuffer[ucSlot ^ 1], ucBytes, hasMcPeers, ucTxBytes);
          if (hasMcPeers) {
            // Count the local slice after its TMA store completes, or after its input read for in-place calls.
            if (!inPlace) cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>());
            uint64_t* counter = reinterpret_cast<uint64_t*>(recvWindowBase + counterOffset);
            cuda::atomic_ref<uint64_t, cuda::thread_scope_system> receivedBytes{*counter};
            receivedBytes.fetch_add(ucBytes, cuda::memory_order_release);
          }
          ucCft.flushSmem(threadCoop);
          if (!hasMcPeers && !inPlace) ncclTmaStoreWait(threadCoop);
          ucTxCount++;
        }
        if (ucCpCount < ucChunkCount) {
          ncclTmaLoadWait(threadCoop, copyState[ucSlot]);
          ucCpCount++;
          ucSlot ^= 1;
        }
      }

      if (ucTxBytes != 0) ucCft.flush(threadCoop);
      ncclTmaFinalize(threadCoop, copyState[0]);
      ncclTmaFinalize(threadCoop, copyState[1]);
    }

    if (isMcIssuer && hasMcPeers) {
      ncclCoopThread threadCoop;
      ncclCft<ncclCoopThread> mcCft{threadCoop, mcCftSmem};
      ncclTmaInit(threadCoop, copyState[2]);
      ncclTmaInit(threadCoop, copyState[3]);

      size_t mcTxBytes = 0;
      const size_t mcRailCount = ucRailCount;
      const size_t mcItemCount = ucChunkCount * mcRailCount;
      size_t mcCpCount = 0;
      size_t mcTxCount = 0;
      int mcSlot = 2;

      // Poll the next source slice and send the previous one even if the next slice has not arrived.
      while (mcTxCount < mcItemCount) {
        bool mcLoadIssued = false;
        if (mcCpCount < mcItemCount) {
          const size_t mcCpChunk = chunkIndex(block + (mcCpCount / mcRailCount) * nBlocks);
          int mcCpRank = teams.ucTeam.rank + mcCpCount % mcRailCount;
          if (mcCpRank >= ucRailCount) mcCpRank -= ucRailCount;
          const size_t mcCpByteOffset = mcCpChunk * chunkBytes;
          const uint32_t mcCpBytes = uint32_t(min(count - mcCpByteOffset, chunkBytes));
          if (hasUcPeers) {
            uint64_t* counter = reinterpret_cast<uint64_t*>(recvWindowBase + counters.sliceOffset(mcCpChunk, mcCpRank));
            if (mcCft.waitCounted(threadCoop, cuda::memory_order_acquire, ncclMemProxyType::Generic, counter, mcCpBytes,
                                  /*timeoutCycles=*/uint64_t(0)) == ncclSuccess) {
              // Acquire the release add when the slice was produced by the local issuer.
              cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
              const size_t recvByteOffset =
                teams.recvByteOffset(mcCpRank, teams.mcTeam.rank, nAllBytes, mcCpByteOffset);
              ncclTmaLoadAsync(threadCoop, copyState[mcSlot], smemBuffer[mcSlot], recv + recvByteOffset, mcCpBytes);
              mcLoadIssued = true;
            }
          } else {
            ncclTmaLoadAsync(threadCoop, copyState[mcSlot], smemBuffer[mcSlot], send + mcCpByteOffset, mcCpBytes);
            mcLoadIssued = true;
          }
        }

        if (mcTxCount < mcCpCount) {
          const size_t mcTxChunk = chunkIndex(block + (mcTxCount / mcRailCount) * nBlocks);
          int mcTxRank = teams.ucTeam.rank + mcTxCount % mcRailCount;
          if (mcTxRank >= ucRailCount) mcTxRank -= ucRailCount;
          const size_t mcTxByteOffset = mcTxChunk * chunkBytes;
          const uint32_t mcTxBytesThisChunk = uint32_t(min(count - mcTxByteOffset, chunkBytes));
          const size_t mcTxRecvByteOffset =
            teams.recvByteOffset(mcTxRank, teams.mcTeam.rank, nAllBytes, mcTxByteOffset);
          ncclCftLeId leId;
          size_t leOffset;
          ncclGetMultimemLeInfo(output.window, output.offset + mcTxRecvByteOffset, devComm, &leId, &leOffset);
          mcCft.putMultimem(threadCoop, leId, leOffset, smemBuffer[mcSlot ^ 1], mcTxBytesThisChunk);
          mcCft.submit(threadCoop);
          mcTxBytes += mcTxBytesThisChunk;
        }

        if (mcTxCount < mcCpCount) {
          // A full MC flush both protects the mbarrier transaction limit and releases the current SMEM source.
          if ((ncclSymkAllGatherCftMBarrierMaxBytes - mcTxBytes) < chunkBytes) {
            mcCft.flush(threadCoop);
            mcTxBytes = 0;
          } else {
            mcCft.flushSmem(threadCoop);
          }
          mcTxCount++;
        }
        if (mcLoadIssued) {
          ncclTmaLoadWait(threadCoop, copyState[mcSlot]);
          mcCpCount++;
          mcSlot ^= 1;
        }
      }

      if (mcTxBytes != 0) mcCft.flush(threadCoop);
      ncclTmaFinalize(threadCoop, copyState[2]);
      ncclTmaFinalize(threadCoop, copyState[3]);
    }
  });

  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);
  cftBarrier.sync(ctaCoop, cuda::memory_order_release, ncclMemProxyType::Fabric, ncclMemProxyType::Generic);
}
#endif
