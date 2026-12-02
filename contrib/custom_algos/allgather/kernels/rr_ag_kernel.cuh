/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 *************************************************************************/

// rr_ag_kernel.cuh — RailRR_LsaSTMC
//
// Multi-domain (multi-rail) AllGather. Each rank puts its M elements directly
// to all K-1 rail peers over GIN (IB); data lands in its final output slot with
// no ring forwarding or staging buffers. Two optimisations:
//   1. Round-robin puts (chunk-outer, peer-inner): interleave chunk c to every
//      peer before chunk c+1, so all peers start receiving ~simultaneously.
//   2. Non-blocking broadcast: the broadcast warps mmStore self first, then poll
//      each peer's arrival signal and mmStore whatever chunk has landed, never
//      blocking on a peer that has not arrived yet.
//
// Warp layout (any blockDim, >= 2 warps): warp 0 issues the GIN puts; warps 1+
// multimem-store arrived data to the intra-domain (LSA) peers.
//
// Signal layout: one slot per peer per CTA (signalBase = blockIdx.x * (K-1)); a
// value of N means chunks 0..N-1 from that peer have landed (GIN preserves
// per-destination put ordering). Requires sm >= 90, an ncclDevComm with
// lsaMultimem + ginForceEnable, and ginSignalCount >= (K-1) * numCTAs. This is a
// multi-domain kernel: the host only launches it when K > 1.

#pragma once

#include <cstdio>
#include <cuda_runtime.h>
#include "nccl_device.h"
#include "kernel_common.cuh"

// Max rail peers (K-1) the per-thread tracking arrays hold. K-1 > kMaxPeers is
// rejected at launch rather than overrunning the stack arrays.
constexpr int kMaxPeers = 128;

// RailRR_LsaSTMC over one buffer, without the barriers, the GIN flush and the signal baselines, which the caller owns.
// Every CTA takes its share of the buffer.
//   inputSym    this rank's M input elements
//   outputSym   rank 0's block of the output; rank r's block starts r * M elements further on
//   signalBase  first of the K-1 consecutive signal slots this CTA owns
//   peerSigVal  [K-1] running consumed counts for those slots, advanced here by the chunks this buffer delivers. Only
//               the broadcast warps wait (the GIN warp sends directly and never forwards), so their copy counts every
//               arrival and consecutive calls stay in step.
// A caller with several buffers in one launch (e.g. the works of a batched launch) opens the barrier once, calls this
// once per buffer, then railRRLsaFinish(), persists the counts and closes the barrier: one barrier pair per launch
// instead of one per buffer.
template <typename T>
__device__ __forceinline__ void railRRLsaSlice(
    struct ncclDevComm const& devComm, ncclGin& gin,
    ncclSymPtr<T> inputSym, ncclSymPtr<T> outputSym, size_t M, size_t chunkElts, uint32_t signalBase,
    uint64_t* peerSigVal)
{
  ncclTeam rail  = ncclTeamRail(devComm);
  const int K           = rail.nRanks;
  const int nPeers      = K - 1;
  const int myWorldRank = ncclTeamWorld(devComm).rank;

  // This CTA's slice of the M elements (padded so the slices tile M).
  const size_t perCta  = (M + gridDim.x - 1) / gridDim.x;
  const size_t ctaOff  = (size_t)blockIdx.x * perCta;
  const size_t ctaM    = (ctaOff < M) ? min(perCta, M - ctaOff) : (size_t)0;
  const int    nChunks = (int)((ctaM + chunkElts - 1) / chunkElts);

  // Warp 0 is the GIN warp; warps 1+ are the broadcast warps.
  const int ginWarpThreads = WARP_SIZE;

  if (threadIdx.x < ginWarpThreads) {
    // ==== GIN warp: round-robin puts (chunk-outer, peer-inner) ====
    ncclCoopWarpSpan warps(0, 1, 0);
    ncclSymPtr<T> src = inputSym + ctaOff;
    ncclSymPtr<T> dst = outputSym + myWorldRank * M + ctaOff;

    for (size_t c = 0; c < nChunks; c++) {
      size_t chunkOff = c * chunkElts;
      size_t chunk    = min(chunkElts, ctaM - chunkOff);
      for (int p = 0; p < nPeers; p++) {
        int peerRailRank = (rail.rank + 1 + p) % K;
        gin.put(rail, peerRailRank,
                dst + chunkOff, src + chunkOff, chunk,
                ncclGin_StrongSignalInc{signalBase + p}, ncclGin_None{}, warps);
      }
    }

  } else {
    // ==== Broadcast warps: self first, then non-blocking poll-and-store ====
    ncclCoopWarpSpan warps(1, blockDim.x / WARP_SIZE - 1, 1);
    const int bcastTn = warps.num_threads();
    const int bcastT  = warps.thread_rank();

    T* localOut  = (T*)outputSym.localPtr();
    T* localSend = (T*)inputSym.localPtr();
    uintptr_t mmBase = reinterpret_cast<uintptr_t>(outputSym.lsaMultimemPtr(devComm));

    // Self first — always available, fills NVLink while peer data is still in
    // flight over IB.
    for (size_t offset = 0; offset < ctaM; ) {
      size_t chunk = min(ctaM - offset, chunkElts);
      mmStoreChunk(localSend + ctaOff + offset,
                   mmBase + ((size_t)myWorldRank * M + ctaOff + offset) * sizeof(T),
                   chunk, bcastTn, bcastT);
      offset += chunk;
    }

    // For each peer, track its world rank and how many of its chunks we've
    // stored; poll signals and store the next in-order chunk as it arrives.
    int peerWorldRank[kMaxPeers];
    int peerChunk[kMaxPeers];
    for (int p = 0; p < nPeers; p++) {
      int peerRailRank = (rail.rank - 1 - p + K) % K;
      peerWorldRank[p] = ncclTeamRankToWorld(devComm, rail, peerRailRank);
      peerChunk[p] = 0;
    }

    int remaining = nPeers * nChunks;
    while (remaining > 0) {
      for (int p = 0; p < nPeers; p++) {
        if (peerChunk[p] >= nChunks) continue;

        uint64_t needed = peerSigVal[p] + 1;
        uint64_t cur    = gin.readSignal(signalBase + p, 32);
        // Wraparound-safe "cur >= needed": the signal counter is cumulative
        // across launches and read as 32 bits.
        if (!nccl::utility::rollingLessEq(needed, cur, 32)) continue;

        peerSigVal[p] = needed;
        int wRank       = peerWorldRank[p];
        size_t chunkOff = (size_t)peerChunk[p] * chunkElts;
        size_t chunk    = min(chunkElts, ctaM - chunkOff);
        mmStoreChunk(localOut + wRank * M + ctaOff + chunkOff,
                     mmBase + ((size_t)wRank * M + ctaOff + chunkOff) * sizeof(T),
                     chunk, bcastTn, bcastT);

        peerChunk[p]++;
        remaining--;
      }
    }
  }
}

// Completes a run of railRRLsaSlice() calls: the GIN warp pushes its puts to the NIC. The broadcast warps already
// waited for every chunk inside the slices. Call once, after the last slice.
__device__ __forceinline__ void railRRLsaFinish(ncclGin& gin) {
  if (threadIdx.x < WARP_SIZE) {
    ncclCoopWarpSpan warps(0, 1, 0);
    gin.flush(warps);
  }
}

template <typename T>
__global__ void RailRR_LsaSTMC(
    ncclWindow_t sendwin, ncclWindow_t recvwin,
    size_t M, struct ncclDevComm devComm, size_t chunkElts)
{
  ncclCoopCta cta;
  const int nPeers = ncclTeamRail(devComm).nRanks - 1;

  // GIN context for this CTA (round-robined across the available contexts) and a
  // world-wide, CTA-granular barrier that brackets the exchange.
  // The sample drivers request at least one context per CTA. Keep an external
  // launch safe if its context hint is not honored: CTA-local queue state is
  // valid only while no two CTAs share a context.
  const ncclGinResourceSharingMode sharingMode =
      gridDim.x <= devComm.ginContextCount ? NCCL_GIN_RESOURCE_SHARING_CTA
                                           : NCCL_GIN_RESOURCE_SHARING_GPU;
  ncclGin gin(devComm, blockIdx.x % devComm.ginContextCount, sharingMode);
  ncclBarrierSession<ncclCoopCta> bar(
    cta, ncclTeamTagWorld(), gin, blockIdx.x, true);

  // Per-CTA signal slots [signalBase, signalBase + nPeers). Only the running
  // per-peer value is real state; the slot index (signalBase + p) and its shadow
  // pointer are pure functions of p, recomputed inline rather than cached.
  const uint32_t signalBase = (uint32_t)blockIdx.x * nPeers;
  uint64_t peerSigVal[kMaxPeers];
  for (int p = 0; p < nPeers; p++)
    peerSigVal[p] = *gin.getSignalShadowPtr(signalBase + p);

  bar.sync(cta, cuda::memory_order_acquire, ncclGinFenceLevel::None);
  railRRLsaSlice<T>(devComm, gin, ncclSymPtr<T>(sendwin, 0), ncclSymPtr<T>(recvwin, 0), M, chunkElts, signalBase,
                    peerSigVal);
  railRRLsaFinish(gin);   // push all puts to the NIC before the exit barrier

  // Persist consumed signal values so the next launch reads the right baseline.
  if (threadIdx.x == WARP_SIZE) {
    for (int p = 0; p < nPeers; p++)
      *gin.getSignalShadowPtr(signalBase + p) = peerSigVal[p];
  }

  bar.sync(cta, cuda::memory_order_release, ncclGinFenceLevel::None);
}

template <typename T>
void launchRailRR_LsaSTMC(int ctas, int threads, cudaStream_t s,
    ncclWindow_t sw, ncclWindow_t rw, size_t count,
    ncclDevComm dc, size_t chunkElts) {
  // Reject K-1 > kMaxPeers instead of overrunning the per-thread arrays. All
  // ranks share K, so they skip symmetrically (no partial launch, no hang).
  const int K = dc.nRanks / dc.lsaSize;  // rail ranks = #domains; ncclTeamRail(dc) is device-only
  if (K - 1 > kMaxPeers) {
    fprintf(stderr, "ERROR: RailRR K=%d exceeds kMaxPeers+1=%d; no kernel launched\n",
            K, kMaxPeers + 1);
    return;
  }
  RailRR_LsaSTMC<T><<<ctas, threads, 0, s>>>(
      sw, rw, count, dc, chunkElts);
}
