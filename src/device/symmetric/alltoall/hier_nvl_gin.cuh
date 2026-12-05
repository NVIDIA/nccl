/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_SYMMETRIC_ALLTOALL_HIER_NVL_GIN_H_
#define NCCL_DEVICE_SYMMETRIC_ALLTOALL_HIER_NVL_GIN_H_

#include "common.cuh"

// Hierarchical (network) route: NVLink inside each domain, GIN over the rail, straight into the receive window. Rank (A,i) is
// NVLink domain A, domain rank i; the rail of i holds rank i of every domain. Only the source stages data.
//   stage 0  gather over NVLink the blocks of domain A for rail peer (B,i) into an outbox buffer; the GIN warp puts the
//            D slices of the buffer into the output of (B,i), the first D-1 with aggregated doorbells and the last with a
//            strong signal (which covers the earlier puts to that peer). One put when the chunk is a whole block.
//   stage 1  pull over NVLink the blocks of our own domain into the output
// Nothing is allocated for it: the staging is the rail outbox, the signals are the rail signals of ginSyncHandle (the same
// ones AllGather_RailRing keeps shadows for, so the shadows are advanced the same way).
// Rail signals of a CTA, indexed by rail rank r:
//   slot[r] on rank s   credit from r: its output is ready for the puts of s. Sent once per kernel, waited once before the
//                       first put to r.
//   slot[me] on rank me  nobody credits itself, so this slot is free to count the arriving put signals, (railRanks - 1)
//                       per chunk.
template <typename NvlTransport, bool EnableProfiler>
static NCCL_DEVICE_INLINE void ncclSymkA2ARunHierNvlGin(ncclSymkDevWorkArgs const* args, ncclSymkArgsHandler& handler) {
  using T = uint8_t;
  ncclCoopCta cta;
  ncclDevComm const& comm = handler.comm;
  ncclTeam world = ncclTeamWorld(comm);
  ncclTeam ginRailTeam = NvlTransport::ginRailTeam(comm);
  ncclTeam nvlDomainTeam = NvlTransport::nvlDomainTeam(comm);
  ncclGin gin{handler.comm, int(blockIdx.x % handler.comm.ginContextCount), ncclSymkA2AGinSharingMode(handler)};
  // L == 1 (GIN only): no NVLink peers, pull copies our own slice and issues no CFT gets
  int const L = nvlDomainTeam.nRanks;
  // The order in which the domain peers are pulled from.
  ncclSymkA2AOrdering const ordering{world, nvlDomainTeam, ncclTeamLsa(comm)};

  // The rail signals of this CTA (same stride as the other rail kernels, so the shadows stay consistent).
  ncclGinSignal_t const sig0 = handler.ginSyncHandle.railSignals + blockIdx.x * ncclTeamRail(comm).nRanks;
  uint64_t const dataBase = *gin.getSignalShadowPtr(sig0 + ginRailTeam.rank);
  uint64_t expected = 0;
  bool credited = false; // the GIN warp has waited for the credits (the first chunk covers every peer)

  // One GIN warp (stage 0); the others work. Each stage needs its two worker warps: the host always launches
  // ncclSymkMaxThreads / WARP_SIZE = 16 warps (sym_model.cc).
  int const nWarps = blockDim.x / 32;
  int const nWorkWarps = nWarps - 1;
  // Stage 0 reads L slices per rail peer. Stage 1 reads the L same-domain slices.
  int const stage0_work = L * (ginRailTeam.nRanks - 1);
  int const stage1_work = L;
  int stage0_nWorkWarps = __float2int_rn(__fdividef(nWorkWarps * stage0_work, stage0_work + stage1_work));
  stage0_nWorkWarps = max(2, min(stage0_nWorkWarps, nWorkWarps - 2));

  // 2 stage pipeline, one coop per stage.
  int const stage = threadIdx.x / 32 < 1 + stage0_nWorkWarps ? 0 : 1;
  ncclCoopWarpSpan coopStage{/*warp0=*/stage == 0 ? 0 : 1 + stage0_nWorkWarps,
                             /*nWarps=*/stage == 0 ? 1 + stage0_nWorkWarps : nWarps - 1 - stage0_nWorkWarps,
                             /*id=*/stage};
  // Stage 0 has a GIN warp and workers; stage 1 only workers.
  bool const roleIsWorker = stage == 1 || 32 <= coopStage.thread_rank();
  ncclCoopWarpSpan coopRole{/*warp0=*/stage == 0 ? (roleIsWorker ? 1 : 0) : 1 + stage0_nWorkWarps,
                            /*nWarps=*/stage == 1 ? nWarps - 1 - stage0_nWorkWarps :
                                                    (roleIsWorker ? stage0_nWorkWarps : 1),
                            /*id=*/2 + stage};

  // The credit: our output is free for the puts of every rail peer. No barrier, no waiting; the signal goes out at once.
  if (threadIdx.x < 32) {
    for (int p = threadIdx.x; p < ginRailTeam.nRanks; p += 32) {
      if (p != ginRailTeam.rank) gin.signal(ginRailTeam, p, ncclGin_SignalInc{sig0 + ginRailTeam.rank});
    }
  }

  // The outbox only exists in stage 0.
  alignas(ncclGinOutboxSession<ncclCoopWarpSpan>) char outbox_storage[sizeof(ncclGinOutboxSession<ncclCoopWarpSpan>)];
  ncclGinOutboxSession<ncclCoopWarpSpan>& outbox =
    stage == 0 ?
      *::new (&outbox_storage) ncclGinOutboxSession<ncclCoopWarpSpan>{coopStage, gin, handler.ginOutbox, blockIdx.x} :
      reinterpret_cast<ncclGinOutboxSession<ncclCoopWarpSpan>&>(outbox_storage);

  // Peers pull from our input throughout both stages, so the release barrier also keeps the input alive.
  NvlTransport const transport{BoolTag</*Hier=*/true>(), handler};
  typename NvlTransport::NvlBarrier nvlDomainBar{cta, handler};
  nvlDomainBar.acquire(cta);
  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);

  handler.template forEachWorkNoFusion<T>([&] __device__(ncclSymkDevWork const&, size_t nElts, size_t nAllElts,
                                                         ncclSymPtr<T> input, ncclSymPtr<T> output) {
    // One outbox buffer carries L slices of nChunkElts bytes, at most half the outbox so that chunks overlap.
    int const bufSize_log2 = int(handler.ginOutbox.size_log2);
    int msgBytes_log2 = log2Up(size_t(L) * nElts);
    msgBytes_log2 = min(msgBytes_log2, bufSize_log2 - 1);
    // NCCL_SYM_A2A_GIN_CHUNK_SIZE: a message of at most that many bytes (rounded down to a power of two), so that a CTA
    // with more work than that runs several chunks and the stages overlap. The floor below still wins.
    if (handler.a2aGinChunkBytes != 0) msgBytes_log2 = min(msgBytes_log2, log2Down(size_t(handler.a2aGinChunkBytes)));
    msgBytes_log2 = max(msgBytes_log2, bufSize_log2 - ncclGinScratchMaxBufs_log2);
    int const nBufs_log2 = bufSize_log2 - msgBytes_log2;

    int maxChunkElts = int(min(size_t(1) << msgBytes_log2, size_t(1) << 30) / unsigned(L));
    // CFT gets and TMA loads move whole 16-byte units, so each of the L slices is a multiple of 16 bytes. At least one
    // unit fits: the cost model only offers the kernel when half the outbox holds L slices of 16 bytes (sym_model/gin.cc).
    maxChunkElts &= ~15;

    // The rail peer of send step `step`.
    auto sendPeer = [&] __device__(int step) -> int {
      int peer = ginRailTeam.rank + 1 + step;
      return peer >= ginRailTeam.nRanks ? peer - ginRailTeam.nRanks : peer;
    };

    auto forEachChunk = [&] __device__(auto chunkFn) {
      size_t loopElts = nElts;
      ncclSymPtr<T> loopInput = input;
      ncclSymPtr<T> loopOutput = output;
      NVCC_PRAGMA_UNROLL_DISABLED
      while (loopElts != 0) {
        int nChunkElts = min(loopElts, (size_t)maxChunkElts);
        chunkFn(nChunkElts, loopInput, loopOutput);
        expected += ginRailTeam.nRanks - 1; // one put signal from each rail peer
        loopInput += nChunkElts;
        loopOutput += nChunkElts;
        loopElts -= nChunkElts;
      }
    };

    if (stage == 0) {
      // Pipeline Stage 0
      outbox.apportion(coopStage, /*subcoop=*/coopRole, /*subcoopIsNonTrivial=*/roleIsWorker, nBufs_log2,
                       /*deferSync=*/true);

      // Generalize worker and GIN warp logic with compile time BoolTag to differentiate.
      auto stage0_impl = [&](/*BoolTag<roleIsWorker>*/ auto roleIsWorker_tag) {
        // Shadow runtime value with compile time value.
        constexpr bool roleIsWorker = roleIsWorker_tag.value;
        forEachChunk([&] __device__(int nChunkElts, ncclSymPtr<T> inPtr, ncclSymPtr<T> outPtr) -> void {
          // outbox.apportion() was told to defer sync so that we don't sync the whole stage. We sync just this warp.
          if (roleIsWorker) coopRole.sync();

          int nSteps = min(ginRailTeam.nRanks - 1, 1 << (nBufs_log2 - 1));
          int step0 = 0;
          do {
            nSteps = min(nSteps, ginRailTeam.nRanks - 1 - step0);
            // Offset in each source rank's input of the slice for the destination on rail peer `step`.
            auto getInputOffset = [&] __device__(int step) -> size_t {
              int dstWorld = ncclTeamRankToTeam(world, ginRailTeam, sendPeer(step));
              return dstWorld * nAllElts;
            };

            if (roleIsWorker) {
              // Wait for outbox bufs to free up. Since outbox advances with each batch we always index starting at 0.
              outbox.waitBufs(coopRole, nSteps);
              coopRole.sync();
              // Make `outbox.getBufPtr()` as cheap as possible within the copy loop.
              auto outbox_getBufPtr = outbox.make_getBufPtr(0);
              // Group i: the slices of every domain rank for rail peer step0 + i, packed into outbox buffer i.
              transport.pull(coopRole, stage, comm, inPtr, nSteps, L, ordering, /*nBytes=*/nChunkElts,
                             /*dstStride=*/nChunkElts, [&] __device__(int i) {
                               return ncclSymkA2APullGroup{(uint8_t*)outbox_getBufPtr(i), getInputOffset(step0 + i)};
                             });
            }
            coopStage.sync();

            if (!roleIsWorker) {
              NVCC_PRAGMA_UNROLL_DISABLED
              for (int i = coopRole.thread_rank(); i < nSteps; i += coopRole.size()) {
                int const peer = sendPeer(step0 + i);
                // The first put to a peer waits for its credit: its output is free.
                if (!credited) gin.waitSignal(ncclCoopThread(), sig0 + peer, *gin.getSignalShadowPtr(sig0 + peer) + 1);
                ncclSymPtr<T> const src = (ncclSymPtr<T>)outbox.getBuf(i);
                // The slice of domain rank j goes to the block of world rank ginRailTeam.rank*L + j.
                ncclSymPtr<T> const dst = outPtr + size_t(ginRailTeam.rank * L) * nAllElts;
                // The peer counts the signal on its own slot.
                ncclGin_StrongSignalInc const done{sig0 + peer};
                if (nChunkElts == nAllElts) {
                  // Whole blocks: both sides are contiguous.
                  gin.put(ginRailTeam, peer, dst, src, size_t(L) * nChunkElts, done);
                } else {
                  for (int j = 0; j < L - 1; j++) {
                    gin.put(ginRailTeam, peer, dst + size_t(j) * nAllElts, src + size_t(j) * nChunkElts,
                            size_t(nChunkElts), ncclGin_None{}, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                            cuda::thread_scope_thread, cuda::thread_scope_device, ncclGinOptFlagsAggregateRequests);
                  }
                  gin.put(ginRailTeam, peer, dst + size_t(L - 1) * nAllElts, src + size_t(L - 1) * nChunkElts,
                          size_t(nChunkElts), done);
                }
                outbox.recordRequest(ginRailTeam, peer, i);
              }
            }

            // Advance scratch/request slots in lockstep across worker and GIN roles.
            outbox.advance(coopStage, nSteps);
            step0 += nSteps;
          } while (step0 != ginRailTeam.nRanks - 1);
          credited = true; // the first chunk has visited every peer
        });
      };

      // Instantiate stage0_impl specialized to each case of roleIsWorker.
      if (!roleIsWorker) stage0_impl(BoolTag</*roleIsWorker=*/false>());
      else stage0_impl(BoolTag</*roleIsWorker=*/true>());

    } else {
      // Pipeline Stage 1
      // Same-domain data: pull our slice from every domain peer j into the block of source (our domain, j).
      forEachChunk([&] __device__(int nChunkElts, ncclSymPtr<T> inPtr, ncclSymPtr<T> outPtr) -> void {
        T* outLocal = outPtr.localPtr();
        transport.pull(coopRole, stage, comm, inPtr, /*nGroups=*/1, L, ordering,
                       /*nBytes=*/nChunkElts, /*dstStride=*/nAllElts, [&] __device__(int) {
                         return ncclSymkA2APullGroup{(uint8_t*)outLocal + size_t(ginRailTeam.rank * L) * nAllElts,
                                                     size_t(world.rank) * nAllElts};
                       });
      });
    }
  });

  if (stage == 0) {
    // The destructor drains the live requests: every put has completed locally, so the outbox is free for the next call.
    outbox.template ~ncclGinOutboxSession<ncclCoopWarpSpan>();
  }

  // Every rail peer's puts into our output have landed once the signal count is reached.
  gin.waitSignal(cta, sig0 + ginRailTeam.rank, dataBase + expected);
  cta.sync();
  // Advance the shadows with the signals: the data slot by what arrived, each credit slot by its one credit.
  for (int p = threadIdx.x; p < ginRailTeam.nRanks; p += blockDim.x) {
    *gin.getSignalShadowPtr(sig0 + p) += p == ginRailTeam.rank ? expected : 1;
  }

  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);
  nvlDomainBar.release(cta, /*push=*/false);
}
#endif // NCCL_DEVICE_SYMMETRIC_ALLTOALL_HIER_NVL_GIN_H_
