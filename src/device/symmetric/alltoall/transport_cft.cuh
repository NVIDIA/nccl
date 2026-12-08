/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_SYMMETRIC_ALLTOALL_TRANSPORT_CFT_H_
#define NCCL_DEVICE_SYMMETRIC_ALLTOALL_TRANSPORT_CFT_H_

#include "common.cuh"

// As in cft__funcs.h, a macro private to this header says whether the TMA/CFT code is built. It is empty for older targets
// (ptx:: exists only for sm_100+, see symk.cuh), which never run it: generate.py builds AlltoAll_Generic only for sm_100+
// and CUDA 13.3+. Undefined at the end.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(CUDART_VERSION) && CUDART_VERSION >= 13030
#define NCCL_SYMK_A2A_ENABLE 1
#else
#define NCCL_SYMK_A2A_ENABLE 0
#endif

// The NVLink transport: the NVLink domain is the CFT team (whole LSA teams); the remote end of a chunk is a CFT put (push) or
// get (pull) through shared memory. It owns its shared memory (the slots, the round barriers, the CFT scopes), declared in the
// constructor; GIN is not part of it.

// A CFT scope's mbarrier counts 20 bits (16-byte units for puts, bytes for gets); a full flush starts a new phase, so
// it bounds what a scope has outstanding. A CTA (NVLink) or stage (hierarchical) has one scope. Gets need no budget: a
// round gets at most half the shared memory, well under the (1 << 20) - 1 bytes, and ends with a full flush.
constexpr uint32_t ncclSymkA2ACftMaxPutBytes = ((1u << 20) - 1) * 16;

// symk.cuh includes <cuda/barrier> only for the host pass and sm_100+, so older device passes (which never run this kernel)
// get an empty stand-in for the barrier type.
#if (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
using ncclSymkA2ABar = cuda::barrier<cuda::thread_scope_block>;
#else
struct ncclSymkA2ABar {};
#endif

// The shared memory of a CTA's rounds.
struct ncclSymkA2APipelineShared {
  uint8_t* smem; // dynamic: the slots
  uint32_t smemBytes; // all of the dynamic shared memory that the launch gave the CTA, a multiple of 32
  ncclSymkA2ABar* mbar; // static: one "full" barrier per round region
  uint32_t peersPerIssue; // NCCL_SYM_A2A_PEERS_PER_ISSUE: roundPeers, or 0 to choose it from the size of the slice
};

// Shared memory for the TMA copy of our own block, taken off the end of the dynamic shared memory: the 64-byte barrier header
// of ncclLsaCopyTma's pipelined path and its 4 stages of 8 KiB (see lsaCopyTma). The slots of the rounds get the rest.
constexpr uint32_t ncclSymkA2AOwnCopySmemBytes = 64 + 4 * 8192;

// All dynamic shared memory of the launch.
static NCCL_DEVICE_INLINE uint32_t ncclSymkA2ADynamicSmemBytes() {
#if NCCL_SYMK_A2A_ENABLE
  return ptx::get_sreg_dynamic_smem_size() & ~31u;
#else
  return 0;
#endif
}

// Declares the shared memory, with `Mbars` barriers; called from the transport's constructor.
template <int Mbars>
static NCCL_DEVICE_INLINE ncclSymkA2APipelineShared ncclSymkA2ADeclarePipelineShared(
  ncclSymkArgsHandler const& handler) {
  extern __shared__ __align__(256) uint4 ctaSmem[];
  // Raw storage, viewed as barriers: a __shared__ cuda::barrier would warn about its constructor, which never runs there. The
  // barriers are initialized with init() before use.
  using Bar = ncclSymkA2ABar;
  __shared__ alignas(Bar) char mbarStorage[Mbars * sizeof(Bar)];
  return ncclSymkA2APipelineShared{reinterpret_cast<uint8_t*>(ctaSmem), ncclSymkA2ADynamicSmemBytes(),
                                   reinterpret_cast<Bar*>(mbarStorage), handler.a2aPeersPerIssue};
}

// Slots per round: the forced value if set, else all `maxPeers` if their slices fit, else the largest power of two
// that fits.
static NCCL_DEVICE_INLINE uint32_t ncclSymkA2AChoosePeers(uint32_t forced, uint32_t regionBytes, size_t sliceBytes,
                                                          uint32_t maxPeers) {
  if (forced != 0) return forced;
  // All peers in one round if they fit.
  if (maxPeers != 0 && size_t(maxPeers) * sliceBytes <= regionBytes) return maxPeers;
  uint32_t peers = 1;
  while (2 * peers <= maxPeers && size_t(2 * peers) * sliceBytes <= regionBytes) peers *= 2;
  return peers;
}

struct ncclSymkA2ANvlTransport {
private:
  // ---- shared memory: the slots and the mbarriers of the rounds, and the mbarrier of every CFT scope
  struct Shared : ncclSymkA2APipelineShared {
    ncclCftSmem* cftSmem;
  };
  Shared shared;

public:
  // Declares the shared memory. NVLink: the rounds of the CTA, with one scope. Hierarchical: those of each stage, with one
  // scope each.
  template <bool Hier>
  NCCL_DEVICE_INLINE ncclSymkA2ANvlTransport(BoolTag<Hier>, ncclSymkArgsHandler const& handler) {
    __shared__ ncclCftSmem cftSmem[Hier ? 2 : 1];
    static_cast<ncclSymkA2APipelineShared&>(shared) = ncclSymkA2ADeclarePipelineShared<Hier ? 2 : 1>(handler);
    shared.cftSmem = cftSmem;
  }

  // ---- the domain

  static NCCL_DEVICE_INLINE ncclTeam nvlDomainTeam(ncclDevComm const& comm) {
    return ncclTeamCft(comm);
  }
  // The rail holds one rank per CFT team (the CFT teams are contiguous, equal-size blocks of the world).
  static NCCL_DEVICE_INLINE ncclTeam ginRailTeam(ncclDevComm const& comm) {
    ncclTeam cft = ncclTeamCft(comm);
    ncclTeam ans;
    ans.nRanks = comm.nRanks / cft.nRanks;
    ans.rank = comm.rank / cft.nRanks;
    ans.stride = cft.nRanks;
    return ans;
  }

  // How the ranks of the domain agree that the data is in place: the CFT barrier.
  struct NvlBarrier {
    ncclCftBarrierSession<ncclCoopCta> bar;

    NCCL_DEVICE_INLINE NvlBarrier(ncclCoopCta cta, ncclSymkArgsHandler const& handler)
      : bar{cta, handler.comm, blockIdx.x} {}
    // Every rank of the domain has entered the kernel, so its windows may be accessed.
    NCCL_DEVICE_INLINE void acquire(ncclCoopCta cta) {
      bar.sync(cta, cuda::memory_order_acquire, ncclMemProxyType::Generic, ncclMemProxyType::Generic);
    }
    // After pushes, they have completed and are visible to the peers. After pulls, the peers are done reading from us.
    NCCL_DEVICE_INLINE void release(ncclCoopCta cta, bool push) {
      // Puts complete on the fabric proxy. Pulls only read, so the generic proxy is enough.
      bar.sync(cta, cuda::memory_order_release, push ? ncclMemProxyType::Fabric : ncclMemProxyType::Generic,
               ncclMemProxyType::Generic);
    }
  };

  // ---- NVLink

  // My slice of the block for each domain rank, into that rank's receive window, as CFT puts staged through shared memory.
  // The slice of block b starts at byte 0 of input/output + b * blockBytes. Called by the whole CTA.
  //
  // The shared memory holds roundPeers slots of slotBytes. A round loads roundPeers chunks (one per slot) by TMA from my
  // send buffer, puts them, and waits for the fabric to read the slots before the next round reuses them. The chunks go
  // chunk-major and peer-minor, so consecutive ones go to different peers; peers are visited in ordering order, skipping ourselves.
  // Thread 0 issues; the other warps copy our own block.
  NCCL_DEVICE_INLINE void push(ncclDevComm const& comm, ncclSymkA2AOrdering const& ordering, ncclSymPtr<uint8_t> input,
                               ncclSymPtr<uint8_t> output, size_t blockBytes, size_t sliceBytes) const {
#if NCCL_SYMK_A2A_ENABLE
    ncclCoopCta cta;
    int const nPeers = ordering.nvlDomainTeam.nRanks - 1; // everyone but ourselves
    int const selfStep = ordering.selfStep();

    // The last ownBytes of the shared memory stage the copy of our own block, which runs while the rounds do; the slots get
    // the rest (a quarter at most goes to the copy, in case the launch has little shared memory).
    uint32_t const ownBytes = min(ncclSymkA2AOwnCopySmemBytes, (shared.smemBytes / 4) & ~31u);
    uint32_t const slotsBytes = shared.smemBytes - ownBytes;

    // Slots: all peers in one round if their slices fit, else the largest power of two that does.
    uint32_t const roundPeers =
      max(1u, ncclSymkA2AChoosePeers(shared.peersPerIssue, slotsBytes, sliceBytes, uint32_t(nPeers)));
    uint32_t const slotBytes = (slotsBytes / roundPeers) & ~15u;
    size_t const nSlots = size_t(nPeers) * ((sliceBytes + slotBytes - 1) / slotBytes);
    size_t const nRounds = (nSlots + roundPeers - 1) / roundPeers;
    cuda::barrier<cuda::thread_scope_block>& full = shared.mbar[0]; // completes one phase per round

    if (cta.thread_rank() == 0) init(&full, 1);
    cta.sync();

    if (cta.thread_rank() == 0 && nSlots != 0) {
      ncclCoopThread coop;
      ncclCft<ncclCoopThread> cft{coop, shared.cftSmem[0]};
      ncclTeam const cftTeam = ncclTeamCft(comm);

      // Item n: chunk n / nPeers of the slice, for the peer at step `step`.
      auto peerDistForSlot = [&](size_t n) {
        int const p = int(n % nPeers);
        return p >= selfStep ? p + 1 : p;
      };
      auto offsetForSlot = [&](size_t n) { return (n / nPeers) * slotBytes; };
      auto bytesForSlot = [&](size_t n) { return uint32_t(min(size_t(slotBytes), sliceBytes - offsetForSlot(n))); };

      uint32_t txBytes = 0; // put bytes since the last full flush

      // Loads round `round` into the slots; the barrier completes when all have arrived.
      auto load = [&](size_t round) {
        size_t const first = round * roundPeers;
        uint32_t const count = uint32_t(min(size_t(roundPeers), nSlots - first));
        uint32_t loadBytes = 0;
        for (uint32_t i = 0; i < count; i++) loadBytes += bytesForSlot(first + i);
        for (uint32_t i = 0; i < count; i++) {
          size_t const n = first + i;
          uint8_t const* src =
            (input + size_t(ordering.peerWorldRank(peerDistForSlot(n))) * blockBytes + offsetForSlot(n)).localPtr();
          cuda::device::memcpy_async_tx(shared.smem + size_t(i) * slotBytes, src,
                                        cuda::aligned_size_t<16>(bytesForSlot(n)), full);
        }
        cuda::barrier<cuda::thread_scope_block>::arrival_token token =
          cuda::device::barrier_arrive_tx(full, 1, loadBytes);
        full.wait(std::move(token));
      };

      load(0);
      for (size_t round = 0; round < nRounds; round++) {
        size_t const first = round * roundPeers;
        uint32_t const count = uint32_t(min(size_t(roundPeers), nSlots - first));
        for (uint32_t i = 0; i < count; i++) {
          size_t const n = first + i;
          uint32_t const bytes = bytesForSlot(n);
          // The scope's mbarrier counts 20 bits of 16-byte units: a full flush bounds what it has outstanding.
          if (txBytes != 0 && bytes > ncclSymkA2ACftMaxPutBytes - txBytes) {
            if (i != 0) cft.submit(coop); // this round's puts so far
            cft.flush(coop);
            txBytes = 0;
          }
          // Into the receive window of the peer, in the block from me.
          ncclSymPtr<uint8_t> const dst = output + size_t(ordering.world.rank) * blockBytes + offsetForSlot(n);
          ncclCftLeId leId;
          size_t leOffset;
          ncclGetCftLeInfo(dst.window, dst.offset, ordering.peerNvlDomainRank(peerDistForSlot(n)), cftTeam, comm, &leId,
                           &leOffset);
          cft.put(coop, leId, leOffset, shared.smem + size_t(i) * slotBytes, bytes);
          txBytes += bytes;
        }
        cft.submit(coop);
        cft.flushSmem(coop); // the fabric has read the slots; the puts keep flying
        if (round + 1 < nRounds) load(round + 1);
      }
      if (txBytes != 0) cft.flush(coop); // all puts complete before leaving the CFT scope
    }
    // Our own block, by the other warps. (A Generic launch always has the full 16 warps.)
    if (cta.thread_rank() >= WARP_SIZE) {
      uint8_t* const ownDst = (output + size_t(ordering.world.rank) * blockBytes).localPtr();
      ncclLsaCopyTma<uint8_t>(
        ncclCoopWarpSpan(1, blockDim.x / WARP_SIZE - 1, /*id=*/0),
        (input + size_t(ordering.world.rank) * blockBytes).localPtr(),
        [=] __device__(int /*dstIdx*/) -> uint8_t* { return ownDst; }, /*nDst=*/1, sliceBytes,
        reinterpret_cast<char*>(shared.smem) + slotsBytes, int(ownBytes));
    }

    cta.sync();
#endif // NCCL_SYMK_A2A_ENABLE
  }

  // ---- hierarchical

  // `nGroups` groups of `nPeers` slices of `nBytes`: slice j of group g is read from domain rank j's send window at
  // src + group.srcOff, by CFT gets staged through shared memory, and written to local memory at group.dst + j * dstStride.
  // Called by all threads of `role` (at least two warps); returns once every slice has been written.
  //
  // The stage owns half of the shared memory, roundPeers slots of slotBytes. A round gets roundPeers chunks (one per
  // slot), then stores them with TMA; the next round's gets wait for the stores to have read the slots. The chunks go
  // chunk-major and slice-minor, so consecutive ones come from different peers, in order specified by
  // ncclSymkA2AOrdering. Thread 0 issues; the other warps copy our own slices.
  template <typename GroupAt>
  NCCL_DEVICE_INLINE void pull(ncclCoopWarpSpan role, int stage, ncclDevComm const& comm, ncclSymPtr<uint8_t> src,
                               int nGroups, int nPeers, ncclSymkA2AOrdering const& ordering, int nBytes,
                               size_t dstStride, GroupAt const& groupAt) const {
    if (nBytes == 0) return;
#if NCCL_SYMK_A2A_ENABLE
    int const nOthers = nPeers - 1; // everyone but ourselves
    int const nSlices = nGroups * nOthers;
    int const selfStep = ordering.selfStep();

    uint32_t const regionBytes = shared.smemBytes / 2;
    uint8_t* const smem = shared.smem + size_t(stage) * regionBytes;
    uint32_t const roundPeers =
      max(1u, ncclSymkA2AChoosePeers(shared.peersPerIssue, regionBytes, size_t(nBytes), uint32_t(nSlices)));
    uint32_t const slotBytes = (regionBytes / roundPeers) & ~15u;
    size_t const nSlots = nSlices == 0 ? 0 : size_t(nSlices) * ((nBytes + slotBytes - 1) / slotBytes);
    size_t const nRounds = (nSlots + roundPeers - 1) / roundPeers;

    if (role.thread_rank() == 0 && nSlots != 0) {
      ncclCoopThread coop;
      ncclCft<ncclCoopThread> cft{coop, shared.cftSmem[stage]};
      ncclTeam const cftTeam = ncclTeamCft(comm);

      // Item n: chunk n / nSlices of the slice, of slice n % nSlices.
      auto groupForSlot = [&](size_t n) { return groupAt(int(n % nSlices) / nOthers); };
      auto peerNvlRankForSlot = [&](size_t n) {
        int const other = int(n % nSlices) % nOthers;
        return ordering.peerNvlDomainRank(other >= selfStep ? other + 1 : other);
      };
      auto offsetForSlot = [&](size_t n) { return (n / nSlices) * slotBytes; };
      auto bytesForSlot = [&](size_t n) { return uint32_t(min(size_t(slotBytes), size_t(nBytes) - offsetForSlot(n))); };

      // Gets round `round` into the slots and waits for them.
      auto fetch = [&](size_t round) {
        size_t const first = round * roundPeers;
        uint32_t const count = uint32_t(min(size_t(roundPeers), nSlots - first));
        for (uint32_t i = 0; i < count; i++) {
          size_t const n = first + i;
          ncclSymPtr<uint8_t> const remote = src + groupForSlot(n).srcOff + offsetForSlot(n);
          ncclCftLeId leId;
          size_t leOffset;
          ncclGetCftLeInfo(remote.window, remote.offset, peerNvlRankForSlot(n), cftTeam, comm, &leId, &leOffset);
          cft.get(coop, leId, leOffset, smem + size_t(i) * slotBytes, bytesForSlot(n));
        }
        cft.submit(coop);
        cft.flush(coop);
      };

      fetch(0);
      for (size_t round = 0; round < nRounds; round++) {
        size_t const first = round * roundPeers;
        uint32_t const count = uint32_t(min(size_t(roundPeers), nSlots - first));
        for (uint32_t i = 0; i < count; i++) {
          size_t const n = first + i;
          ptx::cp_async_bulk(ptx::space_global, ptx::space_shared,
                             groupForSlot(n).dst + size_t(peerNvlRankForSlot(n)) * dstStride + offsetForSlot(n),
                             smem + size_t(i) * slotBytes, bytesForSlot(n));
          ptx::cp_async_bulk_commit_group();
        }
        ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>()); // the slots are free
        if (round + 1 < nRounds) fetch(round + 1);
      }
      ptx::cp_async_bulk_wait_group(ptx::n32_t<0>()); // the stores have written, visible to the generic proxy
      ptx::fence_proxy_async(ptx::space_global);
    }
    // Our own slices, by the other warps.
    if (role.thread_rank() >= WARP_SIZE) {
      ncclCoopWarpSpan const others(role.warp0 + 1, role.nWarps - 1, /*id=*/role.id + 2);
      for (int g = 0; g < nGroups; g++) {
        ncclSymkA2APullGroup const group = groupAt(g);
        ncclLocalCopy<uint8_t>(others, (src + group.srcOff).localPtr(), /*nDst=*/1,
                               group.dst + size_t(ordering.nvlDomainTeam.rank) * dstStride, /*displ=*/0, nBytes);
      }
    }
    role.sync();
#endif // NCCL_SYMK_A2A_ENABLE
  }
};

#undef NCCL_SYMK_A2A_ENABLE

#endif // NCCL_DEVICE_SYMMETRIC_ALLTOALL_TRANSPORT_CFT_H_
