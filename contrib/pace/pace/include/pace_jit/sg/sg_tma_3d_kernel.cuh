#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda.h>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_TMA3D_NLR
#define PACE_SG_TMA3D_NLR 4
#endif
#ifndef PACE_SG_TMA3D_NUM_NODES
#define PACE_SG_TMA3D_NUM_NODES 1
#endif
#ifndef PACE_SG_TMA3D_SCATTER_DIM
#define PACE_SG_TMA3D_SCATTER_DIM 0
#endif
#ifndef PACE_SG_TMA3D_OUT_USE_3D
#define PACE_SG_TMA3D_OUT_USE_3D 1
#endif
#ifndef PACE_SG_TMA3D_STAGES
#define PACE_SG_TMA3D_STAGES 5
#endif
#ifndef PACE_SG_TMA3D_SELF_STAGES
#define PACE_SG_TMA3D_SELF_STAGES 2
#endif
#ifndef PACE_SG_TMA3D_SIGNAL_BATCH
#define PACE_SG_TMA3D_SIGNAL_BATCH 0
#endif

namespace pace_sg_tma3d {

constexpr int kNlr = PACE_SG_TMA3D_NLR;
constexpr int kNumNodes = PACE_SG_TMA3D_NUM_NODES;
constexpr int kNumRanks = kNlr * kNumNodes;
constexpr int kNlrWords = (kNlr + 63) / 64;
constexpr int kNodeWords = (kNumNodes + 63) / 64;
constexpr int kScatterDim = PACE_SG_TMA3D_SCATTER_DIM;
constexpr bool kOutUse3D = (PACE_SG_TMA3D_OUT_USE_3D != 0);
constexpr int kStages = PACE_SG_TMA3D_STAGES;
constexpr int kStoreDepth = (kStages >= 7) ? 5 : ((kStages >= 6) ? 4 : ((kStages >= 5) ? 3 : ((kStages >= 3) ? 2 : 1)));
constexpr int kSignalBatchOverride = PACE_SG_TMA3D_SIGNAL_BATCH;
constexpr int kChunkBytes = 16384;
constexpr bool kMultiNodeHier = (kNumNodes > 1 && kNlr >= 2);
// Exact 1-warp-per-role specialization:
//   Regimes A/B/C: 4 warps (128 threads, 1:1 with the 4 SM sub-cores/warp schedulers;
//                  Self copy folded into Recv Load/Store warps 2 & 3 at start of each slot).
//   Regime D:      6 warps (192 threads; Self copy folded into Recv Load/Store warps 4 & 5).
#if PACE_SG_TMA3D_NUM_NODES > 1 && PACE_SG_TMA3D_NLR >= 2
constexpr int kNumThreads = 192;
#else
constexpr int kNumThreads = 128;
#endif

struct alignas(128) SmemAlign128 {
    uint8_t bytes[128];
};

static_assert(kNlr >= 1, "PACE_SG_TMA3D_NLR must be >= 1");
static_assert(kNumNodes >= 1, "PACE_SG_TMA3D_NUM_NODES must be >= 1");
static_assert(kScatterDim == 0 || kScatterDim == 1, "PACE_SG_TMA3D_SCATTER_DIM must be 0 or 1");
static_assert(kStages >= 2, "PACE_SG_TMA3D_STAGES must be >= 2");
static_assert(kStoreDepth >= 1 && kStoreDepth < kStages, "kStoreDepth must satisfy 1 <= kStoreDepth < kStages");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

constexpr size_t kMetaStride = align_up(sizeof(pace_jit::TmaRingMeta<kStages>), static_cast<size_t>(64));
constexpr size_t kPeerRingOff = 2 * kMetaStride;
constexpr size_t kAckProgOff = align_up(kPeerRingOff + static_cast<size_t>(kStages) * sizeof(int), static_cast<size_t>(16));
constexpr size_t kAckProgBytes = kMultiNodeHier ? (static_cast<size_t>(kNumNodes) * sizeof(uint32_t)) : 0;
constexpr size_t kMetaPadBytes = align_up(kAckProgOff + kAckProgBytes, static_cast<size_t>(1024));

__device__ __forceinline__ void tma_global_fence() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void wait_sig_geq(
    const uint64_t* ptr, uint64_t want, int rank, uint32_t sm_id, int peer, const char* tag) {
    auto bt = clock64();
    while (ld_acquire_sys_global(ptr) < want) {
        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d sm %u] sg_tma3d %s stuck peer=%d want=%lu got=%lu\n",
                   rank, sm_id, tag, peer, static_cast<unsigned long>(want),
                   static_cast<unsigned long>(ld_acquire_sys_global(ptr)));
            __trap();
        }
    }
}

template <int kRingStages, int kReadWaitGroup = 1, bool kSysScope = false>
__device__ __forceinline__ void drain_store_ring_and_fence(
    pace_jit::TmaRingMeta<kRingStages>& meta, uint32_t base_iter, uint32_t num_chunks) {
    if (num_chunks == 0) return;
    tma_store_wait_complete<0>();
    if constexpr (kSysScope) {
        tma_store_gmem_fence<2>();
    } else {
        tma_global_fence();
    }
    const uint32_t tail = num_chunks < static_cast<uint32_t>(kReadWaitGroup)
                              ? num_chunks
                              : static_cast<uint32_t>(kReadWaitGroup);
    for (uint32_t t = 0; t < tail; ++t) {
        const uint32_t done_iter = base_iter + num_chunks - tail + t;
        mbarrier_arrive(&meta.empty[done_iter % static_cast<uint32_t>(kRingStages)]);
    }
}

template <int kRingStages, int kReadWaitGroup>
__device__ __forceinline__ void drain_recv_store_ring(
    pace_jit::TmaRingMeta<kRingStages>& meta, uint32_t total_iters) {
    if (total_iters == 0) return;
    tma_store_wait_complete<0>();
    tma_global_fence();
    const uint32_t tail = total_iters < static_cast<uint32_t>(kReadWaitGroup)
                              ? total_iters
                              : static_cast<uint32_t>(kReadWaitGroup);
    for (uint32_t t = 0; t < tail; ++t) {
        const uint32_t done_stage = (total_iters - tail + t) % static_cast<uint32_t>(kRingStages);
        mbarrier_arrive(&meta.empty[done_stage]);
    }
}

__device__ __forceinline__ int select_signal_batch(int seg_batch, size_t nt) {
    constexpr int kMaxPeers = (kNlr > 1) ? (kNlr - 1) : 1;
    if constexpr (kSignalBatchOverride > 0) {
        return (kSignalBatchOverride < kMaxPeers) ? kSignalBatchOverride : kMaxPeers;
    }
    if constexpr (kNlr <= 4) {
        return (nt <= 8 || seg_batch > 1) ? kMaxPeers : 1;
    } else {
        // With one shared fence.release.sys + parallel warp-lane st.relaxed.sys.global
        // per batch, batching 8 peers for small/medium tiles (nt <= 4) and 4 peers for
        // large tiles (nt > 4) amortizes the ~10 us NVSwitch .sys release drain while
        // keeping recv pipelining overlapping with send.
        const int b = (nt <= 4) ? 8 : 4;
        return (b < kMaxPeers) ? b : kMaxPeers;
    }
}

__device__ __forceinline__ size_t select_rdma_eff_tiles_per_slot(
    size_t sm_tiles, size_t tiles_per_slot, size_t tile_bytes) {
    constexpr size_t kMinSubSlotBytes = 131072;
    const size_t min_sub_tiles = ceil_div(kMinSubSlotBytes, tile_bytes);
    size_t eff = tiles_per_slot;
    if (sm_tiles >= 2 * min_sub_tiles && tiles_per_slot > min_sub_tiles) {
        const size_t target_slots = (sm_tiles >= 4 * min_sub_tiles)
            ? static_cast<size_t>(4)
            : static_cast<size_t>(2);
        const size_t cand = ceil_div(sm_tiles, target_slots);
        if (cand < eff) {
            eff = cand;
        }
    }
    return eff;
}

__device__ __forceinline__ void emit_self_load_tiles(
    pace_jit::TmaRingMeta<kStages>& recv_meta,
    uint8_t* recv_smem,
    const CUtensorMap& in_tmap,
    int my_rank,
    size_t t0,
    size_t nt,
    size_t num_h_tiles,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    int tile_bytes_i32,
    uint32_t& recv_iter) {
    for (size_t k = 0; k < nt; ++k) {
        const size_t ti = t0 + k;
        const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
        const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
        const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
        const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
        const int32_t c1 = (kScatterDim == 1)
            ? (my_rank * static_cast<int32_t>(H_chunk) + h_off)
            : h_off;
        const int32_t c2 = (kScatterDim == 0)
            ? (my_rank * static_cast<int32_t>(S_chunk) + s_off)
            : s_off;
        pace_jit::tma_ring_load_3d<kStages>(
            recv_meta, recv_smem, kChunkBytes, &in_tmap,
            0, c1, c2, tile_bytes_i32, recv_iter++);
    }
}

__device__ __forceinline__ void emit_self_store_tiles(
    pace_jit::TmaRingMeta<kStages>& recv_meta,
    const uint8_t* recv_smem,
    const CUtensorMap& out_tmap,
    uint8_t* out_ptr,
    int my_rank,
    size_t t0,
    size_t nt,
    size_t num_h_tiles,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    size_t tile_row_bytes,
    uint32_t& recv_iter) {
    for (size_t k = 0; k < nt; ++k) {
        const size_t ti = t0 + k;
        const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
        const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
        const size_t s_off = s_tile * box_S;
        const size_t h_off = h_tile * box_H;
        const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
        const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
        mbarrier_wait_parity(&recv_meta.full[stage], phase);
        const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
        if constexpr (kOutUse3D) {
            const int32_t c1 = (kScatterDim == 0)
                ? (my_rank * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                : static_cast<int32_t>(h_off);
            const int32_t c2 = (kScatterDim == 0)
                ? static_cast<int32_t>(s_off)
                : (my_rank * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
            tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
        } else {
            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
            const int step = static_cast<int>(valid_s * tile_row_bytes);
            uint8_t* dst = out_ptr + (static_cast<size_t>(my_rank) * S_chunk + s_off) * tile_row_bytes;
            tma_store_1d<true>(smem_slot, dst, step, true);
        }
        tma_store_wait<kStoreDepth>();
        if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
            const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
            mbarrier_arrive(&recv_meta.empty[done_stage]);
        }
        ++recv_iter;
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_sg_tma3d

extern "C" __global__ void __launch_bounds__(pace_sg_tma3d::kNumThreads, 1)
pace_sg_tma_3d_kernel(
    const __grid_constant__ CUtensorMap in_tmap,
    const __grid_constant__ CUtensorMap out_tmap,
    uint8_t* out_ptr,
    size_t S_chunk,
    size_t H_chunk,
    size_t box_H,
    size_t box_S,
    size_t tile_row_bytes,
    size_t tile_bytes,
    void* gin_win_ptr,
    void** p2p_ptrs,
    int* gmem_barrier,
    int nvl_ring,
    int rdma_ring,
    size_t rdma_unroll,
    int rank,
    ncclWindow_t gin_win,
    ncclDevComm dev_comm,
    int round_n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_sg_tma3d;
    extern __shared__ SmemAlign128 dyn_smem_aligned[];
    uint8_t* dyn_smem = dyn_smem_aligned[0].bytes;
    __shared__ int s_gin_lock;
    __shared__ uint64_t s_ack_sig;
    (void)out_tmap;
    (void)gin_win;
    (void)dev_comm;
    (void)round_n;

    const int node_id = rank / kNlr;
    const int local_rank = rank % kNlr;
    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t slot_bytes = rdma_unroll * GIN_CTA_THREADS * sizeof(float4);
    const size_t sig_base_off = pace_sg::sg_sig_base_offset(kNlr);

    auto sig_ptr = [&](int peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + sig_base_off;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + sig_base_off;
    };

    auto c1_gstart_ptr = [&]() -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + 2 * kNlr * gridDim.x + blockIdx.x;
    };
    const uint64_t gstart_id = __ldg(c1_gstart_ptr());

    const size_t sig_base = static_cast<size_t>(2) * kNlr * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * kNumNodes * kNlr;

    auto c1_done_st_ptr = [&](int N, int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_peer)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + local_rank;
    };
    auto c2_got_ld_ptr = [&](int N, int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + src_peer;
    };
    auto c2_ack_st_ptr = [&](int N, int src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + local_rank;
    };
    auto c1_picked_ld_ptr = [&](int N, int dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * kNumNodes + N) * kNlr + dst_peer;
    };

    auto rdma_ready_sig_w_index = [&]() -> uint32_t {
        return static_cast<uint32_t>(sm_id * kNumNodes + node_id);
    };
    auto rdma_ready_sig_r_index = [&](int src_node) -> uint32_t {
        return static_cast<uint32_t>(sm_id * kNumNodes + src_node);
    };
    auto rdma_picked_sig_w_index = [&]() -> uint32_t {
        return static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + node_id);
    };
    auto rdma_picked_sig_r_index = [&](int dst_node) -> uint32_t {
        return static_cast<uint32_t>(num_sms * kNumNodes + sm_id * kNumNodes + dst_node);
    };

    auto peer_send_st_ptr = [&](int dst_node, size_t slot, int dst_local) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) +
               ((static_cast<size_t>(sm_id) * kNumNodes + dst_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(local_rank) * slot_bytes;
    };
    auto my_send_ld_ptr = [&](size_t slot, int src_local) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) +
               ((static_cast<size_t>(sm_id) * kNumNodes + node_id) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * slot_bytes;
    };
    auto my_recv_ptr = [&](int src_node, int src_local, size_t slot) -> const uint8_t* {
        const size_t send_area = static_cast<size_t>(num_sms) * kNumRanks * R * slot_bytes;
        return reinterpret_cast<const uint8_t*>(gin_win_ptr) + send_area +
               ((static_cast<size_t>(sm_id) * kNumNodes + src_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes +
               static_cast<size_t>(src_local) * slot_bytes;
    };
    auto rdma_send_offset = [&](int dst_node, size_t slot) -> uint64_t {
        return ((static_cast<size_t>(sm_id) * kNumNodes + dst_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes;
    };
    auto rdma_recv_offset = [&](int src_node, size_t slot) -> uint64_t {
        const size_t send_area = static_cast<size_t>(num_sms) * kNumRanks * R * slot_bytes;
        return send_area + ((static_cast<size_t>(sm_id) * kNumNodes + src_node) * R + (slot % static_cast<size_t>(R))) * kNlr * slot_bytes;
    };

    auto& send_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(dyn_smem);
    auto& recv_meta = *reinterpret_cast<pace_jit::TmaRingMeta<kStages>*>(dyn_smem + kMetaStride);
    volatile int* recv_peer_ring = reinterpret_cast<volatile int*>(dyn_smem + kPeerRingOff);
    uint32_t* ack_prog = reinterpret_cast<uint32_t*>(dyn_smem + kAckProgOff);

    uint8_t* send_smem = dyn_smem + kMetaPadBytes;
    uint8_t* recv_smem = send_smem + static_cast<size_t>(kStages) * kChunkBytes;

    if (threadIdx.x == 0) {
        pace_jit::tma_ring_init(send_meta);
        pace_jit::tma_ring_init(recv_meta);
        s_gin_lock = 0;
        s_ack_sig = 0;
    }
    if constexpr (kMultiNodeHier) {
        for (int i = static_cast<int>(threadIdx.x); i < kNumNodes; i += blockDim.x) {
            ack_prog[i] = 0;
        }
    }
    __syncthreads();

    const size_t num_h_tiles = H_chunk / box_H;
    const size_t total_s_tiles = ceil_div(S_chunk, box_S);
    const size_t total_tiles = total_s_tiles * num_h_tiles;

    size_t tile_start = 0, tile_end = 0;
    get_work_range(total_tiles, static_cast<int>(num_sms), static_cast<int>(sm_id), tile_start, tile_end);
    const size_t sm_tiles = tile_end - tile_start;
    const size_t raw_tiles_per_slot = slot_bytes / tile_bytes;
    const size_t tiles_per_slot = (kNumNodes > 1 && kNlr == 1)
        ? select_rdma_eff_tiles_per_slot(sm_tiles, raw_tiles_per_slot, tile_bytes)
        : raw_tiles_per_slot;
    const int seg_batch = (sm_tiles > 0) ? static_cast<int>(ceil_div(sm_tiles, tiles_per_slot)) : 0;
    const int tile_bytes_i32 = static_cast<int>(tile_bytes);

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    if constexpr (kNumNodes == 1 && kNlr == 1) {
        // Regime A: Single-rank trivial self-copy (reuses recv_meta/recv_smem on warps 2 & 3)
        if (warp_id == 2 && lane_id == 0) {
            uint32_t recv_iter = 0;
            emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, tile_start, sm_tiles,
                                 num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
        } else if (warp_id == 3 && lane_id == 0) {
            uint32_t recv_iter = 0;
            emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, tile_start, sm_tiles,
                                  num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
            drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
        }
    } else if constexpr (kNumNodes == 1 && kNlr >= 2) {
        // Regime B: Single-node & NVL16/32/36/72 Hypernode (4-warp = 128-thread NVLink fast path)
        if (warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                            const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                            const int32_t c1 = (kScatterDim == 1)
                                ? (dst_peer * static_cast<int32_t>(H_chunk) + h_off)
                                : h_off;
                            const int32_t c2 = (kScatterDim == 0)
                                ? (dst_peer * static_cast<int32_t>(S_chunk) + s_off)
                                : s_off;
                            pace_jit::tma_ring_load_3d<kStages>(
                                send_meta, send_smem, kChunkBytes, &in_tmap,
                                0, c1, c2, tile_bytes_i32, send_iter++);
                        }
                    }
                }
            }
        } else if (warp_id == 1) {
            uint32_t send_iter = 0;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                const int batch_sz = select_signal_batch(seg_batch, nt);
                for (int b_start = 0; b_start < kNlr - 1; b_start += batch_sz) {
                    const int b_end = (b_start + batch_sz < kNlr - 1) ? (b_start + batch_sz) : (kNlr - 1);
                    if (lane_id == 0) {
                        if (gslot >= static_cast<size_t>(R)) {
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                                wait_sig_geq(c1_picked_ld_ptr(0, dst_peer), gslot + 1 - static_cast<size_t>(R),
                                             rank, sm_id, dst_peer, "c1_picked");
                            }
                        }
                        const uint32_t batch_base_iter = send_iter;
                        uint32_t batch_local_iter = 0;
                        for (int p = b_start; p < b_end; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            uint8_t* dst_base = peer_send_st_ptr(0, gslot, dst_peer);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                    send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                    send_iter++, batch_local_iter++);
                            }
                        }
                        drain_store_ring_and_fence<kStages, kStoreDepth>(send_meta, batch_base_iter, batch_local_iter);
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int p = b_start + lane_id; p < b_end; p += 32) {
                        const int dst_peer = (local_rank + 1 + ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                        st_relaxed_sys_global(c1_done_st_ptr(0, dst_peer), gslot + 1);
                    }
                    __syncwarp();
                }
            }
        } else if (warp_id == 2) {
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    // Overlap Self 3D TMA Load right at slot start while remote peers are in flight!
                    emit_self_load_tiles(recv_meta, recv_smem, in_tmap, local_rank, t0, nt,
                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    pace_sg::SgBitset<kNlrWords> done_bits;
                    done_bits.clear();
                    int done_cnt = 0;
                    auto bt = clock64();
                    while (done_cnt < kNlr - 1) {
                        bool progressed = false;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_peer = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            if (done_bits.test(src_peer)) continue;
                            if (ld_acquire_sys_global(c2_got_ld_ptr(0, src_peer)) < gslot + 1) continue;
                            done_bits.set(src_peer);
                            ++done_cnt;
                            progressed = true;
                            const uint8_t* src_base = my_send_ld_ptr(gslot, src_peer);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                recv_peer_ring[stage] = src_peer;
                                void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                                ++recv_iter;
                            }
                        }
                        if (progressed) {
                            bt = clock64();
                        } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d sm %u] sg_tma3d c2_got stuck slot=%d gslot=%lu done=%d/%d low64=0x%lx\n",
                                   rank, sm_id, slot_idx, static_cast<unsigned long>(gslot),
                                   done_cnt, kNlr - 1, static_cast<unsigned long>(done_bits.low64()));
                            __trap();
                        }
                    }
                }
            }
        } else if (warp_id == 3) {
            uint32_t recv_iter = 0;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                if (lane_id == 0) {
                    emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, local_rank, t0, nt,
                                          num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    for (int p = 0; p < kNlr - 1; ++p) {
                        int src_peer = 0;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const size_t s_off = s_tile * box_S;
                            const size_t h_off = h_tile * box_H;
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.full[stage], phase);
                            if (k == 0) {
                                src_peer = recv_peer_ring[stage];
                            }
                            const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            if constexpr (kOutUse3D) {
                                const int32_t c1 = (kScatterDim == 0)
                                    ? (src_peer * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                    : static_cast<int32_t>(h_off);
                                const int32_t c2 = (kScatterDim == 0)
                                    ? static_cast<int32_t>(s_off)
                                    : (src_peer * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                                tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                            } else {
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                uint8_t* dst = out_ptr + (static_cast<size_t>(src_peer) * S_chunk + s_off) * tile_row_bytes;
                                tma_store_1d<true>(smem_slot, dst, step, true);
                            }
                            tma_store_wait<kStoreDepth>();
                            if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&recv_meta.empty[done_stage]);
                            }
                            ++recv_iter;
                        }
                    }
                    // All kNlr-1 peers' recv TMA loads for this slot finished mbarrier_wait_parity;
                    // release once at .sys scope and emit c2_ack in parallel across warp 3.
                    fence_release_sys();
                }
                __syncwarp();
                for (int p = lane_id; p < kNlr - 1; p += 32) {
                    const int ack_peer = (local_rank + 1 + p) % kNlr;
                    st_relaxed_sys_global(c2_ack_st_ptr(0, ack_peer), gslot + 1);
                }
                __syncwarp();
            }
            if (lane_id == 0) {
                drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
            }
        }
    } else if constexpr (kNumNodes > 1 && kNlr == 1) {
        // Regime C: Pure-RDMA Multi-Node 3D TMA (p2p_domain_size=1, 4 warps = 128 threads)
        ncclGin gin{dev_comm, static_cast<int>(sm_id)};
        ncclTeam world = ncclTeamWorld(dev_comm);

        if (warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int n = 0; n < kNumNodes - 1; ++n) {
                        const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % (kNumNodes - 1))) % kNumNodes;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                            const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                            const int32_t c1 = (kScatterDim == 1)
                                ? (dst_node * static_cast<int32_t>(H_chunk) + h_off)
                                : h_off;
                            const int32_t c2 = (kScatterDim == 0)
                                ? (dst_node * static_cast<int32_t>(S_chunk) + s_off)
                                : s_off;
                            pace_jit::tma_ring_load_3d<kStages>(
                                send_meta, send_smem, kChunkBytes, &in_tmap,
                                0, c1, c2, tile_bytes_i32, send_iter++);
                        }
                    }
                }
            }
        } else if (warp_id == 1) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    const size_t last_ti = t0 + nt - 1;
                    const size_t last_s_off = ((num_h_tiles == 1) ? last_ti : (last_ti / num_h_tiles)) * box_S;
                    const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                    const size_t valid_slot_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                    for (int n = 0; n < kNumNodes - 1; ++n) {
                        const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % (kNumNodes - 1))) % kNumNodes;
                        if (gslot >= static_cast<size_t>(R)) {
                            const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                            LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                      dst_node, static_cast<int>(sm_id));
                        }
                        uint8_t* dst_base = reinterpret_cast<uint8_t*>(gin_win_ptr) + rdma_send_offset(dst_node, gslot);
                        const uint32_t peer_base_iter = send_iter;
                        uint32_t peer_local_iter = 0;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                            const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                            const int step = static_cast<int>(valid_s * tile_row_bytes);
                            pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                send_iter++, peer_local_iter++);
                        }
                        drain_store_ring_and_fence<kStages, kStoreDepth, true>(send_meta, peer_base_iter, peer_local_iter);
                        pace_sg::sg_gin_lock(&s_gin_lock);
                        gin.put(world, dst_node, gin_win, rdma_recv_offset(node_id, gslot),
                                gin_win, rdma_send_offset(dst_node, gslot),
                                valid_slot_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                        pace_sg::sg_gin_unlock(&s_gin_lock);
                    }
                }
                if (seg_batch > 0) {
                    // No network wait at kernel exit: my_rdma_send_st_ptr is persistent
                    // in gin_win and protected across calls by the gslot >= R rdma_picked
                    // wait above. Advance local-HBM c1_done/c2_ack shadow counters so
                    // switching backends on the same SGComm stays consistent.
                    const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                    for (int N = 0; N < kNumNodes; ++N) {
                        st_release_sys_global(c1_done_st_ptr(N, 0), end_slot);
                        st_release_sys_global(c2_ack_st_ptr(N, 0), end_slot);
                    }
                }
            }
        } else if (warp_id == 2) {
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, t0, nt,
                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    pace_sg::SgBitset<kNodeWords> done_bits;
                    done_bits.clear();
                    int done_cnt = 0;
                    auto bt = clock64();
                    while (done_cnt < kNumNodes - 1) {
                        bool progressed = false;
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int src_node = (node_id + kNumNodes - 1 - ((n + static_cast<int>(sm_id)) % (kNumNodes - 1))) % kNumNodes;
                            if (done_bits.test(src_node)) continue;
                            if (gin.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                            done_bits.set(src_node);
                            ++done_cnt;
                            progressed = true;
                            const uint8_t* src_base = my_recv_ptr(src_node, 0, gslot);
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                recv_peer_ring[stage] = src_node;
                                void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                                ++recv_iter;
                            }
                        }
                        if (progressed) {
                            bt = clock64();
                        } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d sm %u] sg_tma3d rdma_ready stuck slot=%d gslot=%lu done=%d/%d low64=0x%lx\n",
                                   rank, sm_id, slot_idx, static_cast<unsigned long>(gslot),
                                   done_cnt, kNumNodes - 1, static_cast<unsigned long>(done_bits.low64()));
                            __trap();
                        }
                    }
                }
            }
        } else if (warp_id == 3) {
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                          num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    for (int n = 0; n < kNumNodes - 1; ++n) {
                        int src_node = 0;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const size_t s_off = s_tile * box_S;
                            const size_t h_off = h_tile * box_H;
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.full[stage], phase);
                            if (k == 0) {
                                src_node = recv_peer_ring[stage];
                            }
                            if (k + 1 == nt) {
                                pace_sg::sg_gin_lock(&s_gin_lock);
                                gin.signal(world, src_node, ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                pace_sg::sg_gin_unlock(&s_gin_lock);
                            }
                            const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            if constexpr (kOutUse3D) {
                                const int32_t c1 = (kScatterDim == 0)
                                    ? (src_node * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                    : static_cast<int32_t>(h_off);
                                const int32_t c2 = (kScatterDim == 0)
                                    ? static_cast<int32_t>(s_off)
                                    : (src_node * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                                tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                            } else {
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                uint8_t* dst = out_ptr + (static_cast<size_t>(src_node) * S_chunk + s_off) * tile_row_bytes;
                                tma_store_1d<true>(smem_slot, dst, step, true);
                            }
                            tma_store_wait<kStoreDepth>();
                            if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&recv_meta.empty[done_stage]);
                            }
                            ++recv_iter;
                        }
                    }
                }
                drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
            }
        }
    } else {
        // Regime D: Hierarchical Multi-Node NVLink + RDMA 3D TMA (6 warps = 192 threads)
        ncclGin gin{dev_comm, static_cast<int>(sm_id)};
        ncclTeam world = ncclTeamWorld(dev_comm);

        if (warp_id == 0) {
            if (lane_id == 0) {
                uint32_t send_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    for (int n = 0; n < kNumNodes; ++n) {
                        const int dst_node = (node_id + ((n + static_cast<int>(sm_id)) % kNumNodes)) % kNumNodes;
                        for (int p = 0; p < kNlr; ++p) {
                            const int dst_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                            if (dst_node == node_id && dst_local == local_rank) continue;
                            const int dst_rank = dst_node * kNlr + dst_local;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                                const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                                const int32_t s_off = static_cast<int32_t>(s_tile * box_S);
                                const int32_t h_off = static_cast<int32_t>(h_tile * box_H);
                                const int32_t c1 = (kScatterDim == 1)
                                    ? (dst_rank * static_cast<int32_t>(H_chunk) + h_off)
                                    : h_off;
                                const int32_t c2 = (kScatterDim == 0)
                                    ? (dst_rank * static_cast<int32_t>(S_chunk) + s_off)
                                    : s_off;
                                pace_jit::tma_ring_load_3d<kStages>(
                                    send_meta, send_smem, kChunkBytes, &in_tmap,
                                    0, c1, c2, tile_bytes_i32, send_iter++);
                            }
                        }
                    }
                }
            }
        } else if (warp_id == 1) {
            uint32_t send_iter = 0;
            constexpr int kSignalBatch = (kNlr > 8) ? 4 : kNlr;
            const int batch_sz = (kSignalBatchOverride > 0)
                ? ((kSignalBatchOverride < kNlr) ? kSignalBatchOverride : kNlr)
                : kSignalBatch;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                for (int n = 0; n < kNumNodes; ++n) {
                    const int dst_node = (node_id + ((n + static_cast<int>(sm_id)) % kNumNodes)) % kNumNodes;
                    for (int b_start = 0; b_start < kNlr; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kNlr) ? (b_start + batch_sz) : kNlr;
                        if (lane_id == 0) {
                            if (gslot >= static_cast<size_t>(R)) {
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                                    if (dst_node == node_id && dst_local == local_rank) continue;
                                    wait_sig_geq(c1_picked_ld_ptr(dst_node, dst_local), gslot + 1 - static_cast<size_t>(R),
                                                 rank, sm_id, dst_node * kNlr + dst_local, "mn_c1_picked");
                                }
                            }
                            const uint32_t batch_base_iter = send_iter;
                            uint32_t batch_local_iter = 0;
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                                if (dst_node == node_id && dst_local == local_rank) continue;
                                uint8_t* dst_base = peer_send_st_ptr(dst_node, gslot, dst_local);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    pace_jit::tma_ring_store_chunk<kStages, kStoreDepth>(
                                        send_meta, send_smem, kChunkBytes, dst_base + k * tile_bytes, step,
                                        send_iter++, batch_local_iter++);
                                }
                            }
                            if (batch_local_iter > 0) {
                                drain_store_ring_and_fence<kStages, kStoreDepth>(send_meta, batch_base_iter, batch_local_iter);
                                fence_release_sys();
                            }
                        }
                        __syncwarp();
                        for (int p = b_start + lane_id; p < b_end; p += 32) {
                            const int dst_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                            if (dst_node == node_id && dst_local == local_rank) continue;
                            st_relaxed_sys_global(c1_done_st_ptr(dst_node, dst_local), gslot + 1);
                        }
                        __syncwarp();
                    }
                }
            }
        } else if (warp_id == 2) {
            // GIN RDMA Send Coordinator: waits for all kNlr local peers' c2_got(dst_node, s), issues gin.put
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t pending_slot = gslot + 1;
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                const size_t last_s_off = ((t0 + nt - 1) / num_h_tiles) * box_S;
                const size_t last_valid_s = (box_S < S_chunk - last_s_off) ? box_S : (S_chunk - last_s_off);
                const size_t valid_sub_bytes = (nt - 1) * tile_bytes + last_valid_s * tile_row_bytes;

                pace_sg::SgBitset<kNodeWords> sent_bits;
                sent_bits.clear();
                int sent_cnt = 0;
                auto bt = clock64();
                while (sent_cnt < kNumNodes - 1) {
                    bool progressed = false;
                    for (int n = 0; n < kNumNodes - 1; ++n) {
                        const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % (kNumNodes - 1))) % kNumNodes;
                        if (sent_bits.test(dst_node)) continue;
                        uint64_t mn = UINT64_MAX;
                        for (int s = lane_id; s < kNlr; s += 32) {
                            const uint64_t v = ld_acquire_sys_global(c2_got_ld_ptr(dst_node, s));
                            if (v < mn) mn = v;
                        }
                        mn = warp_reduce_min(mn);
                        if (mn < pending_slot) continue;

                        sent_bits.set(dst_node);
                        ++sent_cnt;
                        progressed = true;

                        if (lane_id == 0) {
                            if (gslot >= static_cast<size_t>(R)) {
                                const uint64_t wait_val = gslot + 1 - static_cast<size_t>(R);
                                LOOP_READ_GIN_SIGNAL_64GE(wait_val, gin.readSignal(rdma_picked_sig_r_index(dst_node)),
                                                          dst_node * kNlr + local_rank, static_cast<int>(sm_id));
                            }
                            __threadfence_system();
                            const int target = dst_node * kNlr + local_rank;
                            const uint64_t dst_base = rdma_recv_offset(node_id, gslot);
                            const uint64_t src_base = rdma_send_offset(dst_node, gslot);
                            pace_sg::sg_gin_lock(&s_gin_lock);
                            if (valid_sub_bytes >= slot_bytes) {
                                const size_t batch_bytes = slot_bytes * static_cast<size_t>(kNlr);
                                gin.put(world, target, gin_win, dst_base, gin_win, src_base,
                                        batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                            } else {
                                for (int s = 0; s < kNlr; ++s) {
                                    const uint64_t sub_off = static_cast<uint64_t>(s) * slot_bytes;
                                    if (s < kNlr - 1) {
                                        gin.put(world, target, gin_win, dst_base + sub_off,
                                                gin_win, src_base + sub_off, valid_sub_bytes, ncclGin_None{});
                                    } else {
                                        gin.put(world, target, gin_win, dst_base + sub_off,
                                                gin_win, src_base + sub_off, valid_sub_bytes,
                                                ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                    }
                                }
                            }
                            pace_sg::sg_gin_unlock(&s_gin_lock);
                        }
                        __syncwarp();
                    }
                    if (progressed) {
                        bt = clock64();
                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                        if (lane_id == 0) {
                            printf("[rank %d sm %u] sg_tma3d rdma send cord stuck slot=%d pending=%lu sent=%d/%d\n",
                                   rank, sm_id, slot_idx, static_cast<unsigned long>(pending_slot),
                                   sent_cnt, kNumNodes - 1);
                            __trap();
                        }
                    }
                }
            }
        } else if (warp_id == 3) {
            // GIN RDMA Ack Coordinator: per-node non-blocking progress tracker + broadcast c2_ack to all kNlr peers
            const uint32_t total_acks = static_cast<uint32_t>(kNumNodes - 1) * static_cast<uint32_t>(seg_batch);
            uint32_t acks_done = 0;
            const uint64_t target_max = gstart_id + static_cast<uint64_t>(seg_batch);
            auto bt = clock64();
            while (acks_done < total_acks) {
                bool progressed = false;
                for (int n = 0; n < kNumNodes - 1; ++n) {
                    const int dst_node = (node_id + 1 + ((n + static_cast<int>(sm_id)) % (kNumNodes - 1))) % kNumNodes;
                    const uint32_t cur = ack_prog[dst_node];
                    if (cur >= static_cast<uint32_t>(seg_batch)) continue;
                    if (lane_id == 0) {
                        uint64_t sv = gin.readSignal(rdma_picked_sig_r_index(dst_node));
                        if (sv > target_max) sv = target_max;
                        s_ack_sig = sv;
                    }
                    __syncwarp();
                    const uint64_t sig_val = s_ack_sig;
                    if (sig_val > gstart_id + static_cast<uint64_t>(cur)) {
                        const uint32_t new_cur = static_cast<uint32_t>(sig_val - gstart_id);
                        if (lane_id == 0) {
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int s = lane_id; s < kNlr; s += 32) {
                            st_relaxed_sys_global(c2_ack_st_ptr(dst_node, s), sig_val);
                        }
                        __syncwarp();
                        if (lane_id == 0) {
                            ack_prog[dst_node] = new_cur;
                        }
                        __syncwarp();
                        acks_done += (new_cur - cur);
                        progressed = true;
                    }
                }
                if (progressed) {
                    bt = clock64();
                } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                    if (lane_id == 0) {
                        printf("[rank %d sm %u] sg_tma3d rdma ack cord stuck done=%u/%u\n",
                               rank, sm_id, acks_done, total_acks);
                        __trap();
                    }
                }
            }
        } else if (warp_id == 4) {
            // Recv 1D TMA Load: polls both local NVL peers & remote RDMA nodes out-of-order
            if (lane_id == 0) {
                uint32_t recv_iter = 0;
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                    const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                    const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                    emit_self_load_tiles(recv_meta, recv_smem, in_tmap, rank, t0, nt,
                                         num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_bytes_i32, recv_iter);
                    pace_sg::SgBitset<kNlrWords> nvl_done;
                    pace_sg::SgBitset<kNodeWords> rdma_done;
                    nvl_done.clear();
                    rdma_done.clear();
                    int nvl_cnt = 0;
                    int rdma_cnt = 0;
                    auto bt = clock64();
                    while (nvl_cnt < kNlr - 1 || rdma_cnt < kNumNodes - 1) {
                        bool progressed = false;
                        for (int p = 0; p < kNlr - 1; ++p) {
                            const int src_local = (local_rank + kNlr - 1 - ((p + static_cast<int>(sm_id)) % (kNlr - 1))) % kNlr;
                            if (nvl_done.test(src_local)) continue;
                            if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, src_local)) < gslot + 1) continue;
                            nvl_done.set(src_local);
                            ++nvl_cnt;
                            progressed = true;
                            const uint8_t* src_base = my_send_ld_ptr(gslot, src_local);
                            const int src_rank = node_id * kNlr + src_local;
                            for (size_t k = 0; k < nt; ++k) {
                                const size_t ti = t0 + k;
                                const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                recv_peer_ring[stage] = src_rank;
                                void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                                ++recv_iter;
                            }
                        }
                        for (int n = 0; n < kNumNodes - 1; ++n) {
                            const int src_node = (node_id + kNumNodes - 1 - ((n + static_cast<int>(sm_id)) % (kNumNodes - 1))) % kNumNodes;
                            if (rdma_done.test(src_node)) continue;
                            if (gin.readSignal(rdma_ready_sig_r_index(src_node)) < gslot + 1) continue;
                            rdma_done.set(src_node);
                            ++rdma_cnt;
                            progressed = true;
                            for (int p = 0; p < kNlr; ++p) {
                                const int src_local = (local_rank + ((p + static_cast<int>(sm_id)) % kNlr)) % kNlr;
                                const uint8_t* src_base = my_recv_ptr(src_node, src_local, gslot);
                                const int src_rank = src_node * kNlr + src_local;
                                const int enc = src_rank | ((p + 1 == kNlr) ? (1 << 30) : 0);
                                for (size_t k = 0; k < nt; ++k) {
                                    const size_t ti = t0 + k;
                                    const size_t s_off = ((num_h_tiles == 1) ? ti : (ti / num_h_tiles)) * box_S;
                                    const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                    const int step = static_cast<int>(valid_s * tile_row_bytes);
                                    const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&recv_meta.empty[stage], phase);
                                    recv_peer_ring[stage] = enc;
                                    void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                                    mbarrier_arrive_and_expect_tx(&recv_meta.full[stage], step);
                                    tma_load_1d(smem_slot, src_base + k * tile_bytes, &recv_meta.full[stage], step, true);
                                    ++recv_iter;
                                }
                            }
                        }
                        if (progressed) {
                            bt = clock64();
                        } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d sm %u] sg_tma3d mn recv stuck slot=%d gslot=%lu nvl=%d/%d rdma=%d/%d\n",
                                   rank, sm_id, slot_idx, static_cast<unsigned long>(gslot),
                                   nvl_cnt, kNlr - 1, rdma_cnt, kNumNodes - 1);
                            __trap();
                        }
                    }
                }
            }
        } else if (warp_id == 5) {
            // Recv 3D/1D TMA Store + batched local c2_ack / remote GIN rdma_picked ack
            uint32_t recv_iter = 0;
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + static_cast<size_t>(slot_idx);
                const size_t t0 = tile_start + static_cast<size_t>(slot_idx) * tiles_per_slot;
                const size_t nt = (tiles_per_slot < tile_end - t0) ? tiles_per_slot : (tile_end - t0);
                if (lane_id == 0) {
                    emit_self_store_tiles(recv_meta, recv_smem, out_tmap, out_ptr, rank, t0, nt,
                                          num_h_tiles, S_chunk, H_chunk, box_H, box_S, tile_row_bytes, recv_iter);
                    for (int r_idx = 0; r_idx < kNumRanks - 1; ++r_idx) {
                        int src_rank = 0;
                        bool is_last_rdma_sub = false;
                        for (size_t k = 0; k < nt; ++k) {
                            const size_t ti = t0 + k;
                            const size_t s_tile = (num_h_tiles == 1) ? ti : (ti / num_h_tiles);
                            const size_t h_tile = (num_h_tiles == 1) ? 0 : (ti - s_tile * num_h_tiles);
                            const size_t s_off = s_tile * box_S;
                            const size_t h_off = h_tile * box_H;
                            const uint32_t stage = recv_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (recv_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&recv_meta.full[stage], phase);
                            if (k == 0) {
                                const int enc = recv_peer_ring[stage];
                                is_last_rdma_sub = (enc & (1 << 30)) != 0;
                                src_rank = enc & ~(1 << 30);
                            }
                            if (k + 1 == nt) {
                                const int src_node = src_rank / kNlr;
                                if (src_node != node_id && is_last_rdma_sub) {
                                    pace_sg::sg_gin_lock(&s_gin_lock);
                                    gin.signal(world, src_node * kNlr + local_rank,
                                               ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                    pace_sg::sg_gin_unlock(&s_gin_lock);
                                }
                            }
                            const void* smem_slot = recv_smem + static_cast<size_t>(stage) * kChunkBytes;
                            if constexpr (kOutUse3D) {
                                const int32_t c1 = (kScatterDim == 0)
                                    ? (src_rank * static_cast<int32_t>(H_chunk) + static_cast<int32_t>(h_off))
                                    : static_cast<int32_t>(h_off);
                                const int32_t c2 = (kScatterDim == 0)
                                    ? static_cast<int32_t>(s_off)
                                    : (src_rank * static_cast<int32_t>(S_chunk) + static_cast<int32_t>(s_off));
                                tma_store_3d<true>(smem_slot, &out_tmap, 0, c1, c2, true);
                            } else {
                                const size_t valid_s = (box_S < S_chunk - s_off) ? box_S : (S_chunk - s_off);
                                const int step = static_cast<int>(valid_s * tile_row_bytes);
                                uint8_t* dst = out_ptr + (static_cast<size_t>(src_rank) * S_chunk + s_off) * tile_row_bytes;
                                tma_store_1d<true>(smem_slot, dst, step, true);
                            }
                            tma_store_wait<kStoreDepth>();
                            if (recv_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                const uint32_t done_stage = (recv_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&recv_meta.empty[done_stage]);
                            }
                            ++recv_iter;
                        }
                    }
                    fence_release_sys();
                }
                __syncwarp();
                for (int p = lane_id; p < kNlr - 1; p += 32) {
                    const int ack_local = (local_rank + 1 + p) % kNlr;
                    st_relaxed_sys_global(c2_ack_st_ptr(node_id, ack_local), gslot + 1);
                }
                __syncwarp();
            }
            if (lane_id == 0) {
                drain_recv_store_ring<kStages, kStoreDepth>(recv_meta, recv_iter);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (kMultiNodeHier) {
            if (seg_batch > 0) {
                const uint64_t end_slot = gstart_id + static_cast<uint64_t>(seg_batch);
                st_na_global(c1_done_st_ptr(node_id, local_rank), end_slot);
                st_na_global(c2_ack_st_ptr(node_id, local_rank), end_slot);
            }
        }
        st_na_global(c1_gstart_ptr(), gstart_id + static_cast<uint64_t>(seg_batch));
    }
#else
    (void)in_tmap; (void)out_tmap; (void)out_ptr;
    (void)S_chunk; (void)H_chunk; (void)box_H; (void)box_S;
    (void)tile_row_bytes; (void)tile_bytes;
    (void)gin_win_ptr; (void)p2p_ptrs; (void)gmem_barrier;
    (void)nvl_ring; (void)rdma_ring; (void)rdma_unroll; (void)rank;
    (void)gin_win; (void)dev_comm; (void)round_n;
    DEVICE_ASSERT(false && "pace_sg_tma_3d_kernel requires sm_90+");
#endif
}
