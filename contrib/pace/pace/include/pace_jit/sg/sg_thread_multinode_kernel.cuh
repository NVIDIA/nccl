#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_F8
#define PACE_SG_F8 0
#endif
#ifndef PACE_SG_SINGLE_NODE
#define PACE_SG_SINGLE_NODE 0
#endif
#ifndef PACE_SG_FLAT
#define PACE_SG_FLAT 0
#endif
#ifndef PACE_SG_SCATTER_DIM
#define PACE_SG_SCATTER_DIM 0
#endif
#ifndef PACE_SG_UNROLL_FACTOR
#define PACE_SG_UNROLL_FACTOR 4
#endif
#ifndef PACE_SG_LOG_Z
#define PACE_SG_LOG_Z 0
#endif
#ifndef PACE_SG_GENERAL_STRIDED_H
#define PACE_SG_GENERAL_STRIDED_H 0
#endif

namespace pace_sg_mn {

constexpr bool kF8 = (PACE_SG_F8 != 0);
constexpr bool kSingleNode = (PACE_SG_SINGLE_NODE != 0);
constexpr int kFlat = PACE_SG_FLAT;
constexpr int kScatterDim = PACE_SG_SCATTER_DIM;
constexpr int kUnrollFactor = PACE_SG_UNROLL_FACTOR;
constexpr bool kLogZ = (PACE_SG_LOG_Z != 0);
constexpr bool kGeneralStridedH = (PACE_SG_GENERAL_STRIDED_H != 0);

__device__ __forceinline__ void fence_release_sys() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.release.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

}  // namespace pace_sg_mn

extern "C" __global__ void __launch_bounds__(GIN_CTA_THREADS, 1)
pace_sg_thread_multinode_kernel(
    uint64_t* args,
    size_t nargs,
    void* gin_win_ptr,
    void** p2p_ptrs,
    int* gmem_barrier,
    uint64_t* debug_buf,
    ncclWindow_t gin_win,
    const int nvl_ring,
    const int rdma_ring,
    const size_t rdma_unroll,
    int round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    const int c1_warps,
    const int cord_warps,
    const int c_warps,
    const int scatter_dim,
    const uint64_t d_bytes) {
    using namespace pace_sg;
    using namespace pace_sg_mn;

    const int num_nodes = num_ranks / num_local_ranks;
    const int node_id = rank / num_local_ranks;
    const int local_rank = rank % num_local_ranks;
    const uint32_t sm_id = blockIdx.x, num_sms = gridDim.x;
    constexpr bool kSrcFlat = (kFlat & 1) != 0;
    constexpr bool kDstFlat = (kFlat & 2) != 0;

    __shared__ int prefix_f4[SG_MAX_TENSORS];
    __shared__ int tensor_f4[SG_MAX_TENSORS];
    __shared__ uint64_t cached_args[SG_MAX_TENSORS * 8];
    __shared__ int s_gin_lock;

    DEVICE_ASSERT(nargs <= SG_MAX_TENSORS);

    if (threadIdx.x == 0) {
        s_gin_lock = 0;
    }
    for (size_t i = threadIdx.x; i < nargs * 8; i += blockDim.x) {
        cached_args[i] = args[i];
    }
    __syncthreads();

    if (threadIdx.x < nargs) {
        const uint64_t X = cached_args[threadIdx.x * 8 + 1];
        const uint64_t Z = cached_args[threadIdx.x * 8 + 3];
        const int f4_count = static_cast<int>(static_cast<uint64_t>(X) * Z / sizeof(float4));
        tensor_f4[threadIdx.x] = f4_count;
        prefix_f4[threadIdx.x] = f4_count;
    }
    __syncthreads();

    if ((threadIdx.x >> 5) == 0) {
        hillis_steele_sum<EAGER_SCOPE_WARP>(prefix_f4, static_cast<int>(nargs), threadIdx.x);
    }
    __syncthreads();

    const int total_f4 = prefix_f4[nargs - 1];
    const size_t slot_bytes = rdma_unroll * blockDim.x * sizeof(float4);
    const int slot_f4 = static_cast<int>(rdma_unroll * blockDim.x);

    int smf4start, smf4end;
    if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
        const int total_f8 = total_f4 / 2;
        int smf8start, smf8end;
        get_work_range(total_f8, static_cast<int>(num_sms), static_cast<int>(sm_id), smf8start, smf8end);
        smf4start = smf8start * 2;
        smf4end = smf8end * 2;
    } else {
        get_work_range(total_f4, static_cast<int>(num_sms), static_cast<int>(sm_id), smf4start, smf4end);
    }

    const int sm_f4 = smf4end - smf4start;
    int eff_slot_f4 = slot_f4;
    if constexpr (!kSingleNode) {
        if (num_local_ranks == 1 && sm_f4 > 0) {
            constexpr int kMinSubF4 = 131072 / static_cast<int>(sizeof(float4));
            if (sm_f4 >= 2 * kMinSubF4 && slot_f4 > kMinSubF4) {
                const int target_slots = (sm_f4 >= 4 * kMinSubF4) ? 4 : 2;
                const int cand = static_cast<int>(
                    align_up(static_cast<size_t>(ceil_div(sm_f4, target_slots)), static_cast<size_t>(2)));
                if (cand < eff_slot_f4) {
                    eff_slot_f4 = cand;
                }
            }
        }
    }
    const int unrolled_times = sm_f4 / eff_slot_f4;
    const int tailf4 = sm_f4 - unrolled_times * eff_slot_f4;
    const int seg_batch = unrolled_times + (tailf4 > 0);

    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
    ncclTeam world;
    if constexpr (!kSingleNode) {
        if (num_nodes > 1) {
            world = ncclTeamWorld(dev_comm);
        }
    }

    const size_t sig_base_off = sg_sig_base_offset(num_local_ranks);
    auto sig_ptr = [&](const int& peer) -> uint8_t* {
        if (peer == local_rank) {
            return reinterpret_cast<uint8_t*>(gmem_barrier) + sig_base_off;
        }
        return reinterpret_cast<uint8_t*>(__ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer)) +
               (reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr)) + sig_base_off;
    };

    auto c1_gstart_ptr = [&]() {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + 2 * num_local_ranks * gridDim.x + blockIdx.x;
    };
    const uint64_t gstart_id = __ldg(reinterpret_cast<const uint64_t*>(c1_gstart_ptr()));

    __syncthreads();

    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t sig_base = static_cast<size_t>(2) * num_local_ranks * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * num_nodes * num_local_ranks;
    const size_t sig_base_c3signal = sig_base + 2 * static_cast<size_t>(num_sms) * num_nodes * num_local_ranks;
    const size_t sig_base_c3ack = sig_base_c3signal + static_cast<size_t>(num_sms) * num_nodes;

    auto c1_done_st_ptr = [&](const int& N, const int& dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(dst_peer)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + local_rank;
    };
    auto c2_got_ld_ptr = [&](const int& N, const int& src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1done +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + src_peer;
    };
    auto c2_ack_st_ptr = [&](const int& N, const int& src_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(src_peer)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + local_rank;
    };
    auto c1_picked_ld_ptr = [&](const int& N, const int& dst_peer) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c1picked +
               (static_cast<size_t>(sm_id) * num_nodes + N) * num_local_ranks + dst_peer;
    };
    auto c3_signal_ptr = [&](const int& N) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c3signal +
               static_cast<size_t>(sm_id) * num_nodes + N;
    };
    auto c3_ack_ptr = [&](const int& N) -> uint64_t* {
        return reinterpret_cast<uint64_t*>(sig_ptr(local_rank)) + sig_base_c3ack +
               static_cast<size_t>(sm_id) * num_nodes + N;
    };

    auto rdma_ready_sig_w_index = [&]() { return static_cast<uint32_t>(sm_id * num_nodes + node_id); };
    auto rdma_ready_sig_r_index = [&](const int& src_node) { return static_cast<uint32_t>(sm_id * num_nodes + src_node); };
    auto rdma_picked_sig_w_index = [&]() { return static_cast<uint32_t>(num_sms * num_nodes + sm_id * num_nodes + node_id); };
    auto rdma_picked_sig_r_index = [&](const int& dst_node) { return static_cast<uint32_t>(num_sms * num_nodes + sm_id * num_nodes + dst_node); };

    auto peer_send_st_ptr = [&](const size_t& slot, const int& dst_rank) -> float4* {
        const int dst_node = dst_rank / num_local_ranks;
        const int dst_local = dst_rank % num_local_ranks;
        return reinterpret_cast<float4*>(
            reinterpret_cast<uint8_t*>(p2p_ptrs[dst_local]) +
            ((static_cast<size_t>(sm_id) * num_nodes + dst_node) * R + (slot % R)) * num_local_ranks * slot_bytes +
            static_cast<size_t>(local_rank) * slot_bytes);
    };
    auto my_send_ld_ptr = [&](const size_t& slot, const int& src_local) -> float4* {
        return reinterpret_cast<float4*>(
            reinterpret_cast<uint8_t*>(gin_win_ptr) +
            ((static_cast<size_t>(sm_id) * num_nodes + node_id) * R + (slot % R)) * num_local_ranks * slot_bytes +
            static_cast<size_t>(src_local) * slot_bytes);
    };
    auto my_recv_ptr = [&](const int& src_node, const int& src_local, const size_t& slot) -> float4* {
        const size_t send_area = static_cast<size_t>(num_sms) * num_ranks * R * slot_bytes;
        return reinterpret_cast<float4*>(
            reinterpret_cast<uint8_t*>(gin_win_ptr) + send_area +
            ((static_cast<size_t>(sm_id) * num_nodes + src_node) * R + (slot % R)) * num_local_ranks * slot_bytes +
            static_cast<size_t>(src_local) * slot_bytes);
    };
    auto rdma_send_offset = [&](const int& dst_node, const size_t& slot) -> uint64_t {
        return ((static_cast<size_t>(sm_id) * num_nodes + dst_node) * R + (slot % R)) * num_local_ranks * slot_bytes;
    };
    auto rdma_recv_offset = [&](const int& src_node, const size_t& slot) -> uint64_t {
        const size_t send_area = static_cast<size_t>(num_sms) * num_ranks * R * slot_bytes;
        return send_area + ((static_cast<size_t>(sm_id) * num_nodes + src_node) * R + (slot % R)) * num_local_ranks * slot_bytes;
    };

    const int C1_WARPS = c1_warps;
    const int CORD_WARPS = cord_warps;
    const int C_WARPS = c_warps;
    const int C1_THREADS = C1_WARPS * 32;
    const int C_THREADS = C_WARPS * 32;
    DEVICE_ASSERT(C1_WARPS + CORD_WARPS + C_WARPS == 32);
    const auto warp_id = threadIdx.x >> 5;
    const auto lane_id = threadIdx.x & 31;

    SG_DEBUG_RECORD_TS_AND_BATCH(seg_batch);

    if (warp_id < C1_WARPS) {
        const int c1_tid = threadIdx.x;
        uint32_t c1_progress = 0;
        while (c1_progress < static_cast<uint32_t>(seg_batch)) {
            const uint32_t slot_idx = c1_progress;
            const size_t gslot = gstart_id + slot_idx;

            if (gslot >= static_cast<size_t>(R)) {
                const uint64_t wait_val = gslot + 1 - R;
                const int total = num_nodes * num_local_ranks;
                for (int i = c1_tid; i < total; i += C1_THREADS) {
                    const int N = i / num_local_ranks;
                    const int dst = i % num_local_ranks;
                    if (N == node_id && dst == local_rank) continue;
                    auto bt = clock64();
                    while (true) {
                        if (ld_acquire_sys_global(c1_picked_ld_ptr(N, dst)) >= wait_val) break;
                        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d sm %u] c1 flow ctrl stuck N=%d dst=%d want=%lu\n",
                                   rank, sm_id, N, dst, static_cast<unsigned long>(wait_val));
                            __trap();
                        }
                    }
                }
                WG_BAR_SYNC(1, C1_THREADS);
            }

            const bool hypernode_batched_sig = kSingleNode && (num_local_ranks > 8);
            const auto f4start = smf4start + static_cast<int>(slot_idx) * eff_slot_f4;
            const auto nfloat4 = (static_cast<int>(slot_idx) < unrolled_times) ? eff_slot_f4 : tailf4;
            const int sig_batch = (static_cast<size_t>(nfloat4) * sizeof(float4) <= 65536) ? 8 : 4;

            for (int __p = 0; __p < num_nodes; ++__p) {
                const int _p = (__p < num_nodes - 1)
                    ? ((node_id + 1 + ((__p + static_cast<int>(sm_id)) % (num_nodes - 1))) % num_nodes)
                    : node_id;
                const int n_peers = (_p == node_id) ? (num_local_ranks - 1) : num_local_ranks;
                if (n_peers <= 0) continue;

                int batch_start = 0;
                for (int __lr = 0; __lr < n_peers; ++__lr) {
                    const int local_rank_ = (_p == node_id)
                        ? ((local_rank + 1 + ((__lr + static_cast<int>(sm_id)) % (num_local_ranks - 1))) % num_local_ranks)
                        : ((local_rank + ((__lr + static_cast<int>(sm_id)) % num_local_ranks)) % num_local_ranks);
                    const auto dst_rank = _p * num_local_ranks + local_rank_;
                    int tidx = -1, cbound = -1, clowerbound = 0;
                    uint64_t ciZ = 0, ciZ_log2 = 0, ciZ_mask = 0;
                    uint64_t ciptr = 0, ciStride = 0, ciBytes = 0, ciHStride = 0;
                    auto ld_func = [&](const int& f4idx) {
                        return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float4, kGeneralStridedH>(
                            nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f4idx,
                            tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                    };
                    auto f8_ld_func = [&](const int& f8idx) {
                        return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float8, kGeneralStridedH>(
                            nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f8idx * 2,
                            tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                    };
                    auto st_ptr = peer_send_st_ptr(gslot, dst_rank);
                    if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                        UNROLLED_GROUP_COPY(kUnrollFactor, c1_tid, C1_THREADS, nfloat4 / 2, reinterpret_cast<float8*>(st_ptr), f4start / 2, f8_ld_func, st_na_global);
                    } else {
                        UNROLLED_GROUP_COPY(kUnrollFactor, c1_tid, C1_THREADS, nfloat4, st_ptr, f4start, ld_func, st_na_global);
                    }
                    if (hypernode_batched_sig &&
                        (((__lr - batch_start + 1) == sig_batch) || (__lr + 1 == n_peers))) {
                        WG_BAR_SYNC(1, C1_THREADS);
                        if (warp_id == 0) {
                            if (lane_id == 0) {
                                fence_release_sys();
                            }
                            __syncwarp();
                            for (int b = batch_start + static_cast<int>(lane_id); b <= __lr; b += 32) {
                                const int b_peer = (local_rank + 1 + ((b + static_cast<int>(sm_id)) % (num_local_ranks - 1))) % num_local_ranks;
                                st_relaxed_sys_global(c1_done_st_ptr(_p, b_peer), gslot + 1);
                            }
                            __syncwarp();
                        }
                        batch_start = __lr + 1;
                    }
                }
                if (!hypernode_batched_sig) {
                    WG_BAR_SYNC(1, C1_THREADS);
                    if (warp_id == 0) {
                        if (lane_id == 0) {
                            if constexpr (kSingleNode) {
                                fence_release_sys();
                            } else {
                                fence_acq_rel_sys();
                            }
                        }
                        __syncwarp();
                        for (int p = static_cast<int>(lane_id); p < n_peers; p += 32) {
                            const int dst_local = (_p == node_id)
                                ? ((local_rank + 1 + ((p + static_cast<int>(sm_id)) % (num_local_ranks - 1))) % num_local_ranks)
                                : p;
                            st_relaxed_sys_global(c1_done_st_ptr(_p, dst_local), gslot + 1);
                        }
                        __syncwarp();
                    }
                }
            }
            c1_progress++;
        }
    } else if (warp_id < C1_WARPS + CORD_WARPS) {
        if constexpr (!kSingleNode) {
            if (num_nodes > 1) {
                const int cord_subrole = warp_id - C1_WARPS;
                if (cord_subrole == 0) {
                    const size_t eff_slot_bytes = static_cast<size_t>(eff_slot_f4) * sizeof(float4);
                    for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                        const size_t pending_slot = gstart_id + slot + 1;
                        const size_t valid_sub_bytes = (static_cast<int>(slot) < unrolled_times)
                            ? eff_slot_bytes
                            : static_cast<size_t>(tailf4) * sizeof(float4);
                        for (int n = 0; n < num_nodes - 1; ++n) {
                            const int N = (node_id + 1 + ((n + static_cast<int>(sm_id)) % (num_nodes - 1))) % num_nodes;
                            auto bt = clock64();
                            uint64_t mn;
                            do {
                                mn = UINT64_MAX;
                                for (int p = static_cast<int>(lane_id); p < num_local_ranks; p += 32) {
                                    const uint64_t v = ld_acquire_sys_global(c2_got_ld_ptr(N, p));
                                    if (v < mn) mn = v;
                                }
                                mn = warp_reduce_min(mn);
                                if (mn < pending_slot && clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    if (lane_id == 0) {
                                        printf("[rank %d sm %u] cord gin.put stuck N=%d slot=%u pending=%lu min=%lu\n",
                                               rank, sm_id, N, slot, static_cast<unsigned long>(pending_slot),
                                               static_cast<unsigned long>(mn));
                                    }
                                    __trap();
                                }
                            } while (mn < pending_slot);
                            if (elect_one_sync()) {
                                const int target = N * num_local_ranks + local_rank;
                                const uint64_t dst_base = rdma_recv_offset(node_id, pending_slot - 1);
                                const uint64_t src_base = rdma_send_offset(N, pending_slot - 1);
                                sg_gin_lock(&s_gin_lock);
                                if (valid_sub_bytes >= slot_bytes) {
                                    const size_t batch_bytes = slot_bytes * num_local_ranks;
                                    gin.put(world, target, gin_win, dst_base, gin_win, src_base,
                                            batch_bytes, ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                } else {
                                    for (int s = 0; s < num_local_ranks; ++s) {
                                        const uint64_t sub_off = static_cast<uint64_t>(s) * slot_bytes;
                                        if (s < num_local_ranks - 1) {
                                            gin.put(world, target, gin_win, dst_base + sub_off,
                                                    gin_win, src_base + sub_off, valid_sub_bytes, ncclGin_None{});
                                        } else {
                                            gin.put(world, target, gin_win, dst_base + sub_off,
                                                    gin_win, src_base + sub_off, valid_sub_bytes,
                                                    ncclGin_SignalInc{rdma_ready_sig_w_index()});
                                        }
                                    }
                                }
                                sg_gin_unlock(&s_gin_lock);
                            }
                            __syncwarp();
                        }
                    }
                } else if (cord_subrole == 1) {
                    __shared__ int s_cord1_node;
                    __shared__ int s_cord1_done;
                    constexpr int kCordWords = 8;
                    constexpr int kCordBits = kCordWords * 64;
                    const int n_cord_waves = ceil_div(num_nodes, kCordBits);
                    for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                        const size_t wait_slot = gstart_id + slot + 1;
                        for (int cw = 0; cw < n_cord_waves; ++cw) {
                            const int n_lo = cw * kCordBits;
                            const int n_hi = (n_lo + kCordBits < num_nodes) ? (n_lo + kCordBits) : num_nodes;
                            const int n_len = n_hi - n_lo;
                            const int n_skip = (node_id >= n_lo && node_id < n_hi) ? 1 : 0;
                            const int target_nodes = n_len - n_skip;
                            if (target_nodes <= 0) continue;

                            SgBitset<kCordWords> done_bits;
                            int done_cnt = 0;
                            if (lane_id == 0) {
                                done_bits.clear();
                            }
                            while (true) {
                                if (lane_id == 0) {
                                    int ready_N = -1;
                                    auto bt = clock64();
                                    while (ready_N < 0) {
                                        for (int k = 0; k < n_len; ++k) {
                                            const int idx = (k + static_cast<int>(sm_id)) % n_len;
                                            const int N = n_lo + idx;
                                            if (N == node_id || done_bits.test(idx)) continue;
                                            if (gin.readSignal(rdma_picked_sig_r_index(N)) >= wait_slot) {
                                                done_bits.set(idx);
                                                ++done_cnt;
                                                ready_N = N;
                                                break;
                                            }
                                        }
                                        if (ready_N < 0 && clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                            printf("[rank %d sm %u] cord rdma_picked stuck slot=%u want=%lu done=%d/%d low64=0x%lx\n",
                                                   rank, sm_id, slot, static_cast<unsigned long>(wait_slot),
                                                   done_cnt, target_nodes, static_cast<unsigned long>(done_bits.low64()));
                                            __trap();
                                        }
                                    }
                                    s_cord1_node = ready_N;
                                    s_cord1_done = done_cnt;
                                    fence_release_sys();
                                }
                                __syncwarp();
                                const int ready_N = s_cord1_node;
                                const int cur_done = s_cord1_done;
                                for (int p = static_cast<int>(lane_id); p < num_local_ranks; p += 32) {
                                    st_relaxed_sys_global(c2_ack_st_ptr(ready_N, p), wait_slot);
                                }
                                __syncwarp();
                                if (cur_done >= target_nodes) break;
                            }
                        }
                    }
                } else if (cord_subrole == 2) {
                    constexpr int kCordWords = 8;
                    constexpr int kCordBits = kCordWords * 64;
                    const int n_cord_waves = ceil_div(num_nodes, kCordBits);
                    for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                        const size_t wait_slot = gstart_id + slot + 1;
                        if (elect_one_sync()) {
                            for (int cw = 0; cw < n_cord_waves; ++cw) {
                                const int n_lo = cw * kCordBits;
                                const int n_hi = (n_lo + kCordBits < num_nodes) ? (n_lo + kCordBits) : num_nodes;
                                const int n_len = n_hi - n_lo;
                                const int n_skip = (node_id >= n_lo && node_id < n_hi) ? 1 : 0;
                                const int target_nodes = n_len - n_skip;
                                if (target_nodes <= 0) continue;

                                SgBitset<kCordWords> done_bits;
                                done_bits.clear();
                                int done_cnt = 0;
                                auto bt = clock64();
                                while (done_cnt < target_nodes) {
                                    bool progressed = false;
                                    for (int k = 0; k < n_len; ++k) {
                                        const int idx = (k + static_cast<int>(sm_id)) % n_len;
                                        const int N = n_lo + idx;
                                        if (N == node_id || done_bits.test(idx)) continue;
                                        if (gin.readSignal(rdma_ready_sig_r_index(N)) >= wait_slot) {
                                            done_bits.set(idx);
                                            ++done_cnt;
                                            progressed = true;
                                            st_release_sys_global(c3_signal_ptr(N), wait_slot);
                                        }
                                    }
                                    if (progressed) {
                                        bt = clock64();
                                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] cord rdma_ready stuck slot=%u want=%lu done=%d/%d low64=0x%lx\n",
                                               rank, sm_id, slot, static_cast<unsigned long>(wait_slot),
                                               done_cnt, target_nodes, static_cast<unsigned long>(done_bits.low64()));
                                        __trap();
                                    }
                                }
                            }
                        }
                        __syncwarp();
                    }
                } else {
                    constexpr int kCordWords = 8;
                    constexpr int kCordBits = kCordWords * 64;
                    const int n_cord_waves = ceil_div(num_nodes, kCordBits);
                    for (uint32_t slot = 0; slot < static_cast<uint32_t>(seg_batch); ++slot) {
                        const size_t wait_slot = gstart_id + slot + 1;
                        if (elect_one_sync()) {
                            for (int cw = 0; cw < n_cord_waves; ++cw) {
                                const int n_lo = cw * kCordBits;
                                const int n_hi = (n_lo + kCordBits < num_nodes) ? (n_lo + kCordBits) : num_nodes;
                                const int n_len = n_hi - n_lo;
                                const int n_skip = (node_id >= n_lo && node_id < n_hi) ? 1 : 0;
                                const int target_nodes = n_len - n_skip;
                                if (target_nodes <= 0) continue;

                                SgBitset<kCordWords> done_bits;
                                done_bits.clear();
                                int done_cnt = 0;
                                auto bt = clock64();
                                while (done_cnt < target_nodes) {
                                    bool progressed = false;
                                    for (int k = 0; k < n_len; ++k) {
                                        const int idx = (k + static_cast<int>(sm_id)) % n_len;
                                        const int N = n_lo + idx;
                                        if (N == node_id || done_bits.test(idx)) continue;
                                        if (ld_acquire_sys_global(c3_ack_ptr(N)) >= wait_slot) {
                                            done_bits.set(idx);
                                            ++done_cnt;
                                            progressed = true;
                                            sg_gin_lock(&s_gin_lock);
                                            gin.signal(world, N * num_local_ranks + local_rank,
                                                       ncclGin_SignalInc{rdma_picked_sig_w_index()});
                                            sg_gin_unlock(&s_gin_lock);
                                        }
                                    }
                                    if (progressed) {
                                        bt = clock64();
                                    } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] cord c3_ack stuck slot=%u want=%lu done=%d/%d low64=0x%lx\n",
                                               rank, sm_id, slot, static_cast<unsigned long>(wait_slot),
                                               done_cnt, target_nodes, static_cast<unsigned long>(done_bits.low64()));
                                        __trap();
                                    }
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        }
    } else {
        const int c_tid = threadIdx.x - (C1_WARPS + CORD_WARPS) * 32;
        const int c_first_warp = C1_WARPS + CORD_WARPS;
        constexpr int kWaveWords = 8;
        constexpr int kWaveBits = kWaveWords * 64;
        __shared__ SgBitset<kWaveWords> s_c2_new;
        __shared__ SgBitset<kWaveWords> s_c3_new;
        __shared__ int s_wave_done_cnt;

        const int n_c2_waves = ceil_div(num_local_ranks, kWaveBits);
        const int n_c3_waves = kSingleNode ? 0 : ceil_div(num_nodes, kWaveBits);
        const int n_waves = (n_c2_waves > n_c3_waves) ? n_c2_waves : n_c3_waves;
        const bool hypernode_defer_ack = kSingleNode && (num_local_ranks > 8);

        uint32_t c_progress = 0;
        while (c_progress < static_cast<uint32_t>(seg_batch)) {
            const uint32_t slot_idx = c_progress;
            const size_t gslot = gstart_id + slot_idx;
            const auto f4start = smf4start + static_cast<int>(slot_idx) * eff_slot_f4;
            const auto nfloat4 = (static_cast<int>(slot_idx) < unrolled_times) ? eff_slot_f4 : tailf4;

            {
                int tidx = -1, cbound = -1, clowerbound = 0;
                uint64_t ciZ = 0, ciZ_log2 = 0, ciZ_mask = 0;
                uint64_t ciptr = 0, ciStride = 0, ciBytes = 0, ciHStride = 0;
                auto ld_func = [&](const int& f4idx) {
                    return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float4, kGeneralStridedH>(
                        nargs, cached_args, prefix_f4, tensor_f4, rank, num_ranks, f4idx,
                        tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                };
                int out_tidx = -1, out_cbound = -1, out_lb = 0;
                uint64_t out_Z = 0, out_Z_log2 = 0, out_Z_mask = 0, coptr = 0;
                auto st_func = [&](const int& f4idx, const float4& value) {
                    sg_unified_st<kDstFlat, kLogZ, float4>(
                        nargs, cached_args, prefix_f4, tensor_f4, rank, num_ranks, f4idx,
                        out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                };
                if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                    auto f8_ld_func = [&](const int& f8idx) {
                        return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float8, kGeneralStridedH>(
                            nargs, cached_args, prefix_f4, tensor_f4, rank, num_ranks, f8idx * 2,
                            tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                    };
                    auto f8_st_func = [&](const int& f8idx, const float8& value) {
                        sg_unified_st<kDstFlat, kLogZ, float8>(
                            nargs, cached_args, prefix_f4, tensor_f4, rank, num_ranks, f8idx * 2,
                            out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                    };
                    UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4 / 2, f4start / 2, f4start / 2, f8_ld_func, f8_st_func);
                } else {
                    UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4, f4start, f4start, ld_func, st_func);
                }
            }

            for (int wave = 0; wave < n_waves; ++wave) {
                const int c2_lo = wave * kWaveBits;
                const int c2_hi = (c2_lo + kWaveBits < num_local_ranks) ? (c2_lo + kWaveBits) : num_local_ranks;
                const int c2_len = (c2_lo < c2_hi) ? (c2_hi - c2_lo) : 0;
                const int c2_skip = (local_rank >= c2_lo && local_rank < c2_hi) ? 1 : 0;

                const int c3_lo = wave * kWaveBits;
                const int c3_hi = (!kSingleNode && c3_lo < num_nodes)
                    ? ((c3_lo + kWaveBits < num_nodes) ? (c3_lo + kWaveBits) : num_nodes)
                    : c3_lo;
                const int c3_len = (!kSingleNode && c3_lo < c3_hi) ? (c3_hi - c3_lo) : 0;
                const int c3_skip = (!kSingleNode && node_id >= c3_lo && node_id < c3_hi) ? 1 : 0;
                const int target_cnt = c2_len + (c3_len - c3_skip);
                if (target_cnt <= c2_skip) continue;

                SgBitset<kWaveWords> c2_processed;
                SgBitset<kWaveWords> c3_processed;
                int done_cnt = 0;
                if (warp_id == c_first_warp && lane_id == 0) {
                    c2_processed.clear();
                    c3_processed.clear();
                    if (c2_skip) {
                        c2_processed.set(local_rank - c2_lo);
                        ++done_cnt;
                    }
                }

                while (true) {
                    if (warp_id == c_first_warp && lane_id == 0) {
                        SgBitset<kWaveWords> c2_new;
                        SgBitset<kWaveWords> c3_new;
                        c2_new.clear();
                        c3_new.clear();
                        auto bt = clock64();
                        while (!c2_new.any() && !c3_new.any()) {
                            for (int idx = 0; idx < c2_len; ++idx) {
                                if (c2_processed.test(idx)) continue;
                                const int s = c2_lo + idx;
                                if (ld_acquire_sys_global(c2_got_ld_ptr(node_id, s)) >= gslot + 1) {
                                    c2_new.set(idx);
                                    c2_processed.set(idx);
                                    ++done_cnt;
                                }
                            }
                            if constexpr (!kSingleNode) {
                                for (int idx = 0; idx < c3_len; ++idx) {
                                    const int N = c3_lo + idx;
                                    if (N == node_id) continue;
                                    if (c3_processed.test(idx)) continue;
                                    if (ld_acquire_sys_global(c3_signal_ptr(N)) >= gslot + 1) {
                                        c3_new.set(idx);
                                        c3_processed.set(idx);
                                        ++done_cnt;
                                    }
                                }
                            }
                            if (!c2_new.any() && !c3_new.any() && clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] consumer wait stuck slot=%u want=%lu done=%d/%d\n",
                                       rank, sm_id, slot_idx, static_cast<unsigned long>(gslot + 1),
                                       done_cnt, target_cnt);
                                __trap();
                            }
                        }
                        s_c2_new = c2_new;
                        s_c3_new = c3_new;
                        s_wave_done_cnt = done_cnt;
                    }
                    WG_BAR_SYNC(2, C_THREADS);
                    const int cur_done = s_wave_done_cnt;

                    for (int __p = 0; __p < c2_len; ++__p) {
                        const int idx = (__p + static_cast<int>(sm_id)) % c2_len;
                        if (!s_c2_new.test(idx)) continue;
                        const int _p = c2_lo + idx;
                        if (_p == local_rank) continue;
                        const int src_rank = node_id * num_local_ranks + _p;
                        auto ld_ptr = my_send_ld_ptr(gslot, _p);
                        int out_tidx = -1, out_cbound = -1, out_lb = 0;
                        uint64_t out_Z = 0, out_Z_log2 = 0, out_Z_mask = 0, coptr = 0;
                        auto st_func = [&](const int& f4idx, const float4& value) {
                            sg_unified_st<kDstFlat, kLogZ, float4>(
                                nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f4idx,
                                out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                        };
                        if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                            auto f8_st_func = [&](const int& f8idx, const float8& value) {
                                sg_unified_st<kDstFlat, kLogZ, float8>(
                                    nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f8idx * 2,
                                    out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                            };
                            UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4 / 2, f4start / 2, reinterpret_cast<const float8*>(ld_ptr), ld_nc_global, f8_st_func);
                        } else {
                            UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4, f4start, ld_ptr, ld_nc_global, st_func);
                        }
                    }
                    if constexpr (!kSingleNode) {
                        for (int __node = 0; __node < c3_len; ++__node) {
                            const int nidx = (__node + static_cast<int>(sm_id)) % c3_len;
                            if (!s_c3_new.test(nidx)) continue;
                            const int _node = c3_lo + nidx;
                            if (_node == node_id) continue;
                            for (int __p = 0; __p < num_local_ranks; ++__p) {
                                const int _p = (local_rank + ((__p + static_cast<int>(sm_id)) % num_local_ranks)) % num_local_ranks;
                                const int src_rank = _node * num_local_ranks + _p;
                                auto ld_ptr = my_recv_ptr(_node, _p, gslot);
                                int out_tidx = -1, out_cbound = -1, out_lb = 0;
                                uint64_t out_Z = 0, out_Z_log2 = 0, out_Z_mask = 0, coptr = 0;
                                auto st_func = [&](const int& f4idx, const float4& value) {
                                    sg_unified_st<kDstFlat, kLogZ, float4>(
                                        nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f4idx,
                                        out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                                };
                                if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                                    auto f8_st_func = [&](const int& f8idx, const float8& value) {
                                        sg_unified_st<kDstFlat, kLogZ, float8>(
                                            nargs, cached_args, prefix_f4, tensor_f4, src_rank, num_ranks, f8idx * 2,
                                            out_tidx, out_cbound, out_lb, out_Z, out_Z_log2, out_Z_mask, coptr, value);
                                    };
                                    UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4 / 2, f4start / 2, reinterpret_cast<const float8*>(ld_ptr), ld_nc_global, f8_st_func);
                                } else {
                                    UNROLLED_GROUP_COPY(kUnrollFactor, c_tid, C_THREADS, nfloat4, f4start, ld_ptr, ld_nc_global, st_func);
                                }
                            }
                        }
                    }
                    WG_BAR_SYNC(2, C_THREADS);
                    if (!hypernode_defer_ack) {
                        if (warp_id == c_first_warp) {
                            if (lane_id == 0) {
                                if constexpr (kSingleNode) {
                                    fence_release_sys();
                                } else {
                                    fence_acq_rel_sys();
                                }
                            }
                            __syncwarp();
                            for (int idx = static_cast<int>(lane_id); idx < c2_len; idx += 32) {
                                if (!s_c2_new.test(idx)) continue;
                                st_relaxed_sys_global(c2_ack_st_ptr(node_id, c2_lo + idx), gslot + 1);
                            }
                            if constexpr (!kSingleNode) {
                                for (int idx = static_cast<int>(lane_id); idx < c3_len; idx += 32) {
                                    if (!s_c3_new.test(idx)) continue;
                                    const int N = c3_lo + idx;
                                    if (N == node_id) continue;
                                    st_relaxed_sys_global(c3_ack_ptr(N), gslot + 1);
                                }
                            }
                            __syncwarp();
                        }
                    }
                    if (cur_done >= target_cnt) break;
                }
            }
            if (hypernode_defer_ack) {
                if (warp_id == c_first_warp) {
                    if (lane_id == 0) {
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int p = static_cast<int>(lane_id); p < num_local_ranks; p += 32) {
                        if (p == local_rank) continue;
                        st_relaxed_sys_global(c2_ack_st_ptr(node_id, p), gslot + 1);
                    }
                    __syncwarp();
                }
            }
            c_progress++;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint64_t end_slot = static_cast<uint64_t>(gstart_id + seg_batch);
        st_na_global(c1_gstart_ptr(), end_slot);
        st_na_global(c1_done_st_ptr(node_id, local_rank), end_slot);
        st_na_global(c2_ack_st_ptr(node_id, local_rank), end_slot);
    }
    SG_DEBUG_RECORD_TS(2 + seg_batch * 2 * (num_nodes + num_local_ranks));
}
