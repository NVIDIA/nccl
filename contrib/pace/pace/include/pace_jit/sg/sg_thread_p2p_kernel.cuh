#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/sg/sg_common.cuh>

#ifndef PACE_SG_NLR
#define PACE_SG_NLR 4
#endif
#ifndef PACE_SG_WP
#define PACE_SG_WP 4
#endif
#ifndef PACE_SG_UNROLL
#define PACE_SG_UNROLL 4
#endif
#ifndef PACE_SG_F8
#define PACE_SG_F8 0
#endif
#ifndef PACE_SG_FLAT
#define PACE_SG_FLAT 0
#endif
#ifndef PACE_SG_UNIFIED_VIEW
#define PACE_SG_UNIFIED_VIEW 1
#endif
#ifndef PACE_SG_LOG_Z
#define PACE_SG_LOG_Z 0
#endif
#ifndef PACE_SG_SCATTER_DIM
#define PACE_SG_SCATTER_DIM 0
#endif
#ifndef PACE_SG_GENERAL_STRIDED_H
#define PACE_SG_GENERAL_STRIDED_H 0
#endif

namespace pace_sg_p2p {

constexpr int kNlr = PACE_SG_NLR;
constexpr int kWP = PACE_SG_WP;
constexpr int kNumThreads = kWP * (2 * kNlr - 1) * 32;
constexpr int kUnroll = PACE_SG_UNROLL;
constexpr bool kF8 = (PACE_SG_F8 != 0);
constexpr int kFlat = PACE_SG_FLAT;
constexpr bool kUnifiedView = (PACE_SG_UNIFIED_VIEW != 0);
constexpr bool kLogZ = (PACE_SG_LOG_Z != 0);
constexpr int kScatterDim = PACE_SG_SCATTER_DIM;
constexpr bool kGeneralStridedH = (PACE_SG_GENERAL_STRIDED_H != 0);

static_assert(kNlr >= 2 && kNlr <= 8, "PACE_SG_NLR must be in [2, 8]");
static_assert(kWP >= 1 && kWP <= 16, "PACE_SG_WP must be in [1, 16]");
static_assert(kNumThreads <= 1024, "kNumThreads exceeds 1024");
static_assert(2 * kNlr - 1 <= 15, "too many subgroups for bar.sync ID space");

}  // namespace pace_sg_p2p

extern "C" __global__ void __launch_bounds__(pace_sg_p2p::kNumThreads, 1)
pace_sg_thread_p2p_kernel(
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
    int num_ranks,
    ncclDevComm dev_comm,
    const int scatter_dim,
    const uint64_t d_bytes) {
    using namespace pace_sg;
    using namespace pace_sg_p2p;
    (void)gin_win;
    (void)round_n;
    (void)dev_comm;

    const int num_local_ranks = kNlr;
    const int num_nodes = 1;
    const int node_id = 0;
    const int local_rank = rank % num_local_ranks;
    const uint32_t sm_id = blockIdx.x, num_sms = gridDim.x;
    constexpr bool kSrcFlat = (kFlat & 1) != 0;
    constexpr bool kDstFlat = (kFlat & 2) != 0;

    __shared__ int prefix_f4[SG_MAX_TENSORS];
    __shared__ int tensor_f4[SG_MAX_TENSORS];
    __shared__ uint64_t cached_args[SG_MAX_TENSORS * 8];

    DEVICE_ASSERT(nargs <= SG_MAX_TENSORS);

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
    const size_t slot_bytes = rdma_unroll * GIN_CTA_THREADS * sizeof(float4);
    const int slot_f4 = static_cast<int>(rdma_unroll * GIN_CTA_THREADS);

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
    const int raw_seg_batch = (sm_f4 > 0) ? ceil_div(sm_f4, slot_f4) : 0;
    constexpr int kMinP2pSubF4 = 131072 / static_cast<int>(sizeof(float4));
    int eff_slot_f4 = slot_f4;
    if (raw_seg_batch == 1 && sm_f4 >= kMinP2pSubF4) {
        const int cand = static_cast<int>(
            align_up(static_cast<size_t>(ceil_div(sm_f4, 2)), static_cast<size_t>(2)));
        if (cand < eff_slot_f4) {
            eff_slot_f4 = cand;
        }
    }

    const int unrolled_times = sm_f4 / eff_slot_f4;
    const int tailf4 = sm_f4 - unrolled_times * eff_slot_f4;
    const int seg_batch = unrolled_times + (tailf4 > 0);

    int seg_batch_actual;
    if constexpr (kUnifiedView) {
        seg_batch_actual = seg_batch;
    } else {
        seg_batch_actual = 0;
        for (size_t t = 0; t < nargs; ++t) {
            const int t_lb = (t > 0) ? prefix_f4[t - 1] : 0;
            const int t_sm_start = (smf4start > t_lb) ? smf4start : t_lb;
            const int t_sm_end = (smf4end < prefix_f4[t]) ? smf4end : prefix_f4[t];
            if (t_sm_start >= t_sm_end) continue;
            seg_batch_actual += (t_sm_end - t_sm_start + eff_slot_f4 - 1) / eff_slot_f4;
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

    const int R = (nvl_ring > rdma_ring) ? nvl_ring : rdma_ring;
    const size_t sig_base = static_cast<size_t>(2) * num_local_ranks * num_sms + num_sms;
    const size_t sig_base_c1done = sig_base;
    const size_t sig_base_c1picked = sig_base + static_cast<size_t>(num_sms) * num_nodes * num_local_ranks;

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

    const auto warp_id = threadIdx.x >> 5;
    const int subgroup_id = warp_id / kWP;
    const int subgroup_tid = threadIdx.x - subgroup_id * kWP * 32;
    const int subgroup_size = kWP * 32;
    const bool is_leader = (subgroup_tid == 0);
    const int bar_id = subgroup_id + 1;

    DEVICE_ASSERT(subgroup_id < 2 * kNlr - 1);

    int recv_peer = -1;
    if (subgroup_id >= kNlr) {
        const int r = subgroup_id - kNlr;
        recv_peer = (r < local_rank) ? r : (r + 1);
    }

    SG_DEBUG_RECORD_TS_AND_BATCH(seg_batch_actual);
    if (subgroup_id < kNlr) {
        const int s = subgroup_id;
        if (s == local_rank) {
            if constexpr (kUnifiedView) {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const auto f4start = smf4start + slot_idx * eff_slot_f4;
                    const auto nfloat4 = (slot_idx < unrolled_times) ? eff_slot_f4 : tailf4;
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
                        UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4 / 2, f4start / 2, f4start / 2, f8_ld_func, f8_st_func);
                    } else {
                        UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4, f4start, f4start, ld_func, st_func);
                    }
                }
            } else {
                for (size_t t = 0; t < nargs; ++t) {
                    const int t_lb = (t > 0) ? prefix_f4[t - 1] : 0;
                    const int t_sm_start = (smf4start > t_lb) ? smf4start : t_lb;
                    const int t_sm_end = (smf4end < prefix_f4[t]) ? smf4end : prefix_f4[t];
                    if (t_sm_start >= t_sm_end) continue;
                    const int t_nslots = (t_sm_end - t_sm_start + eff_slot_f4 - 1) / eff_slot_f4;
                    const uint64_t t_src_ptr = cached_args[t * 8 + 0];
                    const uint64_t t_src_Z = cached_args[t * 8 + 3];
                    const uint64_t t_src_Z_log2 = static_cast<uint64_t>(__ffsll(t_src_Z) - 1);
                    const uint64_t t_src_Z_mask = t_src_Z - 1;
                    const uint64_t t_src_stride = cached_args[t * 8 + 2];
                    const uint64_t t_src_h_stride = cached_args[t * 8 + 6];
                    const uint64_t t_src_row_bytes = cached_args[t * 8 + 7];
                    const uint64_t t_dst_ptr = cached_args[t * 8 + 4];
                    const uint64_t t_dst_Z = cached_args[t * 8 + 7];
                    const uint64_t t_dst_Z_log2 = static_cast<uint64_t>(__ffsll(t_dst_Z) - 1);
                    const uint64_t t_dst_Z_mask = t_dst_Z - 1;
                    for (int j = 0; j < t_nslots; ++j) {
                        const auto f4start = t_sm_start + j * eff_slot_f4;
                        const auto nfloat4 = (eff_slot_f4 < t_sm_end - f4start) ? eff_slot_f4 : (t_sm_end - f4start);
                        auto ld_func = [&](const int& f4idx) {
                            return sg_direct_ld<kSrcFlat, kLogZ, kScatterDim, float4, kGeneralStridedH>(
                                t_src_ptr, t_src_Z, t_src_Z_log2, t_src_Z_mask, t_lb, rank, num_ranks, f4idx,
                                t_src_stride, t_src_row_bytes, scatter_dim, t_src_h_stride, d_bytes);
                        };
                        auto st_func = [&](const int& f4idx, const float4& value) {
                            sg_direct_st<kDstFlat, kLogZ, float4>(
                                t_dst_ptr, t_dst_Z, t_dst_Z_log2, t_dst_Z_mask, t_lb, rank, num_ranks, f4idx, value);
                        };
                        if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                            auto f8_ld_func = [&](const int& f8idx) {
                                return sg_direct_ld<kSrcFlat, kLogZ, kScatterDim, float8, kGeneralStridedH>(
                                    t_src_ptr, t_src_Z, t_src_Z_log2, t_src_Z_mask, t_lb, rank, num_ranks, f8idx * 2,
                                    t_src_stride, t_src_row_bytes, scatter_dim, t_src_h_stride, d_bytes);
                            };
                            auto f8_st_func = [&](const int& f8idx, const float8& value) {
                                sg_direct_st<kDstFlat, kLogZ, float8>(
                                    t_dst_ptr, t_dst_Z, t_dst_Z_log2, t_dst_Z_mask, t_lb, rank, num_ranks, f8idx * 2, value);
                            };
                            UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4 / 2, f4start / 2, f4start / 2, f8_ld_func, f8_st_func);
                        } else {
                            UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4, f4start, f4start, ld_func, st_func);
                        }
                    }
                }
            }
        } else {
            const int dst_rank = s;
            if constexpr (kUnifiedView) {
                for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                    const size_t gslot = gstart_id + slot_idx;
                    if (gslot >= static_cast<size_t>(R)) {
                        if (is_leader) {
                            const uint64_t wait_val = gslot + 1 - R;
                            auto bt = clock64();
                            while (ld_acquire_sys_global(c1_picked_ld_ptr(node_id, s)) < wait_val) {
                                if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                    printf("[rank %d sm %u] p2p store flow ctrl stuck peer=%d want=%lu got=%lu\n",
                                           rank, sm_id, s, static_cast<unsigned long>(wait_val),
                                           static_cast<unsigned long>(ld_acquire_sys_global(c1_picked_ld_ptr(node_id, s))));
                                    __trap();
                                }
                            }
                        }
                        WG_BAR_SYNC(bar_id, subgroup_size);
                    }
                    const auto f4start = smf4start + slot_idx * eff_slot_f4;
                    const auto nfloat4 = (slot_idx < unrolled_times) ? eff_slot_f4 : tailf4;
                    int tidx = -1, cbound = -1, clowerbound = 0;
                    uint64_t ciZ = 0, ciZ_log2 = 0, ciZ_mask = 0;
                    uint64_t ciptr = 0, ciStride = 0, ciBytes = 0, ciHStride = 0;
                    auto ld_func = [&](const int& f4idx) {
                        return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float4, kGeneralStridedH>(
                            nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f4idx,
                            tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                    };
                    auto st_ptr = peer_send_st_ptr(gslot, dst_rank);
                    if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                        auto f8_ld_func = [&](const int& f8idx) {
                            return sg_unified_ld<kSrcFlat, kLogZ, kScatterDim, float8, kGeneralStridedH>(
                                nargs, cached_args, prefix_f4, tensor_f4, dst_rank, num_ranks, f8idx * 2,
                                tidx, cbound, clowerbound, ciZ, ciZ_log2, ciZ_mask, ciptr, ciStride, ciBytes, scatter_dim, ciHStride, d_bytes);
                        };
                        UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4 / 2, reinterpret_cast<float8*>(st_ptr), f4start / 2, f8_ld_func, st_na_global);
                    } else {
                        UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4, st_ptr, f4start, ld_func, st_na_global);
                    }
                    WG_BAR_SYNC(bar_id, subgroup_size);
                    if (is_leader) {
                        st_release_sys_global(c1_done_st_ptr(node_id, s), gslot + 1);
                    }
                }
            } else {
                int slot_idx_global = 0;
                for (size_t t = 0; t < nargs; ++t) {
                    const int t_lb = (t > 0) ? prefix_f4[t - 1] : 0;
                    const int t_sm_start = (smf4start > t_lb) ? smf4start : t_lb;
                    const int t_sm_end = (smf4end < prefix_f4[t]) ? smf4end : prefix_f4[t];
                    if (t_sm_start >= t_sm_end) continue;
                    const int t_nslots = (t_sm_end - t_sm_start + eff_slot_f4 - 1) / eff_slot_f4;
                    const uint64_t t_src_ptr = cached_args[t * 8 + 0];
                    const uint64_t t_src_Z = cached_args[t * 8 + 3];
                    const uint64_t t_src_Z_log2 = static_cast<uint64_t>(__ffsll(t_src_Z) - 1);
                    const uint64_t t_src_Z_mask = t_src_Z - 1;
                    const uint64_t t_src_stride = cached_args[t * 8 + 2];
                    const uint64_t t_src_h_stride = cached_args[t * 8 + 6];
                    const uint64_t t_src_row_bytes = cached_args[t * 8 + 7];
                    for (int j = 0; j < t_nslots; ++j, ++slot_idx_global) {
                        const size_t gslot = gstart_id + slot_idx_global;
                        if (gslot >= static_cast<size_t>(R)) {
                            if (is_leader) {
                                const uint64_t wait_val = gslot + 1 - R;
                                auto bt = clock64();
                                while (ld_acquire_sys_global(c1_picked_ld_ptr(node_id, s)) < wait_val) {
                                    if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                        printf("[rank %d sm %u] p2p store flow ctrl stuck peer=%d want=%lu got=%lu\n",
                                               rank, sm_id, s, static_cast<unsigned long>(wait_val),
                                               static_cast<unsigned long>(ld_acquire_sys_global(c1_picked_ld_ptr(node_id, s))));
                                        __trap();
                                    }
                                }
                            }
                            WG_BAR_SYNC(bar_id, subgroup_size);
                        }
                        const auto f4start = t_sm_start + j * eff_slot_f4;
                        const auto nfloat4 = (eff_slot_f4 < t_sm_end - f4start) ? eff_slot_f4 : (t_sm_end - f4start);
                        auto ld_func = [&](const int& f4idx) {
                            return sg_direct_ld<kSrcFlat, kLogZ, kScatterDim, float4, kGeneralStridedH>(
                                t_src_ptr, t_src_Z, t_src_Z_log2, t_src_Z_mask, t_lb, dst_rank, num_ranks, f4idx,
                                t_src_stride, t_src_row_bytes, scatter_dim, t_src_h_stride, d_bytes);
                        };
                        auto st_ptr = peer_send_st_ptr(gslot, dst_rank);
                        if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                            auto f8_ld_func = [&](const int& f8idx) {
                                return sg_direct_ld<kSrcFlat, kLogZ, kScatterDim, float8, kGeneralStridedH>(
                                    t_src_ptr, t_src_Z, t_src_Z_log2, t_src_Z_mask, t_lb, dst_rank, num_ranks, f8idx * 2,
                                    t_src_stride, t_src_row_bytes, scatter_dim, t_src_h_stride, d_bytes);
                            };
                            UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4 / 2, reinterpret_cast<float8*>(st_ptr), f4start / 2, f8_ld_func, st_na_global);
                        } else {
                            UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4, st_ptr, f4start, ld_func, st_na_global);
                        }
                        WG_BAR_SYNC(bar_id, subgroup_size);
                        if (is_leader) {
                            st_release_sys_global(c1_done_st_ptr(node_id, s), gslot + 1);
                        }
                    }
                }
            }
        }
    } else {
        const int p = recv_peer;
        const int src_rank = p;
        if constexpr (kUnifiedView) {
            for (int slot_idx = 0; slot_idx < seg_batch; ++slot_idx) {
                const size_t gslot = gstart_id + slot_idx;
                if (is_leader) {
                    auto bt = clock64();
                    while (ld_acquire_sys_global(c2_got_ld_ptr(node_id, p)) < gslot + 1) {
                        if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                            printf("[rank %d sm %u] p2p recv stuck peer=%d want=%lu got=%lu\n",
                                   rank, sm_id, p, static_cast<unsigned long>(gslot + 1),
                                   static_cast<unsigned long>(ld_acquire_sys_global(c2_got_ld_ptr(node_id, p))));
                            __trap();
                        }
                    }
                }
                WG_BAR_SYNC(bar_id, subgroup_size);
                const auto f4start = smf4start + slot_idx * eff_slot_f4;
                const auto nfloat4 = (slot_idx < unrolled_times) ? eff_slot_f4 : tailf4;
                auto ld_ptr = my_send_ld_ptr(gslot, p);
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
                    UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4 / 2, f4start / 2, reinterpret_cast<const float8*>(ld_ptr), ld_nc_global, f8_st_func);
                } else {
                    UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4, f4start, ld_ptr, ld_nc_global, st_func);
                }
                WG_BAR_SYNC(bar_id, subgroup_size);
                if (is_leader) {
                    st_release_sys_global(c2_ack_st_ptr(node_id, p), gslot + 1);
                }
            }
        } else {
            int slot_idx_global = 0;
            for (size_t t = 0; t < nargs; ++t) {
                const int t_lb = (t > 0) ? prefix_f4[t - 1] : 0;
                const int t_sm_start = (smf4start > t_lb) ? smf4start : t_lb;
                const int t_sm_end = (smf4end < prefix_f4[t]) ? smf4end : prefix_f4[t];
                if (t_sm_start >= t_sm_end) continue;
                const int t_nslots = (t_sm_end - t_sm_start + eff_slot_f4 - 1) / eff_slot_f4;
                const uint64_t t_dst_ptr = cached_args[t * 8 + 4];
                const uint64_t t_dst_Z = cached_args[t * 8 + 7];
                const uint64_t t_dst_Z_log2 = static_cast<uint64_t>(__ffsll(t_dst_Z) - 1);
                const uint64_t t_dst_Z_mask = t_dst_Z - 1;
                for (int j = 0; j < t_nslots; ++j, ++slot_idx_global) {
                    const size_t gslot = gstart_id + slot_idx_global;
                    if (is_leader) {
                        auto bt = clock64();
                        while (ld_acquire_sys_global(c2_got_ld_ptr(node_id, p)) < gslot + 1) {
                            if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d sm %u] p2p recv stuck peer=%d want=%lu got=%lu\n",
                                       rank, sm_id, p, static_cast<unsigned long>(gslot + 1),
                                       static_cast<unsigned long>(ld_acquire_sys_global(c2_got_ld_ptr(node_id, p))));
                                __trap();
                            }
                        }
                    }
                    WG_BAR_SYNC(bar_id, subgroup_size);
                    const auto f4start = t_sm_start + j * eff_slot_f4;
                    const auto nfloat4 = (eff_slot_f4 < t_sm_end - f4start) ? eff_slot_f4 : (t_sm_end - f4start);
                    auto ld_ptr = my_send_ld_ptr(gslot, p);
                    auto st_func = [&](const int& f4idx, const float4& value) {
                        sg_direct_st<kDstFlat, kLogZ, float4>(
                            t_dst_ptr, t_dst_Z, t_dst_Z_log2, t_dst_Z_mask, t_lb, src_rank, num_ranks, f4idx, value);
                    };
                    if constexpr (kF8 && SG_F8_ARCH_SUPPORTED) {
                        auto f8_st_func = [&](const int& f8idx, const float8& value) {
                            sg_direct_st<kDstFlat, kLogZ, float8>(
                                t_dst_ptr, t_dst_Z, t_dst_Z_log2, t_dst_Z_mask, t_lb, src_rank, num_ranks, f8idx * 2, value);
                        };
                        UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4 / 2, f4start / 2, reinterpret_cast<const float8*>(ld_ptr), ld_nc_global, f8_st_func);
                    } else {
                        UNROLLED_GROUP_COPY(kUnroll, subgroup_tid, subgroup_size, nfloat4, f4start, ld_ptr, ld_nc_global, st_func);
                    }
                    WG_BAR_SYNC(bar_id, subgroup_size);
                    if (is_leader) {
                        st_release_sys_global(c2_ack_st_ptr(node_id, p), gslot + 1);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t end_slot = static_cast<uint64_t>(gstart_id + seg_batch_actual);
        st_na_global(c1_gstart_ptr(), end_slot);
        st_na_global(c1_done_st_ptr(node_id, local_rank), end_slot);
        st_na_global(c2_ack_st_ptr(node_id, local_rank), end_slot);
    }
    SG_DEBUG_RECORD_TS(2 + seg_batch_actual * 2 * (num_nodes + num_local_ranks));
}
