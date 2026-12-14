#pragma once

#include <pace_jit/rs/rs_common.cuh>

namespace pace_rs_cfg {
#ifndef PACE_RS_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif
#ifndef PACE_RS_HAS_ALLOC_SMS
constexpr int kAllocSms = 0;
#endif
}  // namespace pace_rs_cfg

// Expects `namespace pace_rs_cfg` constexpr specialization constants injected
// by the host JIT launcher before including this header:
//   kInIsBF16, kWireBF16, kMul, kOutMode, kAligned, kSingleTensor,
//   kNumLocalRanks, kNumRanks, kNumNodes, kUseWG, kWG, kTmaWG, kNvlRing,
//   kRdmaRing, kSlotBytes, kChunkBytes, kStages, kUseF8, kUseHypernodeDirect

namespace pace_rs {

template <int kStages>
struct alignas(128) RsTmaRingMeta {
    static_assert(kStages >= 2 && kStages <= 10, "RsTmaRingMeta requires 2 <= kStages <= 10");
    uint64_t empty[kStages];
    uint64_t full[kStages];
    uint64_t computed[kStages];
    uint64_t acc_done;
};

static_assert(sizeof(RsTmaRingMeta<10>) <= 256, "RsTmaRingMeta must fit within 256B header");

template <int kSendStages, int kRecvInStages, int kRecvOutStages>
struct alignas(128) RsTmaHdMeta {
    uint64_t send_empty[kSendStages];
    uint64_t send_full[kSendStages];
    uint64_t recv_in_empty[kRecvInStages];
    uint64_t recv_in_full[kRecvInStages];
    uint64_t recv_out_empty[kRecvOutStages];
    uint64_t recv_out_full[kRecvOutStages];
};

template <bool kInIsBF16, bool kWireBF16, bool kMul>
__device__ __forceinline__ void rs_tma_hd_send_convert_chunk(
    uint8_t* smem_slot,
    int c_elems,
    int lane_id,
    float extra_mul) {
    if constexpr (kWireBF16) {
        if constexpr (kMul) {
            const int n_vec8 = c_elems >> 3;
            auto* v = reinterpret_cast<int4*>(smem_slot);
            #pragma unroll 4
            for (int i = lane_id; i < n_vec8; i += 32) {
                v[i] = rs_bf16x8_scale(v[i], extra_mul);
            }
        }
    } else if constexpr (kInIsBF16) {
        const int n_f4 = c_elems >> 2;
        constexpr int kMaxPerLane = (16384 / 16) / 32;
        int2 reg_in[kMaxPerLane];
        const auto* in_v = reinterpret_cast<const int2*>(smem_slot);
        #pragma unroll
        for (int k = 0; k < kMaxPerLane; ++k) {
            const int idx = lane_id + k * 32;
            if (idx < n_f4) {
                reg_in[k] = in_v[idx];
            }
        }
        __syncwarp();
        auto* out_v = reinterpret_cast<float4*>(smem_slot);
        #pragma unroll
        for (int k = 0; k < kMaxPerLane; ++k) {
            const int idx = lane_id + k * 32;
            if (idx < n_f4) {
                float4 f = rs_bf16x4_to_f4(reg_in[k]);
                if constexpr (kMul) {
                    f = rs_f4_scale(f, extra_mul);
                }
                out_v[idx] = f;
            }
        }
    } else if constexpr (kMul) {
        const int n_f4 = c_elems >> 2;
        auto* v = reinterpret_cast<float4*>(smem_slot);
        #pragma unroll 4
        for (int i = lane_id; i < n_f4; i += 32) {
            v[i] = rs_f4_scale(v[i], extra_mul);
        }
    }
}

__device__ __forceinline__ size_t rs_tma_select_eff_slot_units(
    size_t sm_units, size_t slot_units, size_t chunk_units, size_t wire_unit_bytes, size_t target_segs) {
    const size_t min_raw = ceil_div<size_t>(65536ULL, wire_unit_bytes);
    const size_t min_aligned = align_up<size_t>(min_raw, chunk_units);
    const size_t min_units = (min_aligned < slot_units) ? min_aligned : slot_units;
    size_t eff = slot_units;
    if (sm_units > 0 && sm_units < slot_units * target_segs) {
        eff = align_up<size_t>(ceil_div<size_t>(sm_units, target_segs), chunk_units);
        if (eff < min_units) eff = min_units;
        if (eff > slot_units) eff = slot_units;
    }
    return eff;
}

constexpr int kTmaLoadWarp = 0;
constexpr int kTmaStoreWarp = 1;
constexpr int kTmaComputeWarpBase = 2;
constexpr int kTmaComputeWarps = 2;
constexpr int kTmaComputeThreads = kTmaComputeWarps * 32;  // 64
constexpr int kTmaWgWarps = kTmaComputeWarpBase + kTmaComputeWarps;  // 4
constexpr int kTmaWgThreads = kTmaWgWarps * 32;  // 128

__device__ __forceinline__ void rs_tma_comp_sync(int comp_bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(comp_bar_id), "n"(kTmaComputeThreads) : "memory");
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg>
__device__ __forceinline__ void rs_tma_compute_chunk(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peer_slot,
    int chunk_elems,
    bool has_peer_in,
    bool is_final_out,
    int comp_tid,
    int comp_bar_id,
    float extra_mul,
    float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    if constexpr (kWireBF16) {
        // BF16 -> BF16 wire -> BF16 out (8 BF16 per int4)
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<int4*>(smem_peer_slot);
        if (!has_peer_in) {
            const float s = is_final_out
                                ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                : extra_mul;
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_scale(in_v[i], s);
            }
        } else if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<kMul, true>(in_v[i], peer_v[i], extra_mul, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<kMul, false>(in_v[i], peer_v[i], extra_mul, 1.0f);
            }
        }
    } else if constexpr (kInIsBF16) {
        // BF16 -> FP32 wire -> FP32 out (4 elems per step: int2 in -> float4 wire/out)
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const int2*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!has_peer_in) {
            const float s = is_final_out
                                ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                : extra_mul;
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                float4 a = rs_bf16x4_to_f4(in_v[i]);
                if constexpr (kMul) {
                    a = rs_f4_scale(a, s);
                } else if (is_final_out && kNeedFinalScale) {
                    a = rs_f4_scale(a, s);
                }
                peer_v[i] = a;
            }
        } else if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                const float4 a = rs_bf16x4_to_f4(in_v[i]);
                peer_v[i] = rs_f4_reduce<kMul, true>(a, peer_v[i], extra_mul, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                const float4 a = rs_bf16x4_to_f4(in_v[i]);
                peer_v[i] = rs_f4_reduce<kMul, false>(a, peer_v[i], extra_mul, 1.0f);
            }
        }
    } else if constexpr (!kOutIsBF16) {
        // FP32 -> FP32 wire -> FP32 out (4 FP32 per float4)
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!has_peer_in) {
            const float s = is_final_out
                                ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                : extra_mul;
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_scale(in_v[i], s);
            }
        } else if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<kMul, true>(in_v[i], peer_v[i], extra_mul, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<kMul, false>(in_v[i], peer_v[i], extra_mul, 1.0f);
            }
        }
    } else {
        // FP32 -> FP32 wire -> BF16 out
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!is_final_out) {
            if (!has_peer_in) {
                #pragma unroll 4
                for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                    peer_v[i] = rs_f4_scale(in_v[i], extra_mul);
                }
            } else {
                #pragma unroll 4
                for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                    peer_v[i] = rs_f4_reduce<kMul, false>(in_v[i], peer_v[i], extra_mul, 1.0f);
                }
            }
        } else {
            // Final FP32 -> BF16 cast: stage into registers + bar.sync before
            // repacking 8B int2 into smem_peer_slot so threads never overwrite
            // unread 16B float4s belonging to other threads.
            constexpr int kMaxF4PerThread = (16384 / 16) / kTmaComputeThreads;
            static_assert((16384 / 16) % kTmaComputeThreads == 0,
                          "kTmaComputeThreads must divide 1024 float4s per 16 KB chunk");
            int2 reg_out[kMaxF4PerThread];
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    const float4 a = in_v[idx];
                    float4 r;
                    if (has_peer_in) {
                        r = rs_f4_reduce<kMul, kNeedFinalScale>(a, peer_v[idx], extra_mul, post_scale);
                    } else {
                        const float s = (kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f);
                        r = (kMul || kNeedFinalScale) ? rs_f4_scale(a, s) : a;
                    }
                    reg_out[k] = rs_f4_to_bf16x4(r);
                }
            }
            rs_tma_comp_sync(comp_bar_id);
            auto* out_v = reinterpret_cast<int2*>(smem_peer_slot);
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    out_v[idx] = reg_out[k];
                }
            }
        }
    }
}

// Wire-to-wire accumulation helper for Hypernode Direct-Push Recv(k >= 1):
// both smem_in_slot (running acc) and smem_peer_slot (incoming peer partial)
// are already in wire format with extra_mul applied.
template <bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale>
__device__ __forceinline__ void rs_tma_accum_wire_chunk(
    const uint8_t* smem_in_slot,
    uint8_t* smem_peer_slot,
    int chunk_elems,
    bool is_final_out,
    int comp_tid,
    int comp_bar_id,
    float post_scale) {
    if constexpr (kWireBF16) {
        const int n_vec8 = chunk_elems >> 3;
        const auto* in_v = reinterpret_cast<const int4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<int4*>(smem_peer_slot);
        if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<false, true>(in_v[i], peer_v[i], 1.0f, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_vec8; i += kTmaComputeThreads) {
                peer_v[i] = rs_bf16x8_reduce<false, false>(in_v[i], peer_v[i], 1.0f, 1.0f);
            }
        }
    } else if constexpr (!kOutIsBF16) {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (is_final_out && kNeedFinalScale) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<false, true>(in_v[i], peer_v[i], 1.0f, post_scale);
            }
        } else {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<false, false>(in_v[i], peer_v[i], 1.0f, 1.0f);
            }
        }
    } else {
        const int n_f4 = chunk_elems >> 2;
        const auto* in_v = reinterpret_cast<const float4*>(smem_in_slot);
        auto* peer_v = reinterpret_cast<float4*>(smem_peer_slot);
        if (!is_final_out) {
            #pragma unroll 4
            for (int i = comp_tid; i < n_f4; i += kTmaComputeThreads) {
                peer_v[i] = rs_f4_reduce<false, false>(in_v[i], peer_v[i], 1.0f, 1.0f);
            }
        } else {
            constexpr int kMaxF4PerThread = (16384 / 16) / kTmaComputeThreads;
            int2 reg_out[kMaxF4PerThread];
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    const float4 r = rs_f4_reduce<false, kNeedFinalScale>(
                        in_v[idx], peer_v[idx], 1.0f, post_scale);
                    reg_out[k] = rs_f4_to_bf16x4(r);
                }
            }
            rs_tma_comp_sync(comp_bar_id);
            auto* out_v = reinterpret_cast<int2*>(smem_peer_slot);
            #pragma unroll
            for (int k = 0; k < kMaxF4PerThread; ++k) {
                const int idx = comp_tid + k * kTmaComputeThreads;
                if (idx < n_f4) {
                    out_v[idx] = reg_out[k];
                }
            }
        }
    }
}

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__(pace_rs_cfg::kTmaWG * pace_rs::kTmaWgThreads, 1)
pace_reduce_scatter_tma_ring(
    const float extra_mul,
    const float extra_post_mul,
    const void* in_ptr,
    const size_t per_rank_elems,
    const uint64_t* args,
    const size_t nargs,
    void* out_ptr,
    ncclWindow_t gin_win,
    void* gin_win_ptr,
    int* gmem_barrier,
    int round_n,
    int rank,
    ncclDevComm devComm,
    int arrival_sig_base,
    int cuda_device_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_rs;
    using namespace pace_rs_cfg;

    static_assert(kChunkBytes == 16384, "TMA RS ring kernel expects 16 KB wire chunks");
    static_assert(kSlotBytes >= static_cast<size_t>(kChunkBytes), "kSlotBytes must be >= kChunkBytes");
    static_assert(kTmaWG >= 1 && kTmaWG <= 2, "TMA RS ring kernel supports 1 or 2 TMA warp-groups per CTA");
    static_assert(kTmaWG <= kWG, "kTmaWG must not exceed allocated kWG slots");
    static_assert(kTmaWG == 1 || kUseWG, "kTmaWG > 1 requires kUseWG");

    constexpr bool kNeedAvg = (kOutMode == kOutModeAvg || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kOutIsBF16 = (kOutMode == kOutModeCastBF16 || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    constexpr size_t kInElemBytes = kInIsBF16 ? 2 : 4;
    constexpr size_t kWireElemBytes = kWireBF16 ? 2 : 4;
    constexpr size_t kOutElemBytes = kOutIsBF16 ? 2 : 4;

    // Work unit guarantees 16B alignment on input, wire, and output simultaneously.
    constexpr size_t kUnitElems = (kInIsBF16 || kOutIsBF16) ? 8 : 4;
    constexpr size_t kInUnitBytes = kUnitElems * kInElemBytes;
    constexpr size_t kWireUnitBytes = kUnitElems * kWireElemBytes;
    constexpr size_t kChunkUnits = static_cast<size_t>(kChunkBytes) / kWireUnitBytes;
    constexpr size_t kSlotUnits = kSlotBytes / kWireUnitBytes;
    constexpr uint64_t kSafeNvlRing = (kNvlRing > 0) ? static_cast<uint64_t>(kNvlRing) : 1ULL;
    constexpr uint64_t kSafeRdmaRing = (kRdmaRing > 0) ? static_cast<uint64_t>(kRdmaRing) : 1ULL;

    constexpr bool kDirectActive = kUseHypernodeDirect && (kNumLocalRanks >= 2);
    constexpr bool kSingleNodeDirect = (kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect);
    constexpr size_t kWireChunkStride = static_cast<size_t>(kChunkBytes);
    constexpr size_t kInChunkStride = (kInIsBF16 && !kWireBF16 && !kDirectActive)
                                          ? (static_cast<size_t>(kChunkBytes) / 2)
                                          : static_cast<size_t>(kChunkBytes);
    constexpr size_t kWgSmemStride =
        256 + static_cast<size_t>(kStages) * (kWireChunkStride + kInChunkStride);

    constexpr bool kPureCopyStep0 = (!kMul) && (kInIsBF16 == kWireBF16);
    constexpr bool kPureCopySingleRank = (!kMul) && (kInIsBF16 == kOutIsBF16);

    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;
    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int alloc_sms = (kAllocSms > 0) ? kAllocSms : num_sms;

    rs_emit_arrival_beacon<kNumLocalRanks, kNumNodes>(
        devComm, rank, local_rank, node_id, arrival_sig_base);

    __shared__ int s_gin_lock;
    __shared__ int s_hd_arrived_order[kSingleNodeDirect ? kNumLocalRanks : 1];
    __shared__ uint64_t s_in_ptrs[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_prefix_units[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_rank_stride_bytes[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_total_units;

    if (threadIdx.x == 0) {
        s_gin_lock = 0;
    }
    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(nargs); i += static_cast<int>(blockDim.x)) {
            const uint64_t in_addr = __ldg(args + i * 4 + 0);
            const uint64_t chunks = __ldg(args + i * 4 + 1);
            const uint64_t chunk_elements = __ldg(args + i * 4 + 2);
            const size_t t_per_rank = static_cast<size_t>((chunks / static_cast<uint64_t>(kNumRanks)) * chunk_elements);
            s_in_ptrs[i] = in_addr;
            s_prefix_units[i] = t_per_rank / kUnitElems;
            s_rank_stride_bytes[i] = t_per_rank * kInElemBytes;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            size_t pref = 0;
            for (size_t i = 0; i < nargs; ++i) {
                pref += s_prefix_units[i];
                s_prefix_units[i] = pref;
            }
            s_total_units = pref;
        }
        __syncthreads();
    }

    const size_t total_units = kSingleTensor ? (per_rank_elems / kUnitElems) : s_total_units;
    size_t sm_u_start = 0, sm_u_end = 0;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    const size_t seg_batch = ceil_div<size_t>(sm_units, kSlotUnits);
    if (seg_batch == 0) {
        return;
    }

    const int wg = (kTmaWG > 1) ? (static_cast<int>(threadIdx.x) / kTmaWgThreads) : 0;
    const int wg_tid = (kTmaWG > 1) ? (static_cast<int>(threadIdx.x) % kTmaWgThreads) : static_cast<int>(threadIdx.x);
    const int wg_warp = wg_tid >> 5;
    const int lane_id = wg_tid & 31;
    const int comp_tid = wg_tid - kTmaComputeWarpBase * 32;
    const int comp_bar_id = wg + 1;

    extern __shared__ uint8_t smem_dyn[];
    uint8_t* wg_smem = smem_dyn + static_cast<size_t>(wg) * kWgSmemStride;
    auto* mbar = reinterpret_cast<RsTmaRingMeta<kStages>*>(wg_smem);
    uint8_t* smem_peer_base = wg_smem + 256;
    uint8_t* smem_in_base = smem_peer_base + static_cast<size_t>(kStages) * kWireChunkStride;

    if constexpr (!kSingleNodeDirect) {
        if (wg_tid == 0) {
            #pragma unroll
            for (int st = 0; st < kStages; ++st) {
                mbarrier_init(&mbar->empty[st], 1);
                mbarrier_init(&mbar->full[st], 1);
                mbarrier_init(&mbar->computed[st], 1);
            }
            mbarrier_init(&mbar->acc_done, 1);
            fence_barrier_init();
            #pragma unroll
            for (int st = 0; st < kStages; ++st) {
                mbarrier_arrive(&mbar->empty[st]);
            }
        }
        __syncthreads();
    }

    const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
    const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(out_ptr);
    const size_t in_rank_stride_bytes = per_rank_elems * kInElemBytes;

    // -------------------------------------------------------------------------
    // Shared 3-stage TMA pipeline step helpers (one per warp specialization)
    // -------------------------------------------------------------------------
    uint32_t load_iter = 0;
    uint32_t comp_iter = 0;
    uint32_t store_iter = 0;
    uint32_t full_phase_mask = 0;
    uint32_t acc_phase = 0;

    auto find_rs_tensor = [&](size_t u_off) -> int {
        int lo = 0;
        int hi = static_cast<int>(nargs) - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_prefix_units[mid] <= u_off) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    };

    auto tma_load_in_chunk = [&](uint8_t* smem_dst, uint64_t* mbar_ptr, size_t u_off, size_t c_units, int wrank) {
        if constexpr (kSingleTensor) {
            const uint8_t* g_in = in_base + static_cast<size_t>(wrank) * in_rank_stride_bytes + u_off * kInUnitBytes;
            tma_load_1d(smem_dst, g_in, mbar_ptr, static_cast<int>(c_units * kInUnitBytes), true);
        } else {
            int t = find_rs_tensor(u_off);
            size_t cur = u_off;
            size_t smem_off = 0;
            size_t rem = c_units;
            while (rem > 0) {
                while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                    ++t;
                }
                const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                const int sub_bytes = static_cast<int>(sub_u * kInUnitBytes);
                const uint8_t* g_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                    + static_cast<size_t>(wrank) * s_rank_stride_bytes[t]
                    + (cur - t_lb) * kInUnitBytes;
                tma_load_1d(smem_dst + smem_off, g_in, mbar_ptr, sub_bytes, true);
                cur += sub_u;
                smem_off += static_cast<size_t>(sub_bytes);
                rem -= sub_u;
            }
        }
    };

    auto tma_load_step = [&](size_t seg_u_off,
                             int wrank,
                             const uint8_t* src_peer_seg,
                             size_t seg_units,
                             bool has_peer_in,
                             bool is_pure_copy) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (lane_id == 0) {
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = load_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t ephase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const size_t c_elems = c_units * kUnitElems;
                const int in_bytes = static_cast<int>(c_elems * kInElemBytes);
                const int wire_bytes = static_cast<int>(c_elems * kWireElemBytes);

                mbarrier_wait_parity(&mbar->empty[stage], ephase);
                uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;

                if (is_pure_copy) {
                    mbarrier_arrive_and_expect_tx(&mbar->computed[stage], in_bytes);
                    tma_load_in_chunk(smem_peer_slot, &mbar->computed[stage], seg_u_off + c_u_off, c_units, wrank);
                } else if (!has_peer_in) {
                    mbarrier_arrive_and_expect_tx(&mbar->full[stage], in_bytes);
                    tma_load_in_chunk(smem_in_slot, &mbar->full[stage], seg_u_off + c_u_off, c_units, wrank);
                } else {
                    const uint8_t* g_peer = src_peer_seg + c_u_off * kWireUnitBytes;
                    mbarrier_arrive_and_expect_tx(&mbar->full[stage], in_bytes + wire_bytes);
                    tma_load_in_chunk(smem_in_slot, &mbar->full[stage], seg_u_off + c_u_off, c_units, wrank);
                    tma_load_1d(smem_peer_slot, g_peer, &mbar->full[stage], wire_bytes, true);
                }
            }
        }
        load_iter += num_chunks;
    };

    auto tma_load_wire_pair_step = [&](const uint8_t* src_acc_seg,
                                       const uint8_t* src_peer_seg,
                                       size_t seg_units) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (lane_id == 0) {
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = load_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t ephase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);

                mbarrier_wait_parity(&mbar->empty[stage], ephase);
                uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;
                const uint8_t* g_acc = src_acc_seg + c_u_off * kWireUnitBytes;
                const uint8_t* g_peer = src_peer_seg + c_u_off * kWireUnitBytes;

                mbarrier_arrive_and_expect_tx(&mbar->full[stage], wire_bytes * 2);
                tma_load_1d(smem_in_slot, g_acc, &mbar->full[stage], wire_bytes, true);
                tma_load_1d(smem_peer_slot, g_peer, &mbar->full[stage], wire_bytes, true);
            }
        }
        load_iter += num_chunks;
    };

    auto tma_compute_step = [&](size_t seg_units,
                                bool has_peer_in,
                                bool is_final_out,
                                bool is_pure_copy) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (!is_pure_copy) {
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = comp_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t fphase = (full_phase_mask >> stage) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const int c_elems = static_cast<int>(c_units * kUnitElems);

                mbarrier_wait_parity(&mbar->full[stage], fphase);
                full_phase_mask ^= (1u << stage);

                uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                const uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;

                rs_tma_compute_chunk<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg>(
                    smem_in_slot, smem_peer_slot, c_elems, has_peer_in, is_final_out,
                    comp_tid, comp_bar_id, extra_mul, post_scale);

                tma_store_fence();
                rs_tma_comp_sync(comp_bar_id);
                if (comp_tid == 0) {
                    mbarrier_arrive(&mbar->computed[stage]);
                }
            }
        }
        comp_iter += num_chunks;
    };

    auto tma_compute_wire_step = [&](size_t seg_units, bool is_final_out) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        for (uint32_t c = 0; c < num_chunks; ++c) {
            const uint32_t iter = comp_iter + c;
            const uint32_t stage = iter % static_cast<uint32_t>(kStages);
            const uint32_t fphase = (full_phase_mask >> stage) & 1u;
            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
            const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
            const int c_elems = static_cast<int>(c_units * kUnitElems);

            mbarrier_wait_parity(&mbar->full[stage], fphase);
            full_phase_mask ^= (1u << stage);

            uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
            const uint8_t* smem_in_slot = smem_in_base + static_cast<size_t>(stage) * kInChunkStride;

            rs_tma_accum_wire_chunk<kWireBF16, kOutIsBF16, kNeedFinalScale>(
                smem_in_slot, smem_peer_slot, c_elems, is_final_out,
                comp_tid, comp_bar_id, post_scale);

            tma_store_fence();
            rs_tma_comp_sync(comp_bar_id);
            if (comp_tid == 0) {
                mbarrier_arrive(&mbar->computed[stage]);
            }
        }
        comp_iter += num_chunks;
    };

    auto tma_store_step = [&](uint8_t* dst_seg,
                              size_t seg_units,
                              bool is_final_out,
                              bool need_sys_fence) {
        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
        if (num_chunks == 0) return;
        if (lane_id == 0) {
            constexpr uint32_t kStoreWait = (kStages >= 4) ? 2u : 1u;
            const size_t dst_unit_bytes = is_final_out ? (kUnitElems * kOutElemBytes) : kWireUnitBytes;
            for (uint32_t c = 0; c < num_chunks; ++c) {
                const uint32_t iter = store_iter + c;
                const uint32_t stage = iter % static_cast<uint32_t>(kStages);
                const uint32_t cphase = (iter / static_cast<uint32_t>(kStages)) & 1u;
                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                const size_t c_units = (seg_units - c_u_off) < kChunkUnits ? (seg_units - c_u_off) : kChunkUnits;
                const int store_bytes = static_cast<int>(c_units * dst_unit_bytes);

                mbarrier_wait_parity(&mbar->computed[stage], cphase);
                const uint8_t* smem_peer_slot = smem_peer_base + static_cast<size_t>(stage) * kWireChunkStride;
                tma_store_1d<true>(smem_peer_slot, dst_seg + c_u_off * dst_unit_bytes, store_bytes, true);
                tma_store_wait<static_cast<int>(kStoreWait)>();
                if (c >= kStoreWait) {
                    const uint32_t done_stage = (iter - kStoreWait) % static_cast<uint32_t>(kStages);
                    mbarrier_arrive(&mbar->empty[done_stage]);
                }
            }
            tma_store_wait<0>();
            const uint32_t tail_drain = (num_chunks < kStoreWait) ? num_chunks : kStoreWait;
            for (uint32_t t = 0; t < tail_drain; ++t) {
                const uint32_t done_stage = (store_iter + num_chunks - tail_drain + t) % static_cast<uint32_t>(kStages);
                mbarrier_arrive(&mbar->empty[done_stage]);
            }
            if (!is_final_out || need_sys_fence) {
                if (need_sys_fence) {
                    rs_tma_drain_and_fence<true>();
                } else {
                    rs_tma_drain_and_fence<false>();
                }
            }
        }
        store_iter += num_chunks;
    };

    // =========================================================================
    // Mode 1: Single-Rank Fast Copy / Scale / Cast (single or multi-tensor)
    // =========================================================================
    if constexpr (kNumRanks == 1) {
        for (size_t s = static_cast<size_t>(wg); s < seg_batch; s += static_cast<size_t>(kTmaWG)) {
            const size_t seg_u_off = sm_u_start + s * kSlotUnits;
            const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
            uint8_t* dst_out = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

            if (wg_warp == kTmaLoadWarp) {
                tma_load_step(seg_u_off, 0, nullptr, seg_units, false, kPureCopySingleRank);
            } else if (wg_warp == kTmaStoreWarp) {
                tma_store_step(dst_out, seg_units, true, false);
            } else {
                tma_compute_step(seg_units, false, true, kPureCopySingleRank);
            }
        }
    }
    // =========================================================================
    // Mode 2: Single-Node NVLink (Hypernode Direct-Push or Bidirectional Ring)
    // =========================================================================
    else if constexpr (kNumNodes == 1 && kNumLocalRanks > 1) {
        if constexpr (kUseHypernodeDirect) {
            constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
            constexpr size_t kPerSmNvlBytes = kWgStride * static_cast<size_t>(kNvlRing) * kSlotBytes;
            constexpr int kDirectRing =
                (kPerSmNvlBytes >= 2ULL * static_cast<size_t>(kNumLocalRanks) * static_cast<size_t>(kChunkBytes))
                    ? 2
                    : 1;
            constexpr size_t kRawPeerSlotBytes =
                kPerSmNvlBytes / (static_cast<size_t>(kDirectRing) * static_cast<size_t>(kNumLocalRanks));
            constexpr size_t kPeerSlotBytes =
                (kRawPeerSlotBytes >= static_cast<size_t>(kChunkBytes))
                    ? ((kRawPeerSlotBytes / static_cast<size_t>(kChunkBytes)) * static_cast<size_t>(kChunkBytes))
                    : ((kRawPeerSlotBytes / kWireUnitBytes) * kWireUnitBytes);
            static_assert(!(kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect) ||
                              kPeerSlotBytes >= kWireUnitBytes,
                          "Direct-Push per-peer slot must hold >= 1 unit");
            static_assert(!(kNumNodes == 1 && kNumLocalRanks > 1 && kUseHypernodeDirect) ||
                              kChunkBytes <= 16384,
                          "Direct-Push register accumulator assumes kChunkBytes <= 16384");
            constexpr size_t kPeerSlotUnits = (kPeerSlotBytes >= kWireUnitBytes)
                                                  ? (kPeerSlotBytes / kWireUnitBytes)
                                                  : 1ULL;
            constexpr int kPeers = (kNumLocalRanks > 1) ? (kNumLocalRanks - 1) : 1;
            constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;

            constexpr int kAvailChunks = kTmaWG * kStages * 2;
            constexpr int kRecvOutStages = (kAvailChunks >= 6) ? 2 : 1;
            constexpr int kSendStages = (kAvailChunks >= 12) ? 4 : ((kAvailChunks >= 8) ? 3 : 2);
            constexpr int kRecvInStagesRaw = kAvailChunks - kSendStages - kRecvOutStages;
            constexpr int kRecvInStages = (kRecvInStagesRaw > 8) ? 8 : kRecvInStagesRaw;
            static_assert(kSendStages >= 2 && kRecvInStages >= 1 && kRecvOutStages >= 1,
                          "Direct-Push SMEM requires >= 4 chunk buffers");
            using HdMeta = RsTmaHdMeta<kSendStages, kRecvInStages, kRecvOutStages>;
            static_assert(sizeof(HdMeta) <= 256, "RsTmaHdMeta must fit within 256B header");

            auto* mbar_hd = reinterpret_cast<HdMeta*>(smem_dyn);
            uint8_t* send_smem = smem_dyn + 256;
            uint8_t* recv_in_smem = send_smem + static_cast<size_t>(kSendStages) * static_cast<size_t>(kChunkBytes);
            uint8_t* recv_out_smem = recv_in_smem + static_cast<size_t>(kRecvInStages) * static_cast<size_t>(kChunkBytes);

            if (threadIdx.x == 0) {
                #pragma unroll
                for (int st = 0; st < kSendStages; ++st) {
                    mbarrier_init(&mbar_hd->send_empty[st], 1);
                    mbarrier_init(&mbar_hd->send_full[st], 1);
                }
                #pragma unroll
                for (int st = 0; st < kRecvInStages; ++st) {
                    mbarrier_init(&mbar_hd->recv_in_empty[st], 1);
                    mbarrier_init(&mbar_hd->recv_in_full[st], 1);
                }
                #pragma unroll
                for (int st = 0; st < kRecvOutStages; ++st) {
                    mbarrier_init(&mbar_hd->recv_out_empty[st], 1);
                    mbarrier_init(&mbar_hd->recv_out_full[st], 1);
                }
                fence_barrier_init();
                #pragma unroll
                for (int st = 0; st < kSendStages; ++st) {
                    mbarrier_arrive(&mbar_hd->send_empty[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvInStages; ++st) {
                    mbarrier_arrive(&mbar_hd->recv_in_empty[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvOutStages; ++st) {
                    mbarrier_arrive(&mbar_hd->recv_out_empty[st]);
                }
            }
            __syncthreads();

            const size_t hd_seg_batch = ceil_div<size_t>(sm_units, kPeerSlotUnits);
            const uint64_t gstart = __ldg(
                rs_peer_direct_gstart_ptr<kNumLocalRanks>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id));

            auto my_peer_slot = [&](int ring_slot, int peer_idx) -> uint8_t* {
                return reinterpret_cast<uint8_t*>(gin_win_ptr)
                    + static_cast<size_t>(sm_id) * kPerSmNvlBytes
                    + (static_cast<size_t>(ring_slot) * static_cast<size_t>(kNumLocalRanks)
                       + static_cast<size_t>(peer_idx)) * kPeerSlotBytes;
            };

            auto hd_select_signal_batch = [&](size_t seg_cnt, uint32_t num_chunks) -> int {
                if constexpr (kNumLocalRanks <= 4) {
                    return (num_chunks <= 8 || seg_cnt > 1) ? kPeers : 1;
                } else {
                    const int b = (num_chunks <= 4) ? 8 : 4;
                    return (b < kPeers) ? b : kPeers;
                }
            };

            const int cta_warp = static_cast<int>(threadIdx.x) >> 5;
            const int cta_lane = static_cast<int>(threadIdx.x) & 31;

            if (cta_warp == 0) {
                if (cta_lane == 0) {
                    uint32_t s_iter = 0;
                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const size_t seg_u_off = sm_u_start + slot_idx * kPeerSlotUnits;
                        const size_t seg_units = (sm_u_end - seg_u_off) < kPeerSlotUnits
                                                     ? (sm_u_end - seg_u_off)
                                                     : kPeerSlotUnits;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                        for (int p = 0; p < kPeers; ++p) {
                            const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = s_iter % static_cast<uint32_t>(kSendStages);
                                const uint32_t phase = (s_iter / static_cast<uint32_t>(kSendStages)) & 1u;
                                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                           ? (seg_units - c_u_off)
                                                           : kChunkUnits;
                                const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                                mbarrier_wait_parity(&mbar_hd->send_empty[stage], phase);
                                mbarrier_arrive_and_expect_tx(&mbar_hd->send_full[stage], in_bytes);
                                tma_load_in_chunk(
                                    send_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes),
                                    &mbar_hd->send_full[stage], seg_u_off + c_u_off, c_units, dst_peer);
                                ++s_iter;
                            }
                        }
                    }
                }
            } else if (cta_warp == 1) {
                constexpr uint32_t kSendStoreWait = (kSendStages >= 4) ? 2u : 1u;
                uint32_t s_iter = 0;
                for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                    const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                    const int ring_slot = static_cast<int>(gslot % static_cast<uint64_t>(kDirectRing));
                    const size_t seg_u_off = sm_u_start + slot_idx * kPeerSlotUnits;
                    const size_t seg_units = (sm_u_end - seg_u_off) < kPeerSlotUnits
                                                 ? (sm_u_end - seg_u_off)
                                                 : kPeerSlotUnits;
                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                    const int batch_sz = hd_select_signal_batch(hd_seg_batch, num_chunks);

                    for (int b_start = 0; b_start < kPeers; b_start += batch_sz) {
                        const int b_end = (b_start + batch_sz < kPeers) ? (b_start + batch_sz) : kPeers;
                        const uint32_t batch_base_iter = s_iter;
                        const uint32_t batch_chunks = static_cast<uint32_t>(b_end - b_start) * num_chunks;

                        if (cta_lane == 0 && gslot >= static_cast<uint64_t>(kDirectRing)) {
                            const uint64_t need_ack = gslot + 1ULL - static_cast<uint64_t>(kDirectRing);
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                const uint64_t* ack_ld = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, dst_peer);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    ack_ld, need_ack, rank, dst_peer, cuda_device_id, "hd_ack", p,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                        }

                        if constexpr (kPureCopyStep0) {
                            if (cta_lane == 0) {
                                uint32_t b_local = 0;
                                for (int p = b_start; p < b_end; ++p) {
                                    const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                    uint8_t* dst_slot = rs_peer_data_ptr(
                                        dst_peer, local_rank, gmem_barrier, gin_win_ptr,
                                        my_peer_slot(ring_slot, local_rank));
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const uint32_t iter = batch_base_iter + b_local;
                                        const uint32_t stage = iter % static_cast<uint32_t>(kSendStages);
                                        const uint32_t phase = (iter / static_cast<uint32_t>(kSendStages)) & 1u;
                                        const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                        const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                                   ? (seg_units - c_u_off)
                                                                   : kChunkUnits;
                                        const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                                        mbarrier_wait_parity(&mbar_hd->send_full[stage], phase);
                                        const uint8_t* smem_slot =
                                            send_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                        tma_store_1d<true>(smem_slot, dst_slot + c_u_off * kWireUnitBytes, wire_bytes, true);
                                        tma_store_wait<static_cast<int>(kSendStoreWait)>();
                                        if (b_local >= kSendStoreWait) {
                                            const uint32_t done_stage =
                                                (iter - kSendStoreWait) % static_cast<uint32_t>(kSendStages);
                                            mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                        }
                                        ++b_local;
                                    }
                                }
                                tma_store_wait<0>();
                                const uint32_t tail = (batch_chunks < kSendStoreWait) ? batch_chunks : kSendStoreWait;
                                for (uint32_t t = 0; t < tail; ++t) {
                                    const uint32_t done_stage =
                                        (batch_base_iter + batch_chunks - tail + t) % static_cast<uint32_t>(kSendStages);
                                    mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                }
                                rs_tma_drain_and_fence<false>();
                            }
                        } else {
                            __syncwarp();
                            uint32_t b_local = 0;
                            for (int p = b_start; p < b_end; ++p) {
                                const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                uint8_t* dst_slot = rs_peer_data_ptr(
                                    dst_peer, local_rank, gmem_barrier, gin_win_ptr,
                                    my_peer_slot(ring_slot, local_rank));
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t iter = batch_base_iter + b_local;
                                    const uint32_t stage = iter % static_cast<uint32_t>(kSendStages);
                                    const uint32_t phase = (iter / static_cast<uint32_t>(kSendStages)) & 1u;
                                    const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                    const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                               ? (seg_units - c_u_off)
                                                               : kChunkUnits;
                                    const int c_elems = static_cast<int>(c_units * kUnitElems);
                                    const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                                    if (cta_lane == 0) {
                                        mbarrier_wait_parity(&mbar_hd->send_full[stage], phase);
                                    }
                                    __syncwarp();
                                    uint8_t* smem_slot =
                                        send_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                    rs_tma_hd_send_convert_chunk<kInIsBF16, kWireBF16, kMul>(
                                        smem_slot, c_elems, cta_lane, extra_mul);
                                    tma_store_fence();
                                    __syncwarp();
                                    if (cta_lane == 0) {
                                        tma_store_1d<true>(smem_slot, dst_slot + c_u_off * kWireUnitBytes, wire_bytes, true);
                                        tma_store_wait<static_cast<int>(kSendStoreWait)>();
                                        if (b_local >= kSendStoreWait) {
                                            const uint32_t done_stage =
                                                (iter - kSendStoreWait) % static_cast<uint32_t>(kSendStages);
                                            mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                        }
                                    }
                                    ++b_local;
                                }
                            }
                            if (cta_lane == 0) {
                                tma_store_wait<0>();
                                const uint32_t tail = (batch_chunks < kSendStoreWait) ? batch_chunks : kSendStoreWait;
                                for (uint32_t t = 0; t < tail; ++t) {
                                    const uint32_t done_stage =
                                        (batch_base_iter + batch_chunks - tail + t) % static_cast<uint32_t>(kSendStages);
                                    mbarrier_arrive(&mbar_hd->send_empty[done_stage]);
                                }
                                rs_tma_drain_and_fence<false>();
                            }
                        }

                        s_iter += batch_chunks;
                        __syncwarp();
                        const int b_cnt = b_end - b_start;
                        if (cta_lane < b_cnt) {
                            rs_fence_release_sys();
                        }
                        for (int p = b_start + cta_lane; p < b_end; p += 32) {
                            const int dst_peer = (local_rank + 1 + ((p + sm_id) % kPeers)) % kNumLocalRanks;
                            uint64_t* dst_sig = rs_peer_direct_data_sig_ptr<kNumLocalRanks>(
                                dst_peer, local_rank, gmem_barrier, gin_win_ptr, sm_id, local_rank);
                            rs_st_relaxed_sys_global(dst_sig, gslot + 1ULL);
                        }
                        __syncwarp();
                    }
                }
            } else if (cta_warp == 2) {
                if (cta_lane == 0) {
                    uint32_t r_iter = 0;
                    auto load_local_in_chunk = [&](size_t u_start, size_t c_units) {
                        const uint32_t stage = r_iter % static_cast<uint32_t>(kRecvInStages);
                        const uint32_t phase = (r_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                        const int in_bytes = static_cast<int>(c_units * kInUnitBytes);
                        mbarrier_wait_parity(&mbar_hd->recv_in_empty[stage], phase);
                        mbarrier_arrive_and_expect_tx(&mbar_hd->recv_in_full[stage], in_bytes);
                        tma_load_in_chunk(
                            recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes),
                            &mbar_hd->recv_in_full[stage], u_start, c_units, local_rank);
                        ++r_iter;
                    };
                    auto load_peer_wire_chunk = [&](int ring_slot, int src_peer, size_t c_u_off, size_t c_units) {
                        const uint32_t stage = r_iter % static_cast<uint32_t>(kRecvInStages);
                        const uint32_t phase = (r_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                        const int wire_bytes = static_cast<int>(c_units * kWireUnitBytes);
                        mbarrier_wait_parity(&mbar_hd->recv_in_empty[stage], phase);
                        mbarrier_arrive_and_expect_tx(&mbar_hd->recv_in_full[stage], wire_bytes);
                        tma_load_1d(
                            recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes),
                            my_peer_slot(ring_slot, src_peer) + c_u_off * kWireUnitBytes,
                            &mbar_hd->recv_in_full[stage],
                            wire_bytes, true);
                        ++r_iter;
                    };

                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                        const int ring_slot = static_cast<int>(gslot % static_cast<uint64_t>(kDirectRing));
                        const size_t seg_u_off = sm_u_start + slot_idx * kPeerSlotUnits;
                        const size_t seg_units = (sm_u_end - seg_u_off) < kPeerSlotUnits
                                                     ? (sm_u_end - seg_u_off)
                                                     : kPeerSlotUnits;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));

                        const size_t c0_units = (seg_units < kChunkUnits) ? seg_units : kChunkUnits;
                        load_local_in_chunk(seg_u_off, c0_units);

                        RsBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int done_cnt = 0;
                        auto bt = clock64();
                        while (done_cnt < kPeers) {
                            bool progressed = false;
                            for (int p = 0; p < kPeers; ++p) {
                                const int src_peer =
                                    (local_rank + kNumLocalRanks - 1 - ((p + sm_id) % kPeers)) % kNumLocalRanks;
                                if (done_bits.test(src_peer)) continue;
                                const uint64_t* sig_ld = rs_peer_direct_data_sig_ptr<kNumLocalRanks>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, src_peer);
                                if (ld_acquire_sys_global(sig_ld) < gslot + 1ULL) continue;
                                done_bits.set(src_peer);
                                s_hd_arrived_order[done_cnt++] = src_peer;
                                progressed = true;
                                load_peer_wire_chunk(ring_slot, src_peer, 0ULL, c0_units);
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("PACE RS TMA Direct-Push timeout rank=%d sm=%d gslot=%llu done=%d/%d mask=0x%llx\n",
                                       rank, sm_id, static_cast<unsigned long long>(gslot),
                                       done_cnt, kPeers, static_cast<unsigned long long>(done_bits.low64()));
                                __trap();
                            }
                        }

                        for (uint32_t c = 1; c < num_chunks; ++c) {
                            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                            const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                       ? (seg_units - c_u_off)
                                                       : kChunkUnits;
                            load_local_in_chunk(seg_u_off + c_u_off, c_units);
                            for (int idx = 0; idx < kPeers; ++idx) {
                                load_peer_wire_chunk(ring_slot, s_hd_arrived_order[idx], c_u_off, c_units);
                            }
                        }
                    }
                }
            } else if constexpr (kTmaWG >= 2) {
                if (cta_warp == 3) {
                    constexpr uint32_t kRecvOutWait = (kRecvOutStages >= 2) ? 1u : 0u;
                    constexpr size_t kDstUnitBytes = kUnitElems * kOutElemBytes;
                    uint32_t out_iter = 0;
                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                        const size_t seg_u_off = sm_u_start + slot_idx * kPeerSlotUnits;
                        const size_t seg_units = (sm_u_end - seg_u_off) < kPeerSlotUnits
                                                     ? (sm_u_end - seg_u_off)
                                                     : kPeerSlotUnits;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                        uint8_t* dst_out_seg = out_base + seg_u_off * kDstUnitBytes;

                        if (cta_lane == 0) {
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const uint32_t stage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                                const uint32_t phase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;
                                const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                                const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                           ? (seg_units - c_u_off)
                                                           : kChunkUnits;
                                const int store_bytes = static_cast<int>(c_units * kDstUnitBytes);
                                mbarrier_wait_parity(&mbar_hd->recv_out_full[stage], phase);
                                const uint8_t* smem_out =
                                    recv_out_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                tma_store_1d<true>(smem_out, dst_out_seg + c_u_off * kDstUnitBytes, store_bytes, true);
                                tma_store_wait<static_cast<int>(kRecvOutWait)>();
                                if (out_iter >= kRecvOutWait) {
                                    const uint32_t done_stage =
                                        (out_iter - kRecvOutWait) % static_cast<uint32_t>(kRecvOutStages);
                                    mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                                }
                                ++out_iter;
                            }
                        } else {
                            out_iter += num_chunks;
                        }

                        __syncwarp();
                        if (cta_lane < kPeers) {
                            rs_fence_release_sys();
                        }
                        for (int p = cta_lane; p < kPeers; p += 32) {
                            const int ack_peer = (local_rank + 1 + p) % kNumLocalRanks;
                            uint64_t* ack_st = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                                ack_peer, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, local_rank);
                            rs_st_relaxed_sys_global(ack_st, gslot + 1ULL);
                        }
                        __syncwarp();
                    }

                    if (cta_lane == 0) {
                        tma_store_wait<0>();
                        const uint32_t tail = (out_iter < kRecvOutWait) ? out_iter : kRecvOutWait;
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (out_iter - tail + t) % static_cast<uint32_t>(kRecvOutStages);
                            mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                        }
                        rs_tma_drain_and_fence<false>();
                    }
                } else {
                    const int rcomp_tid = static_cast<int>(threadIdx.x) - 128;
                    constexpr int kRCompBarId = 3;
                    uint32_t in_iter = 0;
                    uint32_t out_iter = 0;

                    for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                        const size_t seg_u_off = sm_u_start + slot_idx * kPeerSlotUnits;
                        const size_t seg_units = (sm_u_end - seg_u_off) < kPeerSlotUnits
                                                     ? (sm_u_end - seg_u_off)
                                                     : kPeerSlotUnits;
                        const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));

                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                            const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                       ? (seg_units - c_u_off)
                                                       : kChunkUnits;
                            const int c_elems = static_cast<int>(c_units * kUnitElems);

                            if constexpr (kWireBF16) {
                                const int n_vec8 = c_elems >> 3;
                                float4 acc[16];

                                {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const auto* in_v = reinterpret_cast<const int4*>(
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        const int idx = rcomp_tid + j * 128;
                                        if (idx < n_vec8) {
                                            float8 f = rs_bf16x8_to_f8(in_v[idx]);
                                            if constexpr (kMul) f = rs_f8_scale(f, extra_mul);
                                            acc[2 * j] = f.low;
                                            acc[2 * j + 1] = f.high;
                                        }
                                    }
                                    asm volatile("bar.sync %0, 128;" :: "r"(kRCompBarId) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                for (int p = 0; p < kPeers; ++p) {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const auto* peer_v = reinterpret_cast<const int4*>(
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        const int idx = rcomp_tid + j * 128;
                                        if (idx < n_vec8) {
                                            const float8 f = rs_bf16x8_to_f8(peer_v[idx]);
                                            acc[2 * j].x += f.low.x;
                                            acc[2 * j].y += f.low.y;
                                            acc[2 * j].z += f.low.z;
                                            acc[2 * j].w += f.low.w;
                                            acc[2 * j + 1].x += f.high.x;
                                            acc[2 * j + 1].y += f.high.y;
                                            acc[2 * j + 1].z += f.high.z;
                                            acc[2 * j + 1].w += f.high.w;
                                        }
                                    }
                                    asm volatile("bar.sync %0, 128;" :: "r"(kRCompBarId) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                {
                                    const uint32_t ostage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                                    const uint32_t ophase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                                    auto* out_v = reinterpret_cast<int4*>(
                                        recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        const int idx = rcomp_tid + j * 128;
                                        if (idx < n_vec8) {
                                            float8 f;
                                            f.low = acc[2 * j];
                                            f.high = acc[2 * j + 1];
                                            if constexpr (kNeedFinalScale) f = rs_f8_scale(f, post_scale);
                                            out_v[idx] = rs_f8_to_bf16x8(f);
                                        }
                                    }
                                    tma_store_fence();
                                    asm volatile("bar.sync %0, 128;" :: "r"(kRCompBarId) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_out_full[ostage]);
                                    ++out_iter;
                                }
                            } else {
                                const int n_f4 = c_elems >> 2;
                                float4 acc[8];

                                {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const uint8_t* smem_in =
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                    if constexpr (kInIsBF16) {
                                        const auto* in_v = reinterpret_cast<const int2*>(smem_in);
                                        #pragma unroll
                                        for (int j = 0; j < 8; ++j) {
                                            const int idx = rcomp_tid + j * 128;
                                            if (idx < n_f4) {
                                                float4 f = rs_bf16x4_to_f4(in_v[idx]);
                                                if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                                acc[j] = f;
                                            }
                                        }
                                    } else {
                                        const auto* in_v = reinterpret_cast<const float4*>(smem_in);
                                        #pragma unroll
                                        for (int j = 0; j < 8; ++j) {
                                            const int idx = rcomp_tid + j * 128;
                                            if (idx < n_f4) {
                                                float4 f = in_v[idx];
                                                if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                                acc[j] = f;
                                            }
                                        }
                                    }
                                    asm volatile("bar.sync %0, 128;" :: "r"(kRCompBarId) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                for (int p = 0; p < kPeers; ++p) {
                                    const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                    const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                    const auto* peer_v = reinterpret_cast<const float4*>(
                                        recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        const int idx = rcomp_tid + j * 128;
                                        if (idx < n_f4) {
                                            const float4 f = peer_v[idx];
                                            acc[j].x += f.x;
                                            acc[j].y += f.y;
                                            acc[j].z += f.z;
                                            acc[j].w += f.w;
                                        }
                                    }
                                    asm volatile("bar.sync %0, 128;" :: "r"(kRCompBarId) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                    ++in_iter;
                                }

                                {
                                    const uint32_t ostage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                                    const uint32_t ophase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;
                                    mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                                    uint8_t* smem_out =
                                        recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes);
                                    if constexpr (kOutIsBF16) {
                                        auto* out_v = reinterpret_cast<int2*>(smem_out);
                                        #pragma unroll
                                        for (int j = 0; j < 8; ++j) {
                                            const int idx = rcomp_tid + j * 128;
                                            if (idx < n_f4) {
                                                float4 f = acc[j];
                                                if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                                out_v[idx] = rs_f4_to_bf16x4(f);
                                            }
                                        }
                                    } else {
                                        auto* out_v = reinterpret_cast<float4*>(smem_out);
                                        #pragma unroll
                                        for (int j = 0; j < 8; ++j) {
                                            const int idx = rcomp_tid + j * 128;
                                            if (idx < n_f4) {
                                                float4 f = acc[j];
                                                if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                                out_v[idx] = f;
                                            }
                                        }
                                    }
                                    tma_store_fence();
                                    asm volatile("bar.sync %0, 128;" :: "r"(kRCompBarId) : "memory");
                                    if (rcomp_tid == 0) mbarrier_arrive(&mbar_hd->recv_out_full[ostage]);
                                    ++out_iter;
                                }
                            }
                        }
                    }
                }
            } else {
                constexpr uint32_t kRecvOutWait = (kRecvOutStages >= 2) ? 1u : 0u;
                constexpr size_t kDstUnitBytes = kUnitElems * kOutElemBytes;
                uint32_t in_iter = 0;
                uint32_t out_iter = 0;

                for (size_t slot_idx = 0; slot_idx < hd_seg_batch; ++slot_idx) {
                    const uint64_t gslot = gstart + static_cast<uint64_t>(slot_idx);
                    const size_t seg_u_off = sm_u_start + slot_idx * kPeerSlotUnits;
                    const size_t seg_units = (sm_u_end - seg_u_off) < kPeerSlotUnits
                                                 ? (sm_u_end - seg_u_off)
                                                 : kPeerSlotUnits;
                    const uint32_t num_chunks = static_cast<uint32_t>(ceil_div<size_t>(seg_units, kChunkUnits));
                    uint8_t* dst_out_seg = out_base + seg_u_off * kDstUnitBytes;

                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t c_u_off = static_cast<size_t>(c) * kChunkUnits;
                        const size_t c_units = (seg_units - c_u_off) < kChunkUnits
                                                   ? (seg_units - c_u_off)
                                                   : kChunkUnits;
                        const int c_elems = static_cast<int>(c_units * kUnitElems);
                        const int store_bytes = static_cast<int>(c_units * kDstUnitBytes);
                        const uint32_t ostage = out_iter % static_cast<uint32_t>(kRecvOutStages);
                        const uint32_t ophase = (out_iter / static_cast<uint32_t>(kRecvOutStages)) & 1u;

                        if constexpr (kWireBF16) {
                            const int n_vec8 = c_elems >> 3;
                            int4 acc[32];
                            {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const auto* in_v = reinterpret_cast<const int4*>(
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_vec8) {
                                        int4 v = in_v[idx];
                                        if constexpr (kMul) v = rs_bf16x8_scale(v, extra_mul);
                                        acc[j] = v;
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            for (int p = 0; p < kPeers; ++p) {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const auto* peer_v = reinterpret_cast<const int4*>(
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_vec8) {
                                        acc[j] = rs_bf16x8_reduce<false, false>(acc[j], peer_v[idx], 1.0f, 1.0f);
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                            __syncwarp();
                            auto* out_v = reinterpret_cast<int4*>(
                                recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes));
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                const int idx = cta_lane + j * 32;
                                if (idx < n_vec8) {
                                    int4 v = acc[j];
                                    if constexpr (kNeedFinalScale) v = rs_bf16x8_scale(v, post_scale);
                                    out_v[idx] = v;
                                }
                            }
                        } else {
                            const int n_f4 = c_elems >> 2;
                            float4 acc[32];
                            {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const uint8_t* smem_in =
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes);
                                if constexpr (kInIsBF16) {
                                    const auto* in_v = reinterpret_cast<const int2*>(smem_in);
                                    #pragma unroll
                                    for (int j = 0; j < 32; ++j) {
                                        const int idx = cta_lane + j * 32;
                                        if (idx < n_f4) {
                                            float4 f = rs_bf16x4_to_f4(in_v[idx]);
                                            if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                            acc[j] = f;
                                        }
                                    }
                                } else {
                                    const auto* in_v = reinterpret_cast<const float4*>(smem_in);
                                    #pragma unroll
                                    for (int j = 0; j < 32; ++j) {
                                        const int idx = cta_lane + j * 32;
                                        if (idx < n_f4) {
                                            float4 f = in_v[idx];
                                            if constexpr (kMul) f = rs_f4_scale(f, extra_mul);
                                            acc[j] = f;
                                        }
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            for (int p = 0; p < kPeers; ++p) {
                                const uint32_t stage = in_iter % static_cast<uint32_t>(kRecvInStages);
                                const uint32_t phase = (in_iter / static_cast<uint32_t>(kRecvInStages)) & 1u;
                                if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_in_full[stage], phase);
                                __syncwarp();
                                const auto* peer_v = reinterpret_cast<const float4*>(
                                    recv_in_smem + static_cast<size_t>(stage) * static_cast<size_t>(kChunkBytes));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_f4) {
                                        const float4 f = peer_v[idx];
                                        acc[j].x += f.x;
                                        acc[j].y += f.y;
                                        acc[j].z += f.z;
                                        acc[j].w += f.w;
                                    }
                                }
                                __syncwarp();
                                if (cta_lane == 0) mbarrier_arrive(&mbar_hd->recv_in_empty[stage]);
                                ++in_iter;
                            }
                            if (cta_lane == 0) mbarrier_wait_parity(&mbar_hd->recv_out_empty[ostage], ophase);
                            __syncwarp();
                            uint8_t* smem_out =
                                recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes);
                            if constexpr (kOutIsBF16) {
                                auto* out_v = reinterpret_cast<int2*>(smem_out);
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_f4) {
                                        float4 f = acc[j];
                                        if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                        out_v[idx] = rs_f4_to_bf16x4(f);
                                    }
                                }
                            } else {
                                auto* out_v = reinterpret_cast<float4*>(smem_out);
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) {
                                    const int idx = cta_lane + j * 32;
                                    if (idx < n_f4) {
                                        float4 f = acc[j];
                                        if constexpr (kNeedFinalScale) f = rs_f4_scale(f, post_scale);
                                        out_v[idx] = f;
                                    }
                                }
                            }
                        }

                        tma_store_fence();
                        __syncwarp();
                        if (cta_lane == 0) {
                            const uint8_t* smem_out =
                                recv_out_smem + static_cast<size_t>(ostage) * static_cast<size_t>(kChunkBytes);
                            tma_store_1d<true>(smem_out, dst_out_seg + c_u_off * kDstUnitBytes, store_bytes, true);
                            tma_store_wait<static_cast<int>(kRecvOutWait)>();
                            if (out_iter >= kRecvOutWait) {
                                const uint32_t done_stage =
                                    (out_iter - kRecvOutWait) % static_cast<uint32_t>(kRecvOutStages);
                                mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                            }
                        }
                        ++out_iter;
                    }

                    __syncwarp();
                    if (cta_lane < kPeers) {
                        rs_fence_release_sys();
                    }
                    for (int p = cta_lane; p < kPeers; p += 32) {
                        const int ack_peer = (local_rank + 1 + p) % kNumLocalRanks;
                        uint64_t* ack_st = rs_peer_direct_ack_sig_ptr<kNumLocalRanks>(
                            ack_peer, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, local_rank);
                        rs_st_relaxed_sys_global(ack_st, gslot + 1ULL);
                    }
                    __syncwarp();
                }

                if (cta_lane == 0) {
                    tma_store_wait<0>();
                    const uint32_t tail = (out_iter < kRecvOutWait) ? out_iter : kRecvOutWait;
                    for (uint32_t t = 0; t < tail; ++t) {
                        const uint32_t done_stage =
                            (out_iter - tail + t) % static_cast<uint32_t>(kRecvOutStages);
                        mbarrier_arrive(&mbar_hd->recv_out_empty[done_stage]);
                    }
                    rs_tma_drain_and_fence<false>();
                }
            }

            __syncthreads();
            if (threadIdx.x == 0) {
                if (hd_seg_batch > 0) {
                    st_na_global(
                        rs_peer_direct_gstart_ptr<kNumLocalRanks>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id),
                        gstart + static_cast<uint64_t>(hd_seg_batch));
                }
                #pragma unroll
                for (int st = 0; st < kSendStages; ++st) {
                    mbarrier_inval(&mbar_hd->send_empty[st]);
                    mbarrier_inval(&mbar_hd->send_full[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvInStages; ++st) {
                    mbarrier_inval(&mbar_hd->recv_in_empty[st]);
                    mbarrier_inval(&mbar_hd->recv_in_full[st]);
                }
                #pragma unroll
                for (int st = 0; st < kRecvOutStages; ++st) {
                    mbarrier_inval(&mbar_hd->recv_out_empty[st]);
                    mbarrier_inval(&mbar_hd->recv_out_full[st]);
                }
            }
            return;
        } else {
            const size_t eff_slot_units = kSlotUnits;
            const size_t mode2_seg_batch = ceil_div<size_t>(sm_units, eff_slot_units);

            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            const bool ccw = (num_sms >= 2) && ((sm_id & 1) != 0);
            const int nvl_next = ccw
                                     ? (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1))
                                     : (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1));
            const int nvl_prev = ccw
                                     ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                     : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));
            const int wrank_init = ccw
                                       ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                       : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));

            uint64_t prev_sig = gstart * static_cast<uint64_t>(kNumLocalRanks - 1);
            uint64_t next_ack = gstart * static_cast<uint64_t>(kNumLocalRanks - 1);

            const uint64_t* data_sig_ld = rs_intra_data_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            const uint64_t* ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
            uint64_t* data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);

            size_t my_segs = 0;
            for (size_t s = static_cast<size_t>(wg); s < mode2_seg_batch; s += static_cast<size_t>(kTmaWG)) {
                ++my_segs;
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                int wrank = wrank_init;
                for (int _w = 0; _w < kNumLocalRanks; ++_w) {
                    const bool has_peer_in = (_w != 0);
                    const bool is_final_out = (_w == kNumLocalRanks - 1);
                    const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                    if (has_peer_in) {
                        prev_sig += 1;
                    }
                    const int read_slot = static_cast<int>(prev_sig % kSafeNvlRing);

                    const uint64_t ack_before = next_ack;
                    if (!is_final_out) {
                        next_ack += 1;
                    }
                    const int write_slot = static_cast<int>(next_ack % kSafeNvlRing);

                    if (wg_warp == kTmaLoadWarp) {
                        const uint8_t* src_peer = nullptr;
                        if (has_peer_in) {
                            if (lane_id == 0) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    data_sig_ld, prev_sig, rank, nvl_prev, cuda_device_id, "_w", _w,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                gin_win_ptr, sm_id, wg, read_slot);
                        }
                        tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                    } else if (wg_warp == kTmaStoreWarp) {
                        uint8_t* dst_seg = dst_out_seg;
                        if (!is_final_out) {
                            if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kNvlRing)) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    ack_sig_ld, ack_before - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                    rank, nvl_next, cuda_device_id, "_w_ack", _w,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, write_slot);
                        }
                        tma_store_step(dst_seg, seg_units, is_final_out, false);
                        if (lane_id == 0) {
                            if (!is_final_out) {
                                st_release_sys_global(data_sig_st, next_ack);
                            }
                            if (has_peer_in) {
                                st_release_sys_global(ack_sig_st, prev_sig);
                            }
                        }
                    } else {
                        tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                    }

                    wrank = ccw
                                ? (wrank == kNumLocalRanks - 1 ? 0 : (wrank + 1))
                                : (wrank == 0 ? (kNumLocalRanks - 1) : (wrank - 1));
                }
            }

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }
    // =========================================================================
    // Mode 3: Pure-Inter Bidirectional Pipelined RDMA Ring (num_nodes > 1, Nlr == 1)
    //   - kTmaWG independent WGs (default 2 when use_wg=true)
    //   - Bidirectional across SMs (even sm_id CW, odd sm_id CCW)
    //   - Lead-ahead / windowed RDMA pipelining via rs_for_each_sn
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks == 1) {
        ncclGin gin{devComm, sm_id};
        ncclTeam world = ncclTeamWorld(devComm);

        const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
        const bool ccw = (num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0);
        const int rdma_next = ccw
                                  ? (rank == 0 ? (kNumRanks - 1) : (rank - 1))
                                  : (rank == kNumRanks - 1 ? 0 : (rank + 1));
        const int rdma_prev = ccw
                                  ? (rank == kNumRanks - 1 ? 0 : (rank + 1))
                                  : (rank == 0 ? (kNumRanks - 1) : (rank - 1));
        const uint32_t data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        constexpr size_t kTargetSegs = static_cast<size_t>((kTmaWG > 1) ? (2 * kTmaWG) : 2);
        const size_t eff_slot_units = rs_tma_select_eff_slot_units(
            sm_units, kSlotUnits, kChunkUnits, kWireUnitBytes, kTargetSegs);
        const size_t mode3_seg_batch = (sm_units > 0) ? ceil_div<size_t>(sm_units, eff_slot_units) : 0ULL;

        const size_t my_segs = (static_cast<size_t>(wg) < mode3_seg_batch)
                                   ? ((mode3_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                      static_cast<size_t>(kTmaWG))
                                   : 0ULL;

        rs_for_each_sn<kNumNodes, kRdmaRing>(
            gstart, my_segs,
            [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                const bool has_peer_in = (_w != 0);
                const bool is_final_out = (_w == kNumRanks - 1);
                const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                const int read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);

                const uint64_t ack_before = rdma_push_seq;
                const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                const int wrank = ccw
                                      ? ((rank + 1 + _w) % kNumRanks)
                                      : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                if (wg_warp == kTmaLoadWarp) {
                    const uint8_t* src_peer = nullptr;
                    if (has_peer_in) {
                        if (lane_id == 0) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        src_peer = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                            gin_win_ptr, alloc_sms, sm_id, wg, read_slot);
                    }
                    tma_load_step(seg_u_off, wrank, src_peer, seg_units, has_peer_in, is_pure_copy);
                } else if (wg_warp == kTmaStoreWarp) {
                    uint8_t* dst_seg = dst_out_seg;
                    if (!is_final_out) {
                        if (lane_id == 0 && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin, ack_sig_idx, ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                rank, rdma_next, cuda_device_id, "_w_ack", _w,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        dst_seg = rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                            gin_win_ptr, alloc_sms, sm_id, wg, write_slot);
                    }
                    tma_store_step(dst_seg, seg_units, is_final_out, !is_final_out);
                    if (lane_id == 0 && (!is_final_out || has_peer_in)) {
                        if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                        if (!is_final_out) {
                            const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                alloc_sms, sm_id, wg, write_slot);
                            const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                alloc_sms, sm_id, wg, write_slot);
                            gin.put(world, rdma_next, gin_win, dst_off, gin_win, src_off,
                                    seg_wire_bytes, ncclGin_SignalInc{data_sig_idx});
                        }
                        if (has_peer_in) {
                            gin.signal(world, rdma_prev, ncclGin_SignalInc{ack_sig_idx});
                        }
                        if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                    }
                } else {
                    tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                }
            });

        __syncthreads();
        if (wg_tid == 0 && my_segs > 0) {
            st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                         gstart + static_cast<uint64_t>(my_segs));
        }
    }
    // =========================================================================
    // Mode 4: Mixed Outer Rail-Aligned RDMA Ring + Inner NVL (Direct-Push or Ring)
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks > 1) {
        ncclGin gin{devComm, sm_id};
        ncclTeam world = ncclTeamWorld(devComm);

        const int rdma_next_node = (node_id == kNumNodes - 1) ? 0 : (node_id + 1);
        const int rdma_prev_node = (node_id == 0) ? (kNumNodes - 1) : (node_id - 1);
        const int rdma_next_peer = rdma_next_node * kNumLocalRanks + local_rank;
        const int rdma_prev_peer = rdma_prev_node * kNumLocalRanks + local_rank;

        const uint32_t rdma_data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t rdma_ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        if constexpr (kUseHypernodeDirect) {
            constexpr bool kNeedScratchAcc = (!kInIsBF16 && kOutIsBF16);
            constexpr int kDirectRing = (kNeedScratchAcc && kNvlRing > 1)
                                            ? (kNvlRing - 1)
                                            : (kNvlRing > 0 ? kNvlRing : 1);
            constexpr int kPeers = kNumLocalRanks - 1;
            constexpr int kLead = ((kDirectRing - 1) < kPeers) ? (kDirectRing - 1) : kPeers;
            static_assert(!(kUseHypernodeDirect && kNumNodes > 1 && kNumLocalRanks > 1) || kDirectRing >= 1,
                          "RS Multi-Node Hypernode Direct-Push requires kDirectRing >= 1");

            const size_t my_segs = (static_cast<size_t>(wg) < seg_batch)
                                       ? ((seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                          static_cast<size_t>(kTmaWG))
                                       : 0ULL;

            const uint64_t gstart = __ldg(
                rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                    local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            uint64_t nvl_step = gstart * static_cast<uint64_t>(kNumNodes);

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                    const size_t seg_u_off = sm_u_start + s * kSlotUnits;
                    const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    const bool has_rdma_in = (_n != 0);
                    const bool has_rdma_out = (_n != kNumNodes - 1);

                    const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                    const int rdma_read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);
                    const uint64_t rdma_ack_before = rdma_push_seq;
                    const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                    const int rdma_write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    const int self_shard = wnode * kNumLocalRanks + local_rank;

                    uint8_t* rdma_send_seg = has_rdma_out
                                                 ? rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                                       gin_win_ptr, alloc_sms, sm_id, wg, rdma_write_slot)
                                                 : dst_out_seg;
                    uint8_t* final_seg = has_rdma_out ? rdma_send_seg : dst_out_seg;
                    uint8_t* acc_seg = has_rdma_out
                                           ? rdma_send_seg
                                           : (kNeedScratchAcc
                                                  ? rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                                        gin_win_ptr, sm_id, wg, kNvlRing - 1)
                                                  : dst_out_seg);

                    const uint64_t gstep_base = nvl_step * static_cast<uint64_t>(kPeers);
                    ++nvl_step;

                    bool rdma_send_ready = !has_rdma_out;
                    auto ensure_rdma_send_ready = [&]() {
                        if (!rdma_send_ready) {
                            if (lane_id == 0 && rdma_ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin, rdma_ack_sig_idx, rdma_ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                    rank, rdma_next_peer, cuda_device_id, "_n_ack", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            rdma_send_ready = true;
                        }
                    };

                    if (has_rdma_in) {
                        if (wg_warp == kTmaLoadWarp) {
                            if (lane_id == 0) {
                                rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                    gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                    cuda_device_id, "_n", _n,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            const uint8_t* src_rdma = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                gin_win_ptr, alloc_sms, sm_id, wg, rdma_read_slot);
                            tma_load_step(seg_u_off, self_shard, src_rdma, seg_units, true, false);
                        } else if (wg_warp == kTmaStoreWarp) {
                            ensure_rdma_send_ready();
                            tma_store_step(acc_seg, seg_units, false, false);
                            if (lane_id == 0) {
                                mbarrier_arrive(&mbar->acc_done);
                                if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                            }
                        } else {
                            tma_compute_step(seg_units, true, false, false);
                        }
                    }

                    auto do_send = [&](int k) {
                        const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                        const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                        const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                        const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                        const int dst_local = (local_rank + d) % kNumLocalRanks;
                        const int dst_shard = wnode * kNumLocalRanks + dst_local;

                        if (wg_warp == kTmaLoadWarp) {
                            tma_load_step(seg_u_off, dst_shard, nullptr, seg_units, false, kPureCopyStep0);
                        } else if (wg_warp == kTmaStoreWarp) {
                            if (lane_id == 0 && ep > 1ULL) {
                                const uint64_t* dst_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    dst_free_ptr, ep - 1ULL, rank, node_id * kNumLocalRanks + dst_local,
                                    cuda_device_id, "hd_free", k,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            tma_store_step(dst_seg, seg_units, false, false);
                            if (lane_id == 0) {
                                uint64_t* dst_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                st_release_sys_global(dst_data_ptr, ep);
                            }
                        } else {
                            tma_compute_step(seg_units, false, false, kPureCopyStep0);
                        }
                    };

                    auto do_recv = [&](int k) {
                        const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                        const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                        const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                        const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                        const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                        const bool fold_self_input = (!has_rdma_in) && (k == 0);
                        const bool is_last_k = (k == kPeers - 1);
                        const bool is_final_out = is_last_k && (!has_rdma_out);
                        const bool writes_rdma_now = is_last_k && has_rdma_out;

                        if (wg_warp == kTmaLoadWarp) {
                            if (lane_id == 0) {
                                const uint64_t* my_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    my_data_ptr, ep, rank, node_id * kNumLocalRanks + src_local,
                                    cuda_device_id, "hd_data", k,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                                if (!fold_self_input) {
                                    mbarrier_wait_parity(&mbar->acc_done, acc_phase);
                                    acc_phase ^= 1u;
                                }
                            }
                            const uint8_t* src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                gin_win_ptr, sm_id, wg, m);
                            if (fold_self_input) {
                                tma_load_step(seg_u_off, self_shard, src_peer, seg_units, true, false);
                            } else {
                                tma_load_wire_pair_step(acc_seg, src_peer, seg_units);
                            }
                        } else if (wg_warp == kTmaStoreWarp) {
                            ensure_rdma_send_ready();
                            uint8_t* dst_seg = is_last_k ? final_seg : acc_seg;
                            tma_store_step(dst_seg, seg_units, is_final_out, writes_rdma_now);
                            if (lane_id == 0) {
                                if (!is_last_k) {
                                    mbarrier_arrive(&mbar->acc_done);
                                }
                                if (writes_rdma_now) {
                                    const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                    gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                            seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                    if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                                }
                                uint64_t* my_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                st_release_sys_global(my_free_ptr, ep);
                            }
                        } else {
                            if (fold_self_input) {
                                tma_compute_step(seg_units, true, is_final_out, false);
                            } else {
                                tma_compute_wire_step(seg_units, is_final_out);
                            }
                        }
                    };

                    if constexpr (kLead == 0) {
                        for (int k = 0; k < kPeers; ++k) {
                            do_send(k);
                            do_recv(k);
                        }
                    } else {
                        for (int k = 0; k < kLead; ++k) {
                            do_send(k);
                        }
                        for (int k = kLead; k < kPeers; ++k) {
                            do_recv(k - kLead);
                            do_send(k);
                        }
                        for (int k = kPeers - kLead; k < kPeers; ++k) {
                            do_recv(k);
                        }
                    }
                });

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(
                    rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                        local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                    gstart + static_cast<uint64_t>(my_segs));
            }
        } else {
            const size_t eff_slot_units = kSlotUnits;
            const size_t mode4_seg_batch = ceil_div<size_t>(sm_units, eff_slot_units);
            const size_t my_segs = (static_cast<size_t>(wg) < mode4_seg_batch)
                                       ? ((mode4_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kTmaWG) - 1) /
                                          static_cast<size_t>(kTmaWG))
                                       : 0ULL;

            const uint64_t gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));

            const bool nvl_ccw = (num_sms >= 2) && ((sm_id & 1) != 0);
            const int nvl_next_local = nvl_ccw
                                           ? (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1))
                                           : (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1));
            const int nvl_prev_local = nvl_ccw
                                           ? (local_rank == kNumLocalRanks - 1 ? 0 : (local_rank + 1))
                                           : (local_rank == 0 ? (kNumLocalRanks - 1) : (local_rank - 1));
            const int nvl_next_peer = node_id * kNumLocalRanks + nvl_next_local;
            const int nvl_prev_peer = node_id * kNumLocalRanks + nvl_prev_local;

            const uint64_t* nvl_data_sig_ld = rs_intra_data_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            const uint64_t* nvl_ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
            uint64_t* nvl_data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* nvl_ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev_local, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);

            uint64_t nvl_prev_sig = gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));
            uint64_t nvl_next_ack = gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * static_cast<size_t>(kTmaWG);
                    const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                    const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                    const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                    uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                    const bool has_rdma_in = (_n != 0);
                    const bool has_rdma_out = (_n != kNumNodes - 1);

                    const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                    const int rdma_read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);

                    const uint64_t rdma_ack_before = rdma_push_seq;
                    const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                    const int rdma_write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    int wlocal = nvl_ccw
                                     ? ((local_rank + kNumNodes - _n) % kNumLocalRanks)
                                     : ((local_rank - kNumNodes + _n + kNumRanks) % kNumLocalRanks);
                    for (int _l = 0; _l < kNumLocalRanks; ++_l) {
                        const bool has_nvl_in = (_l != 0);
                        const bool has_nvl_out = (_l != kNumLocalRanks - 1);
                        const bool reads_rdma = (!has_nvl_in) && has_rdma_in;
                        const bool has_peer_in = has_nvl_in || reads_rdma;
                        const bool writes_rdma = (!has_nvl_out) && has_rdma_out;
                        const bool is_final_out = (!has_nvl_out) && (!has_rdma_out);
                        const bool is_pure_copy = (!has_peer_in) && kPureCopyStep0;

                        if (has_nvl_in) {
                            nvl_prev_sig += 1;
                        }
                        const int nvl_read_slot = static_cast<int>(nvl_prev_sig % kSafeNvlRing);

                        const uint64_t nvl_ack_before = nvl_next_ack;
                        if (has_nvl_out) {
                            nvl_next_ack += 1;
                        }
                        const int nvl_write_slot = static_cast<int>(nvl_next_ack % kSafeNvlRing);

                        const int current_rank = wnode * kNumLocalRanks + wlocal;

                        if (wg_warp == kTmaLoadWarp) {
                            const uint8_t* src_peer = nullptr;
                            if (reads_rdma) {
                                if (lane_id == 0) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                        cuda_device_id, "_n", _n,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                    gin_win_ptr, alloc_sms, sm_id, wg, rdma_read_slot);
                            } else if (has_nvl_in) {
                                if (lane_id == 0) {
                                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                        nvl_data_sig_ld, nvl_prev_sig, rank, nvl_prev_peer,
                                        cuda_device_id, "_l", _l,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                src_peer = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                    gin_win_ptr, sm_id, wg, nvl_read_slot);
                            }
                            tma_load_step(seg_u_off, current_rank, src_peer, seg_units, has_peer_in, is_pure_copy);
                        } else if (wg_warp == kTmaStoreWarp) {
                            uint8_t* dst_seg = dst_out_seg;
                            if (has_nvl_out) {
                                if (lane_id == 0 && nvl_ack_before >= static_cast<uint64_t>(kNvlRing)) {
                                    rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                        nvl_ack_sig_ld, nvl_ack_before - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                        rank, nvl_next_peer, cuda_device_id, "_l_ack", _l,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                    nvl_next_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, nvl_write_slot);
                            } else if (writes_rdma) {
                                if (lane_id == 0 && rdma_ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                        gin, rdma_ack_sig_idx, rdma_ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                        rank, rdma_next_peer, cuda_device_id, "_n_ack", _n,
                                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                                }
                                dst_seg = rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                    gin_win_ptr, alloc_sms, sm_id, wg, rdma_write_slot);
                            }

                            tma_store_step(dst_seg, seg_units, is_final_out, writes_rdma);

                            if (lane_id == 0) {
                                if (has_nvl_out) {
                                    st_release_sys_global(nvl_data_sig_st, nvl_next_ack);
                                } else if (writes_rdma) {
                                    const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                        alloc_sms, sm_id, wg, rdma_write_slot);
                                    if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                    gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                            seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                    if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                                }
                                if (has_nvl_in) {
                                    st_release_sys_global(nvl_ack_sig_st, nvl_prev_sig);
                                }
                                if (reads_rdma) {
                                    if constexpr (kTmaWG > 1) rs_gin_lock(&s_gin_lock);
                                    gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                                    if constexpr (kTmaWG > 1) rs_gin_unlock(&s_gin_lock);
                                }
                            }
                        } else {
                            tma_compute_step(seg_units, has_peer_in, is_final_out, is_pure_copy);
                        }

                        wlocal = nvl_ccw
                                     ? ((wlocal == kNumLocalRanks - 1) ? 0 : (wlocal + 1))
                                     : ((wlocal == 0) ? (kNumLocalRanks - 1) : (wlocal - 1));
                    }
                });

            __syncthreads();
            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }

    if (wg_warp == kTmaStoreWarp && lane_id == 0) {
        rs_tma_drain_and_fence<false>();
    }
    __syncthreads();
    if (wg_tid == 0) {
        #pragma unroll
        for (int st = 0; st < kStages; ++st) {
            mbarrier_inval(&mbar->empty[st]);
            mbarrier_inval(&mbar->full[st]);
            mbarrier_inval(&mbar->computed[st]);
        }
        mbarrier_inval(&mbar->acc_done);
    }
#else
    (void)extra_mul;
    (void)extra_post_mul;
    (void)in_ptr;
    (void)per_rank_elems;
    (void)args;
    (void)nargs;
    (void)out_ptr;
    (void)gin_win;
    (void)gin_win_ptr;
    (void)gmem_barrier;
    (void)round_n;
    (void)rank;
    (void)devComm;
    (void)arrival_sig_base;
    (void)cuda_device_id;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        printf("pace_reduce_scatter_tma_ring requires sm_90+\n");
        __trap();
    }
#endif
}
