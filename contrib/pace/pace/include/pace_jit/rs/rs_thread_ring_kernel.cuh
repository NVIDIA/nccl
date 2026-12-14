#pragma once

#include <pace_jit/rs/rs_common.cuh>

namespace pace_rs_cfg {
#ifndef PACE_RS_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif
#ifndef PACE_RS_HAS_ACTIVE_WG
constexpr int kActiveWG = (kNumNodes > 1 && kUseWG) ? 2 : (kUseWG ? kWG : 1);
#endif
#ifndef PACE_RS_HAS_ALLOC_SMS
constexpr int kAllocSms = 0;
#endif
}  // namespace pace_rs_cfg

// Expects `namespace pace_rs_cfg` constexpr specialization constants injected
// by the host JIT launcher before including this header:
//   kInIsBF16, kWireBF16, kMul, kOutMode, kAligned, kSingleTensor,
//   kNumLocalRanks, kNumRanks, kNumNodes, kUseWG, kWG, kNvlRing, kRdmaRing,
//   kSlotBytes, kChunkBytes, kStages, kUseF8, kDirect16, kUseHypernodeDirect

namespace pace_rs {

constexpr int kThreadCtaThreads = GIN_CTA_THREADS;  // 1024

template <int kWG>
__device__ __forceinline__ void rs_wg_sync(int wg) {
    constexpr int kWGthreads = kThreadCtaThreads / kWG;
    static_assert(kWG <= 15 || kWGthreads <= 32,
                  "bar.sync IDs are 0..15; named-barrier path requires kWG <= 15");
    if constexpr (kWGthreads > 32) {
        asm volatile("bar.sync %0, %1;" :: "r"(wg + 1), "n"(kWGthreads) : "memory");
    } else {
        __syncwarp();
    }
}

// =============================================================================
// Direct 256-bit (float8) Step Core: sm_100+ / sm_120+ 32B-aligned fast path
// =============================================================================
template <int kUF, bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg>
__device__ __forceinline__ void rs_thread_step_f8(
    int tid, int gsize, size_t n_units,
    const uint8_t* in_seg, const uint8_t* peer_seg, uint8_t* dst_seg,
    bool has_peer_in, bool is_final_out, float extra_mul, float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    const size_t stride = static_cast<size_t>(gsize) * static_cast<size_t>(kUF);
    const size_t main_n = (n_units / stride) * stride;

    if constexpr (kWireBF16) {
        // 16 BF16 per float8 (32B in, 32B wire, 32B out)
        const auto* src0 = reinterpret_cast<const float8*>(in_seg);
        const auto* src1 = reinterpret_cast<const float8*>(peer_seg);
        auto* dst = reinterpret_cast<float8*>(dst_seg);

        auto process_body = [&](size_t base, bool is_tail) {
            float8 v0[kUF];
            float8 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) v0[j] = ld_nc_global(src0 + idx);
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) v1[j] = ld_nc_global(src1 + idx);
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_bf16x16_reduce<kMul, true>(v0[j], v1[j], extra_mul, post_scale);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_bf16x16_reduce<kMul, false>(v0[j], v1[j], extra_mul, 1.0f);
                    }
                }
            } else if constexpr (kMul) {
                const float s = is_final_out ? (extra_mul * post_scale) : extra_mul;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                        v0[j] = rs_bf16x16_scale(v0[j], s);
                }
            } else if (is_final_out && kNeedFinalScale) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                        v0[j] = rs_bf16x16_scale(v0[j], post_scale);
                }
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) st_na_global(dst + idx, v0[j]);
            }
        };

        for (size_t i = static_cast<size_t>(tid); i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + static_cast<size_t>(tid), true);
    } else if constexpr (kInIsBF16) {
        // 8 elems per unit: 16B int4 in -> 32B float8 wire/out
        const auto* src0 = reinterpret_cast<const int4*>(in_seg);
        const auto* src1 = reinterpret_cast<const float8*>(peer_seg);
        auto* dst = reinterpret_cast<float8*>(dst_seg);

        auto process_body = [&](size_t base, bool is_tail) {
            int4 raw0[kUF];
            float8 v0[kUF];
            float8 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) raw0[j] = ld_nc_global(src0 + idx);
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) v1[j] = ld_nc_global(src1 + idx);
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f8_reduce<kMul, true>(rs_bf16x8_to_f8(raw0[j]), v1[j], extra_mul, post_scale);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f8_reduce<kMul, false>(rs_bf16x8_to_f8(raw0[j]), v1[j], extra_mul, 1.0f);
                    }
                }
            } else {
                const float s = is_final_out
                                    ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                    : extra_mul;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units) {
                        float8 f = rs_bf16x8_to_f8(raw0[j]);
                        if (kMul || (is_final_out && kNeedFinalScale)) f = rs_f8_scale(f, s);
                        v0[j] = f;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) st_na_global(dst + idx, v0[j]);
            }
        };

        for (size_t i = static_cast<size_t>(tid); i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + static_cast<size_t>(tid), true);
    } else {
        // FP32 -> FP32 wire -> FP32 or BF16 out (8 FP32 per float8)
        const auto* src0 = reinterpret_cast<const float8*>(in_seg);
        const auto* src1 = reinterpret_cast<const float8*>(peer_seg);
        auto* dst_f8 = reinterpret_cast<float8*>(dst_seg);
        auto* dst_bf = reinterpret_cast<int4*>(dst_seg);

        auto process_body = [&](size_t base, bool is_tail) {
            float8 v0[kUF];
            float8 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) v0[j] = ld_nc_global(src0 + idx);
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) v1[j] = ld_nc_global(src1 + idx);
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f8_reduce<kMul, true>(v0[j], v1[j], extra_mul, post_scale);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f8_reduce<kMul, false>(v0[j], v1[j], extra_mul, 1.0f);
                    }
                }
            } else if (kMul || (is_final_out && kNeedFinalScale)) {
                const float s = is_final_out
                                    ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                    : extra_mul;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                        v0[j] = rs_f8_scale(v0[j], s);
                }
            }
            if (kOutIsBF16 && is_final_out) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) st_na_global(dst_bf + idx, rs_f8_to_bf16x8(v0[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) st_na_global(dst_f8 + idx, v0[j]);
                }
            }
        };

        for (size_t i = static_cast<size_t>(tid); i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + static_cast<size_t>(tid), true);
    }
}

// =============================================================================
// Direct 128-bit (int4 / float4) Step Core: 16B-aligned single-tensor fast path
// =============================================================================
template <int kUF, bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg>
__device__ __forceinline__ void rs_thread_step_v16(
    int tid, int gsize, size_t n_units,
    const uint8_t* in_seg, const uint8_t* peer_seg, uint8_t* dst_seg,
    bool has_peer_in, bool is_final_out, float extra_mul, float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    const size_t stride = static_cast<size_t>(gsize) * static_cast<size_t>(kUF);
    const size_t main_n = (n_units / stride) * stride;

    if constexpr (kWireBF16) {
        // 8 BF16 per int4 (16B in, 16B wire, 16B out)
        const auto* src0 = reinterpret_cast<const int4*>(in_seg);
        const auto* src1 = reinterpret_cast<const int4*>(peer_seg);
        auto* dst = reinterpret_cast<int4*>(dst_seg);

        auto process_body = [&](size_t base, bool is_tail) {
            int4 v0[kUF];
            int4 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) v0[j] = ld_nc_global(src0 + idx);
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) v1[j] = ld_nc_global(src1 + idx);
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_bf16x8_reduce<kMul, true>(v0[j], v1[j], extra_mul, post_scale);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_bf16x8_reduce<kMul, false>(v0[j], v1[j], extra_mul, 1.0f);
                    }
                }
            } else if constexpr (kMul) {
                const float s = is_final_out ? (extra_mul * post_scale) : extra_mul;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                        v0[j] = rs_bf16x8_scale(v0[j], s);
                }
            } else if (is_final_out && kNeedFinalScale) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                        v0[j] = rs_bf16x8_scale(v0[j], post_scale);
                }
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) st_na_global(dst + idx, v0[j]);
            }
        };

        for (size_t i = static_cast<size_t>(tid); i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + static_cast<size_t>(tid), true);
    } else if constexpr (kInIsBF16) {
        // 4 elems per unit: 8B int2 in -> 16B float4 wire/out
        const auto* src0 = reinterpret_cast<const int2*>(in_seg);
        const auto* src1 = reinterpret_cast<const float4*>(peer_seg);
        auto* dst = reinterpret_cast<float4*>(dst_seg);

        auto process_body = [&](size_t base, bool is_tail) {
            int2 raw0[kUF];
            float4 v0[kUF];
            float4 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) raw0[j] = ld_nc_global(src0 + idx);
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) v1[j] = ld_nc_global(src1 + idx);
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f4_reduce<kMul, true>(rs_bf16x4_to_f4(raw0[j]), v1[j], extra_mul, post_scale);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f4_reduce<kMul, false>(rs_bf16x4_to_f4(raw0[j]), v1[j], extra_mul, 1.0f);
                    }
                }
            } else {
                const float s = is_final_out
                                    ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                    : extra_mul;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units) {
                        float4 f = rs_bf16x4_to_f4(raw0[j]);
                        if (kMul || (is_final_out && kNeedFinalScale)) f = rs_f4_scale(f, s);
                        v0[j] = f;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) st_na_global(dst + idx, v0[j]);
            }
        };

        for (size_t i = static_cast<size_t>(tid); i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + static_cast<size_t>(tid), true);
    } else {
        // FP32 -> FP32 wire -> FP32 or BF16 out (4 FP32 per float4)
        const auto* src0 = reinterpret_cast<const float4*>(in_seg);
        const auto* src1 = reinterpret_cast<const float4*>(peer_seg);
        auto* dst_f4 = reinterpret_cast<float4*>(dst_seg);
        auto* dst_bf = reinterpret_cast<int2*>(dst_seg);

        auto process_body = [&](size_t base, bool is_tail) {
            float4 v0[kUF];
            float4 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const size_t idx = base + static_cast<size_t>(j) * gsize;
                if (!is_tail || idx < n_units) v0[j] = ld_nc_global(src0 + idx);
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) v1[j] = ld_nc_global(src1 + idx);
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f4_reduce<kMul, true>(v0[j], v1[j], extra_mul, post_scale);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                            v0[j] = rs_f4_reduce<kMul, false>(v0[j], v1[j], extra_mul, 1.0f);
                    }
                }
            } else if (kMul || (is_final_out && kNeedFinalScale)) {
                const float s = is_final_out
                                    ? ((kMul ? extra_mul : 1.0f) * (kNeedFinalScale ? post_scale : 1.0f))
                                    : extra_mul;
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + static_cast<size_t>(j) * gsize) < n_units)
                        v0[j] = rs_f4_scale(v0[j], s);
                }
            }
            if (kOutIsBF16 && is_final_out) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) st_na_global(dst_bf + idx, rs_f4_to_bf16x4(v0[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const size_t idx = base + static_cast<size_t>(j) * gsize;
                    if (!is_tail || idx < n_units) st_na_global(dst_f4 + idx, v0[j]);
                }
            }
        };

        for (size_t i = static_cast<size_t>(tid); i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + static_cast<size_t>(tid), true);
    }
}

// =============================================================================
// General Multi-Tensor / Unaligned / Tail-Padded Step Core (4-element units)
// =============================================================================
template <int kUF, bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, bool kNeedAvg,
          bool kAligned, bool kSingleTensor>
__device__ __forceinline__ void rs_thread_step_general(
    int tid, int gsize, int n_u4, int u4_start, int wrank,
    size_t nargs, const uint64_t* args,
    const int* prefix_elem, const int* rank_elems, const uint64_t* full_elems,
    const RS_locator& base_locator,
    const uint8_t* peer_seg, uint8_t* dst_seg,
    bool has_peer_in, bool is_final_out, float extra_mul, float post_scale) {
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    const int stride = gsize * kUF;
    const int main_n = (n_u4 / stride) * stride;
    RS_locator locator = base_locator;

    if constexpr (kWireBF16) {
        // 4 BF16 per int2 (8B wire, 8B out)
        const auto* src1 = reinterpret_cast<const int2*>(peer_seg);
        auto* dst = reinterpret_cast<int2*>(dst_seg);

        auto process_body = [&](int base, bool is_tail) {
            if (!has_peer_in && !kMul && !(is_final_out && kNeedFinalScale)) {
                int2 v0[kUF];
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) {
                        v0[j] = rs_unified_ld_bf16x4_raw<kAligned, kSingleTensor>(
                            nargs, args, prefix_elem, rank_elems, full_elems, wrank, u4_start + idx, locator);
                    }
                }
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) st_na_global(dst + idx, v0[j]);
                }
            } else {
                float4 v0[kUF];
                int2 p1[kUF];
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) {
                        v0[j] = rs_unified_ld_f4_mul<true, kAligned, kSingleTensor, kMul>(
                            nargs, args, prefix_elem, rank_elems, full_elems, wrank, u4_start + idx, locator, extra_mul);
                    }
                }
                if (has_peer_in) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        const int idx = base + j * gsize;
                        if (!is_tail || idx < n_u4) p1[j] = ld_nc_global(src1 + idx);
                    }
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + j * gsize) < n_u4) {
                            const float4 f1 = rs_bf16x4_to_f4(p1[j]);
                            v0[j].x += f1.x;
                            v0[j].y += f1.y;
                            v0[j].z += f1.z;
                            v0[j].w += f1.w;
                        }
                    }
                }
                if (is_final_out && kNeedFinalScale) {
                    #pragma unroll
                    for (int j = 0; j < kUF; ++j) {
                        if (!is_tail || (base + j * gsize) < n_u4) v0[j] = rs_f4_scale(v0[j], post_scale);
                    }
                }
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) st_na_global(dst + idx, rs_f4_to_bf16x4(v0[j]));
                }
            }
        };

        for (int i = tid; i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + tid, true);
    } else {
        // 4 elems per float4 (16B wire; 16B FP32 or 8B BF16 out)
        const auto* src1 = reinterpret_cast<const float4*>(peer_seg);
        auto* dst_f4 = reinterpret_cast<float4*>(dst_seg);
        auto* dst_bf = reinterpret_cast<int2*>(dst_seg);

        auto process_body = [&](int base, bool is_tail) {
            float4 v0[kUF];
            float4 v1[kUF];
            #pragma unroll
            for (int j = 0; j < kUF; ++j) {
                const int idx = base + j * gsize;
                if (!is_tail || idx < n_u4) {
                    v0[j] = rs_unified_ld_f4_mul<kInIsBF16, kAligned, kSingleTensor, kMul>(
                        nargs, args, prefix_elem, rank_elems, full_elems, wrank, u4_start + idx, locator, extra_mul);
                }
            }
            if (has_peer_in) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) v1[j] = ld_nc_global(src1 + idx);
                }
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + j * gsize) < n_u4) {
                        v0[j].x += v1[j].x;
                        v0[j].y += v1[j].y;
                        v0[j].z += v1[j].z;
                        v0[j].w += v1[j].w;
                    }
                }
            }
            if (is_final_out && kNeedFinalScale) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    if (!is_tail || (base + j * gsize) < n_u4) v0[j] = rs_f4_scale(v0[j], post_scale);
                }
            }
            if (kOutIsBF16 && is_final_out) {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) st_na_global(dst_bf + idx, rs_f4_to_bf16x4(v0[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < kUF; ++j) {
                    const int idx = base + j * gsize;
                    if (!is_tail || idx < n_u4) st_na_global(dst_f4 + idx, v0[j]);
                }
            }
        };

        for (int i = tid; i < main_n; i += stride) {
            process_body(i, false);
        }
        process_body(main_n + tid, true);
    }
}

// =============================================================================
// Wire-to-Wire Accumulation Core (for Hypernode Direct-Push Recv(k >= 1))
// =============================================================================
template <bool kUseF8, bool kDirect16, bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale>
__device__ __forceinline__ void rs_thread_accum_wire(
    int tid, int gsize, size_t n_units,
    const uint8_t* acc_seg, const uint8_t* peer_seg, uint8_t* dst_seg,
    bool is_final_out, float post_scale) {
    if constexpr (kUseF8) {
        if constexpr (kWireBF16) {
            const auto* s0 = reinterpret_cast<const float8*>(acc_seg);
            const auto* s1 = reinterpret_cast<const float8*>(peer_seg);
            auto* dst = reinterpret_cast<float8*>(dst_seg);
            for (size_t i = static_cast<size_t>(tid); i < n_units; i += static_cast<size_t>(gsize)) {
                const float8 a = ld_nc_global(s0 + i);
                const float8 b = ld_nc_global(s1 + i);
                const float8 r = (is_final_out && kNeedFinalScale)
                                     ? rs_bf16x16_reduce<false, true>(a, b, 1.0f, post_scale)
                                     : rs_bf16x16_reduce<false, false>(a, b, 1.0f, 1.0f);
                st_na_global(dst + i, r);
            }
        } else {
            const auto* s0 = reinterpret_cast<const float8*>(acc_seg);
            const auto* s1 = reinterpret_cast<const float8*>(peer_seg);
            auto* dst_f8 = reinterpret_cast<float8*>(dst_seg);
            auto* dst_bf = reinterpret_cast<int4*>(dst_seg);
            for (size_t i = static_cast<size_t>(tid); i < n_units; i += static_cast<size_t>(gsize)) {
                const float8 a = ld_nc_global(s0 + i);
                const float8 b = ld_nc_global(s1 + i);
                const float8 r = (is_final_out && kNeedFinalScale)
                                     ? rs_f8_reduce<false, true>(a, b, 1.0f, post_scale)
                                     : rs_f8_reduce<false, false>(a, b, 1.0f, 1.0f);
                if (kOutIsBF16 && is_final_out) {
                    st_na_global(dst_bf + i, rs_f8_to_bf16x8(r));
                } else {
                    st_na_global(dst_f8 + i, r);
                }
            }
        }
    } else if constexpr (kDirect16) {
        if constexpr (kWireBF16) {
            const auto* s0 = reinterpret_cast<const int4*>(acc_seg);
            const auto* s1 = reinterpret_cast<const int4*>(peer_seg);
            auto* dst = reinterpret_cast<int4*>(dst_seg);
            for (size_t i = static_cast<size_t>(tid); i < n_units; i += static_cast<size_t>(gsize)) {
                const int4 a = ld_nc_global(s0 + i);
                const int4 b = ld_nc_global(s1 + i);
                const int4 r = (is_final_out && kNeedFinalScale)
                                   ? rs_bf16x8_reduce<false, true>(a, b, 1.0f, post_scale)
                                   : rs_bf16x8_reduce<false, false>(a, b, 1.0f, 1.0f);
                st_na_global(dst + i, r);
            }
        } else {
            const auto* s0 = reinterpret_cast<const float4*>(acc_seg);
            const auto* s1 = reinterpret_cast<const float4*>(peer_seg);
            auto* dst_f4 = reinterpret_cast<float4*>(dst_seg);
            auto* dst_bf = reinterpret_cast<int2*>(dst_seg);
            for (size_t i = static_cast<size_t>(tid); i < n_units; i += static_cast<size_t>(gsize)) {
                const float4 a = ld_nc_global(s0 + i);
                const float4 b = ld_nc_global(s1 + i);
                const float4 r = (is_final_out && kNeedFinalScale)
                                     ? rs_f4_reduce<false, true>(a, b, 1.0f, post_scale)
                                     : rs_f4_reduce<false, false>(a, b, 1.0f, 1.0f);
                if (kOutIsBF16 && is_final_out) {
                    st_na_global(dst_bf + i, rs_f4_to_bf16x4(r));
                } else {
                    st_na_global(dst_f4 + i, r);
                }
            }
        }
    } else {
        if constexpr (kWireBF16) {
            const auto* s0 = reinterpret_cast<const int2*>(acc_seg);
            const auto* s1 = reinterpret_cast<const int2*>(peer_seg);
            auto* dst = reinterpret_cast<int2*>(dst_seg);
            for (size_t i = static_cast<size_t>(tid); i < n_units; i += static_cast<size_t>(gsize)) {
                const int2 a = ld_nc_global(s0 + i);
                const int2 b = ld_nc_global(s1 + i);
                const int2 r = (is_final_out && kNeedFinalScale)
                                   ? rs_bf16x4_reduce<false, true>(a, b, 1.0f, post_scale)
                                   : rs_bf16x4_reduce<false, false>(a, b, 1.0f, 1.0f);
                st_na_global(dst + i, r);
            }
        } else {
            const auto* s0 = reinterpret_cast<const float4*>(acc_seg);
            const auto* s1 = reinterpret_cast<const float4*>(peer_seg);
            auto* dst_f4 = reinterpret_cast<float4*>(dst_seg);
            auto* dst_bf = reinterpret_cast<int2*>(dst_seg);
            for (size_t i = static_cast<size_t>(tid); i < n_units; i += static_cast<size_t>(gsize)) {
                const float4 a = ld_nc_global(s0 + i);
                const float4 b = ld_nc_global(s1 + i);
                const float4 r = (is_final_out && kNeedFinalScale)
                                     ? rs_f4_reduce<false, true>(a, b, 1.0f, post_scale)
                                     : rs_f4_reduce<false, false>(a, b, 1.0f, 1.0f);
                if (kOutIsBF16 && is_final_out) {
                    st_na_global(dst_bf + i, rs_f4_to_bf16x4(r));
                } else {
                    st_na_global(dst_f4 + i, r);
                }
            }
        }
    }
}

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__(pace_rs::kThreadCtaThreads, 1)
pace_reduce_scatter_thread_ring(
    const float extra_mul,
    const float extra_post_mul,
    uint64_t* args,
    size_t nargs,
    void* out_ptr,
    ncclWindow_t gin_win,
    void* gin_win_ptr,
    int* gmem_barrier,
    int round_n,
    int rank,
    ncclDevComm devComm,
    int arrival_sig_base,
    int cuda_device_id) {
    using namespace pace_rs;
    using namespace pace_rs_cfg;

    constexpr bool kNeedAvg = (kOutMode == kOutModeAvg || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kOutIsBF16 = (kOutMode == kOutModeCastBF16 || kOutMode == kOutModeAvgCastBF16);
    constexpr size_t kInElemBytes = kInIsBF16 ? 2 : 4;
    constexpr size_t kWireElemBytes = kWireBF16 ? 2 : 4;
    constexpr size_t kOutElemBytes = kOutIsBF16 ? 2 : 4;

    // Select work unit size based on compile-time specialization tier:
    //   1. kUseF8:    32B wire unit (16 BF16 or 8 FP32), single-tensor 32B-aligned, no tail pad
    //   2. kDirect16: 16B wire unit (8 BF16 or 4 FP32), single-tensor 16B-aligned, no tail pad
    //   3. General:   4-element unit (8B BF16 or 16B FP32), supports multi-tensor / unaligned / tail pad
    constexpr bool kIsDirect = kUseF8 || kDirect16;
    constexpr size_t kWireUnitBytes = kUseF8 ? 32 : (kDirect16 ? 16 : (kWireBF16 ? 8 : 16));
    constexpr size_t kUnitElems = kWireUnitBytes / kWireElemBytes;
    constexpr size_t kSlotUnits = kSlotBytes / kWireUnitBytes;
    constexpr uint64_t kSafeNvlRing = (kNvlRing > 0) ? static_cast<uint64_t>(kNvlRing) : 1ULL;
    constexpr uint64_t kSafeRdmaRing = (kRdmaRing > 0) ? static_cast<uint64_t>(kRdmaRing) : 1ULL;

    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;
    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);
    const int alloc_sms = (kAllocSms > 0) ? kAllocSms : num_sms;

    rs_emit_arrival_beacon<kNumLocalRanks, kNumNodes>(
        devComm, rank, local_rank, node_id, arrival_sig_base);

    // Per-tensor metadata (only loaded into shared memory for multi-tensor general path)
    __shared__ int prefix_elem[kIsDirect || kSingleTensor ? 1 : kMaxTensors];
    __shared__ int rank_elems[kIsDirect || kSingleTensor ? 1 : kMaxTensors];
    __shared__ uint64_t full_elems[kIsDirect || kSingleTensor ? 1 : kMaxTensors];

    const uint8_t* direct_in_base = nullptr;
    size_t direct_in_rank_stride_bytes = 0;
    RS_locator base_locator{};
    base_locator.t = -1;
    size_t total_units = 0;

    if constexpr (kIsDirect) {
        const uint64_t in_addr = __ldg(args);
        const uint64_t chunks = __ldg(args + 1);
        const uint64_t chunk_elements = __ldg(args + 2);
        const size_t per_rank_elems = static_cast<size_t>((chunks / static_cast<uint64_t>(kNumRanks)) * chunk_elements);
        direct_in_base = reinterpret_cast<const uint8_t*>(in_addr);
        direct_in_rank_stride_bytes = per_rank_elems * kInElemBytes;
        total_units = per_rank_elems / kUnitElems;
    } else if constexpr (kSingleTensor) {
        const uint64_t in_addr = __ldg(args);
        const uint32_t chunks = static_cast<uint32_t>(__ldg(args + 1));
        const uint32_t chunk_elements = static_cast<uint32_t>(__ldg(args + 2));
        const uint32_t rank_chunk = ceil_div<uint32_t>(chunks, static_cast<uint32_t>(kNumRanks));
        const uint32_t per_rank = rank_chunk * chunk_elements;
        const uint32_t aligned_per_rank = align_up<uint32_t>(per_rank, 4u);
        base_locator.t = 0;
        base_locator.cache_lb = 0;
        base_locator.cache_bound = static_cast<int>(aligned_per_rank);
        base_locator.cache_per_rank = static_cast<int>(per_rank);
        base_locator.cache_ptr = in_addr;
        base_locator.full_elems = static_cast<uint64_t>(chunks) * static_cast<uint64_t>(chunk_elements);
        total_units = static_cast<size_t>(aligned_per_rank >> 2);
    } else {
        DEVICE_ASSERT(nargs <= kMaxTensors);
        for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(nargs); i += static_cast<int>(blockDim.x)) {
            const uint32_t chunks = static_cast<uint32_t>(__ldg(args + i * 4 + 1));
            const uint32_t chunk_elements = static_cast<uint32_t>(__ldg(args + i * 4 + 2));
            const uint32_t rank_chunk = ceil_div<uint32_t>(chunks, static_cast<uint32_t>(kNumRanks));
            const uint32_t per_rank = rank_chunk * chunk_elements;
            rank_elems[i] = static_cast<int>(per_rank);
            prefix_elem[i] = static_cast<int>(align_up<uint32_t>(per_rank, 4u));
            full_elems[i] = static_cast<uint64_t>(chunks) * static_cast<uint64_t>(chunk_elements);
        }
        __syncthreads();
        if ((threadIdx.x >> 5) == 0) {
            hillis_steele_sum<EAGER_SCOPE_WARP>(prefix_elem, static_cast<int>(nargs), static_cast<int>(threadIdx.x));
        }
        __syncthreads();
        total_units = static_cast<size_t>(ceil_div<int>(prefix_elem[nargs - 1], 4));
    }

    size_t sm_u_start = 0, sm_u_end = 0;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    const size_t seg_batch = ceil_div<size_t>(sm_units, kSlotUnits);
    if (seg_batch == 0) {
        return;
    }

    const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
    const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(out_ptr);

    auto run_step = [&](int tid, int gsize, size_t seg_u_off, size_t seg_units, int wrank,
                        const uint8_t* peer_seg, uint8_t* dst_seg,
                        bool has_peer_in, bool is_final_out) {
        if constexpr (kUseF8) {
            const uint8_t* in_seg = direct_in_base + static_cast<size_t>(wrank) * direct_in_rank_stride_bytes +
                                    seg_u_off * (kUnitElems * kInElemBytes);
            rs_thread_step_f8<4, kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg>(
                tid, gsize, seg_units, in_seg, peer_seg, dst_seg,
                has_peer_in, is_final_out, extra_mul, post_scale);
        } else if constexpr (kDirect16) {
            const uint8_t* in_seg = direct_in_base + static_cast<size_t>(wrank) * direct_in_rank_stride_bytes +
                                    seg_u_off * (kUnitElems * kInElemBytes);
            rs_thread_step_v16<8, kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg>(
                tid, gsize, seg_units, in_seg, peer_seg, dst_seg,
                has_peer_in, is_final_out, extra_mul, post_scale);
        } else {
            rs_thread_step_general<8, kInIsBF16, kWireBF16, kOutIsBF16, kMul, kNeedAvg, kAligned, kSingleTensor>(
                tid, gsize, static_cast<int>(seg_units), static_cast<int>(seg_u_off), wrank,
                nargs, args, prefix_elem, rank_elems, full_elems, base_locator,
                peer_seg, dst_seg, has_peer_in, is_final_out, extra_mul, post_scale);
        }
    };

    // =========================================================================
    // Mode 1: Single-Rank Pure Copy / Scale / Cast
    // =========================================================================
    if constexpr (kNumRanks == 1) {
        uint8_t* dst_out = out_base + sm_u_start * (kUnitElems * kOutElemBytes);
        run_step(static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x),
                 sm_u_start, sm_units, 0, nullptr, dst_out, false, true);
    }
    // =========================================================================
    // Mode 2: Single-Node NVLink (Hypernode Direct-Push or Bidirectional Ring)
    // =========================================================================
    else if constexpr (kNumNodes == 1 && kNumLocalRanks > 1) {
        static_assert(kActiveWG >= 1 && kActiveWG <= kWG && (kThreadCtaThreads % kActiveWG) == 0,
                      "kActiveWG must divide kThreadCtaThreads and be <= kWG");
        constexpr int kActiveWGthreads = kThreadCtaThreads / kActiveWG;

        if constexpr (kUseHypernodeDirect) {
            const bool wg_work = kUseWG && (kActiveWG >= 2) && (seg_batch >= 2);
            const int wg = wg_work ? static_cast<int>(threadIdx.x) / kActiveWGthreads : 0;
            const int wg_tid = wg_work ? static_cast<int>(threadIdx.x) % kActiveWGthreads : static_cast<int>(threadIdx.x);
            const int wg_size = wg_work ? kActiveWGthreads : kThreadCtaThreads;
            const size_t wg_step = wg_work ? static_cast<size_t>(kActiveWG) : 1;

            constexpr bool kNeedFinalScale = kNeedAvg || kMul;
            constexpr bool kNeedScratchAcc = (!kInIsBF16 && kOutIsBF16 && kNumLocalRanks > 2);
            constexpr int kDirectRing = (kNeedScratchAcc && kNvlRing > 1)
                                            ? (kNvlRing - 1)
                                            : (kNvlRing > 0 ? kNvlRing : 1);
            constexpr int kPeers = kNumLocalRanks - 1;
            constexpr int kLead = ((kDirectRing - 1) < kPeers) ? (kDirectRing - 1) : kPeers;

            const uint64_t my_gstart = __ldg(
                rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                    local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            uint64_t seg_seq = my_gstart;

            for (size_t s = static_cast<size_t>(wg); s < seg_batch; s += wg_step) {
                const size_t seg_u_off = sm_u_start + s * kSlotUnits;
                const size_t seg_units = (sm_u_end - seg_u_off) < kSlotUnits ? (sm_u_end - seg_u_off) : kSlotUnits;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);
                uint8_t* acc_seg = kNeedScratchAcc
                                       ? rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                             gin_win_ptr, sm_id, wg, kNvlRing - 1)
                                       : dst_out_seg;
                const uint64_t gstep_base = seg_seq * static_cast<uint64_t>(kPeers);

                auto do_send = [&](int k) {
                    const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                    const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                    const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                    const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                    const int dst_local = (local_rank + d) % kNumLocalRanks;

                    if (ep > 1ULL) {
                        if (wg_tid == 0) {
                            const uint64_t* dst_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                dst_free_ptr, ep - 1ULL, rank, dst_local, cuda_device_id, "hd_free", k,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                    }
                    uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                        dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                    run_step(wg_tid, wg_size, seg_u_off, seg_units, dst_local, nullptr, dst_seg, false, false);
                    wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                    if (wg_tid == 0) {
                        uint64_t* dst_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                            dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                        st_release_sys_global(dst_data_ptr, ep);
                    }
                };

                auto do_recv = [&](int k) {
                    const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                    const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                    const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                    const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                    const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                    const bool is_first_recv = (k == 0);
                    const bool is_final_out = (k == kPeers - 1);

                    if (wg_tid == 0) {
                        const uint64_t* my_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                            local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                        rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                            my_data_ptr, ep, rank, src_local, cuda_device_id, "hd_data", k,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();

                    const uint8_t* peer_seg = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                        gin_win_ptr, sm_id, wg, m);
                    uint8_t* dst_seg = is_final_out ? dst_out_seg : acc_seg;
                    if (is_first_recv) {
                        run_step(wg_tid, wg_size, seg_u_off, seg_units, local_rank, peer_seg, dst_seg, true, is_final_out);
                    } else {
                        rs_thread_accum_wire<kUseF8, kDirect16, kWireBF16, kOutIsBF16, kNeedFinalScale>(
                            wg_tid, wg_size, seg_units, acc_seg, peer_seg, dst_seg, is_final_out, post_scale);
                    }
                    wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                    if (wg_tid == 0) {
                        uint64_t* my_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                            local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                        st_release_sys_global(my_free_ptr, ep);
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
                ++seg_seq;
            }

            if (wg_tid == 0) {
                const size_t my_segs = wg_work
                                           ? ((static_cast<size_t>(wg) < seg_batch)
                                                  ? ((seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kActiveWG) - 1) / static_cast<size_t>(kActiveWG))
                                                  : 0ULL)
                                           : seg_batch;
                if (my_segs > 0) {
                    st_na_global(
                        rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                            local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                        my_gstart + static_cast<uint64_t>(my_segs));
                }
            }
        } else {
            const size_t eff_slot_units = kSlotUnits;
            const size_t mode2_seg_batch = (sm_units > 0) ? ceil_div<size_t>(sm_units, eff_slot_units) : 0ULL;

            const bool wg_work = kUseWG && (kActiveWG >= 2) && (mode2_seg_batch >= 2);
            const int wg = wg_work ? static_cast<int>(threadIdx.x) / kActiveWGthreads : 0;
            const int wg_tid = wg_work ? static_cast<int>(threadIdx.x) % kActiveWGthreads : static_cast<int>(threadIdx.x);
            const int wg_size = wg_work ? kActiveWGthreads : kThreadCtaThreads;
            const size_t wg_step = wg_work ? static_cast<size_t>(kActiveWG) : 1;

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

            const uint64_t my_gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            uint64_t prev_sig = my_gstart * static_cast<uint64_t>(kNumLocalRanks - 1);
            uint64_t next_ack = my_gstart * static_cast<uint64_t>(kNumLocalRanks - 1);

            const uint64_t* data_sig_ld = rs_intra_data_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            const uint64_t* ack_sig_ld = rs_intra_ack_sig_ptr<kWG>(local_rank, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);
            uint64_t* data_sig_st = rs_intra_data_sig_ptr<kWG>(nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg);
            uint64_t* ack_sig_st = rs_intra_ack_sig_ptr<kWG>(nvl_prev, local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg);

            constexpr int kAckLane = (kActiveWGthreads > 32) ? 32 : 0;

            for (size_t s = static_cast<size_t>(wg); s < mode2_seg_batch; s += wg_step) {
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                int wrank = wrank_init;
                for (int _w = 0; _w < kNumLocalRanks; ++_w) {
                    const bool has_peer_in = (_w != 0);
                    const bool is_final_out = (_w == kNumLocalRanks - 1);

                    if (has_peer_in) {
                        prev_sig += 1;
                        if (wg_tid == 0) {
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                data_sig_ld, prev_sig, rank, nvl_prev, cuda_device_id, "_w", _w,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                    }
                    if (!is_final_out) {
                        if (wg_tid == kAckLane && next_ack >= static_cast<uint64_t>(kNvlRing)) {
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                ack_sig_ld, next_ack - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                rank, nvl_next, cuda_device_id, "_w_ack", _w,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        next_ack += 1;
                    }
                    wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();

                    const int read_slot = static_cast<int>(prev_sig % kSafeNvlRing);
                    const int write_slot = static_cast<int>(next_ack % kSafeNvlRing);
                    const uint8_t* peer_seg = has_peer_in
                                                  ? rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                                        gin_win_ptr, sm_id, wg, read_slot)
                                                  : nullptr;
                    uint8_t* dst_seg = is_final_out
                                           ? dst_out_seg
                                           : rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                                 nvl_next, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, write_slot);

                    run_step(wg_tid, wg_size, seg_u_off, seg_units, wrank, peer_seg, dst_seg, has_peer_in, is_final_out);

                    wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                    if (wg_tid == 0) {
                        if (!is_final_out) {
                            st_release_sys_global(data_sig_st, next_ack);
                        }
                        if (has_peer_in) {
                            st_release_sys_global(ack_sig_st, prev_sig);
                        }
                    }

                    wrank = ccw
                                ? (wrank == kNumLocalRanks - 1 ? 0 : (wrank + 1))
                                : (wrank == 0 ? (kNumLocalRanks - 1) : (wrank - 1));
                }
            }

            if (wg_tid == 0) {
                const size_t my_segs = wg_work
                                           ? ((static_cast<size_t>(wg) < mode2_seg_batch)
                                                  ? ((mode2_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kActiveWG) - 1) / static_cast<size_t>(kActiveWG))
                                                  : 0ULL)
                                           : mode2_seg_batch;
                if (my_segs > 0) {
                    st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                                 my_gstart + static_cast<uint64_t>(my_segs));
                }
            }
        }
    }
    // =========================================================================
    // Mode 3: Pure-Inter Bidirectional Pipelined RDMA Ring (num_nodes > 1, Nlr == 1)
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks == 1) {
        ncclGin gin{devComm, sm_id};
        ncclTeam world = ncclTeamWorld(devComm);

        __shared__ int s_gin_lock;
        if (threadIdx.x == 0) {
            s_gin_lock = 0;
        }
        __syncthreads();

        static_assert(kActiveWG >= 1 && kActiveWG <= kWG && (kThreadCtaThreads % kActiveWG) == 0,
                      "kActiveWG must divide kThreadCtaThreads and be <= kWG");
        constexpr size_t kMinSlotUnitsRaw = ceil_div<size_t>(65536ULL, kWireUnitBytes);
        constexpr size_t kMinSlotUnits = (kMinSlotUnitsRaw < kSlotUnits) ? kMinSlotUnitsRaw : kSlotUnits;
        size_t eff_slot_units = kSlotUnits;
        constexpr size_t kTargetSegs = static_cast<size_t>((kUseWG && kActiveWG >= 2) ? (2 * kActiveWG) : 2);
        if (sm_units > 0 && sm_units < kSlotUnits * kTargetSegs) {
            eff_slot_units = ceil_div<size_t>(sm_units, kTargetSegs);
            if (eff_slot_units < kMinSlotUnits) eff_slot_units = kMinSlotUnits;
            if (eff_slot_units > kSlotUnits) eff_slot_units = kSlotUnits;
        }
        const size_t mode3_seg_batch = (sm_units > 0) ? ceil_div<size_t>(sm_units, eff_slot_units) : 0ULL;

        const bool wg_work = kUseWG && (kActiveWG >= 2) && (mode3_seg_batch >= 2);
        constexpr int kActiveWGthreads = kThreadCtaThreads / kActiveWG;
        const int wg = wg_work ? static_cast<int>(threadIdx.x) / kActiveWGthreads : 0;
        const int wg_tid = wg_work ? static_cast<int>(threadIdx.x) % kActiveWGthreads : static_cast<int>(threadIdx.x);
        const int wg_size = wg_work ? kActiveWGthreads : kThreadCtaThreads;
        const size_t wg_step = wg_work ? static_cast<size_t>(kActiveWG) : 1;
        constexpr int kAckLane = (kActiveWGthreads > 32) ? 32 : 0;

        const uint64_t my_gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
        const bool ccw = (num_sms >= 2) && (kNumRanks >= 2) && ((sm_id & 1) != 0);
        const int rdma_next = ccw
                                  ? (rank == 0 ? (kNumRanks - 1) : (rank - 1))
                                  : (rank == kNumRanks - 1 ? 0 : (rank + 1));
        const int rdma_prev = ccw
                                  ? (rank == kNumRanks - 1 ? 0 : (rank + 1))
                                  : (rank == 0 ? (kNumRanks - 1) : (rank - 1));
        const uint32_t data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
        const uint32_t ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

        const size_t my_segs = wg_work
                                   ? ((static_cast<size_t>(wg) < mode3_seg_batch)
                                          ? ((mode3_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kActiveWG) - 1) / static_cast<size_t>(kActiveWG))
                                          : 0ULL)
                                   : mode3_seg_batch;

        rs_for_each_sn<kNumNodes, kRdmaRing>(
            my_gstart, my_segs,
            [&](size_t s_idx, int _w, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                const size_t s = static_cast<size_t>(wg) + s_idx * wg_step;
                const size_t seg_u_off = sm_u_start + s * eff_slot_units;
                const size_t seg_units = (sm_u_end - seg_u_off) < eff_slot_units ? (sm_u_end - seg_u_off) : eff_slot_units;
                const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                uint8_t* dst_out_seg = out_base + seg_u_off * (kUnitElems * kOutElemBytes);

                const bool has_peer_in = (_w != 0);
                const bool is_final_out = (_w == kNumRanks - 1);
                const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
                const int read_slot = static_cast<int>(rdma_recv_sig % kSafeRdmaRing);
                const uint64_t ack_before = rdma_push_seq;
                const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
                const int write_slot = static_cast<int>(rdma_put_sig % kSafeRdmaRing);
                const int wrank = ccw
                                      ? ((rank + 1 + _w) % kNumRanks)
                                      : ((rank - 1 - _w + 2 * kNumRanks) % kNumRanks);

                if (has_peer_in && wg_tid == 0) {
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin, data_sig_idx, rdma_recv_sig, rank, rdma_prev, cuda_device_id, "_w", _w,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                if (!is_final_out && wg_tid == kAckLane && ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin, ack_sig_idx, ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                        rank, rdma_next, cuda_device_id, "_w_ack", _w,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
                wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();

                const uint8_t* peer_seg = has_peer_in
                                              ? rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                                    gin_win_ptr, alloc_sms, sm_id, wg, read_slot)
                                              : nullptr;
                uint8_t* dst_seg = is_final_out
                                       ? dst_out_seg
                                       : rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                             gin_win_ptr, alloc_sms, sm_id, wg, write_slot);

                run_step(wg_tid, wg_size, seg_u_off, seg_units, wrank, peer_seg, dst_seg, has_peer_in, is_final_out);

                wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                if (wg_tid == 0 && (!is_final_out || has_peer_in)) {
                    if (!is_final_out) {
                        asm volatile("fence.acq_rel.sys;" ::: "memory");
                    }
                    if (wg_work) rs_gin_lock(&s_gin_lock);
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
                    if (wg_work) rs_gin_unlock(&s_gin_lock);
                }
            });

        if (wg_tid == 0 && my_segs > 0) {
            st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                         my_gstart + static_cast<uint64_t>(my_segs));
        }
    }
    // =========================================================================
    // Mode 4: Mixed Outer Rail-Aligned RDMA Ring + Inner NVL (Direct-Push or Ring)
    // =========================================================================
    else if constexpr (kNumNodes > 1 && kNumLocalRanks > 1) {
        ncclGin gin{devComm, sm_id};
        ncclTeam world = ncclTeamWorld(devComm);

        __shared__ int s_gin_lock;
        if (threadIdx.x == 0) {
            s_gin_lock = 0;
        }
        __syncthreads();

        static_assert(kActiveWG >= 1 && kActiveWG <= kWG && (kThreadCtaThreads % kActiveWG) == 0,
                      "kActiveWG must divide kThreadCtaThreads and be <= kWG");
        constexpr int kActiveWGthreads = kThreadCtaThreads / kActiveWG;

        const int rdma_next_node = (node_id == kNumNodes - 1) ? 0 : (node_id + 1);
        const int rdma_prev_node = (node_id == 0) ? (kNumNodes - 1) : (node_id - 1);
        const int rdma_next_peer = rdma_next_node * kNumLocalRanks + local_rank;
        const int rdma_prev_peer = rdma_prev_node * kNumLocalRanks + local_rank;

        if constexpr (kUseHypernodeDirect) {
            const bool wg_work = kUseWG && (kActiveWG >= 2) && (seg_batch >= 2);
            const int wg = wg_work ? static_cast<int>(threadIdx.x) / kActiveWGthreads : 0;
            const int wg_tid = wg_work ? static_cast<int>(threadIdx.x) % kActiveWGthreads : static_cast<int>(threadIdx.x);
            const int wg_size = wg_work ? kActiveWGthreads : kThreadCtaThreads;
            const size_t wg_step = wg_work ? static_cast<size_t>(kActiveWG) : 1;

            const uint32_t rdma_data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
            const uint32_t rdma_ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

            constexpr bool kNeedFinalScale = kNeedAvg || kMul;
            constexpr bool kNeedScratchAcc = (!kInIsBF16 && kOutIsBF16);
            constexpr int kDirectRing = (kNeedScratchAcc && kNvlRing > 1)
                                            ? (kNvlRing - 1)
                                            : (kNvlRing > 0 ? kNvlRing : 1);
            constexpr int kPeers = kNumLocalRanks - 1;
            constexpr int kLead = ((kDirectRing - 1) < kPeers) ? (kDirectRing - 1) : kPeers;
            constexpr int kAckLane = (kActiveWGthreads > 32) ? 32 : 0;

            const uint64_t my_gstart = __ldg(
                rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                    local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            const size_t my_segs = wg_work
                                       ? ((static_cast<size_t>(wg) < seg_batch)
                                              ? ((seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kActiveWG) - 1) / static_cast<size_t>(kActiveWG))
                                              : 0ULL)
                                       : seg_batch;
            uint64_t nvl_step = my_gstart * static_cast<uint64_t>(kNumNodes);

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                my_gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * wg_step;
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

                    if (has_rdma_in && wg_tid == 0) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                            cuda_device_id, "_n", _n,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    if (has_rdma_out && wg_tid == kAckLane && rdma_ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                        rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                            gin, rdma_ack_sig_idx, rdma_ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                            rank, rdma_next_peer, cuda_device_id, "_n_ack", _n,
                            devComm, local_rank, node_id, arrival_sig_base, round_n);
                    }
                    if (has_rdma_in || has_rdma_out) {
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                    }

                    if (has_rdma_in) {
                        const uint8_t* src_rdma = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                            gin_win_ptr, alloc_sms, sm_id, wg, rdma_read_slot);
                        run_step(wg_tid, wg_size, seg_u_off, seg_units, self_shard, src_rdma, acc_seg, true, false);
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                        if (wg_tid == 0) {
                            if (wg_work) rs_gin_lock(&s_gin_lock);
                            gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                            if (wg_work) rs_gin_unlock(&s_gin_lock);
                        }
                    }

                    auto do_send = [&](int k) {
                        const uint64_t gstep = gstep_base + static_cast<uint64_t>(k);
                        const int m = static_cast<int>(gstep % static_cast<uint64_t>(kDirectRing));
                        const uint64_t ep = gstep / static_cast<uint64_t>(kDirectRing) + 1ULL;
                        const int d = rs_hypernode_shift<kNumLocalRanks>(sm_id, wg, k);
                        const int dst_local = (local_rank + d) % kNumLocalRanks;
                        const int dst_shard = wnode * kNumLocalRanks + dst_local;

                        if (ep > 1ULL) {
                            if (wg_tid == 0) {
                                const uint64_t* dst_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                    dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    dst_free_ptr, ep - 1ULL, rank, node_id * kNumLocalRanks + dst_local,
                                    cuda_device_id, "hd_free", k,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                        }
                        uint8_t* dst_seg = rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                            dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                        run_step(wg_tid, wg_size, seg_u_off, seg_units, dst_shard, nullptr, dst_seg, false, false);
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                        if (wg_tid == 0) {
                            uint64_t* dst_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                dst_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            st_release_sys_global(dst_data_ptr, ep);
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

                        if (wg_tid == 0) {
                            const uint64_t* my_data_ptr = rs_direct_data_sig_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                my_data_ptr, ep, rank, node_id * kNumLocalRanks + src_local,
                                cuda_device_id, "hd_data", k,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();

                        const uint8_t* peer_seg = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                            gin_win_ptr, sm_id, wg, m);
                        uint8_t* dst_seg = is_last_k ? final_seg : acc_seg;
                        if (fold_self_input) {
                            run_step(wg_tid, wg_size, seg_u_off, seg_units, self_shard, peer_seg, dst_seg, true, is_final_out);
                        } else {
                            rs_thread_accum_wire<kUseF8, kDirect16, kWireBF16, kOutIsBF16, kNeedFinalScale>(
                                wg_tid, wg_size, seg_units, acc_seg, peer_seg, dst_seg, is_final_out, post_scale);
                        }
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                        if (wg_tid == 0) {
                            if (writes_rdma_now) {
                                asm volatile("fence.acq_rel.sys;" ::: "memory");
                                const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                    alloc_sms, sm_id, wg, rdma_write_slot);
                                const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                    alloc_sms, sm_id, wg, rdma_write_slot);
                                if (wg_work) rs_gin_lock(&s_gin_lock);
                                gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                        seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                                if (wg_work) rs_gin_unlock(&s_gin_lock);
                            }
                            uint64_t* my_free_ptr = rs_direct_slot_free_ptr<kNumLocalRanks, kWG, kNvlRing>(
                                local_rank, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, m);
                            st_release_sys_global(my_free_ptr, ep);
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

            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(
                    rs_direct_gstart_ptr<kNumLocalRanks, kWG, kNvlRing>(
                        local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                    my_gstart + static_cast<uint64_t>(my_segs));
            }
        } else {
            // Mode 4 Ring: dynamic sub-slotting + kActiveWG=2 + rs_for_each_sn RDMA lead-ahead
            // + early rdma_ack at _l==0 + deferred rdma_ack wait at _l==L-1 + bidirectional NVLink ring
            const size_t eff_slot_units = kSlotUnits;
            const size_t mode4_seg_batch = (sm_units > 0) ? ceil_div<size_t>(sm_units, eff_slot_units) : 0ULL;

            const bool wg_work = kUseWG && (kActiveWG >= 2) && (mode4_seg_batch >= 2);
            const int wg = wg_work ? static_cast<int>(threadIdx.x) / kActiveWGthreads : 0;
            const int wg_tid = wg_work ? static_cast<int>(threadIdx.x) % kActiveWGthreads : static_cast<int>(threadIdx.x);
            const int wg_size = wg_work ? kActiveWGthreads : kThreadCtaThreads;
            const size_t wg_step = wg_work ? static_cast<size_t>(kActiveWG) : 1;

            const uint32_t rdma_data_sig_idx = rs_inter_data_sig_idx<kWG>(sm_id, wg);
            const uint32_t rdma_ack_sig_idx = rs_inter_ack_sig_idx<kWG>(sm_id, wg);

            const uint64_t my_gstart = __ldg(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg));
            const size_t my_segs = wg_work
                                       ? ((static_cast<size_t>(wg) < mode4_seg_batch)
                                              ? ((mode4_seg_batch - static_cast<size_t>(wg) + static_cast<size_t>(kActiveWG) - 1) / static_cast<size_t>(kActiveWG))
                                              : 0ULL)
                                       : mode4_seg_batch;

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

            uint64_t nvl_prev_sig = my_gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));
            uint64_t nvl_next_ack = my_gstart * static_cast<uint64_t>(kNumNodes * (kNumLocalRanks - 1));

            constexpr int kLaneRdmaData = 0;
            constexpr int kLaneRdmaAck = (kActiveWGthreads >= 64) ? 32 : 0;
            constexpr int kLaneNvlData = (kActiveWGthreads >= 96) ? 64 : 0;
            constexpr int kLaneNvlAck = (kActiveWGthreads >= 128) ? 96 : 0;

            rs_for_each_sn<kNumNodes, kRdmaRing>(
                my_gstart, my_segs,
                [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
                    const size_t s = static_cast<size_t>(wg) + s_idx * wg_step;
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

                    uint8_t* rdma_out_seg = has_rdma_out
                                                ? rs_rdma_send_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                                      gin_win_ptr, alloc_sms, sm_id, wg, rdma_write_slot)
                                                : dst_out_seg;

                    const int wnode = (node_id - 1 - _n + 2 * kNumNodes) % kNumNodes;
                    int wlocal = nvl_ccw
                                     ? ((local_rank + kNumNodes - _n) % kNumLocalRanks)
                                     : ((local_rank - kNumNodes + _n + kNumRanks) % kNumLocalRanks);

                    for (int _l = 0; _l < kNumLocalRanks; ++_l) {
                        const bool has_nvl_in = (_l != 0);
                        const bool has_nvl_out = (_l != kNumLocalRanks - 1);
                        const bool reads_rdma = (!has_nvl_in) && has_rdma_in;
                        const bool writes_rdma = (!has_nvl_out) && has_rdma_out;
                        const bool has_peer_in = has_nvl_in || reads_rdma;
                        const bool is_final_out = (!has_nvl_out) && (!has_rdma_out);

                        if (reads_rdma && wg_tid == kLaneRdmaData) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                                cuda_device_id, "_n", _n,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        if (has_nvl_in) {
                            nvl_prev_sig += 1;
                            if (wg_tid == kLaneNvlData) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    nvl_data_sig_ld, nvl_prev_sig, rank, nvl_prev_peer,
                                    cuda_device_id, "_l", _l,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                        }
                        if (has_nvl_out) {
                            if (wg_tid == kLaneNvlAck && nvl_next_ack >= static_cast<uint64_t>(kNvlRing)) {
                                rs_wait_nvl_signal_ge<kNumLocalRanks, kNumNodes>(
                                    nvl_ack_sig_ld, nvl_next_ack - static_cast<uint64_t>(kNvlRing) + 1ULL,
                                    rank, nvl_next_peer, cuda_device_id, "_l_ack", _l,
                                    devComm, local_rank, node_id, arrival_sig_base, round_n);
                            }
                            nvl_next_ack += 1;
                        }
                        if (writes_rdma && wg_tid == kLaneRdmaAck && rdma_ack_before >= static_cast<uint64_t>(kRdmaRing)) {
                            rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                                gin, rdma_ack_sig_idx, rdma_ack_before - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                                rank, rdma_next_peer, cuda_device_id, "_n_ack", _n,
                                devComm, local_rank, node_id, arrival_sig_base, round_n);
                        }
                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();

                        const int nvl_read_slot = static_cast<int>(nvl_prev_sig % kSafeNvlRing);
                        const int nvl_write_slot = static_cast<int>(nvl_next_ack % kSafeNvlRing);
                        const int current_rank = wnode * kNumLocalRanks + wlocal;

                        const uint8_t* peer_seg = nullptr;
                        if (reads_rdma) {
                            peer_seg = rs_rdma_recv_slot_bytes<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                gin_win_ptr, alloc_sms, sm_id, wg, rdma_read_slot);
                        } else if (has_nvl_in) {
                            peer_seg = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                gin_win_ptr, sm_id, wg, nvl_read_slot);
                        }
                        uint8_t* dst_seg = has_nvl_out
                                               ? rs_peer_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(
                                                     nvl_next_local, local_rank, gmem_barrier, gin_win_ptr, sm_id, wg, nvl_write_slot)
                                               : rdma_out_seg;

                        run_step(wg_tid, wg_size, seg_u_off, seg_units, current_rank, peer_seg, dst_seg, has_peer_in, is_final_out);

                        wg_work ? rs_wg_sync<kActiveWG>(wg) : __syncthreads();
                        if (has_nvl_out && wg_tid == kLaneNvlAck) {
                            st_release_sys_global(nvl_data_sig_st, nvl_next_ack);
                        }
                        if (has_nvl_in && wg_tid == kLaneNvlData) {
                            st_release_sys_global(nvl_ack_sig_st, nvl_prev_sig);
                        }
                        if (reads_rdma && wg_tid == kLaneRdmaData) {
                            if (wg_work) rs_gin_lock(&s_gin_lock);
                            gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                            if (wg_work) rs_gin_unlock(&s_gin_lock);
                        }
                        if (writes_rdma && wg_tid == kLaneRdmaData) {
                            asm volatile("fence.acq_rel.sys;" ::: "memory");
                            const size_t dst_off = rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                alloc_sms, sm_id, wg, rdma_write_slot);
                            const size_t src_off = rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
                                alloc_sms, sm_id, wg, rdma_write_slot);
                            if (wg_work) rs_gin_lock(&s_gin_lock);
                            gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                    seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                            if (wg_work) rs_gin_unlock(&s_gin_lock);
                        }

                        wlocal = nvl_ccw
                                     ? ((wlocal == kNumLocalRanks - 1) ? 0 : (wlocal + 1))
                                     : ((wlocal == 0) ? (kNumLocalRanks - 1) : (wlocal - 1));
                    }
                });

            if (wg_tid == 0 && my_segs > 0) {
                st_na_global(rs_gstart_ptr<kWG>(local_rank, gmem_barrier, gin_win_ptr, alloc_sms, sm_id, wg),
                             my_gstart + static_cast<uint64_t>(my_segs));
            }
        }
    }
}
