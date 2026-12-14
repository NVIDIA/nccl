#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/rs/rs_common.cuh>

// ==========================================================================
// DeepJIT NVLS Hardware Multicast (multimem.ld_reduce) ReduceScatter Kernel
// (Hopper sm_90+ / Blackwell sm_100+/sm_103+ NVSwitch)
//
// Expects `namespace pace_rs_cfg` constexpr specialization constants injected
// by rs.cpp before including this header:
//   kInIsBF16, kWireBF16, kMul, kOutMode, kSingleTensor,
//   kNumLocalRanks, kNumRanks, kNumNodes, kUseWG, kWG,
//   kNvlRing, kRdmaRing, kSlotBytes
//
// Architecture:
//   - Single-node (N=1, Nlr>=2) AND Multi-node (N>1, Nlr>=2, outer rail-aligned
//     GIN RDMA ring + inner 1-hop NVSwitch hardware reduction).
//   - Supports ALL 4 (in_is_bf16, out_is_bf16) combinations:
//       * BF16->BF16 : multimem.ld_reduce.global.add.acc::f32.v4.bf16x2
//       * BF16->FP32 : stage FP32 + multimem.ld_reduce.global.add.v4.f32
//       * FP32->FP32 : multimem.ld_reduce.global.add.v4.f32
//       * FP32->BF16 : multimem.ld_reduce.global.add.v4.f32 + cast to BF16
//   - Reuses RSComm's existing symmetric buffer (kFullSlotBytes = kWgStride * kSlotBytes),
//     divided into kNumLocalRanks equal sub-slots of kSubBytes.
//   - Uses a dedicated signal region at 2 MiB offset inside signal_buffer and
//     dedicated GIN signals at (num_sms * kWG + sm_id) * 2 + {0, 1} so consecutive
//     calls can switch between Multimem and Ring/TMA/ThreadCopy safely.
// ==========================================================================

namespace pace_rs {

constexpr size_t kRsMultimemSigOffset = 2ULL * 1024ULL * 1024ULL;
constexpr bool kRsMmCompactPc =
    (pace_rs_cfg::kNumNodes == 1) && (pace_rs_cfg::kNvlRing >= 2) && (pace_rs_cfg::kNumLocalRanks <= 4);
constexpr int kRsMultimemWgThreads = 256;
constexpr int kRsMultimemProdThreads = kRsMmCompactPc ? 128 : 256;
constexpr int kRsMultimemConsThreads = kRsMmCompactPc ? 128 : 256;
constexpr int kRsMultimemThreads = 256;
constexpr int kRsMultimemUnroll = 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

template <int kThreads>
__device__ __forceinline__ void rs_mm_wg_sync(int bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "n"(kThreads) : "memory");
}

__device__ __forceinline__ int4 rs_mm_ld_reduce_bf16x8(const void* mm_ptr) {
    uint32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "l"(mm_ptr));
    return make_int4(static_cast<int>(r0), static_cast<int>(r1),
                     static_cast<int>(r2), static_cast<int>(r3));
}

__device__ __forceinline__ float4 rs_mm_ld_reduce_f4(const void* mm_ptr) {
    float4 v{0.0f, 0.0f, 0.0f, 0.0f};
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(mm_ptr));
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) rs_mm_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ rs_mm_u32x8 rs_mm_ld_nc_u8(const rs_mm_u32x8* ptr) {
    rs_mm_u32x8 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void rs_mm_st_cs_u8(rs_mm_u32x8* ptr, const rs_mm_u32x8& v) {
    asm volatile(
        "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
}
#endif

__device__ __forceinline__ void rs_mm_st_cs_i4(int4* ptr, int4 v) {
    asm volatile(
        "st.global.cs.v4.s32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void rs_mm_st_cs_f4(float4* ptr, float4 v) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void rs_mm_red_release_sys_add_u32(uint32_t* mm_sig_ptr) {
    asm volatile(
        "multimem.red.release.sys.add.u32 [%0], 1;"
        :: "l"(mm_sig_ptr)
        : "memory");
}

__device__ __forceinline__ uint32_t rs_mm_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t ret = 0;
    asm volatile(
        "ld.acquire.sys.global.u32 %0, [%1];"
        : "=r"(ret)
        : "l"(ptr)
        : "memory");
    return ret;
}

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void rs_mm_wait_sig_ge(
    const uint32_t* sig_ptr,
    uint32_t target,
    const char* tag,
    ncclDevComm devComm,
    int local_rank,
    int node_id,
    int arrival_sig_base,
    int round_n,
    int rank,
    int sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint32_t value = 0;
    while (static_cast<uint32_t>((value = rs_mm_ld_acquire_sys_u32(sig_ptr)) - target) > 0x7FFFFFFFu) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %d] rs_multimem %s wait timeout: %u !>= %u\n",
                   rank, cuda_device_id, sm_id, tag, value, target);
#ifdef PACE_ARRIVAL_DEBUG
            if constexpr (kNumNodes > 1) {
                ::dump_arrival_status(devComm, kNumLocalRanks, kNumNodes,
                                      local_rank, node_id, arrival_sig_base, round_n,
                                      rank, sm_id, cuda_device_id);
            }
#else
            (void)devComm;
            (void)local_rank;
            (void)node_id;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
}

template <bool kInIsBF16, bool kWireBF16, bool kOutIsBF16, bool kMul, int kGroupThreads = kRsMultimemWgThreads>
__device__ __forceinline__ void rs_mm_stage_contiguous(
    const uint8_t* src_in,
    uint8_t* dst_wire,
    size_t n_units,
    float extra_mul,
    size_t wg_tid) {
    constexpr int kUnroll = 8;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    if constexpr (kWireBF16) {
        // BF16 -> BF16 wire (1 int4 = 8 BF16 per unit), Blackwell 256-bit v8 fast path when !kMul
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        if constexpr (!kMul) {
            if ((((reinterpret_cast<uintptr_t>(src_in) | reinterpret_cast<uintptr_t>(dst_wire)) & 31u) == 0u) &&
                ((n_units & 1u) == 0u)) {
                const size_t n_v8 = n_units >> 1;
                const auto* s8 = reinterpret_cast<const rs_mm_u32x8*>(src_in);
                auto* d8 = reinterpret_cast<rs_mm_u32x8*>(dst_wire);
                const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
                for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
                    rs_mm_u32x8 v[kUnroll];
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        v[u] = rs_mm_ld_nc_u8(s8 + base + static_cast<size_t>(u) * kWarp);
                    }
                    #pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        rs_mm_st_cs_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
                    }
                }
                #pragma unroll 4
                for (size_t idx = main_n + wg_tid; idx < n_v8; idx += static_cast<size_t>(kGroupThreads)) {
                    rs_mm_st_cs_u8(d8 + idx, rs_mm_ld_nc_u8(s8 + idx));
                }
                return;
            }
        }
#endif
        const auto* src = reinterpret_cast<const int4*>(src_in);
        auto* dst = reinterpret_cast<int4*>(dst_wire);
        const size_t main_n = (n_units / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            int4 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ld_nc_global(src + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                if constexpr (kMul) {
                    v[u] = rs_bf16x8_scale(v[u], extra_mul);
                }
                rs_mm_st_cs_i4(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_units; idx += static_cast<size_t>(kGroupThreads)) {
            int4 v = ld_nc_global(src + idx);
            if constexpr (kMul) {
                v = rs_bf16x8_scale(v, extra_mul);
            }
            rs_mm_st_cs_i4(dst + idx, v);
        }
    } else if constexpr (kInIsBF16) {
        // BF16 -> FP32 wire (1 int4 = 8 BF16 in -> 2 float4 = 8 FP32 wire per unit)
        constexpr int kU4 = 4;
        constexpr size_t kWc4 = kWarp * static_cast<size_t>(kU4);
        constexpr size_t kGc4 = (static_cast<size_t>(kGroupThreads) / kWarp) * kWc4;
        const auto* src = reinterpret_cast<const int4*>(src_in);
        auto* dst = reinterpret_cast<float4*>(dst_wire);
        const size_t main_n = (n_units / kGc4) * kGc4;
        for (size_t base = warp_id * kWc4 + lane_id; base < main_n; base += kGc4) {
            int4 v[kU4];
            #pragma unroll
            for (int u = 0; u < kU4; ++u) {
                v[u] = ld_nc_global(src + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kU4; ++u) {
                float8 f = rs_bf16x8_to_f8(v[u]);
                if constexpr (kMul) {
                    f = rs_f8_scale(f, extra_mul);
                }
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                rs_mm_st_cs_f4(dst + idx * 2ULL + 0ULL, f.low);
                rs_mm_st_cs_f4(dst + idx * 2ULL + 1ULL, f.high);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_units; idx += static_cast<size_t>(kGroupThreads)) {
            float8 f = rs_bf16x8_to_f8(ld_nc_global(src + idx));
            if constexpr (kMul) {
                f = rs_f8_scale(f, extra_mul);
            }
            rs_mm_st_cs_f4(dst + idx * 2ULL + 0ULL, f.low);
            rs_mm_st_cs_f4(dst + idx * 2ULL + 1ULL, f.high);
        }
    } else {
        // FP32 -> FP32 wire (1 float4 per unit if !kOutIsBF16, else 2 float4 per unit)
        const size_t n_f4 = kOutIsBF16 ? (n_units * 2ULL) : n_units;
        const auto* src = reinterpret_cast<const float4*>(src_in);
        auto* dst = reinterpret_cast<float4*>(dst_wire);
        const size_t main_n = (n_f4 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            float4 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ld_nc_global(src + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                if constexpr (kMul) {
                    v[u] = rs_f4_scale(v[u], extra_mul);
                }
                rs_mm_st_cs_f4(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_f4; idx += static_cast<size_t>(kGroupThreads)) {
            float4 v = ld_nc_global(src + idx);
            if constexpr (kMul) {
                v = rs_f4_scale(v, extra_mul);
            }
            rs_mm_st_cs_f4(dst + idx, v);
        }
    }
}

template <bool kWireBF16, bool kOutIsBF16, bool kNeedFinalScale, bool kHasRdmaIn, bool kIsFinalOut, int kGroupThreads = kRsMultimemWgThreads>
__device__ __forceinline__ void rs_mm_reduce_store(
    const uint8_t* mm_src,
    const uint8_t* rdma_recv_src,
    uint8_t* dst_buf,
    size_t n_units,
    size_t wire_bytes,
    float post_scale,
    size_t wg_tid) {
    // Warp-contiguous coalesced 128-bit v4 unrolling to hide cross-NVSwitch
    // multimem.ld_reduce latency (16x v4 under 256T compact P/C with ~250 regs/T,
    // 8x v4 under 512T P/C or multi-node).
    constexpr int kUnroll = kRsMmCompactPc ? 16 : 8;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    if constexpr (kWireBF16) {
        const auto* mm_v = reinterpret_cast<const int4*>(mm_src);
        const auto* r_v = reinterpret_cast<const int4*>(rdma_recv_src);
        auto* dst_v = reinterpret_cast<int4*>(dst_buf);
        const size_t main_n = (n_units / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            int4 v[kUnroll];
            int4 rv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                v[u] = rs_mm_ld_reduce_bf16x8(mm_v + idx);
                if constexpr (kHasRdmaIn) {
                    rv[u] = ld_nc_global(r_v + idx);
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                int4 out_v = v[u];
                if constexpr (kHasRdmaIn) {
                    out_v = rs_bf16x8_reduce<false, (kIsFinalOut && kNeedFinalScale)>(
                        out_v, rv[u], 1.0f, post_scale);
                } else if constexpr (kIsFinalOut && kNeedFinalScale) {
                    out_v = rs_bf16x8_scale(out_v, post_scale);
                }
                rs_mm_st_cs_i4(dst_v + base + static_cast<size_t>(u) * kWarp, out_v);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_units; idx += static_cast<size_t>(kGroupThreads)) {
            int4 out_v = rs_mm_ld_reduce_bf16x8(mm_v + idx);
            if constexpr (kHasRdmaIn) {
                const int4 rv = ld_nc_global(r_v + idx);
                out_v = rs_bf16x8_reduce<false, (kIsFinalOut && kNeedFinalScale)>(
                    out_v, rv, 1.0f, post_scale);
            } else if constexpr (kIsFinalOut && kNeedFinalScale) {
                out_v = rs_bf16x8_scale(out_v, post_scale);
            }
            rs_mm_st_cs_i4(dst_v + idx, out_v);
        }
    } else if constexpr (!kOutIsBF16 || !kIsFinalOut) {
        // FP32 wire -> FP32 dst (final FP32 out OR intermediate FP32 rdma_send)
        const size_t n_f4 = wire_bytes >> 4;
        const auto* mm_v = reinterpret_cast<const float4*>(mm_src);
        const auto* r_v = reinterpret_cast<const float4*>(rdma_recv_src);
        auto* dst_v = reinterpret_cast<float4*>(dst_buf);
        const size_t main_n = (n_f4 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            float4 v[kUnroll];
            float4 rv[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                v[u] = rs_mm_ld_reduce_f4(mm_v + idx);
                if constexpr (kHasRdmaIn) {
                    rv[u] = ld_nc_global(r_v + idx);
                }
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                float4 out_v = v[u];
                if constexpr (kHasRdmaIn) {
                    f4_add(out_v, rv[u]);
                }
                if constexpr (kIsFinalOut && kNeedFinalScale) {
                    out_v = rs_f4_scale(out_v, post_scale);
                }
                rs_mm_st_cs_f4(dst_v + base + static_cast<size_t>(u) * kWarp, out_v);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_f4; idx += static_cast<size_t>(kGroupThreads)) {
            float4 out_v = rs_mm_ld_reduce_f4(mm_v + idx);
            if constexpr (kHasRdmaIn) {
                f4_add(out_v, ld_nc_global(r_v + idx));
            }
            if constexpr (kIsFinalOut && kNeedFinalScale) {
                out_v = rs_f4_scale(out_v, post_scale);
            }
            rs_mm_st_cs_f4(dst_v + idx, out_v);
        }
    } else {
        // FP32 wire -> final BF16 out (2 float4 wire -> 1 int4 = 8 BF16 out per unit)
        constexpr int kCastUnroll = 4;
        constexpr size_t kCastWc = kWarp * static_cast<size_t>(kCastUnroll);
        constexpr size_t kCastGc = (static_cast<size_t>(kGroupThreads) / kWarp) * kCastWc;
        const auto* mm_v = reinterpret_cast<const float4*>(mm_src);
        const auto* r_v = reinterpret_cast<const float4*>(rdma_recv_src);
        auto* dst_v = reinterpret_cast<int4*>(dst_buf);
        const size_t main_n = (n_units / kCastGc) * kCastGc;
        for (size_t base = warp_id * kCastWc + lane_id; base < main_n; base += kCastGc) {
            float8 acc[kCastUnroll];
            float8 rv[kCastUnroll];
            #pragma unroll
            for (int u = 0; u < kCastUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                acc[u].low = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 0ULL);
                acc[u].high = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 1ULL);
                if constexpr (kHasRdmaIn) {
                    rv[u].low = ld_nc_global(r_v + idx * 2ULL + 0ULL);
                    rv[u].high = ld_nc_global(r_v + idx * 2ULL + 1ULL);
                }
            }
            #pragma unroll
            for (int u = 0; u < kCastUnroll; ++u) {
                if constexpr (kHasRdmaIn) {
                    f4_add(acc[u].low, rv[u].low);
                    f4_add(acc[u].high, rv[u].high);
                }
                if constexpr (kNeedFinalScale) {
                    acc[u] = rs_f8_scale(acc[u], post_scale);
                }
                rs_mm_st_cs_i4(dst_v + base + static_cast<size_t>(u) * kWarp,
                               rs_f8_to_bf16x8(acc[u]));
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_units; idx += static_cast<size_t>(kGroupThreads)) {
            float8 acc;
            acc.low = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 0ULL);
            acc.high = rs_mm_ld_reduce_f4(mm_v + idx * 2ULL + 1ULL);
            if constexpr (kHasRdmaIn) {
                f4_add(acc.low, ld_nc_global(r_v + idx * 2ULL + 0ULL));
                f4_add(acc.high, ld_nc_global(r_v + idx * 2ULL + 1ULL));
            }
            if constexpr (kNeedFinalScale) {
                acc = rs_f8_scale(acc, post_scale);
            }
            rs_mm_st_cs_i4(dst_v + idx, rs_f8_to_bf16x8(acc));
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_rs

extern "C" __global__ void __launch_bounds__((pace_rs_cfg::kNumNodes == 1 && pace_rs_cfg::kNvlRing >= 2 && pace_rs_cfg::kNumLocalRanks > 4) ? 512 : 256, 1)
pace_reduce_scatter_multimem(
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
    void* multimem_ptr,
    size_t buffer_bytes,
    int round_n,
    int rank,
    ncclDevComm devComm,
    int arrival_sig_base,
    int cuda_device_id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_rs;
    using namespace pace_rs_cfg;

    static_assert(kNumLocalRanks >= 2 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "RS multimem kernel requires kNumLocalRanks >= 2");
    static_assert(kNvlRing >= 1, "RS multimem kernel requires kNvlRing >= 1");
    static_assert(kNumNodes == 1 || kRdmaRing >= 1, "RS multimem kernel requires kRdmaRing >= 1 for multi-node");

    constexpr bool kNeedAvg = (kOutMode == kOutModeAvg || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kOutIsBF16 = (kOutMode == kOutModeCastBF16 || kOutMode == kOutModeAvgCastBF16);
    constexpr bool kNeedFinalScale = kNeedAvg || kMul;
    constexpr size_t kInElemBytes = kInIsBF16 ? 2ULL : 4ULL;
    constexpr size_t kWireElemBytes = kWireBF16 ? 2ULL : 4ULL;
    constexpr size_t kOutElemBytes = kOutIsBF16 ? 2ULL : 4ULL;

    constexpr size_t kUnitElems = (kInIsBF16 || kOutIsBF16) ? 8ULL : 4ULL;
    constexpr size_t kInUnitBytes = kUnitElems * kInElemBytes;
    constexpr size_t kWireUnitBytes = kUnitElems * kWireElemBytes;
    constexpr size_t kOutUnitBytes = kUnitElems * kOutElemBytes;

    constexpr size_t kWgStride = kUseWG ? static_cast<size_t>(kWG) : 1ULL;
    constexpr size_t kFullSlotBytes = kWgStride * kSlotBytes;
    constexpr size_t kRawSubBytes = (kFullSlotBytes / static_cast<size_t>(kNumLocalRanks)) & ~size_t(15);
    constexpr bool kUseProducerConsumer = (kNumNodes == 1) && (kNvlRing >= 2);
    // Adaptive P/C sub-chunk cap (~1 MiB / Nlr: 256 KiB for Nlr<=4, 128 KiB for
    // Nlr<=8, 64 KiB for Nlr>8) so small Nlr reduces multimem.red barriers while
    // larger Nlr keeps >=2 slots/SM P/C overlap at 64 MiB.
    constexpr size_t kSubCap = (kNumLocalRanks <= 4)
        ? 262144ULL
        : ((kNumLocalRanks <= 8) ? 131072ULL : 65536ULL);
    constexpr size_t kSubBytes = (kUseProducerConsumer && kRawSubBytes > kSubCap)
        ? kSubCap
        : kRawSubBytes;
    constexpr size_t kSubUnits = kSubBytes / kWireUnitBytes;
    static_assert(kSubBytes >= 256 && (kSubBytes % 16) == 0 && kSubUnits >= 1,
                  "RS multimem kSubBytes must be >= 256 and hold at least 1 work unit");

    constexpr size_t kPerSmSigBytes = align_up<size_t>(
        static_cast<size_t>(kNvlRing) * 2ULL * sizeof(uint32_t) + 2ULL * sizeof(uint64_t), 128ULL);
    constexpr size_t kStateFieldOff = align_up<size_t>(
        static_cast<size_t>(kNvlRing) * 2ULL * sizeof(uint32_t), 8ULL);

    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;
    const int sm_id = static_cast<int>(blockIdx.x);
    const int num_sms = static_cast<int>(gridDim.x);

    rs_emit_arrival_beacon<kNumLocalRanks, kNumNodes>(
        devComm, rank, local_rank, node_id, arrival_sig_base);

    __shared__ uint64_t s_in_ptrs[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_prefix_units[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_rank_stride_bytes[kSingleTensor ? 1 : kMaxTensors];
    __shared__ size_t s_total_units;

    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < static_cast<int>(nargs); i += kRsMultimemThreads) {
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
    if (total_units == 0) {
        return;
    }

    size_t sm_u_start = 0, sm_u_end = 0;
    get_work_range<size_t>(total_units, num_sms, sm_id, sm_u_start, sm_u_end);
    const size_t sm_units = sm_u_end - sm_u_start;
    if (sm_units == 0) {
        return;
    }

    const size_t sm_segs = ceil_div<size_t>(sm_units, kSubUnits);

    const float inv_num_ranks = kNeedAvg ? (1.0f / static_cast<float>(kNumRanks)) : 1.0f;
    const float post_scale = (kNeedAvg ? inv_num_ranks : 1.0f) * (kMul ? extra_post_mul : 1.0f);

    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(in_ptr);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(out_ptr);
    const size_t in_rank_stride_bytes = per_rank_elems * kInElemBytes;

    uint8_t* local_data_base = reinterpret_cast<uint8_t*>(gin_win_ptr);
    uint8_t* mm_data_base = reinterpret_cast<uint8_t*>(multimem_ptr);

    const size_t sm_sig_off = kRsMultimemSigOffset + static_cast<size_t>(sm_id) * kPerSmSigBytes;
    uint8_t* local_sig_block = reinterpret_cast<uint8_t*>(gmem_barrier) + sm_sig_off;
    uint8_t* mm_sig_block = mm_data_base + buffer_bytes + sm_sig_off;

    const uint32_t* local_data_sig = reinterpret_cast<const uint32_t*>(local_sig_block);
    const uint32_t* local_ack_sig = local_data_sig + kNvlRing;
    uint32_t* mm_data_sig = reinterpret_cast<uint32_t*>(mm_sig_block);
    uint32_t* mm_ack_sig = mm_data_sig + kNvlRing;
    uint64_t* local_state_ptr = reinterpret_cast<uint64_t*>(local_sig_block + kStateFieldOff);

    const uint64_t init_nvl_step = __ldg(local_state_ptr + 0);
    const uint64_t init_rdma_gstart = __ldg(local_state_ptr + 1);

    const size_t sm_nvl_base_off = static_cast<size_t>(sm_id) * static_cast<size_t>(kNvlRing) * kFullSlotBytes;
    const size_t all_nvl_bytes = static_cast<size_t>(num_sms) * static_cast<size_t>(kNvlRing) * kFullSlotBytes;
    const size_t sm_rdma_send_base_off =
        all_nvl_bytes + static_cast<size_t>(sm_id) * static_cast<size_t>(kRdmaRing) * kFullSlotBytes;
    const size_t sm_rdma_recv_base_off =
        all_nvl_bytes + static_cast<size_t>(num_sms + sm_id) * static_cast<size_t>(kRdmaRing) * kFullSlotBytes;

    const int rdma_next_node = (node_id == kNumNodes - 1) ? 0 : (node_id + 1);
    const int rdma_prev_node = (node_id == 0) ? (kNumNodes - 1) : (node_id - 1);
    const int rdma_next_peer = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_peer = rdma_prev_node * kNumLocalRanks + local_rank;
    const uint32_t rdma_data_sig_idx = static_cast<uint32_t>((num_sms * kWG + sm_id) * 2);
    const uint32_t rdma_ack_sig_idx = static_cast<uint32_t>((num_sms * kWG + sm_id) * 2 + 1);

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

    constexpr int kProdT = kUseProducerConsumer ? kRsMultimemProdThreads : kRsMultimemWgThreads;
    constexpr int kConsT = kUseProducerConsumer ? kRsMultimemConsThreads : kRsMultimemWgThreads;
    const bool is_prod = (!kUseProducerConsumer) || (static_cast<int>(threadIdx.x) < kRsMultimemProdThreads);
    const size_t prod_tid = static_cast<size_t>(threadIdx.x);
    const size_t cons_tid = kUseProducerConsumer
        ? static_cast<size_t>(static_cast<int>(threadIdx.x) - kRsMultimemProdThreads)
        : static_cast<size_t>(threadIdx.x);

    auto stage_shard = [&](int target_rank, size_t seg_u_off, size_t seg_units, uint8_t* dst_sub, int t_hint) {
        if constexpr (kSingleTensor) {
            const uint8_t* src_in = in_base
                + static_cast<size_t>(target_rank) * in_rank_stride_bytes
                + seg_u_off * kInUnitBytes;
            rs_mm_stage_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kProdT>(
                src_in, dst_sub, seg_units, extra_mul, prod_tid);
        } else {
            int t = t_hint;
            const size_t t_lb0 = (t == 0) ? 0ULL : s_prefix_units[t - 1];
            if (seg_u_off + seg_units <= s_prefix_units[t]) {
                const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                    + static_cast<size_t>(target_rank) * s_rank_stride_bytes[t]
                    + (seg_u_off - t_lb0) * kInUnitBytes;
                rs_mm_stage_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kProdT>(
                    src_in, dst_sub, seg_units, extra_mul, prod_tid);
            } else {
                size_t cur = seg_u_off;
                size_t dst_off = 0;
                size_t rem = seg_units;
                while (rem > 0) {
                    while (t < static_cast<int>(nargs) && cur >= s_prefix_units[t]) {
                        ++t;
                    }
                    const size_t t_lb = (t == 0) ? 0ULL : s_prefix_units[t - 1];
                    const size_t sub_u = (rem < (s_prefix_units[t] - cur)) ? rem : (s_prefix_units[t] - cur);
                    const uint8_t* src_in = reinterpret_cast<const uint8_t*>(s_in_ptrs[t])
                        + static_cast<size_t>(target_rank) * s_rank_stride_bytes[t]
                        + (cur - t_lb) * kInUnitBytes;
                    rs_mm_stage_contiguous<kInIsBF16, kWireBF16, kOutIsBF16, kMul, kProdT>(
                        src_in, dst_sub + dst_off, sub_u, extra_mul, prod_tid);
                    cur += sub_u;
                    dst_off += sub_u * kWireUnitBytes;
                    rem -= sub_u;
                }
            }
        }
    };

    if constexpr (kUseProducerConsumer) {
        // Asymmetric full-duplex single-node NVLS Multimem ReduceScatter:
        //   Producer (384 threads): stages all Nlr shards into local HBM (8 TB/s)
        //   Consumer (128 threads): runs 8x-unrolled NVSwitch multimem.ld_reduce -> out
        if (is_prod) {
            for (size_t s = 0; s < sm_segs; ++s) {
                const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                const size_t seg_u_off = sm_u_start + s * kSubUnits;
                const size_t seg_units = (sm_u_end - seg_u_off) < kSubUnits ? (sm_u_end - seg_u_off) : kSubUnits;
                const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kNvlRing));
                const uint64_t ep = cur_step / static_cast<uint64_t>(kNvlRing) + 1ULL;

                if (prod_tid == 0 && ep > 1ULL) {
                    const uint32_t ack_target = static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                    rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                        local_ack_sig + m, ack_target, "mm_ack",
                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
                rs_mm_wg_sync<kRsMultimemProdThreads>(1);

                const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                uint8_t* local_slot_base = local_data_base + slot_off;
                const int t_start = kSingleTensor ? 0 : find_rs_tensor(seg_u_off);
                for (int off = 0; off < kNumLocalRanks; ++off) {
                    const int r = (local_rank + off) % kNumLocalRanks;
                    uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                    stage_shard(r, seg_u_off, seg_units, dst_sub, t_start);
                }

                rs_mm_wg_sync<kRsMultimemProdThreads>(1);
                if (prod_tid == 0) {
                    rs_mm_red_release_sys_add_u32(mm_data_sig + m);
                }
            }
        } else {
            for (size_t s = 0; s < sm_segs; ++s) {
                const uint64_t cur_step = init_nvl_step + static_cast<uint64_t>(s);
                const size_t seg_u_off = sm_u_start + s * kSubUnits;
                const size_t seg_units = (sm_u_end - seg_u_off) < kSubUnits ? (sm_u_end - seg_u_off) : kSubUnits;
                const size_t seg_wire_bytes = seg_units * kWireUnitBytes;
                const uint32_t m = static_cast<uint32_t>(cur_step % static_cast<uint64_t>(kNvlRing));
                const uint64_t ep = cur_step / static_cast<uint64_t>(kNvlRing) + 1ULL;

                if (cons_tid == 0) {
                    const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                    rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                        local_data_sig + m, data_target, "mm_data",
                        devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
                rs_mm_wg_sync<kRsMultimemConsThreads>(2);

                const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
                const uint8_t* mm_src = mm_data_base + slot_off + static_cast<size_t>(local_rank) * kSubBytes;
                uint8_t* dst_buf = out_base + seg_u_off * kOutUnitBytes;
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kConsT>(
                    mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid);

                rs_mm_wg_sync<kRsMultimemConsThreads>(2);
                if (cons_tid == 0) {
                    rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // Wait for all local peers' Consumers to finish reducing the final slot
            // so a subsequent call switching to a non-Multimem backend cannot overwrite local_slot early.
            const uint64_t last_step = init_nvl_step + static_cast<uint64_t>(sm_segs) - 1ULL;
            const uint32_t last_m = static_cast<uint32_t>(last_step % static_cast<uint64_t>(kNvlRing));
            const uint64_t last_ep = last_step / static_cast<uint64_t>(kNvlRing) + 1ULL;
            const uint32_t ack_target = static_cast<uint32_t>(last_ep * static_cast<uint64_t>(kNumLocalRanks));
            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                local_ack_sig + last_m, ack_target, "mm_final_ack",
                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            st_na_global(local_state_ptr + 0, init_nvl_step + static_cast<uint64_t>(sm_segs));
        }
        return;
    }

    uint64_t nvl_step = init_nvl_step;
    uint64_t last_nvl_step = init_nvl_step;

    auto run_step = [&](size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq) {
        const uint64_t cur_nvl_step = nvl_step++;
        last_nvl_step = cur_nvl_step;

        const size_t seg_u_off = sm_u_start + s_idx * kSubUnits;
        const size_t seg_units = (sm_u_end - seg_u_off) < kSubUnits ? (sm_u_end - seg_u_off) : kSubUnits;
        const size_t seg_wire_bytes = seg_units * kWireUnitBytes;

        const uint32_t m = static_cast<uint32_t>(cur_nvl_step % static_cast<uint64_t>(kNvlRing));
        const uint64_t ep = cur_nvl_step / static_cast<uint64_t>(kNvlRing) + 1ULL;

        const bool has_rdma_in = (kNumNodes > 1) && (_n != 0);
        const bool has_rdma_out = (kNumNodes > 1) && (_n != kNumNodes - 1);
        const int wnode = (kNumNodes == 1) ? 0 : ((node_id - 1 - _n + 2 * kNumNodes) % kNumNodes);

        const uint64_t rdma_recv_sig = rdma_recv_seq + 1ULL;
        const int rdma_read_slot = (kNumNodes > 1) ? static_cast<int>(rdma_recv_sig % static_cast<uint64_t>(kRdmaRing)) : 0;
        const uint64_t rdma_put_sig = rdma_push_seq + 1ULL;
        const int rdma_write_slot = (kNumNodes > 1) ? static_cast<int>(rdma_put_sig % static_cast<uint64_t>(kRdmaRing)) : 0;

        // 1. Wait NVL slot free (ep > 1) and RDMA send slot ack (if multi-node)
        if (threadIdx.x == 0) {
            if (ep > 1ULL) {
                const uint32_t ack_target = static_cast<uint32_t>((ep - 1ULL) * static_cast<uint64_t>(kNumLocalRanks));
                rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                    local_ack_sig + m, ack_target, "mm_ack",
                    devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
            if constexpr (kNumNodes > 1) {
                if (has_rdma_out && rdma_push_seq >= static_cast<uint64_t>(kRdmaRing)) {
                    ncclGin gin{devComm, sm_id};
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin, rdma_ack_sig_idx, rdma_push_seq - static_cast<uint64_t>(kRdmaRing) + 1ULL,
                        rank, rdma_next_peer, cuda_device_id, "mm_rdma_ack", _n,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }
        }
        __syncthreads();

        // 2. Stage all Nlr local peers' shards into THIS rank's OWN local HBM (8 TB/s!)
        const size_t slot_off = sm_nvl_base_off + static_cast<size_t>(m) * kFullSlotBytes;
        uint8_t* local_slot_base = local_data_base + slot_off;
        const int t_start = kSingleTensor ? 0 : find_rs_tensor(seg_u_off);
        for (int off = 0; off < kNumLocalRanks; ++off) {
            const int r = (local_rank + off) % kNumLocalRanks;
            const int target_rank = wnode * kNumLocalRanks + r;
            uint8_t* dst_sub = local_slot_base + static_cast<size_t>(r) * kSubBytes;
            stage_shard(target_rank, seg_u_off, seg_units, dst_sub, t_start);
        }

        // 3. 1-instruction hardware multicast barrier (+ wait RDMA recv if multi-node)
        __syncthreads();
        if (threadIdx.x == 0) {
            rs_mm_red_release_sys_add_u32(mm_data_sig + m);
            const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
            rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
                local_data_sig + m, data_target, "mm_data",
                devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            if constexpr (kNumNodes > 1) {
                if (has_rdma_in) {
                    ncclGin gin{devComm, sm_id};
                    rs_wait_gin_signal_ge<kNumLocalRanks, kNumNodes>(
                        gin, rdma_data_sig_idx, rdma_recv_sig, rank, rdma_prev_peer,
                        cuda_device_id, "mm_rdma_data", _n,
                        devComm, local_rank, node_id, arrival_sig_base, round_n);
                }
            }
        }
        __syncthreads();

        // 4. Hardware NVSwitch multimem.ld_reduce on THIS rank's shard (+ optional RDMA fold -> out / rdma_send)
        const uint8_t* mm_src = mm_data_base + slot_off + static_cast<size_t>(local_rank) * kSubBytes;
        const uint8_t* rdma_recv_p = (kNumNodes > 1 && has_rdma_in)
            ? (local_data_base + sm_rdma_recv_base_off + static_cast<size_t>(rdma_read_slot) * kFullSlotBytes)
            : nullptr;
        uint8_t* dst_buf = has_rdma_out
            ? (local_data_base + sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kFullSlotBytes)
            : (out_base + seg_u_off * kOutUnitBytes);

        if constexpr (kNumNodes == 1) {
            rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, true, kConsT>(
                mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid);
        } else {
            if (!has_rdma_in && has_rdma_out) {
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, false, false, kConsT>(
                    mm_src, nullptr, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid);
            } else if (has_rdma_in && has_rdma_out) {
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, false, kConsT>(
                    mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid);
            } else {
                rs_mm_reduce_store<kWireBF16, kOutIsBF16, kNeedFinalScale, true, true, kConsT>(
                    mm_src, rdma_recv_p, dst_buf, seg_units, seg_wire_bytes, post_scale, cons_tid);
            }
        }

        // 5. Release NVL slot + post RDMA ack / put
        if constexpr (kNumNodes > 1) {
            if (has_rdma_out) {
                __threadfence_system();
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            rs_mm_red_release_sys_add_u32(mm_ack_sig + m);
            if constexpr (kNumNodes > 1) {
                if (has_rdma_in || has_rdma_out) {
                    ncclGin gin{devComm, sm_id};
                    ncclTeam world = ncclTeamWorld(devComm);
                    if (has_rdma_in) {
                        gin.signal(world, rdma_prev_peer, ncclGin_SignalInc{rdma_ack_sig_idx});
                    }
                    if (has_rdma_out) {
                        const size_t dst_off = sm_rdma_recv_base_off + static_cast<size_t>(rdma_write_slot) * kFullSlotBytes;
                        const size_t src_off = sm_rdma_send_base_off + static_cast<size_t>(rdma_write_slot) * kFullSlotBytes;
                        gin.put(world, rdma_next_peer, gin_win, dst_off, gin_win, src_off,
                                seg_wire_bytes, ncclGin_SignalInc{rdma_data_sig_idx});
                    }
                }
            }
        }
    };

    if constexpr (kNumNodes == 1) {
        for (size_t s = 0; s < sm_segs; ++s) {
            run_step(s, 0, 0ULL, 0ULL);
        }
    } else {
        rs_for_each_sn<kNumNodes, kRdmaRing>(init_rdma_gstart, sm_segs, run_step);
    }

    // Wait for all local peers to finish reducing the final slot before exit.
    if (threadIdx.x == 0) {
        const uint32_t last_m = static_cast<uint32_t>(last_nvl_step % static_cast<uint64_t>(kNvlRing));
        const uint64_t last_ep = last_nvl_step / static_cast<uint64_t>(kNvlRing) + 1ULL;
        const uint32_t last_ack_target = static_cast<uint32_t>(last_ep * static_cast<uint64_t>(kNumLocalRanks));
        rs_mm_wait_sig_ge<kNumLocalRanks, kNumNodes>(
            local_ack_sig + last_m, last_ack_target, "mm_final_ack",
            devComm, local_rank, node_id, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
        st_na_global(local_state_ptr + 0, nvl_step);
        if constexpr (kNumNodes > 1) {
            st_na_global(local_state_ptr + 1, init_rdma_gstart + static_cast<uint64_t>(sm_segs));
        }
    }
#else
    (void)extra_mul; (void)extra_post_mul; (void)in_ptr; (void)per_rank_elems;
    (void)args; (void)nargs; (void)out_ptr; (void)gin_win; (void)gin_win_ptr;
    (void)gmem_barrier; (void)multimem_ptr; (void)buffer_bytes; (void)round_n;
    (void)rank; (void)devComm; (void)arrival_sig_base; (void)cuda_device_id;
#endif
}
