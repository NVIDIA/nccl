#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

// ==========================================================================
// DeepJIT NVLS Hardware Multicast (multimem.st) AllGather Kernel
// (Hopper sm_90+ / Blackwell sm_100+/sm_103+ NVSwitch)
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode, kSingleTensor,
//   kNvlRing, kRdmaRing, kSlotBytes
//
// Architecture:
//   - Single-node (N=1, Nlr>=2) AND Multi-node (N>1, Nlr>=2, outer rail-aligned
//     GIN RDMA ring + inner 1-hop hardware multicast broadcast).
//   - Single-tensor AND fused multi-tensor (16B-aligned).
//   - Divides each SM's nvl_recv ring slot (kSlotBytes) into kNumLocalRanks
//     equal sub-slots of kSubBytes = align_down(kSlotBytes / kNumLocalRanks, 16).
//   - Each step:
//       1. Wait NVL slot ack (if ep > 1) and RDMA prereqs (if multi-node).
//       2. 1-hop hardware multicast broadcast (`multimem.st.global.v4.f32`) of
//          this rank's slice to all local peers' HBM, while simultaneously
//          writing own output shard and (if multi-node) staging rdma_send_slot.
//       3. Post overlapped RDMA ack/put (if multi-node) + 1-instruction
//          hardware multicast barrier (`multimem.red.release.sys.add.u32`).
//       4. Local HBM fanout copy (8 TB/s) of the other Nlr-1 peers' slices
//          into output using 4x unrolled non-allocating loads + streaming stores.
//       5. Release slot via `multimem.red.release.sys.add.u32`.
//   - Uses a dedicated signal region at 2 MiB offset inside signal_buffer and
//     dedicated GIN signal pair (wg = 3) so consecutive calls can freely switch
//     between Multimem and Ring-TMA / ThreadCopy without counter collisions.
// ==========================================================================

#ifndef PACE_AG_MM_IMAP
#define PACE_AG_MM_IMAP 0
#endif

namespace pace_jit::ag {

constexpr int kAgMmImap = PACE_AG_MM_IMAP;
constexpr size_t kAgMultimemSigOffset = 2ull * 1024ull * 1024ull;
constexpr int kAgMultimemWgThreads = 256;
constexpr int kAgMultimemProdThreads = 256;
constexpr int kAgMultimemConsThreads = 256;
constexpr int kAgMultimemThreads = 256;
constexpr int kAgMultimemUnroll = 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

template <int kThreads>
__device__ __forceinline__ void ag_mm_wg_sync(int bar_id) {
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "n"(kThreads) : "memory");
}

__device__ __forceinline__ uint4 ag_mm_ld_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        LD_NC_FUNC ".v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ag_mm_st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void ag_mm_st_v4(void* mm_ptr, uint4 v) {
    asm volatile(
        "multimem.st.global.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(mm_ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) ag_mm_u32x8 {
    uint32_t a, b, c, d, e, f, g, h;
};

__device__ __forceinline__ ag_mm_u32x8 ag_mm_ld_nc_u8(const ag_mm_u32x8* ptr) {
    ag_mm_u32x8 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.a), "=r"(v.b), "=r"(v.c), "=r"(v.d),
          "=r"(v.e), "=r"(v.f), "=r"(v.g), "=r"(v.h)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ag_mm_st_cs_u8(ag_mm_u32x8* ptr, const ag_mm_u32x8& v) {
    asm volatile(
        "st.global.cs.v8.u32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "l"(ptr), "r"(v.a), "r"(v.b), "r"(v.c), "r"(v.d),
           "r"(v.e), "r"(v.f), "r"(v.g), "r"(v.h));
}
#endif

__device__ __forceinline__ void ag_mm_red_release_sys_add_u32(uint32_t* mm_sig_ptr) {
    asm volatile(
        "multimem.red.release.sys.add.u32 [%0], 1;"
        :: "l"(mm_sig_ptr)
        : "memory");
}

__device__ __forceinline__ uint32_t ag_mm_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t ret = 0;
    asm volatile(
        "ld.acquire.sys.global.u32 %0, [%1];"
        : "=r"(ret)
        : "l"(ptr)
        : "memory");
    return ret;
}

template <bool kSingleNode, int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void ag_mm_wait_sig_ge(
    const uint32_t* sig_ptr,
    uint32_t target,
    const char* tag,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint32_t value = 0;
    while (static_cast<uint32_t>((value = ag_mm_ld_acquire_sys_u32(sig_ptr)) - target) > 0x7FFFFFFFu) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_multimem %s wait timeout: %u !>= %u\n",
                   rank, cuda_device_id, sm_id, tag, value, target);
#ifdef PACE_ARRIVAL_DEBUG
            if constexpr (!kSingleNode) {
                ::dump_arrival_status(dev_comm, kNumLocalRanks, kNumNodes,
                                      rank % kNumLocalRanks, rank / kNumLocalRanks,
                                      arrival_sig_base, round_n, rank, static_cast<int>(sm_id),
                                      cuda_device_id);
            }
#else
            (void)dev_comm;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
}

template <int kImap = 0>
__device__ __forceinline__ uint4 ag_mm_ld_src_u4(const uint4* src, size_t idx) {
    if constexpr (kImap == kAgImapFp32ToBf16) {
        const uint4 a = ag_mm_ld_nc_u4(src + (idx << 1));
        const uint4 b = ag_mm_ld_nc_u4(src + (idx << 1) + 1);
        const int4 lo = {static_cast<int>(a.x), static_cast<int>(a.y),
                         static_cast<int>(a.z), static_cast<int>(a.w)};
        const int4 hi = {static_cast<int>(b.x), static_cast<int>(b.y),
                         static_cast<int>(b.z), static_cast<int>(b.w)};
        const int4 c = fp32x8_to_bf16x8(lo, hi);
        return {static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                static_cast<uint32_t>(c.z), static_cast<uint32_t>(c.w)};
    } else {
        return ag_mm_ld_nc_u4(src + idx);
    }
}

template <bool kWriteRdma, bool kWriteOut, int kGroupThreads = kAgMultimemWgThreads, int kImap = 0>
__device__ __forceinline__ void ag_mm_bcast_contiguous(
    const uint4* src,
    uint4* mm_dst,
    uint4* out_dst,
    uint4* rdma_dst,
    size_t n_v4,
    size_t wg_tid) {
    // Warp-contiguous coalesced unrolling (each warp streams kUnroll * 32 * 16B = 4 KiB
    // contiguously) so all kUnroll multimem.st instructions issue back-to-back to hide
    // NVSwitch latency.
    constexpr int kUnroll = 8;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);  // 256 uint4 = 4 KiB
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_mm_ld_src_u4<kImap>(src, base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const size_t idx = base + static_cast<size_t>(u) * kWarp;
            ag_mm_st_v4(mm_dst + idx, v[u]);
        }
        if constexpr (kWriteOut) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                ag_mm_st_cs_u4(out_dst + idx, v[u]);
            }
        }
        if constexpr (kWriteRdma) {
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const size_t idx = base + static_cast<size_t>(u) * kWarp;
                ag_mm_st_cs_u4(rdma_dst + idx, v[u]);
            }
        }
    }
    #pragma unroll 4
    for (size_t idx = main_n + wg_tid; idx < n_v4; idx += static_cast<size_t>(kGroupThreads)) {
        const uint4 v = ag_mm_ld_src_u4<kImap>(src, idx);
        ag_mm_st_v4(mm_dst + idx, v);
        if constexpr (kWriteOut) {
            ag_mm_st_cs_u4(out_dst + idx, v);
        }
        if constexpr (kWriteRdma) {
            ag_mm_st_cs_u4(rdma_dst + idx, v);
        }
    }
}

template <int kGroupThreads = kAgMultimemWgThreads>
__device__ __forceinline__ void ag_mm_copy_local_contiguous(
    const uint4* src,
    uint4* dst,
    size_t n_v4,
    size_t wg_tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0u) &&
        ((n_v4 & 1u) == 0u)) {
        const size_t n_v8 = n_v4 >> 1;
        const auto* s8 = reinterpret_cast<const ag_mm_u32x8*>(src);
        auto* d8 = reinterpret_cast<ag_mm_u32x8*>(dst);
        constexpr int kUnroll = 8;
        constexpr size_t kWarp = 32;
        constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
        constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
        const size_t warp_id = wg_tid >> 5;
        const size_t lane_id = wg_tid & 31u;
        const size_t main_n = (n_v8 / kGroupChunk) * kGroupChunk;
        for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
            ag_mm_u32x8 v[kUnroll];
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                v[u] = ag_mm_ld_nc_u8(s8 + base + static_cast<size_t>(u) * kWarp);
            }
            #pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                ag_mm_st_cs_u8(d8 + base + static_cast<size_t>(u) * kWarp, v[u]);
            }
        }
        #pragma unroll 4
        for (size_t idx = main_n + wg_tid; idx < n_v8; idx += static_cast<size_t>(kGroupThreads)) {
            ag_mm_st_cs_u8(d8 + idx, ag_mm_ld_nc_u8(s8 + idx));
        }
        return;
    }
#endif
    constexpr int kUnroll = 8;
    constexpr size_t kWarp = 32;
    constexpr size_t kWarpChunk = kWarp * static_cast<size_t>(kUnroll);
    constexpr size_t kGroupChunk = (static_cast<size_t>(kGroupThreads) / kWarp) * kWarpChunk;
    const size_t warp_id = wg_tid >> 5;
    const size_t lane_id = wg_tid & 31u;
    const size_t main_n = (n_v4 / kGroupChunk) * kGroupChunk;
    for (size_t base = warp_id * kWarpChunk + lane_id; base < main_n; base += kGroupChunk) {
        uint4 v[kUnroll];
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            v[u] = ag_mm_ld_nc_u4(src + base + static_cast<size_t>(u) * kWarp);
        }
        #pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            ag_mm_st_cs_u4(dst + base + static_cast<size_t>(u) * kWarp, v[u]);
        }
    }
    #pragma unroll 4
    for (size_t idx = main_n + wg_tid; idx < n_v4; idx += static_cast<size_t>(kGroupThreads)) {
        ag_mm_st_cs_u4(dst + idx, ag_mm_ld_nc_u4(src + idx));
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

}  // namespace pace_jit::ag

extern "C" __global__ void __launch_bounds__((kSingleNode && kNvlRing >= 2) ? 512 : 256, 1)
pace_ag_multimem_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t tensor_bytes,
    uint64_t* args_gpu,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    void* multimem_ptr,
    size_t buffer_bytes,
    int rank,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int cuda_device_id)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_jit::ag;

    static_assert(kNumLocalRanks >= 2 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "Invalid multimem topology constants");
    static_assert(kNvlRing >= 1, "kNvlRing must be >= 1");
    static_assert(kSingleNode || kRdmaRing >= 1, "kRdmaRing must be >= 1 for multi-node");

    constexpr size_t kRawSubBytes = (kSlotBytes / static_cast<size_t>(kNumLocalRanks)) & ~size_t(15);
    constexpr bool kUseProducerConsumer = kSingleNode && (kNvlRing >= 2);
    // Adaptive P/C sub-chunk cap (~1 MiB / Nlr: 256 KiB for Nlr<=4, 128 KiB for
    // Nlr<=8, 64 KiB for Nlr>8) so small Nlr avoids redundant multimem.red
    // barriers while larger Nlr keeps >=2 slots/SM P/C overlap at 64 MiB.
    constexpr size_t kSubCap = (kNumLocalRanks <= 4)
        ? 262144ull
        : ((kNumLocalRanks <= 8) ? 131072ull : 65536ull);
    constexpr size_t kSubBytes = (kUseProducerConsumer && kRawSubBytes > kSubCap)
        ? kSubCap
        : kRawSubBytes;
    static_assert(kSubBytes >= 256 && (kSubBytes % 16) == 0, "kSubBytes must be >= 256 and 16B-aligned");

    constexpr size_t kPerSmSigBytes = align_up<size_t>(
        static_cast<size_t>(kNvlRing) * 2ull * sizeof(uint32_t) + sizeof(uint64_t), 128ull);
    constexpr size_t kBaseSlotFieldOff = align_up<size_t>(
        static_cast<size_t>(kNvlRing) * 2ull * sizeof(uint32_t), 8ull);

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    __shared__ uint64_t s_input_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_output_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_tensor_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_prefix_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_total_bytes;

    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < num_tensors; i += kAgMultimemThreads) {
            s_input_ptrs[i] = __ldg(args_gpu + i * 4 + 0);
            s_tensor_bytes[i] = __ldg(args_gpu + i * 4 + 1);
            s_output_ptrs[i] = __ldg(args_gpu + i * 4 + 2);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint64_t prefix = 0;
            for (int i = 0; i < num_tensors; ++i) {
                prefix += s_tensor_bytes[i];
                s_prefix_bytes[i] = prefix;
            }
            s_total_bytes = prefix;
        }
        __syncthreads();
    }

    const uint64_t total_bytes = kSingleTensor ? tensor_bytes : s_total_bytes;
    const uint64_t total_f4 = total_bytes >> 4;
    if (total_f4 == 0) {
        return;
    }

    uint64_t sm_f4_start = 0, sm_f4_end = 0;
    get_work_range<uint64_t>(total_f4, static_cast<int>(num_sms),
                             static_cast<int>(sm_id), sm_f4_start, sm_f4_end);
    const uint64_t sm_byte_start = sm_f4_start << 4;
    const uint64_t sm_byte_end = sm_f4_end << 4;
    const uint64_t my_bytes = sm_byte_end - sm_byte_start;
    if (my_bytes == 0) {
        return;
    }

    const uint64_t sm_slots = ceil_div<uint64_t>(my_bytes, static_cast<uint64_t>(kSubBytes));

    using Layout = SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes>;
    Layout buf(gin_buffer, sm_id);

    uint8_t* mm_data_base = reinterpret_cast<uint8_t*>(multimem_ptr);
    uint8_t* mm_nvl_recv = mm_data_base + static_cast<size_t>(sm_id) * Layout::kPerSmBytes;

    const size_t sm_sig_off = kAgMultimemSigOffset + static_cast<size_t>(sm_id) * kPerSmSigBytes;
    uint8_t* local_sig_block = reinterpret_cast<uint8_t*>(signal_buffer) + sm_sig_off;
    uint8_t* mm_sig_block = mm_data_base + buffer_bytes + sm_sig_off;

    const uint32_t* local_data_sig = reinterpret_cast<const uint32_t*>(local_sig_block);
    const uint32_t* local_ack_sig = local_data_sig + kNvlRing;
    uint32_t* mm_data_sig = reinterpret_cast<uint32_t*>(mm_sig_block);
    uint32_t* mm_ack_sig = mm_data_sig + kNvlRing;
    uint64_t* local_base_slot_ptr = reinterpret_cast<uint64_t*>(local_sig_block + kBaseSlotFieldOff);

    const uint64_t mm_base_slot = __ldg(local_base_slot_ptr);

    const int rdma_next_node = (node_id + 1) % kNumNodes;
    const int rdma_prev_node = (node_id + kNumNodes - 1) % kNumNodes;
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;
    // Dedicated GIN signal pair (wg = 3), disjoint from multi-node Ring/TMA/ThreadCopy (wg in {0, 1}).
    const uint32_t r_data_sig = rdma_data_sig_idx(sm_id, 3u);
    const uint32_t r_ack_sig = rdma_ack_sig_idx(sm_id, 3u);

    const uint8_t* input_u8 = reinterpret_cast<const uint8_t*>(input_ptr);
    uint8_t* output_u8 = reinterpret_cast<uint8_t*>(output_ptr);

    auto find_tensor_byte = [&](uint64_t v_off) -> int {
        int lo = 0;
        int hi = num_tensors - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_prefix_bytes[mid] <= v_off) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    };

    constexpr int kProdT = kUseProducerConsumer ? kAgMultimemProdThreads : kAgMultimemWgThreads;
    constexpr int kConsT = kUseProducerConsumer ? kAgMultimemConsThreads : kAgMultimemWgThreads;
    const bool is_prod = (!kUseProducerConsumer) || (static_cast<int>(threadIdx.x) < kAgMultimemProdThreads);
    const size_t prod_tid = static_cast<size_t>(threadIdx.x);
    const size_t cons_tid = kUseProducerConsumer
        ? static_cast<size_t>(static_cast<int>(threadIdx.x) - kAgMultimemProdThreads)
        : static_cast<size_t>(threadIdx.x);

    auto store_local_to_output = [&](const uint8_t* src_buf, int src_rank, uint64_t v_off, size_t nbytes, int t_hint) {
        if constexpr (kSingleTensor) {
            uint8_t* out_p = output_u8 + static_cast<uint64_t>(src_rank) * tensor_bytes + v_off;
            ag_mm_copy_local_contiguous<kConsT>(
                reinterpret_cast<const uint4*>(src_buf),
                reinterpret_cast<uint4*>(out_p),
                nbytes >> 4, cons_tid);
        } else {
            int t = t_hint;
            const uint64_t t_lb0 = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
            if (v_off + static_cast<uint64_t>(nbytes) <= s_prefix_bytes[t]) {
                uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                    + static_cast<uint64_t>(src_rank) * s_tensor_bytes[t]
                    + (v_off - t_lb0);
                ag_mm_copy_local_contiguous<kConsT>(
                    reinterpret_cast<const uint4*>(src_buf),
                    reinterpret_cast<uint4*>(out_p),
                    nbytes >> 4, cons_tid);
            } else {
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = nbytes;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(src_rank) * s_tensor_bytes[t]
                        + (cur - t_lb);
                    ag_mm_copy_local_contiguous<kConsT>(
                        reinterpret_cast<const uint4*>(src_buf + buf_off),
                        reinterpret_cast<uint4*>(out_p),
                        sub >> 4, cons_tid);
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        }
    };

    auto emit_bcast_input = [&](uint8_t* mm_slot_dst, uint8_t* rdma_send_p, bool do_rdma,
                                int my_src_rank, uint64_t v_off, size_t bytes_local, int t_start) {
        const size_t n_v4 = bytes_local >> 4;
        constexpr uint64_t kInScale = (kAgMmImap == kAgImapFp32ToBf16) ? 2ull : 1ull;
        if constexpr (kSingleTensor) {
            const uint4* in_v4 = reinterpret_cast<const uint4*>(input_u8 + v_off * kInScale);
            uint4* out_v4 = reinterpret_cast<uint4*>(
                output_u8 + static_cast<uint64_t>(my_src_rank) * tensor_bytes + v_off);
            if (!kSingleNode && do_rdma) {
                ag_mm_bcast_contiguous<true, true, kProdT, kAgMmImap>(
                    in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                    out_v4, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
            } else {
                ag_mm_bcast_contiguous<false, true, kProdT, kAgMmImap>(
                    in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                    out_v4, nullptr, n_v4, prod_tid);
            }
        } else {
            int t = t_start;
            const uint64_t t_lb0 = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
            if (v_off + static_cast<uint64_t>(bytes_local) <= s_prefix_bytes[t]) {
                const uint4* in_v4 = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (v_off - t_lb0) * kInScale);
                uint4* out_v4 = reinterpret_cast<uint4*>(
                    reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                    + static_cast<uint64_t>(my_src_rank) * s_tensor_bytes[t]
                    + (v_off - t_lb0));
                if (!kSingleNode && do_rdma) {
                    ag_mm_bcast_contiguous<true, true, kProdT, kAgMmImap>(
                        in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                        out_v4, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
                } else {
                    ag_mm_bcast_contiguous<false, true, kProdT, kAgMmImap>(
                        in_v4, reinterpret_cast<uint4*>(mm_slot_dst),
                        out_v4, nullptr, n_v4, prod_tid);
                }
            } else {
                uint64_t cur = v_off;
                size_t buf_off = 0;
                size_t rem = bytes_local;
                while (rem > 0) {
                    while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                        ++t;
                    }
                    const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                    const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                    const uint4* in_v4 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb) * kInScale);
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                        + static_cast<uint64_t>(my_src_rank) * s_tensor_bytes[t]
                        + (cur - t_lb));
                    if (!kSingleNode && do_rdma) {
                        ag_mm_bcast_contiguous<true, true, kProdT, kAgMmImap>(
                            in_v4, reinterpret_cast<uint4*>(mm_slot_dst + buf_off),
                            out_v4, reinterpret_cast<uint4*>(rdma_send_p + buf_off), sub >> 4, prod_tid);
                    } else {
                        ag_mm_bcast_contiguous<false, true, kProdT, kAgMmImap>(
                            in_v4, reinterpret_cast<uint4*>(mm_slot_dst + buf_off),
                            out_v4, nullptr, sub >> 4, prod_tid);
                    }
                    cur += sub;
                    buf_off += sub;
                    rem -= sub;
                }
            }
        }
    };

    if constexpr (kUseProducerConsumer) {
        // Asymmetric full-duplex single-node NVLS Multimem:
        //   Producer (128 threads): 1-shard multimem.st NVLink broadcast (+ own output)
        //   Consumer (384 threads): (Nlr-1)-shard local HBM drain -> output
        if (is_prod) {
            for (uint64_t s = 0; s < sm_slots; ++s) {
                const uint64_t nvl_step = mm_base_slot + s;
                const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(kSubBytes);
                const size_t bytes_local = static_cast<size_t>(
                    ag_min<uint64_t>(static_cast<uint64_t>(kSubBytes), sm_byte_end - v_off));
                const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kNvlRing));
                const uint64_t ep = nvl_step / static_cast<uint64_t>(kNvlRing) + 1ull;

                if (prod_tid == 0 && ep > 1ull) {
                    const uint32_t ack_target = static_cast<uint32_t>((ep - 1ull) * static_cast<uint64_t>(kNumLocalRanks));
                    ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                        local_ack_sig + m, ack_target, "mm_ack",
                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
                ag_mm_wg_sync<kAgMultimemProdThreads>(1);

                uint8_t* mm_slot_dst = mm_nvl_recv
                    + static_cast<size_t>(m) * kSlotBytes
                    + static_cast<size_t>(local_rank) * kSubBytes;
                const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);
                emit_bcast_input(mm_slot_dst, nullptr, false, local_rank, v_off, bytes_local, t_start);

                ag_mm_wg_sync<kAgMultimemProdThreads>(1);
                if (prod_tid == 0) {
                    ag_mm_red_release_sys_add_u32(mm_data_sig + m);
                }
            }
        } else {
            for (uint64_t s = 0; s < sm_slots; ++s) {
                const uint64_t nvl_step = mm_base_slot + s;
                const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(kSubBytes);
                const size_t bytes_local = static_cast<size_t>(
                    ag_min<uint64_t>(static_cast<uint64_t>(kSubBytes), sm_byte_end - v_off));
                const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kNvlRing));
                const uint64_t ep = nvl_step / static_cast<uint64_t>(kNvlRing) + 1ull;

                if (cons_tid == 0) {
                    const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                    ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                        local_data_sig + m, data_target, "mm_data",
                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
                ag_mm_wg_sync<kAgMultimemConsThreads>(2);

                const uint8_t* local_slot_base = buf.nvl_recv_slot(m);
                const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);
                for (int off = 1; off < kNumLocalRanks; ++off) {
                    const int r = (local_rank + off) % kNumLocalRanks;
                    const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                    store_local_to_output(peer_src, r, v_off, bytes_local, t_start);
                }

                ag_mm_wg_sync<kAgMultimemConsThreads>(2);
                if (cons_tid == 0) {
                    ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // Wait for all local peers' Consumers to finish reading the final slot
            // so a subsequent call switching to a non-Multimem backend cannot overwrite nvl_recv early.
            const uint64_t last_step = mm_base_slot + sm_slots - 1ull;
            const uint32_t last_m = static_cast<uint32_t>(last_step % static_cast<uint64_t>(kNvlRing));
            const uint64_t last_ep = last_step / static_cast<uint64_t>(kNvlRing) + 1ull;
            const uint32_t ack_target = static_cast<uint32_t>(last_ep * static_cast<uint64_t>(kNumLocalRanks));
            ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                local_ack_sig + last_m, ack_target, "mm_final_ack",
                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            st_na_global(local_base_slot_ptr, mm_base_slot + sm_slots);
        }
        return;
    }

    uint64_t last_nvl_step = 0;
    for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
        mm_base_slot, sm_slots,
        [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
            last_nvl_step = nvl_step;
            const uint64_t v_off = sm_byte_start + s * static_cast<uint64_t>(kSubBytes);
            const size_t bytes_local = static_cast<size_t>(
                ag_min<uint64_t>(static_cast<uint64_t>(kSubBytes), sm_byte_end - v_off));
            const size_t n_v4 = bytes_local >> 4;
            const uint32_t m = static_cast<uint32_t>(nvl_step % static_cast<uint64_t>(kNvlRing));
            const uint64_t ep = nvl_step / static_cast<uint64_t>(kNvlRing) + 1ull;

            const int src_node = (node_id - n + kNumNodes) % kNumNodes;
            const int my_src_rank = src_node * kNumLocalRanks + local_rank;
            const bool from_rdma = (!kSingleNode) && (n >= 1);
            const bool do_rdma = (!kSingleNode) && (n < kNumNodes - 1);

            const uint64_t rdma_recv_slot_idx = (!kSingleNode) ? (rdma_recv_seq % static_cast<uint64_t>(kRdmaRing)) : 0ull;
            const uint64_t rdma_push_slot_idx = (!kSingleNode) ? (rdma_push_seq % static_cast<uint64_t>(kRdmaRing)) : 0ull;

            // Phase A: Wait prerequisites (RDMA recv, RDMA ack, NVL slot free)
            if (threadIdx.x == 0) {
                if constexpr (!kSingleNode) {
                    if (from_rdma) {
                        ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                            gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "mm_rdma_data",
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                    if (do_rdma && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                        ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                            gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                            rdma_next_rank, "mm_rdma_ack",
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                }
                if (ep > 1ull) {
                    const uint32_t ack_target = static_cast<uint32_t>((ep - 1ull) * static_cast<uint64_t>(kNumLocalRanks));
                    ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                        local_ack_sig + m, ack_target, "mm_ack",
                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                }
            }
            __syncthreads();

            uint8_t* mm_slot_dst = mm_nvl_recv
                + static_cast<size_t>(m) * kSlotBytes
                + static_cast<size_t>(local_rank) * kSubBytes;
            uint8_t* rdma_send_p = (!kSingleNode && do_rdma) ? buf.rdma_send_slot(rdma_push_slot_idx) : nullptr;
            const int t_start = kSingleTensor ? 0 : find_tensor_byte(v_off);

            // Phase B: 1-hop hardware multicast broadcast (+ own output shard + optional RDMA send staging)
            if (n == 0) {
                emit_bcast_input(mm_slot_dst, rdma_send_p, do_rdma, my_src_rank, v_off, bytes_local, t_start);
            } else {
                const uint8_t* rdma_recv_p = buf.rdma_recv_slot(rdma_recv_slot_idx);
                if constexpr (kSingleTensor) {
                    uint4* out_v4 = reinterpret_cast<uint4*>(
                        output_u8 + static_cast<uint64_t>(my_src_rank) * tensor_bytes + v_off);
                    if (do_rdma) {
                        ag_mm_bcast_contiguous<true, true, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            out_v4, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
                    } else {
                        ag_mm_bcast_contiguous<false, true, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            out_v4, nullptr, n_v4, prod_tid);
                    }
                } else {
                    if (do_rdma) {
                        ag_mm_bcast_contiguous<true, false, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            nullptr, reinterpret_cast<uint4*>(rdma_send_p), n_v4, prod_tid);
                    } else {
                        ag_mm_bcast_contiguous<false, false, kProdT>(
                            reinterpret_cast<const uint4*>(rdma_recv_p),
                            reinterpret_cast<uint4*>(mm_slot_dst),
                            nullptr, nullptr, n_v4, prod_tid);
                    }
                    store_local_to_output(rdma_recv_p, my_src_rank, v_off, bytes_local, t_start);
                }
            }

            if constexpr (!kSingleNode) {
                if (do_rdma) {
                    __threadfence_system();
                }
            }
            __syncthreads();

            // Phase C: Overlap RDMA ack/put + 1-instruction hardware multicast barrier
            if (threadIdx.x == 0) {
                if constexpr (!kSingleNode) {
                    if (from_rdma || do_rdma) {
                        ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                        ncclTeam world = ncclTeamWorld(dev_comm);
                        if (from_rdma) {
                            gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig});
                        }
                        if (do_rdma) {
                            const size_t dst_off = buf.rdma_recv_offset(rdma_push_slot_idx);
                            const size_t src_off = buf.rdma_send_offset(rdma_push_slot_idx);
                            gin.put(world, rdma_next_rank, gin_win, dst_off, gin_win, src_off,
                                    bytes_local, ncclGin_SignalInc{r_data_sig});
                        }
                    }
                }
                ag_mm_red_release_sys_add_u32(mm_data_sig + m);
                const uint32_t data_target = static_cast<uint32_t>(ep * static_cast<uint64_t>(kNumLocalRanks));
                ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
                    local_data_sig + m, data_target, "mm_data",
                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
            }
            __syncthreads();

            // Phase D: Local HBM fanout copy (8 TB/s) for the other Nlr-1 local peers
            const uint8_t* local_slot_base = buf.nvl_recv_slot(m);
            for (int off = 1; off < kNumLocalRanks; ++off) {
                const int r = (local_rank + off) % kNumLocalRanks;
                const int src_rank = src_node * kNumLocalRanks + r;
                const uint8_t* peer_src = local_slot_base + static_cast<size_t>(r) * kSubBytes;
                store_local_to_output(peer_src, src_rank, v_off, bytes_local, t_start);
            }

            // Phase E: Signal slot free to all local peers
            __syncthreads();
            if (threadIdx.x == 0) {
                ag_mm_red_release_sys_add_u32(mm_ack_sig + m);
            }
        });

    // Ensure all local peers have finished draining the final slot before exit
    // so subsequent calls (even if falling back to Ring/ThreadCopy) are race-free.
    if (threadIdx.x == 0) {
        const uint32_t last_m = static_cast<uint32_t>(last_nvl_step % static_cast<uint64_t>(kNvlRing));
        const uint64_t last_ep = last_nvl_step / static_cast<uint64_t>(kNvlRing) + 1ull;
        const uint32_t last_ack_target = static_cast<uint32_t>(last_ep * static_cast<uint64_t>(kNumLocalRanks));
        ag_mm_wait_sig_ge<kSingleNode, kNumLocalRanks, kNumNodes>(
            local_ack_sig + last_m, last_ack_target, "mm_final_ack",
            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
        st_na_global(local_base_slot_ptr, mm_base_slot + sm_slots);
    }
#else
    (void)input_ptr; (void)output_ptr; (void)tensor_bytes; (void)args_gpu;
    (void)num_tensors; (void)gin_win; (void)gin_buffer; (void)signal_buffer;
    (void)multimem_ptr; (void)buffer_bytes; (void)rank; (void)dev_comm;
    (void)arrival_sig_base; (void)round_n; (void)cuda_device_id;
#endif
}
