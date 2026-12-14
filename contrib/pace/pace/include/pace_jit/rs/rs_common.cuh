#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device/coop.h>
#include <nccl_device/core.h>
#include <nccl_device/gin.h>

#include <pace_jit/configs.cuh>
#include <pace_jit/common.cuh>
#include <pace_jit/math.cuh>
#include <pace_jit/mem.cuh>
#include <pace_jit/comm.cuh>

namespace pace_rs {

constexpr int kOutModeDirect = 0;
constexpr int kOutModeAvg = 1;
constexpr int kOutModeCastBF16 = 2;
constexpr int kOutModeAvgCastBF16 = 3;

constexpr int kMaxTensors = 256;

// =============================================================================
// Shared Buffer & Signal Addressing Helpers
// =============================================================================

template <int kNumLocalRanks = 8>
__device__ __forceinline__ uint8_t* rs_sig_area_ptr_sized(
    int peer_local, int local_rank, int* gmem_barrier, void* gin_win_ptr) {
    constexpr size_t kMinHeader = 1024;
    constexpr size_t kTableBytes = align_up<size_t>(static_cast<size_t>(kNumLocalRanks) * sizeof(uint64_t), 128);
    constexpr size_t kHeaderBytes = (kTableBytes > kMinHeader) ? kTableBytes : kMinHeader;
    if (peer_local == local_rank) {
        return reinterpret_cast<uint8_t*>(gmem_barrier) + kHeaderBytes;
    }
    const uintptr_t peer_base = __ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer_local);
    const ptrdiff_t barrier_off = reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr);
    return reinterpret_cast<uint8_t*>(peer_base) + barrier_off + kHeaderBytes;
}

__device__ __forceinline__ uint8_t* rs_sig_area_ptr(
    int peer_local, int local_rank, int* gmem_barrier, void* gin_win_ptr) {
    return rs_sig_area_ptr_sized<8>(peer_local, local_rank, gmem_barrier, gin_win_ptr);
}

template <int kNumLocalRanks>
__device__ __forceinline__ int rs_hypernode_shift(int sm_id, int wg, int k) {
    if constexpr (kNumLocalRanks <= 1) {
        return 0;
    } else {
        return 1 + static_cast<int>((static_cast<uint64_t>(sm_id) + static_cast<uint64_t>(wg)
                                     + static_cast<uint64_t>(k))
                                    % static_cast<uint64_t>(kNumLocalRanks - 1));
    }
}

template <int kNumLocalRanks, int kWG, int kNvlRing>
__device__ __forceinline__ uint64_t* rs_direct_data_sig_ptr(
    int dst_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int sm_id, int wg, int slot) {
    auto* base = reinterpret_cast<uint64_t*>(
        rs_sig_area_ptr_sized<kNumLocalRanks>(dst_local, local_rank, gmem_barrier, gin_win_ptr));
    return base + (static_cast<size_t>(sm_id * kWG + wg) * static_cast<size_t>(kNvlRing)
                   + static_cast<size_t>(slot)) * 2ULL + 0ULL;
}

template <int kNumLocalRanks, int kWG, int kNvlRing>
__device__ __forceinline__ uint64_t* rs_direct_slot_free_ptr(
    int dst_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int sm_id, int wg, int slot) {
    auto* base = reinterpret_cast<uint64_t*>(
        rs_sig_area_ptr_sized<kNumLocalRanks>(dst_local, local_rank, gmem_barrier, gin_win_ptr));
    return base + (static_cast<size_t>(sm_id * kWG + wg) * static_cast<size_t>(kNvlRing)
                   + static_cast<size_t>(slot)) * 2ULL + 1ULL;
}

template <int kNumLocalRanks, int kWG, int kNvlRing>
__device__ __forceinline__ uint64_t* rs_direct_gstart_ptr(
    int local_rank, int* gmem_barrier, void* gin_win_ptr, int num_sms, int sm_id, int wg) {
    auto* base = reinterpret_cast<uint64_t*>(
        rs_sig_area_ptr_sized<kNumLocalRanks>(local_rank, local_rank, gmem_barrier, gin_win_ptr));
    return base + static_cast<size_t>(num_sms * kWG) * static_cast<size_t>(kNvlRing) * 2ULL
        + static_cast<size_t>(sm_id * kWG + wg);
}

constexpr size_t kRsPeerDirectSigOffset = 1ULL * 1024ULL * 1024ULL;

template <int kWords>
struct RsBitset {
    static_assert(kWords >= 1, "RsBitset requires at least 1 word");
    uint64_t words[kWords];

    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            words[i] = 0ULL;
        }
    }

    __device__ __forceinline__ bool test(int idx) const {
        return (words[idx >> 6] & (1ULL << (idx & 63))) != 0ULL;
    }

    __device__ __forceinline__ void set(int idx) {
        words[idx >> 6] |= (1ULL << (idx & 63));
    }

    __device__ __forceinline__ uint64_t low64() const {
        return words[0];
    }
};

__device__ __forceinline__ void rs_fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void rs_st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint8_t* rs_peer_direct_sig_area_ptr(
    int peer_local, int local_rank, int* gmem_barrier, void* gin_win_ptr) {
    if (peer_local == local_rank) {
        return reinterpret_cast<uint8_t*>(gmem_barrier) + kRsPeerDirectSigOffset;
    }
    const uintptr_t peer_base = __ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer_local);
    const ptrdiff_t barrier_off = reinterpret_cast<uint8_t*>(gmem_barrier) - reinterpret_cast<uint8_t*>(gin_win_ptr);
    return reinterpret_cast<uint8_t*>(peer_base) + barrier_off + kRsPeerDirectSigOffset;
}

template <int kNumLocalRanks>
__device__ __forceinline__ uint64_t* rs_peer_direct_data_sig_ptr(
    int dst_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int sm_id, int src_local) {
    auto* base = reinterpret_cast<uint64_t*>(
        rs_peer_direct_sig_area_ptr(dst_local, local_rank, gmem_barrier, gin_win_ptr));
    return base + static_cast<size_t>(sm_id) * static_cast<size_t>(kNumLocalRanks) + static_cast<size_t>(src_local);
}

template <int kNumLocalRanks>
__device__ __forceinline__ uint64_t* rs_peer_direct_ack_sig_ptr(
    int dst_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int alloc_sms, int sm_id, int ack_peer) {
    auto* base = reinterpret_cast<uint64_t*>(
        rs_peer_direct_sig_area_ptr(dst_local, local_rank, gmem_barrier, gin_win_ptr));
    return base + static_cast<size_t>(alloc_sms + sm_id) * static_cast<size_t>(kNumLocalRanks)
        + static_cast<size_t>(ack_peer);
}

template <int kNumLocalRanks>
__device__ __forceinline__ uint64_t* rs_peer_direct_gstart_ptr(
    int local_rank, int* gmem_barrier, void* gin_win_ptr, int alloc_sms, int sm_id) {
    auto* base = reinterpret_cast<uint64_t*>(
        rs_peer_direct_sig_area_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr));
    return base + 2ULL * static_cast<size_t>(alloc_sms) * static_cast<size_t>(kNumLocalRanks)
        + static_cast<size_t>(sm_id);
}

__device__ __forceinline__ uint8_t* rs_peer_data_ptr(
    int peer_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, const void* local_ptr) {
    if (peer_local == local_rank) {
        return const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(local_ptr));
    }
    const uintptr_t peer_base = __ldg(reinterpret_cast<const uint64_t*>(gmem_barrier) + peer_local);
    const ptrdiff_t off = reinterpret_cast<const uint8_t*>(local_ptr) - reinterpret_cast<const uint8_t*>(gin_win_ptr);
    return reinterpret_cast<uint8_t*>(peer_base) + off;
}

template <int kWG>
__device__ __forceinline__ uint64_t* rs_intra_data_sig_ptr(
    int dst_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int sm_id, int wg) {
    auto* base = reinterpret_cast<uint64_t*>(rs_sig_area_ptr(dst_local, local_rank, gmem_barrier, gin_win_ptr));
    return base + (sm_id * kWG + wg);
}

template <int kWG>
__device__ __forceinline__ uint64_t* rs_intra_ack_sig_ptr(
    int dst_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int num_sms, int sm_id, int wg) {
    auto* base = reinterpret_cast<uint64_t*>(rs_sig_area_ptr(dst_local, local_rank, gmem_barrier, gin_win_ptr));
    return base + num_sms * kWG + (sm_id * kWG + wg);
}

template <int kWG>
__device__ __forceinline__ uint64_t* rs_gstart_ptr(
    int local_rank, int* gmem_barrier, void* gin_win_ptr, int num_sms, int sm_id, int wg) {
    auto* base = reinterpret_cast<uint64_t*>(rs_sig_area_ptr(local_rank, local_rank, gmem_barrier, gin_win_ptr));
    return base + 2 * num_sms * kWG + (sm_id * kWG + wg);
}

template <int kWG>
__device__ __forceinline__ uint32_t rs_inter_data_sig_idx(int sm_id, int wg) {
    return static_cast<uint32_t>((sm_id * kWG + wg) * 2);
}

template <int kWG>
__device__ __forceinline__ uint32_t rs_inter_ack_sig_idx(int sm_id, int wg) {
    return static_cast<uint32_t>((sm_id * kWG + wg) * 2 + 1);
}

template <size_t kSlotBytes, int kNvlRing, bool kUseWG, int kWG>
__device__ __forceinline__ uint8_t* rs_my_nvl_slot_bytes(
    void* gin_win_ptr, int sm_id, int wg, int slot) {
    constexpr int kWgStride = kUseWG ? kWG : 1;
    const size_t idx = (static_cast<size_t>(sm_id * kWgStride + wg) * static_cast<size_t>(kNvlRing) +
                        static_cast<size_t>(slot));
    return reinterpret_cast<uint8_t*>(gin_win_ptr) + idx * kSlotBytes;
}

template <size_t kSlotBytes, int kNvlRing, bool kUseWG, int kWG>
__device__ __forceinline__ uint8_t* rs_peer_nvl_slot_bytes(
    int peer_local, int local_rank, int* gmem_barrier, void* gin_win_ptr, int sm_id, int wg, int slot) {
    uint8_t* local_slot = rs_my_nvl_slot_bytes<kSlotBytes, kNvlRing, kUseWG, kWG>(gin_win_ptr, sm_id, wg, slot);
    return rs_peer_data_ptr(peer_local, local_rank, gmem_barrier, gin_win_ptr, local_slot);
}

template <size_t kSlotBytes, int kNumLocalRanks, int kNvlRing, int kRdmaRing, bool kUseWG, int kWG>
__device__ __forceinline__ size_t rs_rdma_send_byte_offset(int num_sms, int sm_id, int wg, int slot) {
    constexpr int kWgStride = kUseWG ? kWG : 1;
    const size_t nvl_slots = (kNumLocalRanks == 1 ? 0 : static_cast<size_t>(num_sms) * kWgStride) *
                             static_cast<size_t>(kNvlRing);
    const size_t rdma_idx = static_cast<size_t>(sm_id * kWgStride + wg) * static_cast<size_t>(kRdmaRing) +
                            static_cast<size_t>(slot);
    return (nvl_slots + rdma_idx) * kSlotBytes;
}

template <size_t kSlotBytes, int kNumLocalRanks, int kNvlRing, int kRdmaRing, bool kUseWG, int kWG>
__device__ __forceinline__ size_t rs_rdma_recv_byte_offset(int num_sms, int sm_id, int wg, int slot) {
    constexpr int kWgStride = kUseWG ? kWG : 1;
    const size_t nvl_slots = (kNumLocalRanks == 1 ? 0 : static_cast<size_t>(num_sms) * kWgStride) *
                             static_cast<size_t>(kNvlRing);
    const size_t rdma_idx = static_cast<size_t>((num_sms + sm_id) * kWgStride + wg) * static_cast<size_t>(kRdmaRing) +
                            static_cast<size_t>(slot);
    return (nvl_slots + rdma_idx) * kSlotBytes;
}

template <size_t kSlotBytes, int kNumLocalRanks, int kNvlRing, int kRdmaRing, bool kUseWG, int kWG>
__device__ __forceinline__ uint8_t* rs_rdma_send_slot_bytes(
    void* gin_win_ptr, int num_sms, int sm_id, int wg, int slot) {
    return reinterpret_cast<uint8_t*>(gin_win_ptr) +
           rs_rdma_send_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
               num_sms, sm_id, wg, slot);
}

template <size_t kSlotBytes, int kNumLocalRanks, int kNvlRing, int kRdmaRing, bool kUseWG, int kWG>
__device__ __forceinline__ uint8_t* rs_rdma_recv_slot_bytes(
    void* gin_win_ptr, int num_sms, int sm_id, int wg, int slot) {
    return reinterpret_cast<uint8_t*>(gin_win_ptr) +
           rs_rdma_recv_byte_offset<kSlotBytes, kNumLocalRanks, kNvlRing, kRdmaRing, kUseWG, kWG>(
               num_sms, sm_id, wg, slot);
}

// =============================================================================
// Portable Signal Wait & Debug Arrival Helpers (IB GDAKI + AWS EFA + Proxy GIN)
// =============================================================================

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void rs_emit_arrival_beacon(
    ncclDevComm devComm, int rank, int local_rank, int node_id, int arrival_sig_base) {
#ifdef PACE_ARRIVAL_DEBUG
    if constexpr (kNumNodes > 1) {
        ncclGin g_dbg{devComm, static_cast<int>(blockIdx.x)};
        ncclTeam world_dbg = ncclTeamWorld(devComm);
        if (threadIdx.x == 0) {
            for (int p = 0; p < kNumLocalRanks; ++p) {
                const int peer = node_id * kNumLocalRanks + p;
                if (peer == rank) continue;
                g_dbg.signal(world_dbg, peer,
                             ncclGin_SignalInc{static_cast<uint32_t>(arrival_sig_base + rank)});
            }
            for (int n = 0; n < kNumNodes; ++n) {
                if (n == node_id) continue;
                const int peer = n * kNumLocalRanks + local_rank;
                g_dbg.signal(world_dbg, peer,
                             ncclGin_SignalInc{static_cast<uint32_t>(arrival_sig_base + rank)});
            }
        }
    }
    __syncthreads();
#else
    (void)devComm;
    (void)rank;
    (void)local_rank;
    (void)node_id;
    (void)arrival_sig_base;
#endif
}

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void rs_wait_nvl_signal_ge(
    const uint64_t* ptr, uint64_t expect,
    int rank, int peer, int cuda_device_id, const char* desc, int step,
    ncclDevComm devComm, int local_rank, int node_id, int arrival_sig_base, int round_n) {
    auto start_t = clock64();
    uint64_t value;
    while ((value = ld_acquire_sys_global(ptr)) < expect) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %d %s=%d]: fail to read NVL sig from rank %d in time, %lu !>= %lu\n",
                   rank, cuda_device_id, static_cast<int>(blockIdx.x), desc, step,
                   peer, static_cast<unsigned long>(value), static_cast<unsigned long>(expect));
#ifdef PACE_ARRIVAL_DEBUG
            ::dump_arrival_status(devComm, kNumLocalRanks, kNumNodes,
                                  local_rank, node_id, arrival_sig_base, round_n,
                                  rank, static_cast<int>(blockIdx.x), cuda_device_id);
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

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void rs_wait_gin_signal_ge(
    const ncclGin& gin, uint32_t sig_idx, uint64_t expect,
    int rank, int peer, int cuda_device_id, const char* desc, int step,
    ncclDevComm devComm, int local_rank, int node_id, int arrival_sig_base, int round_n) {
    auto start_t = clock64();
    uint64_t value;
    while ((value = gin.readSignal(sig_idx)) < expect) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %d %s=%d]: fail to read GIN sig %u from rank %d in time, %lu !>= %lu\n",
                   rank, cuda_device_id, static_cast<int>(blockIdx.x), desc, step,
                   sig_idx, peer, static_cast<unsigned long>(value), static_cast<unsigned long>(expect));
#ifdef PACE_ARRIVAL_DEBUG
            ::dump_arrival_status(devComm, kNumLocalRanks, kNumNodes,
                                  local_rank, node_id, arrival_sig_base, round_n,
                                  rank, static_cast<int>(blockIdx.x), cuda_device_id);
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

// =============================================================================
// CTA-Local GIN Doorbell Spinlock & Lead-Ahead Multi-Node RDMA Scheduler
// =============================================================================

__device__ __forceinline__ void rs_gin_lock(int* lock_ptr) {
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
    __threadfence_block();
}

__device__ __forceinline__ void rs_gin_unlock(int* lock_ptr) {
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
}

// Unified (s_idx, _n) lead-ahead / windowed RDMA ring traversal for Mode 4:
//   - kNumNodes == 2 && kRdmaRing >= 2: continuous lead-ahead L = min(S, kRdmaRing - 1),
//     launching L consecutive _n=0 RDMA puts per WG before waiting on any _n=1 arrival.
//   - kNumNodes >= 3 && kRdmaRing >= 2: windowed W = kRdmaRing - 1 schedule keeping W
//     RDMA puts in flight per WG across every hop _n = 0 .. kNumNodes - 1.
//   - kRdmaRing == 1 fallback: serial (s_idx, _n) order.
// Callback signature: fn(size_t s_idx, int _n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq)
// where rdma_push_seq / rdma_recv_seq are 0-based monotonic counters starting at
// gstart * (kNumNodes - 1) so slot = (seq + 1) % kRdmaRing matches ThreadCopy & prior calls.
template <int kNumNodes, int kRdmaRing, typename Fn>
__device__ __forceinline__ void rs_for_each_sn(
    uint64_t gstart, size_t my_segs, Fn&& fn) {
    if (my_segs == 0) {
        return;
    }
    const uint64_t rdma_base = gstart * static_cast<uint64_t>(kNumNodes - 1);
    if constexpr (kNumNodes == 2 && kRdmaRing >= 2) {
        const size_t lead = my_segs < static_cast<size_t>(kRdmaRing - 1)
                                ? my_segs
                                : static_cast<size_t>(kRdmaRing - 1);
        for (size_t p = 0; p < lead; ++p) {
            fn(p, 0, rdma_base + static_cast<uint64_t>(p), 0ULL);
        }
        for (size_t p = lead; p < my_segs; ++p) {
            const size_t r_idx = p - lead;
            fn(r_idx, 1, 0ULL, rdma_base + static_cast<uint64_t>(r_idx));
            fn(p, 0, rdma_base + static_cast<uint64_t>(p), 0ULL);
        }
        for (size_t p = my_segs - lead; p < my_segs; ++p) {
            fn(p, 1, 0ULL, rdma_base + static_cast<uint64_t>(p));
        }
    } else if constexpr (kNumNodes >= 3 && kRdmaRing >= 2) {
        constexpr size_t kWin = static_cast<size_t>(kRdmaRing - 1);
        uint64_t r_push = rdma_base;
        uint64_t r_recv = rdma_base;
        for (size_t w0 = 0; w0 < my_segs; w0 += kWin) {
            const size_t w1 = (w0 + kWin) < my_segs ? (w0 + kWin) : my_segs;
            for (int _n = 0; _n < kNumNodes; ++_n) {
                for (size_t s_idx = w0; s_idx < w1; ++s_idx) {
                    const uint64_t p_seq = (_n < kNumNodes - 1) ? r_push++ : 0ULL;
                    const uint64_t c_seq = (_n >= 1) ? r_recv++ : 0ULL;
                    fn(s_idx, _n, p_seq, c_seq);
                }
            }
        }
    } else {
        uint64_t r_push = rdma_base;
        uint64_t r_recv = rdma_base;
        for (size_t s_idx = 0; s_idx < my_segs; ++s_idx) {
            for (int _n = 0; _n < kNumNodes; ++_n) {
                const uint64_t p_seq = (_n < kNumNodes - 1) ? r_push++ : 0ULL;
                const uint64_t c_seq = (_n >= 1) ? r_recv++ : 0ULL;
                fn(s_idx, _n, p_seq, c_seq);
            }
        }
    }
}

// =============================================================================
// Portable TMA Drain & Cross-GPU / RDMA Visibility Fence
// =============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
template <bool kSysScope>
__device__ __forceinline__ void rs_tma_drain_and_fence() {
    tma_store_wait_complete<0>();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if constexpr (kSysScope) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
}
#endif

// =============================================================================
// BF16 / FP32 Vector Conversion & Reduction Primitives
// =============================================================================

__device__ __forceinline__ float4 rs_bf16x4_to_f4(int2 v) {
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const float2 lo = __bfloat1622float2(b2[0]);
    const float2 hi = __bfloat1622float2(b2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ int2 rs_f4_to_bf16x4(float4 v) {
    int2 out;
    auto* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
    b2[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
    b2[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
    return out;
}

__device__ __forceinline__ float8 rs_bf16x8_to_f8(int4 v) {
    const auto* i2 = reinterpret_cast<const int2*>(&v);
    float8 out;
    out.low = rs_bf16x4_to_f4(i2[0]);
    out.high = rs_bf16x4_to_f4(i2[1]);
    return out;
}

__device__ __forceinline__ int4 rs_f8_to_bf16x8(const float8& v) {
    int4 out;
    auto* i2 = reinterpret_cast<int2*>(&out);
    i2[0] = rs_f4_to_bf16x4(v.low);
    i2[1] = rs_f4_to_bf16x4(v.high);
    return out;
}

__device__ __forceinline__ float4 rs_f4_scale(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__device__ __forceinline__ float8 rs_f8_scale(const float8& v, float s) {
    float8 out;
    out.low = rs_f4_scale(v.low, s);
    out.high = rs_f4_scale(v.high, s);
    return out;
}

template <bool kMul, bool kPostScale>
__device__ __forceinline__ float4 rs_f4_reduce(
    float4 a, float4 b, float extra_mul, float post_scale) {
    if constexpr (kMul) {
        a = rs_f4_scale(a, extra_mul);
    }
    float4 r = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    if constexpr (kPostScale) {
        r = rs_f4_scale(r, post_scale);
    }
    return r;
}

template <bool kMul, bool kPostScale>
__device__ __forceinline__ float8 rs_f8_reduce(
    const float8& a, const float8& b, float extra_mul, float post_scale) {
    float8 r;
    r.low = rs_f4_reduce<kMul, kPostScale>(a.low, b.low, extra_mul, post_scale);
    r.high = rs_f4_reduce<kMul, kPostScale>(a.high, b.high, extra_mul, post_scale);
    return r;
}

__device__ __forceinline__ int2 rs_bf16x4_scale(int2 raw, float s) {
    return rs_f4_to_bf16x4(rs_f4_scale(rs_bf16x4_to_f4(raw), s));
}

template <bool kMul, bool kPostScale>
__device__ __forceinline__ int2 rs_bf16x4_reduce(
    int2 a_raw, int2 b_raw, float extra_mul, float post_scale) {
    float4 fa = rs_bf16x4_to_f4(a_raw);
    float4 fb = rs_bf16x4_to_f4(b_raw);
    return rs_f4_to_bf16x4(rs_f4_reduce<kMul, kPostScale>(fa, fb, extra_mul, post_scale));
}

__device__ __forceinline__ int4 rs_bf16x8_scale(int4 raw, float s) {
    const auto* a = reinterpret_cast<const __nv_bfloat162*>(&raw);
    int4 out;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(a[i]);
        f.x *= s;
        f.y *= s;
        o[i] = __float22bfloat162_rn(f);
    }
    return out;
}

template <bool kMul, bool kPostScale>
__device__ __forceinline__ int4 rs_bf16x8_reduce(
    int4 a_raw, int4 b_raw, float extra_mul, float post_scale) {
    const auto* a = reinterpret_cast<const __nv_bfloat162*>(&a_raw);
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
    int4 out;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(a[i]);
        float2 fb = __bfloat1622float2(b[i]);
        if constexpr (kMul) {
            fa.x *= extra_mul;
            fa.y *= extra_mul;
        }
        float2 sum = make_float2(fa.x + fb.x, fa.y + fb.y);
        if constexpr (kPostScale) {
            sum.x *= post_scale;
            sum.y *= post_scale;
        }
        o[i] = __float22bfloat162_rn(sum);
    }
    return out;
}

__device__ __forceinline__ float8 rs_bf16x16_scale(const float8& raw, float s) {
    const auto* a = reinterpret_cast<const int4*>(&raw);
    float8 out;
    auto* o = reinterpret_cast<int4*>(&out);
    o[0] = rs_bf16x8_scale(a[0], s);
    o[1] = rs_bf16x8_scale(a[1], s);
    return out;
}

template <bool kMul, bool kPostScale>
__device__ __forceinline__ float8 rs_bf16x16_reduce(
    const float8& a_raw, const float8& b_raw, float extra_mul, float post_scale) {
    const auto* a = reinterpret_cast<const int4*>(&a_raw);
    const auto* b = reinterpret_cast<const int4*>(&b_raw);
    float8 out;
    auto* o = reinterpret_cast<int4*>(&out);
    o[0] = rs_bf16x8_reduce<kMul, kPostScale>(a[0], b[0], extra_mul, post_scale);
    o[1] = rs_bf16x8_reduce<kMul, kPostScale>(a[1], b[1], extra_mul, post_scale);
    return out;
}

// =============================================================================
// Multi-Tensor & Unaligned Input Locator (Fallback / General Path)
// =============================================================================

struct RS_locator {
    int cache_bound, cache_lb, t;
    int cache_per_rank;
    uint64_t cache_ptr, full_elems;
};

template <bool kInIsBF16, bool kAligned, bool kSingleTensor>
__device__ __forceinline__ float4 rs_unified_ld_f4(
    size_t nargs, const uint64_t* args,
    const int* prefix_elem, const int* rank_elems, const uint64_t* full_elems,
    int wrank, int u4idx, RS_locator& locator) {
    constexpr int kElemsPerU4 = 4;
    const int elem_base = u4idx * kElemsPerU4;
    if constexpr (!kSingleTensor) {
        bool need_update = false;
        if (locator.t == -1) {
            if (nargs == 1) {
                locator.t = 0;
            } else {
                locator.t = bound<false>(prefix_elem, static_cast<int>(nargs), elem_base) + 1;
            }
            locator.cache_bound = prefix_elem[locator.t];
            need_update = true;
        } else {
            while (elem_base >= locator.cache_bound) {
                locator.t += 1;
                locator.cache_bound = prefix_elem[locator.t];
                need_update = true;
            }
        }
        if (need_update) {
            locator.cache_lb = (locator.t == 0) ? 0 : prefix_elem[locator.t - 1];
            locator.cache_ptr = __ldg(args + locator.t * 4);
            locator.full_elems = full_elems[locator.t];
            locator.cache_per_rank = rank_elems[locator.t];
        }
    }
    const int per_rank = locator.cache_per_rank;
    const int elem_in_rank = elem_base - locator.cache_lb;
    const uint64_t elem_start = static_cast<uint64_t>(per_rank) * static_cast<uint64_t>(wrank) +
                                static_cast<uint64_t>(elem_in_rank);
    float4 result = {0.0f, 0.0f, 0.0f, 0.0f};
    const int remaining_in_rank = per_rank - elem_in_rank;
    if (remaining_in_rank <= 0) return result;
    int load_width = remaining_in_rank < kElemsPerU4 ? remaining_in_rank : kElemsPerU4;
    const int bound_rem = locator.cache_bound - elem_base;
    if (bound_rem < load_width) load_width = bound_rem;
    const uint64_t full_rem = elem_start < locator.full_elems ? (locator.full_elems - elem_start) : 0ULL;
    if (full_rem < static_cast<uint64_t>(load_width)) load_width = static_cast<int>(full_rem);
    if (load_width == 0) return result;

    if constexpr (!kInIsBF16) {
        const float* ld_ptr = reinterpret_cast<const float*>(locator.cache_ptr) + elem_start;
        if constexpr (kAligned) {
            return ld_nc_global(reinterpret_cast<const float4*>(ld_ptr));
        } else {
            float* v_ptr = reinterpret_cast<float*>(&result);
            #pragma unroll 2
            for (int z = 0; z < load_width; ++z) {
                v_ptr[z] = ld_nc_global(ld_ptr + z);
            }
        }
    } else {
        const __nv_bfloat16* ld_ptr = reinterpret_cast<const __nv_bfloat16*>(locator.cache_ptr) + elem_start;
        if constexpr (kAligned) {
            const int2 pack_v = ld_nc_global(reinterpret_cast<const int2*>(ld_ptr));
            return rs_bf16x4_to_f4(pack_v);
        } else {
            float* v_ptr = reinterpret_cast<float*>(&result);
            #pragma unroll 2
            for (int z = 0; z < load_width; ++z) {
                v_ptr[z] = __bfloat162float(ld_nc_global(ld_ptr + z));
            }
        }
    }
    return result;
}

template <bool kInIsBF16, bool kAligned, bool kSingleTensor, bool kMul>
__device__ __forceinline__ float4 rs_unified_ld_f4_mul(
    size_t nargs, const uint64_t* args,
    const int* prefix_elem, const int* rank_elems, const uint64_t* full_elems,
    int wrank, int u4idx, RS_locator& locator, float extra_mul) {
    float4 v = rs_unified_ld_f4<kInIsBF16, kAligned, kSingleTensor>(
        nargs, args, prefix_elem, rank_elems, full_elems, wrank, u4idx, locator);
    if constexpr (kMul) {
        v = rs_f4_scale(v, extra_mul);
    }
    return v;
}

template <bool kAligned, bool kSingleTensor>
__device__ __forceinline__ int2 rs_unified_ld_bf16x4_raw(
    size_t nargs, const uint64_t* args,
    const int* prefix_elem, const int* rank_elems, const uint64_t* full_elems,
    int wrank, int u4idx, RS_locator& locator) {
    constexpr int kElemsPerU4 = 4;
    const int elem_base = u4idx * kElemsPerU4;
    if constexpr (!kSingleTensor) {
        bool need_update = false;
        if (locator.t == -1) {
            if (nargs == 1) {
                locator.t = 0;
            } else {
                locator.t = bound<false>(prefix_elem, static_cast<int>(nargs), elem_base) + 1;
            }
            locator.cache_bound = prefix_elem[locator.t];
            need_update = true;
        } else {
            while (elem_base >= locator.cache_bound) {
                locator.t += 1;
                locator.cache_bound = prefix_elem[locator.t];
                need_update = true;
            }
        }
        if (need_update) {
            locator.cache_lb = (locator.t == 0) ? 0 : prefix_elem[locator.t - 1];
            locator.cache_ptr = __ldg(args + locator.t * 4);
            locator.full_elems = full_elems[locator.t];
            locator.cache_per_rank = rank_elems[locator.t];
        }
    }
    const int per_rank = locator.cache_per_rank;
    const int elem_in_rank = elem_base - locator.cache_lb;
    const uint64_t elem_start = static_cast<uint64_t>(per_rank) * static_cast<uint64_t>(wrank) +
                                static_cast<uint64_t>(elem_in_rank);
    int2 result = {0, 0};
    const int remaining_in_rank = per_rank - elem_in_rank;
    if (remaining_in_rank <= 0) return result;
    int load_width = remaining_in_rank < kElemsPerU4 ? remaining_in_rank : kElemsPerU4;
    const int bound_rem = locator.cache_bound - elem_base;
    if (bound_rem < load_width) load_width = bound_rem;
    const uint64_t full_rem = elem_start < locator.full_elems ? (locator.full_elems - elem_start) : 0ULL;
    if (full_rem < static_cast<uint64_t>(load_width)) load_width = static_cast<int>(full_rem);
    if (load_width == 0) return result;

    const __nv_bfloat16* ld_ptr = reinterpret_cast<const __nv_bfloat16*>(locator.cache_ptr) + elem_start;
    if constexpr (kAligned) {
        return ld_nc_global(reinterpret_cast<const int2*>(ld_ptr));
    } else {
        auto* v_ptr = reinterpret_cast<__nv_bfloat16*>(&result);
        #pragma unroll 2
        for (int z = 0; z < load_width; ++z) {
            v_ptr[z] = ld_nc_global(ld_ptr + z);
        }
        return result;
    }
}

}  // namespace pace_rs
