#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

namespace pace_jit::ag {

template <typename T>
__device__ __forceinline__ T ag_min(T a, T b) {
    return a < b ? a : b;
}

constexpr int kAgMaxTensors = 256;
constexpr int kAgImapNone = 0;
constexpr int kAgImapFp32ToBf16 = 1;

// Maximum warp groups per SM that maintain independent NVL and GIN signal pairs.
// TMA (kTmaWG=1 or 2) and ThreadCopy (kWG=1, 2, or 4) share this signal layout so
// consecutive calls on the same AGComm can freely switch backends without mismatch.
constexpr int kAgMaxWG = 4;

// Per-(SM, WG) GIN signal indices for multi-node rail-aligned RDMA ring.
constexpr uint32_t kAgGinSigsPerWg = 2;

__device__ __forceinline__ uint32_t rdma_data_sig_idx(uint32_t sm_id, uint32_t wg = 0u) {
    return (sm_id * static_cast<uint32_t>(kAgMaxWG) + wg) * kAgGinSigsPerWg + 0u;
}

__device__ __forceinline__ uint32_t rdma_ack_sig_idx(uint32_t sm_id, uint32_t wg = 0u) {
    return (sm_id * static_cast<uint32_t>(kAgMaxWG) + wg) * kAgGinSigsPerWg + 1u;
}

// CTA-local spinlock serializing gin.put / gin.signal doorbell posts when multiple
// WGs share one per-SM exclusive GIN QP context. Must only be called by a single
// elected lane per WG (never two lanes in the same warp).
__device__ __forceinline__ void gin_lock(int* lock_ptr) {
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
    __threadfence_block();
}

__device__ __forceinline__ void gin_unlock(int* lock_ptr) {
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
}

// Unified (s, n) traversal order shared by TMA Load/Store warps and ThreadCopy WGs:
//   - Single-node (N_n == 1): linear s = 0 .. total_slots-1, n = 0.
//   - 2-node (N_n == 2): continuous lead-ahead L = min(total_slots, kRdmaRing - 1),
//     keeping up to kRdmaRing - 1 RDMA puts continuously in flight per WG (zero bubbles).
//   - N_n >= 3 (even or odd): windowed W = kRdmaRing - 1 schedule keeping W puts in
//     flight across every hop n = 0 .. N_n - 1 with guaranteed liveness for kRdmaRing >= 2.
template <bool kSingleNode, int kNumNodes, int kRdmaRing, typename Fn>
__device__ __forceinline__ void for_each_sn(
    uint64_t base_slot, uint64_t total_slots_for_sm, Fn&& fn) {
    if constexpr (kSingleNode) {
        uint64_t nvl_step = base_slot;
        for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
            fn(s, 0, 0ull, 0ull, nvl_step++);
        }
    } else if constexpr (kNumNodes == 2) {
        static_assert(kRdmaRing >= 1, "kRdmaRing must be >= 1");
        if constexpr (kRdmaRing >= 2) {
            const uint64_t lead = ag_min<uint64_t>(
                total_slots_for_sm, static_cast<uint64_t>(kRdmaRing - 1));
            uint64_t r_push = base_slot;
            uint64_t r_recv = base_slot;
            uint64_t nvl_step = base_slot * 2ull;
            for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                fn(s, 0, r_push++, 0ull, nvl_step++);
                if (s >= lead) {
                    fn(s - lead, 1, 0ull, r_recv++, nvl_step++);
                }
            }
            for (uint64_t s = total_slots_for_sm - lead; s < total_slots_for_sm; ++s) {
                fn(s, 1, 0ull, r_recv++, nvl_step++);
            }
        } else {
            uint64_t r_push = base_slot;
            uint64_t r_recv = base_slot;
            uint64_t nvl_step = base_slot * 2ull;
            for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                fn(s, 0, r_push++, 0ull, nvl_step++);
                fn(s, 1, 0ull, r_recv++, nvl_step++);
            }
        }
    } else {
        static_assert(kRdmaRing >= 2, "kRdmaRing must be >= 2 for num_nodes >= 3");
        constexpr uint64_t kWin = static_cast<uint64_t>(kRdmaRing - 1);
        uint64_t r_push = base_slot * static_cast<uint64_t>(kNumNodes - 1);
        uint64_t r_recv = base_slot * static_cast<uint64_t>(kNumNodes - 1);
        uint64_t nvl_step = base_slot * static_cast<uint64_t>(kNumNodes);
        for (uint64_t s_base = 0; s_base < total_slots_for_sm; s_base += kWin) {
            const uint64_t w_len = ag_min<uint64_t>(kWin, total_slots_for_sm - s_base);
            for (int n = 0; n < kNumNodes; ++n) {
                for (uint64_t j = 0; j < w_len; ++j) {
                    const uint64_t p_seq = (n < kNumNodes - 1) ? r_push++ : 0ull;
                    const uint64_t c_seq = (n >= 1) ? r_recv++ : 0ull;
                    fn(s_base + j, n, p_seq, c_seq, nvl_step++);
                }
            }
        }
    }
}

// Per-SM buffer partitioning inside gin_buffer (must match agcomm.cpp post_connect_fn):
//   [ nvl_recv_ring (kNvlRing * kSlotBytes if single-node or N_l > 1, else 0)
//   | rdma_send_ring (kRdmaRing * kSlotBytes if !single-node, else 0)
//   | rdma_recv_ring (kRdmaRing * kSlotBytes if !single-node, else 0) ]
template <bool kSingleNode, int kNumLocalRanks, int kNvlRing, int kRdmaRing, size_t kSlotBytes>
struct SmBufferLayout {
    static constexpr size_t kNvlRecvBytes =
        (kSingleNode || kNumLocalRanks > 1) ? (kSlotBytes * static_cast<size_t>(kNvlRing)) : 0;
    static constexpr size_t kRdmaSendBytes =
        kSingleNode ? 0 : (kSlotBytes * static_cast<size_t>(kRdmaRing));
    static constexpr size_t kRdmaRecvBytes =
        kSingleNode ? 0 : (kSlotBytes * static_cast<size_t>(kRdmaRing));
    static constexpr size_t kPerSmBytes = kNvlRecvBytes + kRdmaSendBytes + kRdmaRecvBytes;

    uint8_t* gin_base;
    uint8_t* nvl_recv;
    uint8_t* rdma_send;
    uint8_t* rdma_recv;

    __device__ __forceinline__ SmBufferLayout(void* gin_buffer, uint32_t sm_id) {
        gin_base = reinterpret_cast<uint8_t*>(gin_buffer);
        uint8_t* sm_base = gin_base + static_cast<size_t>(sm_id) * kPerSmBytes;
        nvl_recv = sm_base;
        rdma_send = nvl_recv + kNvlRecvBytes;
        rdma_recv = rdma_send + kRdmaSendBytes;
    }

    __device__ __forceinline__ uint8_t* nvl_recv_slot(uint64_t slot_idx) const {
        return nvl_recv + slot_idx * kSlotBytes;
    }

    __device__ __forceinline__ uint8_t* rdma_send_slot(uint64_t slot_idx) const {
        return rdma_send + slot_idx * kSlotBytes;
    }

    __device__ __forceinline__ uint8_t* rdma_recv_slot(uint64_t slot_idx) const {
        return rdma_recv + slot_idx * kSlotBytes;
    }

    __device__ __forceinline__ size_t rdma_send_offset(uint64_t slot_idx, size_t sub_off = 0) const {
        return static_cast<size_t>(rdma_send_slot(slot_idx) - gin_base) + sub_off;
    }

    __device__ __forceinline__ size_t rdma_recv_offset(uint64_t slot_idx, size_t sub_off = 0) const {
        return static_cast<size_t>(rdma_recv_slot(slot_idx) - gin_base) + sub_off;
    }
};

// Signal buffer layout (total SIGNAL_BYTES = 4 MiB, zero-initialized at Connect):
//   [0, ~128 KiB)       : p2p_ptrs[0..Nlr-1] + Ring NVL sigs / ThreadCopy Direct-Push sigs
//   [1 MiB, 2 MiB)      : per-SM persistent uint64_t ring_gstart[sm_id]
//   [2 MiB, 3 MiB)      : AG NVLS Multimem signals (kAgMultimemSigOffset = 2 MiB)
//   [3 MiB, 4 MiB)      : TMA Direct-Push per-SM peer signals (data_ready[Nlr], ack[Nlr], gstart)
constexpr size_t kAgSignalBufferBytes = 4ull * 1024ull * 1024ull;
constexpr size_t kAgRingGstartOffset = 1ull * 1024ull * 1024ull;
constexpr size_t kAgDirectPeerSigOffset = 3ull * 1024ull * 1024ull;
static_assert(kAgRingGstartOffset < 2ull * 1024ull * 1024ull,
              "kAgRingGstartOffset must precede kAgMultimemSigOffset (2 MiB)");
static_assert(kAgDirectPeerSigOffset > 2ull * 1024ull * 1024ull
              && kAgDirectPeerSigOffset < kAgSignalBufferBytes,
              "kAgDirectPeerSigOffset must lie in (2 MiB, 4 MiB)");

__device__ __forceinline__ void fence_release_sys() {
    asm volatile("fence.release.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_sys_global(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

template <int kWords>
struct AgBitset {
    static_assert(kWords >= 1, "AgBitset requires at least 1 word");
    uint64_t words[kWords];

    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            words[i] = 0ull;
        }
    }

    __device__ __forceinline__ bool test(int idx) const {
        return (words[idx >> 6] & (1ull << (idx & 63))) != 0ull;
    }

    __device__ __forceinline__ void set(int idx) {
        words[idx >> 6] |= (1ull << (idx & 63));
    }

    __device__ __forceinline__ uint64_t low64() const {
        return words[0];
    }
};

__device__ __forceinline__ uint64_t* ag_ring_gstart_ptr(void* signal_buffer, uint32_t sm_id) {
    return reinterpret_cast<uint64_t*>(
               reinterpret_cast<uint8_t*>(signal_buffer) + kAgRingGstartOffset)
        + static_cast<size_t>(sm_id);
}

template <int kNumLocalRanks>
constexpr size_t ag_direct_peer_sig_per_sm_bytes() {
    return align_up<size_t>(
        (static_cast<size_t>(kNumLocalRanks) * 2ull + 1ull) * sizeof(uint64_t), 128ull);
}

template <int kNumLocalRanks>
__device__ __forceinline__ uint64_t* ag_direct_peer_sig_block_local(
    void* signal_buffer, uint32_t sm_id) {
    constexpr size_t kPerSmBytes = ag_direct_peer_sig_per_sm_bytes<kNumLocalRanks>();
    return reinterpret_cast<uint64_t*>(
        reinterpret_cast<uint8_t*>(signal_buffer) + kAgDirectPeerSigOffset
        + static_cast<size_t>(sm_id) * kPerSmBytes);
}

// NVL signal layout inside signal_buffer:
//   [ header: align_up(kNumLocalRanks * sizeof(void*), 64) bytes (p2p table)
//   | per-SM block: kAgMaxWG * 2 uint64_t (64 bytes, 1 cache line per SM):
//       w * 2 + 0 = nvl_data_sig[w]
//       w * 2 + 1 = nvl_ack_sig[w] ]
template <int kNumLocalRanks>
__device__ __forceinline__ uint64_t* nvl_sig_block_local(void* signal_buffer, uint32_t sm_id) {
    constexpr size_t kHeaderBytes = align_up<size_t>(static_cast<size_t>(kNumLocalRanks) * sizeof(void*), 64);
    constexpr size_t kPerSmU64 = static_cast<size_t>(kAgMaxWG) * 2;
    return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(signal_buffer) + kHeaderBytes)
        + static_cast<size_t>(sm_id) * kPerSmU64;
}

// Per-SM NVL signal layout for CTA-Rotated Latin-Square Direct-Push mode:
//   [ header: align_up(kNumLocalRanks * sizeof(void*), 128) bytes (p2p table)
//   | per-SM block: kNvlRing * 2 uint64_t:
//       m * 2 + 0 = data_sig[m]   (written by src(gstep) -> epoch ep)
//       m * 2 + 1 = slot_free[m]  (written exclusively by owner dst -> epoch ep) ]
template <int kNumLocalRanks, int kNvlRing>
__device__ __forceinline__ uint64_t* nvl_direct_sig_block_local(void* signal_buffer, uint32_t sm_id) {
    constexpr size_t kHeaderBytes = align_up<size_t>(static_cast<size_t>(kNumLocalRanks) * sizeof(void*), 128);
    constexpr size_t kPerSmU64 = static_cast<size_t>(kNvlRing) * 2;
    return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(signal_buffer) + kHeaderBytes)
        + static_cast<size_t>(sm_id) * kPerSmU64;
}

template <int kNumLocalRanks>
__device__ __forceinline__ int hypernode_shift(uint32_t sm_id, int wg, int k) {
    if constexpr (kNumLocalRanks <= 1) {
        return 0;
    } else {
        return 1 + static_cast<int>((static_cast<uint64_t>(sm_id) + static_cast<uint64_t>(wg)
                                     + static_cast<uint64_t>(k))
                                    % static_cast<uint64_t>(kNumLocalRanks - 1));
    }
}

__device__ __forceinline__ uint8_t* nvl_p2p_ptr(
    uint8_t* local_ptr, uint8_t* local_gin_base, void* const* s_p2p, int dst_local_rank) {
    const size_t off = static_cast<size_t>(local_ptr - local_gin_base);
    return reinterpret_cast<uint8_t*>(s_p2p[dst_local_rank]) + off;
}

__device__ __forceinline__ uint64_t* nvl_p2p_u64(
    uint64_t* local_ptr, uint8_t* local_gin_base, void* const* s_p2p, int dst_local_rank) {
    return reinterpret_cast<uint64_t*>(
        nvl_p2p_ptr(reinterpret_cast<uint8_t*>(local_ptr), local_gin_base, s_p2p, dst_local_rank));
}

template <int kNumLocalRanks, bool kUseBidirectional>
__device__ __forceinline__ void ring_nvl_neighbors(
    int local_rank, uint32_t sm_id, int& nvl_next_local, int& nvl_prev_local, int& dir) {
    if constexpr (kNumLocalRanks <= 1) {
        nvl_next_local = local_rank;
        nvl_prev_local = local_rank;
        dir = 1;
    } else {
        const bool ccw = kUseBidirectional && ((sm_id & 1u) != 0u);
        dir = ccw ? -1 : 1;
        nvl_next_local = ccw
            ? ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks)
            : ((local_rank + 1) % kNumLocalRanks);
        nvl_prev_local = ccw
            ? ((local_rank + 1) % kNumLocalRanks)
            : ((local_rank + kNumLocalRanks - 1) % kNumLocalRanks);
    }
}

template <int kNumLocalRanks>
__device__ __forceinline__ int ring_src_local(int local_rank, int k, int dir) {
    if constexpr (kNumLocalRanks <= 1) {
        return 0;
    } else {
        return (dir > 0)
            ? ((local_rank - k + kNumLocalRanks) % kNumLocalRanks)
            : ((local_rank + k) % kNumLocalRanks);
    }
}

// 32 bytes of fp32 (8 floats from 2 int4 loads) -> 16 bytes of bf16 (8 bf16 packed into 1 int4).
__device__ __forceinline__ int4 fp32x8_to_bf16x8(const int4& f_lo, const int4& f_hi) {
    int4 out;
    const float* fp_lo = reinterpret_cast<const float*>(&f_lo);
    const float* fp_hi = reinterpret_cast<const float*>(&f_hi);
    reinterpret_cast<__nv_bfloat162*>(&out)[0] =
        __float22bfloat162_rn(make_float2(fp_lo[0], fp_lo[1]));
    reinterpret_cast<__nv_bfloat162*>(&out)[1] =
        __float22bfloat162_rn(make_float2(fp_lo[2], fp_lo[3]));
    reinterpret_cast<__nv_bfloat162*>(&out)[2] =
        __float22bfloat162_rn(make_float2(fp_hi[0], fp_hi[1]));
    reinterpret_cast<__nv_bfloat162*>(&out)[3] =
        __float22bfloat162_rn(make_float2(fp_hi[2], fp_hi[3]));
    return out;
}

// Load up to 16 bytes of comm-dtype input (with optional FP32->BF16 wire cast).
// Handles arbitrary alignment and partial tails safely.
template <int kImap>
__device__ __forceinline__ int4 load_input_int4(const uint8_t* in_p, int valid_comm_bytes) {
    int4 val = {0, 0, 0, 0};
    if constexpr (kImap == kAgImapFp32ToBf16) {
        int4 f_lo = {0, 0, 0, 0};
        int4 f_hi = {0, 0, 0, 0};
        const uintptr_t addr = reinterpret_cast<uintptr_t>(in_p);
        if (valid_comm_bytes == static_cast<int>(sizeof(int4)) && (addr & 0xFu) == 0u) {
            f_lo = ld_nc_global(reinterpret_cast<const int4*>(in_p));
            f_hi = ld_nc_global(reinterpret_cast<const int4*>(in_p + sizeof(int4)));
        } else if (valid_comm_bytes == static_cast<int>(sizeof(int4)) && (addr & 0x3u) == 0u) {
            const int* ip = reinterpret_cast<const int*>(in_p);
            f_lo.x = ld_nc_global(ip + 0);
            f_lo.y = ld_nc_global(ip + 1);
            f_lo.z = ld_nc_global(ip + 2);
            f_lo.w = ld_nc_global(ip + 3);
            f_hi.x = ld_nc_global(ip + 4);
            f_hi.y = ld_nc_global(ip + 5);
            f_hi.z = ld_nc_global(ip + 6);
            f_hi.w = ld_nc_global(ip + 7);
        } else {
            uint8_t vbuf[32] = {0};
            const int need = valid_comm_bytes * 2;
            for (int z = 0; z < need; ++z) {
                vbuf[z] = ld_nc_global(in_p + z);
            }
            f_lo = *reinterpret_cast<int4*>(vbuf);
            f_hi = *reinterpret_cast<int4*>(vbuf + sizeof(int4));
        }
        val = fp32x8_to_bf16x8(f_lo, f_hi);
    } else {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(in_p);
        if (valid_comm_bytes == static_cast<int>(sizeof(int4)) && (addr & 0xFu) == 0u) {
            val = ld_nc_global(reinterpret_cast<const int4*>(in_p));
        } else if (valid_comm_bytes == static_cast<int>(sizeof(int4)) && (addr & 0x7u) == 0u) {
            const int2* p2 = reinterpret_cast<const int2*>(in_p);
            const int2 lo = ld_nc_global(p2 + 0);
            const int2 hi = ld_nc_global(p2 + 1);
            val = make_int4(lo.x, lo.y, hi.x, hi.y);
        } else if (valid_comm_bytes == static_cast<int>(sizeof(int4)) && (addr & 0x3u) == 0u) {
            const int* ip = reinterpret_cast<const int*>(in_p);
            val.x = ld_nc_global(ip + 0);
            val.y = ld_nc_global(ip + 1);
            val.z = ld_nc_global(ip + 2);
            val.w = ld_nc_global(ip + 3);
        } else {
            uint8_t vbuf[16] = {0};
            for (int z = 0; z < valid_comm_bytes; ++z) {
                vbuf[z] = ld_nc_global(in_p + z);
            }
            val = *reinterpret_cast<int4*>(vbuf);
        }
    }
    return val;
}

// Store up to 16 bytes safely for arbitrary alignment and partial-byte tails.
__device__ __forceinline__ void store_int4_partial(uint8_t* out_p, const int4& val, int valid_bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(out_p);
    if (valid_bytes == static_cast<int>(sizeof(int4))) {
        if ((addr & 0xFu) == 0u) {
            st_na_global(reinterpret_cast<int4*>(out_p), val);
            return;
        }
        if ((addr & 0x7u) == 0u) {
            int2* p2 = reinterpret_cast<int2*>(out_p);
            st_na_global(p2 + 0, make_int2(val.x, val.y));
            st_na_global(p2 + 1, make_int2(val.z, val.w));
            return;
        }
        if ((addr & 0x3u) == 0u) {
            int* ip = reinterpret_cast<int*>(out_p);
            st_na_global(ip + 0, val.x);
            st_na_global(ip + 1, val.y);
            st_na_global(ip + 2, val.z);
            st_na_global(ip + 3, val.w);
            return;
        }
    }
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(&val);
    for (int z = 0; z < valid_bytes; ++z) {
        st_na_global(out_p + z, vp[z]);
    }
}

template <bool kSingleNode, int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void wait_nvl_sig(
    uint64_t expect,
    const uint64_t* sig_ptr,
    int peer_rank,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint64_t value = 0;
    while ((value = ld_acquire_sys_global(sig_ptr)) < expect) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_ring nvl sig wait timeout from rank %d: %lu !>= %lu\n",
                   rank, cuda_device_id, sm_id, peer_rank,
                   static_cast<unsigned long>(value), static_cast<unsigned long>(expect));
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

template <int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void wait_rdma_sig(
    const ncclGin& gin,
    uint32_t sig_idx,
    uint64_t expect,
    int peer_rank,
    const char* tag,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int rank,
    uint32_t sm_id,
    int cuda_device_id) {
    const auto start_t = clock64();
    uint64_t value = 0;
    while ((value = gin.readSignal(sig_idx)) < expect) {
        if (clock64() - start_t > NUM_TIMEOUT_CYCLES) {
            printf("[rank %d dev %d sm %u] ag_ring %s wait timeout (peer=%d): %lu !>= %lu\n",
                   rank, cuda_device_id, sm_id, tag, peer_rank,
                   static_cast<unsigned long>(value), static_cast<unsigned long>(expect));
#ifdef PACE_ARRIVAL_DEBUG
            ::dump_arrival_status(dev_comm, kNumLocalRanks, kNumNodes,
                                  rank % kNumLocalRanks, rank / kNumLocalRanks,
                                  arrival_sig_base, round_n, rank, static_cast<int>(sm_id),
                                  cuda_device_id);
#else
            (void)dev_comm;
            (void)arrival_sig_base;
            (void)round_n;
#endif
            __trap();
        }
    }
}

template <bool kSingleNode, int kNumLocalRanks, int kNumNodes>
__device__ __forceinline__ void emit_arrival_beacon(
    ncclDevComm dev_comm, int rank, uint32_t sm_id, int arrival_sig_base) {
#ifdef PACE_ARRIVAL_DEBUG
    if constexpr (!kSingleNode) {
        const int node_id = rank / kNumLocalRanks;
        const int local_rank = rank % kNumLocalRanks;
        ncclGin g_dbg{dev_comm, static_cast<int>(sm_id)};
        ncclTeam world_dbg = ncclTeamWorld(dev_comm);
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
                if (peer == rank) continue;
                g_dbg.signal(world_dbg, peer,
                             ncclGin_SignalInc{static_cast<uint32_t>(arrival_sig_base + rank)});
            }
        }
        __syncthreads();
    }
#else
    (void)dev_comm;
    (void)rank;
    (void)sm_id;
    (void)arrival_sig_base;
#endif
}

}  // namespace pace_jit::ag
