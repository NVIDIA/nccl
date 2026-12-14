#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

#ifndef PACE_AG_HAS_SINGLE_TENSOR
constexpr bool kSingleTensor = true;
#endif
#ifndef PACE_AG_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif

// ==========================================================================
// DeepJIT Multi-WG TMA 1D Ring & Hypernode Direct-Push AllGather Kernel
// (Hopper sm_90+ / Blackwell sm_100+/sm_103+)
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode, kSingleTensor,
//   kNvlRing, kRdmaRing, kSlotBytes, kChunkBytes, kStages, kTmaWG,
//   kUseBidirectional, kUseHypernodeDirect
//
// Architecture:
//   - Ring mode (default for num_local_ranks <= 8 and multi-node):
//     kTmaWG independent TMA Warp-Groups per CTA (default kTmaWG = 2 -> 4 warps = 128 threads),
//     runtime eff_slot_f4 sub-slotting (zero extra memory), per-SM device gstart,
//     tma_store_wait<kStoreDepth>() pipelining, and bidirectional Pure-RDMA ring for N_n > 2.
//   - Hypernode Direct-Push mode (auto for single-node num_local_ranks > 8, overridable via
//     PACE_AG_HYPERNODE_DIRECT=0|1):
//     Zero-extra-memory per-peer independent slots carved from nvl_recv, batched
//     fence.release.sys + warp-parallel st.relaxed.sys.global signals, local-HBM ack
//     polling, multi-word bitset out-of-order receive, and single-read SMEM/L2 reuse.
//   - Fused multi-tensor TMA (kSingleTensor == false): splits 16B-aligned chunks at tensor
//     boundaries directly in TMA Load/Store with zero inter-tensor bubble.
// ==========================================================================

extern "C" __global__ void __launch_bounds__(kTmaWG * 64, 1)
pace_ag_tma_ring_kernel(
    uint64_t input_ptr,
    uint64_t output_ptr,
    uint64_t tensor_bytes,
    uint64_t* args_gpu,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    uint64_t eff_slot_f4,
    int rank,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int cuda_device_id)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    using namespace pace_jit::ag;

    static_assert(kNumLocalRanks >= 1 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "Invalid ring topology constants");
    static_assert(kTmaWG == 1 || kTmaWG == 2, "kTmaWG must be 1 or 2");
    static_assert((kSlotBytes % (sizeof(int4) * static_cast<size_t>(kTmaWG) * 2)) == 0 && kSlotBytes > 0,
                  "kSlotBytes must be aligned to 32 * kTmaWG");
    static_assert((kChunkBytes % 16) == 0 && kChunkBytes >= 16, "kChunkBytes must be 16B aligned");
    static_assert(kStages >= 2, "kStages must be >= 2");
    static_assert(!(kUseHypernodeDirect && kNumLocalRanks >= 2) || kTmaWG == 2,
                  "Hypernode Direct-Push TMA requires kTmaWG == 2 (2 Send + 2 Recv warps)");

    constexpr uint64_t kSlotF4 = static_cast<uint64_t>(kSlotBytes / sizeof(int4));
    constexpr size_t kSubSlotBytes = kSlotBytes / static_cast<size_t>(kTmaWG);
    constexpr int kSigStride = kAgMaxWG / kTmaWG;
    constexpr int kStoreDepth = (kStages >= 6) ? 4 : ((kStages >= 4) ? 2 : 1);
    static_assert(kStoreDepth >= 1 && kStoreDepth < kStages,
                  "kStoreDepth must satisfy 1 <= kStoreDepth < kStages");

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_id = static_cast<int>(threadIdx.x & 31u);
    const int wg = (kTmaWG == 1) ? 0 : (warp_id >> 1);
    const bool is_store_warp = (warp_id & 1) != 0;
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    // Dynamic shared memory: kTmaWG independent N-stage TMA ring buffers.
    extern __shared__ __align__(128) uint8_t s_ring_buf[];
    __shared__ pace_jit::TmaRingMeta<kStages> s_meta[kTmaWG];
    __shared__ volatile int s_recv_peer_ring[kStages];
    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ int s_gin_lock;

    __shared__ uint64_t s_input_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_output_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_tensor_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_prefix_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_total_bytes;

    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(signal_buffer)[i];
    }
    if constexpr (!kSingleTensor) {
        for (int i = static_cast<int>(threadIdx.x); i < num_tensors; i += static_cast<int>(blockDim.x)) {
            s_input_ptrs[i] = __ldg(args_gpu + i * 4 + 0);
            s_tensor_bytes[i] = __ldg(args_gpu + i * 4 + 1);
            s_output_ptrs[i] = __ldg(args_gpu + i * 4 + 2);
        }
    }
    if (threadIdx.x == 0) {
        s_gin_lock = 0;
        #pragma unroll
        for (int w = 0; w < kTmaWG; ++w) {
            pace_jit::tma_ring_init<kStages>(s_meta[w]);
        }
    }
    __syncthreads();

    if constexpr (!kSingleTensor) {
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

    uint8_t* wg_ring_buf = s_ring_buf
        + static_cast<size_t>(wg) * static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
    pace_jit::TmaRingMeta<kStages>& wg_meta = s_meta[wg];

    // Partition tensor(s) in 32-byte (2 int4) units matching host & ThreadCopy work_range.
    const uint64_t total_bytes = kSingleTensor ? tensor_bytes : s_total_bytes;
    const uint64_t total_f4 = total_bytes / sizeof(int4);
    if (total_f4 == 0) {
        return;
    }

    const uint64_t total_pairs = ceil_div<uint64_t>(total_f4, 2ull);
    uint64_t sm_pair_start = 0, sm_pair_end = 0;
    get_work_range<uint64_t>(total_pairs, static_cast<int>(num_sms),
                             static_cast<int>(sm_id), sm_pair_start, sm_pair_end);
    const uint64_t smf4start = ag_min<uint64_t>(sm_pair_start * 2ull, total_f4);
    const uint64_t smf4end = ag_min<uint64_t>(sm_pair_end * 2ull, total_f4);
    const uint64_t my_work_f4 = smf4end - smf4start;

    const uint64_t ring_slot_f4 =
        (eff_slot_f4 > 0ull && eff_slot_f4 <= kSlotF4) ? eff_slot_f4 : kSlotF4;
    const uint64_t per_sm_f4_max = ceil_div<uint64_t>(total_pairs, static_cast<uint64_t>(num_sms)) * 2ull;
    const uint64_t total_slots_for_sm = ceil_div<uint64_t>(per_sm_f4_max, ring_slot_f4);
    const uint64_t unrolled_times = my_work_f4 / ring_slot_f4;
    const uint64_t tail_f4 = my_work_f4 - unrolled_times * ring_slot_f4;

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

    auto tma_load_input_chunk = [&](pace_jit::TmaRingMeta<kStages>& meta,
                                    uint8_t* ring_buf,
                                    uint64_t v_byte_off,
                                    int bytes,
                                    uint32_t iter,
                                    bool evict_first = true) {
        if constexpr (kSingleTensor) {
            pace_jit::tma_ring_load_chunk<kStages>(
                meta, ring_buf, kChunkBytes, input_u8 + v_byte_off,
                bytes, iter, evict_first);
        } else {
            const uint32_t stage = iter % static_cast<uint32_t>(kStages);
            const uint32_t phase = (iter / static_cast<uint32_t>(kStages)) & 1u;
            mbarrier_wait_parity(&meta.empty[stage], phase);
            uint8_t* smem_slot = ring_buf + static_cast<size_t>(stage) * kChunkBytes;
            mbarrier_arrive_and_expect_tx(&meta.full[stage], bytes);
            int t = find_tensor_byte(v_byte_off);
            uint64_t cur = v_byte_off;
            size_t smem_off = 0;
            size_t rem = static_cast<size_t>(bytes);
            while (rem > 0) {
                while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                    ++t;
                }
                const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                const uint8_t* in_p = reinterpret_cast<const uint8_t*>(s_input_ptrs[t]) + (cur - t_lb);
                tma_load_1d(smem_slot + smem_off, in_p, &meta.full[stage],
                            static_cast<int>(sub), evict_first);
                cur += sub;
                smem_off += sub;
                rem -= sub;
            }
        }
    };

    auto tma_store_output_chunk = [&](const uint8_t* smem_slot,
                                      int src_rank,
                                      uint64_t v_byte_off,
                                      int bytes) {
        if constexpr (kSingleTensor) {
            uint8_t* out_p = output_u8
                + static_cast<uint64_t>(src_rank) * tensor_bytes
                + v_byte_off;
            tma_store_1d<false>(smem_slot, out_p, bytes, /*evict_first=*/true);
        } else {
            int t = find_tensor_byte(v_byte_off);
            uint64_t cur = v_byte_off;
            size_t smem_off = 0;
            size_t rem = static_cast<size_t>(bytes);
            while (rem > 0) {
                while (t < num_tensors && cur >= s_prefix_bytes[t]) {
                    ++t;
                }
                const uint64_t t_lb = (t == 0) ? 0ull : s_prefix_bytes[t - 1];
                const size_t sub = ag_min<size_t>(rem, static_cast<size_t>(s_prefix_bytes[t] - cur));
                uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[t])
                    + static_cast<uint64_t>(src_rank) * s_tensor_bytes[t]
                    + (cur - t_lb);
                tma_store_1d<false>(smem_slot + smem_off, out_p,
                                    static_cast<int>(sub), /*evict_first=*/true);
                cur += sub;
                smem_off += sub;
                rem -= sub;
            }
        }
    };

    auto get_wg_slice = [&](uint64_t s, uint64_t& wg_byte_off_base, size_t& wg_bytes_local) {
        const uint64_t slot_f4_local =
            (s < unrolled_times) ? ring_slot_f4 : ((s == unrolled_times) ? tail_f4 : 0ull);
        uint64_t wg_f4_start = 0;
        uint64_t wg_f4_len = slot_f4_local;
        if constexpr (kTmaWG > 1) {
            const uint64_t total_slot_pairs = (slot_f4_local + 1ull) >> 1;
            uint64_t p_start = 0, p_end = 0;
            get_work_range<uint64_t>(total_slot_pairs, kTmaWG, wg, p_start, p_end);
            wg_f4_start = ag_min<uint64_t>(p_start * 2ull, slot_f4_local);
            const uint64_t wg_f4_end = ag_min<uint64_t>(p_end * 2ull, slot_f4_local);
            wg_f4_len = wg_f4_end - wg_f4_start;
        }
        wg_byte_off_base = (smf4start + s * ring_slot_f4 + wg_f4_start) * sizeof(int4);
        wg_bytes_local = static_cast<size_t>(wg_f4_len) * sizeof(int4);
    };

    // Special case: single rank (fast local TMA D2D copy, single or multi-tensor).
    if constexpr (kNumRanks == 1) {
        if (!is_store_warp) {
            if (elect_one_sync()) {
                uint32_t load_iter = 0;
                for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    if (bytes_local == 0) continue;
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                        tma_load_input_chunk(wg_meta, wg_ring_buf, byte_off_base + off, bytes, load_iter++);
                    }
                }
            }
        } else {
            if (elect_one_sync()) {
                uint32_t store_iter = 0;
                for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    if (bytes_local == 0) continue;
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    for (uint32_t c = 0; c < num_chunks; ++c) {
                        const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                        const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                        mbarrier_wait_parity(&wg_meta.full[stage], phase);
                        const uint8_t* smem_slot = wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                        const size_t off = static_cast<size_t>(c) * kChunkBytes;
                        const int bytes = static_cast<int>(
                            ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                        tma_store_output_chunk(smem_slot, 0, byte_off_base + off, bytes);
                        tma_commit_group();
                        if (store_iter >= static_cast<uint32_t>(kStoreDepth)) {
                            tma_store_wait<kStoreDepth>();
                            const uint32_t done_stage =
                                (store_iter - static_cast<uint32_t>(kStoreDepth)) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&wg_meta.empty[done_stage]);
                        }
                        ++store_iter;
                    }
                }
                if (store_iter > 0u) {
                    tma_store_wait_complete<0>();
                    tma_store_gmem_fence<1>();
                    const uint32_t tail = ag_min<uint32_t>(store_iter, static_cast<uint32_t>(kStoreDepth));
                    for (uint32_t t = 0; t < tail; ++t) {
                        const uint32_t done_stage =
                            (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                        mbarrier_arrive(&wg_meta.empty[done_stage]);
                    }
                }
            }
        }
        return;
    }

    constexpr bool kUseRdmaBidir = (kNumLocalRanks == 1) && (kNumNodes > 2);
    const bool rdma_ccw = kUseRdmaBidir && (num_sms >= 2u) && ((sm_id & 1u) != 0u);
    const int rdma_next_node = rdma_ccw
        ? ((node_id + kNumNodes - 1) % kNumNodes)
        : ((node_id + 1) % kNumNodes);
    const int rdma_prev_node = rdma_ccw
        ? ((node_id + 1) % kNumNodes)
        : ((node_id + kNumNodes - 1) % kNumNodes);
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;

    SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes> buf(gin_buffer, sm_id);

    // ======================================================================
    // NVL Hypernode Direct-Push (Zero Extra Memory Per-Peer Independent Slots,
    // Batched fence.release.sys + Warp-Parallel st.relaxed.sys.global,
    // Local-HBM Ack Polling, Multi-Word Bitset OOO Recv, Single-Read SMEM/L2)
    // ======================================================================
    if constexpr (kUseHypernodeDirect && kNumLocalRanks >= 2) {
        constexpr size_t kNvlRecvArea = static_cast<size_t>(kNvlRing) * kSlotBytes;
        constexpr size_t kSub2 =
            (kNvlRecvArea / (2ull * static_cast<size_t>(kNumLocalRanks))) & ~size_t(31);
        constexpr size_t kSub1 =
            (kNvlRecvArea / static_cast<size_t>(kNumLocalRanks)) & ~size_t(31);
        constexpr int kDirectRing = (kSub2 >= 16384ull) ? 2 : 1;
        constexpr size_t kDirectSlotBytesRaw = (kDirectRing == 2) ? kSub2 : kSub1;
        constexpr size_t kDirectSlotBytes =
            (kDirectSlotBytesRaw < kSlotBytes) ? kDirectSlotBytesRaw : kSlotBytes;
        static_assert(kDirectSlotBytes >= 16 && (kDirectSlotBytes % 16) == 0
                      && kDirectSlotBytes <= kSlotBytes,
                      "kDirectSlotBytes must be 16B aligned and <= kSlotBytes");
        static_assert(static_cast<size_t>(kDirectRing) * static_cast<size_t>(kNumLocalRanks)
                      * kDirectSlotBytes <= kNvlRecvArea,
                      "Direct-Push per-peer slots exceed nvl_recv area");

        constexpr uint64_t kDirectSlotF4 = static_cast<uint64_t>(kDirectSlotBytes / sizeof(int4));
        constexpr int kMaxDirectBatch = 8;
        constexpr int kNlrWords = (kNumLocalRanks + 63) / 64;

        uint64_t* my_peer_blk = ag_direct_peer_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
        uint64_t* my_data_ready = my_peer_blk;
        uint64_t* my_ack = my_peer_blk + kNumLocalRanks;
        uint64_t* my_direct_gstart = my_peer_blk + 2 * kNumLocalRanks;
        const uint64_t direct_base_slot = __ldg(my_direct_gstart);

        const uint32_t r_data_sig_0 = rdma_data_sig_idx(sm_id, 0u);
        const uint32_t r_ack_sig_0 = rdma_ack_sig_idx(sm_id, 0u);

        const uint64_t total_direct_slots = ceil_div<uint64_t>(per_sm_f4_max, kDirectSlotF4);
        const uint64_t unrolled_direct = my_work_f4 / kDirectSlotF4;
        const uint64_t tail_direct = my_work_f4 - unrolled_direct * kDirectSlotF4;

        auto get_direct_slot = [&](uint64_t s, uint64_t& byte_off_base, size_t& bytes_local) {
            const uint64_t slot_f4_local =
                (s < unrolled_direct) ? kDirectSlotF4 : ((s == unrolled_direct) ? tail_direct : 0ull);
            byte_off_base = (smf4start + s * kDirectSlotF4) * sizeof(int4);
            bytes_local = static_cast<size_t>(slot_f4_local) * sizeof(int4);
        };

        auto direct_nvl_slot = [&](int m, int peer) -> uint8_t* {
            return buf.nvl_recv
                + (static_cast<size_t>(m) * static_cast<size_t>(kNumLocalRanks)
                   + static_cast<size_t>(peer))
                      * kDirectSlotBytes;
        };

        auto select_direct_batch = [](size_t bytes_local) -> int {
            const int b = (bytes_local <= 65536ull) ? 8 : 4;
            return ag_min<int>(b, kNumLocalRanks - 1);
        };

        if (warp_id == 0) {
            // Warp 0: Send TMA Load (input / rdma_recv -> send_smem).
            // Single HBM read via SMEM residency when num_chunks <= kStages, or L2 retention
            // (evict_first = false) across batches when num_chunks > kStages.
            if (lane_id == 0) {
                uint32_t load_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    direct_base_slot, total_direct_slots,
                    [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t rdma_recv_seq, uint64_t /*nvl_step*/) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_direct_slot(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) return;

                        const uint8_t* rdma_recv_base = nullptr;
                        if constexpr (!kSingleNode) {
                            if (n >= 1) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_data_sig_0, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                rdma_recv_base = buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing));
                            }
                        }

                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));
                        const bool smem_resident = (num_chunks <= static_cast<uint32_t>(kStages));
                        if (smem_resident) {
                            for (uint32_t c = 0; c < num_chunks; ++c) {
                                const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                const int bytes = static_cast<int>(
                                    ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                if (n == 0) {
                                    tma_load_input_chunk(
                                        s_meta[0], s_ring_buf, byte_off_base + off, bytes,
                                        load_iter++, /*evict_first=*/true);
                                } else {
                                    pace_jit::tma_ring_load_chunk<kStages>(
                                        s_meta[0], s_ring_buf, kChunkBytes, rdma_recv_base + off,
                                        bytes, load_iter++, /*evict_first=*/true);
                                }
                            }
                        } else {
                            const int batch_sz = select_direct_batch(bytes_local);
                            for (int k0 = 0; k0 < kNumLocalRanks - 1; k0 += batch_sz) {
                                const bool is_last_batch = (k0 + batch_sz >= kNumLocalRanks - 1);
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                    if (n == 0) {
                                        tma_load_input_chunk(
                                            s_meta[0], s_ring_buf, byte_off_base + off, bytes,
                                            load_iter++, /*evict_first=*/is_last_batch);
                                    } else {
                                        pace_jit::tma_ring_load_chunk<kStages>(
                                            s_meta[0], s_ring_buf, kChunkBytes, rdma_recv_base + off,
                                            bytes, load_iter++, /*evict_first=*/is_last_batch);
                                    }
                                }
                            }
                        }
                    });
            }
        } else if (warp_id == 1) {
            // Warp 1: Send TMA Store + Local-HBM Ack Wait + Batched fence.release.sys
            // + Warp-Parallel st.relaxed.sys.global data_ready push.
            uint32_t store_iter = 0;
            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                direct_base_slot, total_direct_slots,
                [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_direct_slot(s, byte_off_base, bytes_local);
                    const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                    const int my_src_rank = src_node * kNumLocalRanks + local_rank;
                    const bool from_rdma = (!kSingleNode) && (n >= 1);
                    const bool do_rdma_stage = (!kSingleNode) && (n < kNumNodes - 1);
                    const int m = static_cast<int>(nvl_step % static_cast<uint64_t>(kDirectRing));
                    const uint64_t want_sig = nvl_step + 1ull;

                    if (bytes_local == 0) {
                        if (lane_id == 0) {
                            if constexpr (!kSingleNode) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                if (from_rdma) {
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_data_sig_0, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (do_rdma_stage) {
                                    if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                        wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                            gin, r_ack_sig_0, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                            rdma_next_rank, "rdma_ack",
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    gin.signal(world, rdma_next_rank, ncclGin_SignalInc{r_data_sig_0});
                                }
                            }
                            if (nvl_step >= static_cast<uint64_t>(kDirectRing)) {
                                const uint64_t ack_want = want_sig - static_cast<uint64_t>(kDirectRing);
                                for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                    const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                    const int dst_local = (local_rank + d) % kNumLocalRanks;
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ack_want, my_ack + dst_local,
                                        node_id * kNumLocalRanks + dst_local,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                            }
                            fence_release_sys();
                        }
                        __syncwarp();
                        for (int k = lane_id; k < kNumLocalRanks - 1; k += 32) {
                            const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                            const int dst_local = (local_rank + d) % kNumLocalRanks;
                            uint64_t* dst_ready =
                                nvl_p2p_u64(my_data_ready, buf.gin_base, s_p2p, dst_local) + local_rank;
                            st_relaxed_sys_global(dst_ready, want_sig);
                        }
                        __syncwarp();
                        if constexpr (!kSingleNode) {
                            if (from_rdma && lane_id == 0) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                ncclTeam world = ncclTeamWorld(dev_comm);
                                gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                            }
                        }
                        return;
                    }

                    uint8_t* rdma_send_base = nullptr;
                    if constexpr (!kSingleNode) {
                        if (do_rdma_stage && lane_id == 0) {
                            if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_ack_sig_0, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                    rdma_next_rank, "rdma_ack",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                            rdma_send_base = buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing));
                        }
                    }

                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));
                    const bool smem_resident = (num_chunks <= static_cast<uint32_t>(kStages));
                    const int batch_sz = select_direct_batch(bytes_local);
                    const uint32_t slot_base_iter = store_iter;
                    uint8_t* local_equiv_slot = direct_nvl_slot(m, local_rank);

                    for (int k0 = 0; k0 < kNumLocalRanks - 1; k0 += batch_sz) {
                        const int batch_len = ag_min<int>(batch_sz, (kNumLocalRanks - 1) - k0);
                        const bool is_first_batch = (k0 == 0);
                        const bool is_last_batch = (k0 + batch_len >= kNumLocalRanks - 1);

                        if (lane_id == 0) {
                            uint8_t* dst_nvl_ptrs[kMaxDirectBatch];
                            for (int b = 0; b < batch_len; ++b) {
                                const int k = k0 + b;
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int dst_local = (local_rank + d) % kNumLocalRanks;
                                if (nvl_step >= static_cast<uint64_t>(kDirectRing)) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        want_sig - static_cast<uint64_t>(kDirectRing),
                                        my_ack + dst_local,
                                        node_id * kNumLocalRanks + dst_local,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                dst_nvl_ptrs[b] = nvl_p2p_ptr(local_equiv_slot, buf.gin_base, s_p2p, dst_local);
                            }

                            if (smem_resident) {
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t it = slot_base_iter + c;
                                    const uint32_t stage = it % static_cast<uint32_t>(kStages);
                                    if (is_first_batch) {
                                        const uint32_t phase = (it / static_cast<uint32_t>(kStages)) & 1u;
                                        mbarrier_wait_parity(&s_meta[0].full[stage], phase);
                                    }
                                    const uint8_t* smem_slot =
                                        s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                    if (is_first_batch) {
                                        tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                        if constexpr (!kSingleNode) {
                                            if (do_rdma_stage) {
                                                tma_store_1d<false>(
                                                    smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                            }
                                        }
                                    }
                                    for (int b = 0; b < batch_len; ++b) {
                                        tma_store_1d<false>(
                                            smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/true);
                                    }
                                    tma_commit_group();
                                }
                                tma_store_wait_complete<0>();
                                if (is_last_batch) {
                                    for (uint32_t c = 0; c < num_chunks; ++c) {
                                        const uint32_t done_stage =
                                            (slot_base_iter + c) % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                    }
                                    store_iter = slot_base_iter + num_chunks;
                                }
                            } else {
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&s_meta[0].full[stage], phase);

                                    const uint8_t* smem_slot =
                                        s_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                                    if (is_first_batch) {
                                        tma_store_output_chunk(smem_slot, my_src_rank, byte_off_base + off, bytes);
                                        if constexpr (!kSingleNode) {
                                            if (do_rdma_stage) {
                                                tma_store_1d<false>(
                                                    smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                            }
                                        }
                                    }
                                    for (int b = 0; b < batch_len; ++b) {
                                        tma_store_1d<false>(
                                            smem_slot, dst_nvl_ptrs[b] + off, bytes, /*evict_first=*/true);
                                    }
                                    tma_commit_group();

                                    if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                        tma_store_wait<kStoreDepth>();
                                        const uint32_t done_stage =
                                            (store_iter - static_cast<uint32_t>(kStoreDepth))
                                            % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                    }
                                    ++store_iter;
                                }
                                tma_store_wait_complete<0>();
                                const uint32_t tail =
                                    ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                                for (uint32_t t = 0; t < tail; ++t) {
                                    const uint32_t done_stage =
                                        (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                                    mbarrier_arrive(&s_meta[0].empty[done_stage]);
                                }
                            }

                            if constexpr (!kSingleNode) {
                                if (is_first_batch && do_rdma_stage) {
                                    tma_store_gmem_fence<2>();
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                    ncclTeam world = ncclTeamWorld(dev_comm);
                                    const uint64_t rslot = rdma_push_seq % static_cast<uint64_t>(kRdmaRing);
                                    gin.put(world, rdma_next_rank,
                                            gin_win, buf.rdma_recv_offset(rslot, 0),
                                            gin_win, buf.rdma_send_offset(rslot, 0),
                                            bytes_local, ncclGin_SignalInc{r_data_sig_0});
                                } else {
                                    tma_store_gmem_fence<1>();
                                    fence_release_sys();
                                }
                            } else {
                                tma_store_gmem_fence<1>();
                                fence_release_sys();
                            }
                        }

                        __syncwarp();
                        for (int b = lane_id; b < batch_len; b += 32) {
                            const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k0 + b);
                            const int dst_local = (local_rank + d) % kNumLocalRanks;
                            uint64_t* dst_ready =
                                nvl_p2p_u64(my_data_ready, buf.gin_base, s_p2p, dst_local) + local_rank;
                            st_relaxed_sys_global(dst_ready, want_sig);
                        }
                        __syncwarp();
                    }

                    if constexpr (!kSingleNode) {
                        if (from_rdma && lane_id == 0) {
                            ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                            ncclTeam world = ncclTeamWorld(dev_comm);
                            gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                        }
                    }
                });
            if (lane_id == 0) {
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
            }
        } else if (warp_id == 2) {
            // Warp 2: Recv TMA Load with Multi-Word Bitset Out-of-Order Polling on local HBM.
            if (lane_id == 0) {
                uint8_t* recv_ring_buf = s_ring_buf
                    + static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
                uint32_t recv_load_iter = 0;
                for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                    direct_base_slot, total_direct_slots,
                    [&](uint64_t s, int /*n*/, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/, uint64_t nvl_step) {
                        uint64_t byte_off_base = 0;
                        size_t bytes_local = 0;
                        get_direct_slot(s, byte_off_base, bytes_local);
                        if (bytes_local == 0) return;

                        const int m = static_cast<int>(nvl_step % static_cast<uint64_t>(kDirectRing));
                        const uint64_t want_sig = nvl_step + 1ull;
                        const uint32_t num_chunks = static_cast<uint32_t>(
                            ceil_div<size_t>(bytes_local, kChunkBytes));

                        AgBitset<kNlrWords> done_bits;
                        done_bits.clear();
                        int done_cnt = 0;
                        auto bt = clock64();
                        while (done_cnt < kNumLocalRanks - 1) {
                            bool progressed = false;
                            for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                                if (done_bits.test(src_local)) continue;
                                if (ld_acquire_sys_global(my_data_ready + src_local) < want_sig) continue;
                                done_bits.set(src_local);
                                ++done_cnt;
                                progressed = true;
                                const uint8_t* recv_base = direct_nvl_slot(m, src_local);
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                    const uint32_t stage = recv_load_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase =
                                        (recv_load_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&s_meta[1].empty[stage], phase);
                                    if (c == 0u) {
                                        s_recv_peer_ring[stage] = src_local;
                                    }
                                    uint8_t* smem_slot =
                                        recv_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    mbarrier_arrive_and_expect_tx(&s_meta[1].full[stage], bytes);
                                    tma_load_1d(smem_slot, recv_base + off, &s_meta[1].full[stage],
                                                bytes, /*evict_first=*/true);
                                    ++recv_load_iter;
                                }
                            }
                            if (progressed) {
                                bt = clock64();
                            } else if (clock64() - bt > NUM_TIMEOUT_CYCLES) {
                                printf("[rank %d dev %d sm %u] ag_tma_direct data_ready timeout want=%lu done=%d/%d low64=0x%lx\n",
                                       rank, cuda_device_id, sm_id,
                                       static_cast<unsigned long>(want_sig),
                                       done_cnt, kNumLocalRanks - 1,
                                       static_cast<unsigned long>(done_bits.low64()));
                                __trap();
                            }
                        }
                    });
            }
        } else {
            // Warp 3: Recv TMA Store with kStoreDepth + Coalesced Batch Local-HBM Ack Push.
            uint8_t* recv_ring_buf = s_ring_buf
                + static_cast<size_t>(kStages) * static_cast<size_t>(kChunkBytes);
            uint32_t recv_store_iter = 0;
            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                direct_base_slot, total_direct_slots,
                [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t /*rdma_recv_seq*/, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_direct_slot(s, byte_off_base, bytes_local);
                    const int src_node = (node_id - n + kNumNodes) % kNumNodes;
                    const uint64_t want_sig = nvl_step + 1ull;
                    const uint32_t num_chunks = (bytes_local == 0)
                        ? 0u
                        : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));

                    if (lane_id == 0) {
                        if (num_chunks == 0u) {
                            for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                                const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                                const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    want_sig, my_data_ready + src_local,
                                    node_id * kNumLocalRanks + src_local,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                        } else {
                            for (int p = 0; p < kNumLocalRanks - 1; ++p) {
                                int src_local = 0;
                                for (uint32_t c = 0; c < num_chunks; ++c) {
                                    const uint32_t stage = recv_store_iter % static_cast<uint32_t>(kStages);
                                    const uint32_t phase =
                                        (recv_store_iter / static_cast<uint32_t>(kStages)) & 1u;
                                    mbarrier_wait_parity(&s_meta[1].full[stage], phase);
                                    if (c == 0u) {
                                        src_local = s_recv_peer_ring[stage];
                                    }
                                    const int src_rank = src_node * kNumLocalRanks + src_local;
                                    const uint8_t* smem_slot =
                                        recv_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                                    const size_t off = static_cast<size_t>(c) * kChunkBytes;
                                    const int bytes = static_cast<int>(
                                        ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                                    tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                                    tma_commit_group();
                                    if (recv_store_iter >= static_cast<uint32_t>(kStoreDepth)) {
                                        tma_store_wait<kStoreDepth>();
                                        const uint32_t done_stage =
                                            (recv_store_iter - static_cast<uint32_t>(kStoreDepth))
                                            % static_cast<uint32_t>(kStages);
                                        mbarrier_arrive(&s_meta[1].empty[done_stage]);
                                    }
                                    ++recv_store_iter;
                                }
                            }
                        }
                        fence_release_sys();
                    }
                    __syncwarp();
                    for (int p = lane_id; p < kNumLocalRanks - 1; p += 32) {
                        const int ack_peer = (local_rank + 1 + p) % kNumLocalRanks;
                        uint64_t* peer_ack =
                            nvl_p2p_u64(my_ack, buf.gin_base, s_p2p, ack_peer) + local_rank;
                        st_relaxed_sys_global(peer_ack, want_sig);
                    }
                    __syncwarp();
                });
            if (lane_id == 0 && recv_store_iter > 0u) {
                tma_store_wait_complete<0>();
                tma_store_gmem_fence<1>();
                const uint32_t tail =
                    ag_min<uint32_t>(recv_store_iter, static_cast<uint32_t>(kStoreDepth));
                for (uint32_t t = 0; t < tail; ++t) {
                    const uint32_t done_stage =
                        (recv_store_iter - tail + t) % static_cast<uint32_t>(kStages);
                    mbarrier_arrive(&s_meta[1].empty[done_stage]);
                }
            }
        }

        __syncthreads();
        if (threadIdx.x == 0) {
            st_na_global(my_direct_gstart, direct_base_slot + total_direct_slots);
        }
        return;
    }

    // Ring neighbors.
    int nvl_next_local = local_rank;
    int nvl_prev_local = local_rank;
    int dir = 1;
    ring_nvl_neighbors<kNumLocalRanks, kUseBidirectional>(
        local_rank, sm_id, nvl_next_local, nvl_prev_local, dir);
    const int nvl_next_rank = node_id * kNumLocalRanks + nvl_next_local;
    const int nvl_prev_rank = node_id * kNumLocalRanks + nvl_prev_local;

    // Buffers & signals for this (SM, WG).
    const size_t wg_buf_byte_off = static_cast<size_t>(wg) * kSubSlotBytes;

    uint64_t* local_sigs = nvl_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
    const int primary_sig = wg * kSigStride;
    uint64_t* nvl_data_local = local_sigs + primary_sig * 2 + 0;
    uint64_t* nvl_ack_local = local_sigs + primary_sig * 2 + 1;
    uint64_t* nvl_data_at_next = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(nvl_data_local, buf.gin_base, s_p2p, nvl_next_local) : nullptr;
    uint64_t* nvl_ack_at_prev_base = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(local_sigs, buf.gin_base, s_p2p, nvl_prev_local) : nullptr;
    uint64_t* nvl_ack_at_prev = (kNumLocalRanks > 1)
        ? (nvl_ack_at_prev_base + primary_sig * 2 + 1) : nullptr;

    const uint32_t r_data_sig = rdma_data_sig_idx(sm_id, static_cast<uint32_t>(wg));
    const uint32_t r_ack_sig = rdma_ack_sig_idx(sm_id, static_cast<uint32_t>(wg));

    const uint64_t sm_base_slot = __ldg(ag_ring_gstart_ptr(signal_buffer, sm_id));

    constexpr uint64_t kNvlPushesPerNodeStep = static_cast<uint64_t>(kNumLocalRanks - 1);
    constexpr uint64_t kNvlPushesPerSlot = static_cast<uint64_t>(kNumNodes) * kNvlPushesPerNodeStep;
    const uint64_t nvl_base_push = sm_base_slot * kNvlPushesPerSlot;

    if (!is_store_warp) {
        // ==================================================================
        // Dedicated TMA Load Warp (one per WG)
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t load_iter = 0;
            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                sm_base_slot, total_slots_for_sm,
                [&](uint64_t s, int n, uint64_t /*rdma_push_seq*/, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    if (bytes_local == 0) {
                        // Empty padded sub-slot: Store warp directly advances peer signals.
                        return;
                    }
                    const uint32_t num_chunks = static_cast<uint32_t>(
                        ceil_div<size_t>(bytes_local, kChunkBytes));

                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        const uint8_t* src_base = nullptr;
                        if (n == 0 && k == 0) {
                            src_base = input_u8 + byte_off_base;
                        } else if (k == 0) {
                            if constexpr (!kSingleNode) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                src_base = buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing))
                                    + wg_buf_byte_off;
                            }
                        } else {
                            if constexpr (kNumLocalRanks > 1) {
                                const uint64_t nvl_recv_seq = nvl_step * kNvlPushesPerNodeStep
                                    + static_cast<uint64_t>(k - 1);
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                src_base = buf.nvl_recv_slot(nvl_recv_seq % static_cast<uint64_t>(kNvlRing))
                                    + wg_buf_byte_off;
                            }
                        }

                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));
                            if (n == 0 && k == 0) {
                                tma_load_input_chunk(wg_meta, wg_ring_buf, byte_off_base + off, bytes, load_iter++);
                            } else {
                                pace_jit::tma_ring_load_chunk<kStages>(
                                    wg_meta, wg_ring_buf, kChunkBytes, src_base + off,
                                    bytes, load_iter++, /*evict_first=*/true);
                            }
                        }
                    }
                });
        }
    } else {
        // ==================================================================
        // Dedicated TMA Store + Peer Signal/Ack + RDMA Put Warp (one per WG)
        // ==================================================================
        if (elect_one_sync()) {
            uint32_t store_iter = 0;

            auto wait_nvl_ack_fn = [&](uint64_t nvl_push_after) {
                if constexpr (kNumLocalRanks > 1) {
                    if (nvl_push_after > static_cast<uint64_t>(kNvlRing)) {
                        const uint64_t ack_target = nvl_push_after - static_cast<uint64_t>(kNvlRing);
                        if constexpr (kSingleNode && kSigStride > 1) {
                            if (ack_target <= nvl_base_push) {
                                #pragma unroll
                                for (int d = 0; d < kSigStride; ++d) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ack_target, local_sigs + (primary_sig + d) * 2 + 1, nvl_next_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                return;
                            }
                        }
                        wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                            ack_target, nvl_ack_local, nvl_next_rank,
                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                    }
                }
            };

            auto post_gin_put = [&](uint64_t rslot, size_t put_bytes) {
                if constexpr (!kSingleNode) {
                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                    ncclTeam world = ncclTeamWorld(dev_comm);
                    if constexpr (kTmaWG > 1) gin_lock(&s_gin_lock);
                    gin.put(world, rdma_next_rank,
                            gin_win, buf.rdma_recv_offset(rslot, wg_buf_byte_off),
                            gin_win, buf.rdma_send_offset(rslot, wg_buf_byte_off),
                            put_bytes, ncclGin_SignalInc{r_data_sig});
                    if constexpr (kTmaWG > 1) gin_unlock(&s_gin_lock);
                }
            };

            auto post_gin_signal = [&](int peer_rank, uint32_t sig_idx) {
                if constexpr (!kSingleNode) {
                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                    ncclTeam world = ncclTeamWorld(dev_comm);
                    if constexpr (kTmaWG > 1) gin_lock(&s_gin_lock);
                    gin.signal(world, peer_rank, ncclGin_SignalInc{sig_idx});
                    if constexpr (kTmaWG > 1) gin_unlock(&s_gin_lock);
                }
            };

            for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
                sm_base_slot, total_slots_for_sm,
                [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                    uint64_t byte_off_base = 0;
                    size_t bytes_local = 0;
                    get_wg_slice(s, byte_off_base, bytes_local);
                    const uint32_t num_chunks = (bytes_local == 0)
                        ? 0u
                        : static_cast<uint32_t>(ceil_div<size_t>(bytes_local, kChunkBytes));

                    const int src_node = rdma_ccw
                        ? ((node_id + n) % kNumNodes)
                        : ((node_id - n + kNumNodes) % kNumNodes);
                    const bool will_rdma_node = (!kSingleNode) && (n < kNumNodes - 1);

                    for (int k = 0; k < kNumLocalRanks; ++k) {
                        const bool from_rdma = (!kSingleNode) && (n >= 1) && (k == 0);
                        const bool from_nvl = (kNumLocalRanks > 1) && (k >= 1);
                        const bool will_nvl_fwd = (kNumLocalRanks > 1) && (k < kNumLocalRanks - 1);
                        const bool do_rdma_stage = will_rdma_node && (k == 0);

                        const uint64_t nvl_push_seq = (kNumLocalRanks > 1)
                            ? (nvl_step * kNvlPushesPerNodeStep + static_cast<uint64_t>(k))
                            : 0ull;
                        const uint64_t nvl_recv_seq = (kNumLocalRanks > 1 && k >= 1)
                            ? (nvl_step * kNvlPushesPerNodeStep + static_cast<uint64_t>(k - 1))
                            : 0ull;

                        // Empty padded sub-slot: advance signal protocol directly in Store warp.
                        if (num_chunks == 0u) {
                            if constexpr (!kSingleNode) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                if (from_rdma) {
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if constexpr (kNumLocalRanks > 1) {
                                    if (from_nvl) {
                                        wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                            nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                    if (will_nvl_fwd) {
                                        wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                    }
                                }
                                if (do_rdma_stage && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                        rdma_next_rank, "rdma_ack",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (do_rdma_stage) {
                                    post_gin_signal(rdma_next_rank, r_data_sig);
                                }
                                if constexpr (kNumLocalRanks > 1) {
                                    if (will_nvl_fwd) {
                                        st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                    }
                                }
                                if (from_rdma) {
                                    post_gin_signal(rdma_prev_rank, r_ack_sig);
                                }
                                if constexpr (kNumLocalRanks > 1) {
                                    if (from_nvl) {
                                        st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                                    }
                                }
                            } else {
                                if (from_nvl) {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        nvl_recv_seq + 1ull, nvl_data_local, nvl_prev_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                if (will_nvl_fwd) {
                                    wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                    st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                }
                                if (from_nvl) {
                                    st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                                }
                            }
                            continue;
                        }

                        // Wait destination slot acks BEFORE reading chunk 0 (overlaps with Load warp!).
                        uint8_t* nvl_fwd_base = nullptr;
                        if constexpr (kNumLocalRanks > 1) {
                            if (will_nvl_fwd) {
                                wait_nvl_ack_fn(nvl_push_seq + 1ull);
                                uint8_t* local_equiv = buf.nvl_recv_slot(nvl_push_seq % static_cast<uint64_t>(kNvlRing))
                                    + wg_buf_byte_off;
                                nvl_fwd_base = nvl_p2p_ptr(local_equiv, buf.gin_base, s_p2p, nvl_next_local);
                            }
                        }

                        uint8_t* rdma_send_base = nullptr;
                        if constexpr (!kSingleNode) {
                            if (do_rdma_stage) {
                                if (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing)) {
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                    wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                        gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                        rdma_next_rank, "rdma_ack",
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                                rdma_send_base = buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing))
                                    + wg_buf_byte_off;
                            }
                        }

                        const int src_local = ring_src_local<kNumLocalRanks>(local_rank, k, dir);
                        const int src_rank = src_node * kNumLocalRanks + src_local;

                        // Fanout streaming TMA stores from smem ring (evict_first=true everywhere).
                        for (uint32_t c = 0; c < num_chunks; ++c) {
                            const uint32_t stage = store_iter % static_cast<uint32_t>(kStages);
                            const uint32_t phase = (store_iter / static_cast<uint32_t>(kStages)) & 1u;
                            mbarrier_wait_parity(&wg_meta.full[stage], phase);

                            const uint8_t* smem_slot = wg_ring_buf + static_cast<size_t>(stage) * kChunkBytes;
                            const size_t off = static_cast<size_t>(c) * kChunkBytes;
                            const int bytes = static_cast<int>(
                                ag_min<size_t>(static_cast<size_t>(kChunkBytes), bytes_local - off));

                            tma_store_output_chunk(smem_slot, src_rank, byte_off_base + off, bytes);
                            if (will_nvl_fwd) {
                                tma_store_1d<false>(smem_slot, nvl_fwd_base + off, bytes, /*evict_first=*/true);
                            }
                            if constexpr (!kSingleNode) {
                                if (do_rdma_stage) {
                                    tma_store_1d<false>(smem_slot, rdma_send_base + off, bytes, /*evict_first=*/true);
                                }
                            }
                            tma_commit_group();

                            if (c >= static_cast<uint32_t>(kStoreDepth)) {
                                tma_store_wait<kStoreDepth>();
                                const uint32_t done_stage =
                                    (store_iter - static_cast<uint32_t>(kStoreDepth))
                                    % static_cast<uint32_t>(kStages);
                                mbarrier_arrive(&wg_meta.empty[done_stage]);
                            }
                            ++store_iter;
                        }

                        // Release all trailing in-flight smem stages once TMA store finishes reading smem.
                        tma_store_wait<0>();
                        const uint32_t tail =
                            ag_min<uint32_t>(num_chunks, static_cast<uint32_t>(kStoreDepth));
                        for (uint32_t t = 0; t < tail; ++t) {
                            const uint32_t done_stage =
                                (store_iter - tail + t) % static_cast<uint32_t>(kStages);
                            mbarrier_arrive(&wg_meta.empty[done_stage]);
                        }

                        // Ensure remote NVL / RDMA staging writes are visible before signaling peers:
                        //   - NVLink-only: lightweight fence.proxy.async.global (<1>) + st_release_sys_global.
                        //   - RDMA stage: full .sys fence (<2>) before gin.put so the NIC sees staged data.
                        if (will_nvl_fwd || do_rdma_stage) {
                            tma_store_wait_complete<0>();
                            if constexpr (!kSingleNode) {
                                if (do_rdma_stage) {
                                    tma_store_gmem_fence<2>();
                                    post_gin_put(rdma_push_seq % static_cast<uint64_t>(kRdmaRing), bytes_local);
                                } else {
                                    tma_store_gmem_fence<1>();
                                }
                            } else {
                                tma_store_gmem_fence<1>();
                            }
                            if constexpr (kNumLocalRanks > 1) {
                                if (will_nvl_fwd) {
                                    st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                                }
                            }
                        }

                        // Ack prev: all TMA loads from rdma_recv / nvl_recv completed before
                        // the last chunk's mbarrier_wait_parity returned.
                        if constexpr (!kSingleNode) {
                            if (from_rdma) {
                                post_gin_signal(rdma_prev_rank, r_ack_sig);
                            }
                        }
                        if constexpr (kNumLocalRanks > 1) {
                            if (from_nvl) {
                                st_release_sys_global(nvl_ack_at_prev, nvl_recv_seq + 1ull);
                            }
                        }
                    }
                });

            // Drain final local output TMA stores before kernel exit.
            tma_store_wait_complete<0>();
            tma_store_gmem_fence<1>();

            // Keep secondary NVL ack counters synchronized on single-node so a subsequent
            // ThreadCopy kWG=4 call on this AGComm sees up-to-date acks.
            if constexpr (kSingleNode && kNumLocalRanks > 1 && kSigStride > 1) {
                const uint64_t final_nvl_acks = (sm_base_slot + total_slots_for_sm) * kNvlPushesPerSlot;
                #pragma unroll
                for (int d = 1; d < kSigStride; ++d) {
                    st_release_sys_global(nvl_ack_at_prev_base + (primary_sig + d) * 2 + 1, final_nvl_acks);
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        st_na_global(ag_ring_gstart_ptr(signal_buffer, sm_id), sm_base_slot + total_slots_for_sm);
    }
#else
    (void)input_ptr;
    (void)output_ptr;
    (void)tensor_bytes;
    (void)args_gpu;
    (void)num_tensors;
    (void)gin_win;
    (void)gin_buffer;
    (void)signal_buffer;
    (void)eff_slot_f4;
    (void)rank;
    (void)dev_comm;
    (void)arrival_sig_base;
    (void)round_n;
    (void)cuda_device_id;
    asm volatile("trap;");
#endif
}
