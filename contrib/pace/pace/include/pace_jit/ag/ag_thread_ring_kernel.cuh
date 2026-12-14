#pragma once

#include <cstddef>
#include <cstdint>
#include <pace_jit/ag/ag_common.cuh>

#ifndef PACE_AG_HAS_HYPERNODE_DIRECT
constexpr bool kUseHypernodeDirect = (kNumLocalRanks > 8);
#endif

// ==========================================================================
// DeepJIT ThreadCopy Ring & Hypernode Direct-Push AllGather Kernel
//   - Primary path on sm_120 (RTX 5090 / RTX PRO 6000) and < sm_90
//   - Fallback on sm_90+ for unaligned pointers, non-16B-multiple tensor byte
//     lengths, and FP32_TO_BF16 wire casting.
//
// Expects compile-time constexpr constants injected by ag_ring.cpp:
//   kNumLocalRanks, kNumRanks, kNumNodes, kSingleNode, kSingleTensor, kImap,
//   kNvlRing, kRdmaRing, kSlotBytes, kAligned16, kUseF8, kUseBidirectional,
//   kWG, kUseHypernodeDirect
// ==========================================================================

extern "C" __global__ void __launch_bounds__(GIN_CTA_THREADS, 1)
pace_ag_thread_ring_kernel(
    uint64_t* args_gpu,
    uint64_t single_input_ptr,
    uint64_t single_output_ptr,
    uint64_t single_tensor_bytes,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    uint64_t base_slot,
    int rank,
    ncclDevComm dev_comm,
    int arrival_sig_base,
    int round_n,
    int cuda_device_id)
{
    using namespace pace_jit::ag;

    static_assert(kNumLocalRanks >= 1 && kNumNodes >= 1 && kNumRanks == kNumLocalRanks * kNumNodes,
                  "Invalid ring topology constants");
    static_assert((kSlotBytes % sizeof(int4)) == 0 && kSlotBytes > 0, "kSlotBytes must be 16B aligned");
    static_assert(kWG == 1 || kWG == 2 || kWG == 4, "kWG must be 1, 2, or 4");
    static_assert((GIN_CTA_THREADS % kWG) == 0, "GIN_CTA_THREADS must be divisible by kWG");

    constexpr int kWGThreads = GIN_CTA_THREADS / kWG;
    constexpr uint64_t kSlotF4 = static_cast<uint64_t>(kSlotBytes / sizeof(int4));
    static_assert((kSlotF4 % (static_cast<uint64_t>(kWG) * 2ull)) == 0,
                  "kSlotF4 must be divisible by 2 * kWG");
    constexpr uint64_t kSubSlotF4 = kSlotF4 / static_cast<uint64_t>(kWG);
    constexpr size_t kSubSlotBytes = kSlotBytes / static_cast<size_t>(kWG);
    constexpr int kSigStride = kAgMaxWG / kWG;
    constexpr int kAckWaitLane = (kWGThreads >= 64) ? 32 : 0;

    const uint32_t sm_id = blockIdx.x;
    const uint32_t num_sms = gridDim.x;
    const int node_id = rank / kNumLocalRanks;
    const int local_rank = rank % kNumLocalRanks;
    const int wg = (kWG == 1) ? 0 : static_cast<int>(threadIdx.x / kWGThreads);
    const int wg_tid = (kWG == 1) ? static_cast<int>(threadIdx.x) : static_cast<int>(threadIdx.x % kWGThreads);

    auto wg_sync = [&]() {
        if constexpr (kWG == 1) {
            __syncthreads();
        } else {
            asm volatile("bar.sync %0, %1;" :: "r"(wg + 1), "n"(kWGThreads) : "memory");
        }
    };

    emit_arrival_beacon<kSingleNode, kNumLocalRanks, kNumNodes>(
        dev_comm, rank, sm_id, arrival_sig_base);

    // Load P2P pointer table, GIN spinlock, and (for multi-tensor) tensor metadata into shared memory.
    __shared__ void* s_p2p[kNumLocalRanks];
    __shared__ int s_gin_lock;
    for (int i = static_cast<int>(threadIdx.x); i < kNumLocalRanks; i += static_cast<int>(blockDim.x)) {
        s_p2p[i] = reinterpret_cast<void**>(signal_buffer)[i];
    }
    if (threadIdx.x == 0) {
        s_gin_lock = 0;
    }

    __shared__ uint64_t s_tensor_bytes[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_prefix_aligned_f4[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_input_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_output_ptrs[kSingleTensor ? 1 : kAgMaxTensors];
    __shared__ uint64_t s_total_aligned_f4;

    if constexpr (kSingleTensor) {
        if (threadIdx.x == 0) {
            s_tensor_bytes[0] = single_tensor_bytes;
            s_input_ptrs[0] = single_input_ptr;
            s_output_ptrs[0] = single_output_ptr;
            const uint64_t aligned_f4 = align_up<uint64_t>(single_tensor_bytes, sizeof(int4)) / sizeof(int4);
            s_prefix_aligned_f4[0] = aligned_f4;
            s_total_aligned_f4 = aligned_f4;
        }
        __syncthreads();
    } else {
        if (static_cast<int>(threadIdx.x) < num_tensors) {
            s_input_ptrs[threadIdx.x] = __ldg(args_gpu + threadIdx.x * 4 + 0);
            s_tensor_bytes[threadIdx.x] = __ldg(args_gpu + threadIdx.x * 4 + 1);
            s_output_ptrs[threadIdx.x] = __ldg(args_gpu + threadIdx.x * 4 + 2);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint64_t prefix = 0;
            for (int i = 0; i < num_tensors; ++i) {
                prefix += align_up<uint64_t>(s_tensor_bytes[i], sizeof(int4));
                s_prefix_aligned_f4[i] = prefix / sizeof(int4);
            }
            s_total_aligned_f4 = prefix / sizeof(int4);
        }
        __syncthreads();
    }

    const uint64_t total_f4 = s_total_aligned_f4;
    if (total_f4 == 0) {
        return;
    }

    // Partition in 32B (2 int4) units so smf4start is always 32B aligned for float8.
    const uint64_t total_pairs = ceil_div<uint64_t>(total_f4, 2ull);
    uint64_t sm_pair_start = 0, sm_pair_end = 0;
    get_work_range<uint64_t>(total_pairs, static_cast<int>(num_sms),
                             static_cast<int>(sm_id), sm_pair_start, sm_pair_end);
    const uint64_t smf4start = ag_min<uint64_t>(sm_pair_start * 2ull, total_f4);
    const uint64_t smf4end = ag_min<uint64_t>(sm_pair_end * 2ull, total_f4);
    const uint64_t my_work_f4 = smf4end - smf4start;

    const uint64_t per_sm_f4_max = ceil_div<uint64_t>(total_pairs, static_cast<uint64_t>(num_sms)) * 2ull;
    const uint64_t total_slots_for_sm = ceil_div<uint64_t>(per_sm_f4_max, kSlotF4);
    const uint64_t unrolled_times = my_work_f4 / kSlotF4;
    const uint64_t tail_f4 = my_work_f4 - unrolled_times * kSlotF4;

    auto find_tensor = [&](uint64_t f4idx, int& t, uint64_t& lb_f4, uint64_t& bound_f4) {
        if constexpr (kSingleTensor) {
            t = 0;
            lb_f4 = 0;
            bound_f4 = s_prefix_aligned_f4[0];
        } else {
            int tt = 0;
            while (tt < num_tensors && f4idx >= s_prefix_aligned_f4[tt]) {
                ++tt;
            }
            t = tt;
            lb_f4 = (tt == 0) ? 0ull : s_prefix_aligned_f4[tt - 1];
            bound_f4 = (tt < num_tensors) ? s_prefix_aligned_f4[tt] : lb_f4;
        }
    };

    // Copy helper executed by all kWGThreads threads in this WG.
    auto copy_slice = [&](bool from_input,
                          int src_rank,
                          uint64_t f4_slice_start,
                          int slice_f4_len,
                          const int4* recv_buf,
                          int4* nvl_fwd_dst,
                          int4* rdma_send_dst,
                          bool will_nvl_fwd,
                          bool do_rdma_stage,
                          bool write_output = true) {
        if (slice_f4_len <= 0) {
            return;
        }

        if constexpr (kSingleTensor && kUseF8 && kImap == kAgImapNone) {
            // 256-bit float8 vectorized path (32B aligned pointers & length).
            constexpr int kUnrollF8 = 4;
            const uint64_t tensor_bytes = single_tensor_bytes;
            const float8* in_f8 = reinterpret_cast<const float8*>(
                reinterpret_cast<const uint8_t*>(single_input_ptr) + f4_slice_start * sizeof(int4));
            float8* out_f8 = reinterpret_cast<float8*>(
                reinterpret_cast<uint8_t*>(single_output_ptr)
                + static_cast<uint64_t>(src_rank) * tensor_bytes
                + f4_slice_start * sizeof(int4));
            const float8* recv_f8 = reinterpret_cast<const float8*>(recv_buf);
            float8* nvl_f8 = reinterpret_cast<float8*>(nvl_fwd_dst);
            float8* rdma_f8 = reinterpret_cast<float8*>(rdma_send_dst);
            const int slice_f8 = slice_f4_len >> 1;

            float8 vbuf[kUnrollF8];
            constexpr int kStride = kWGThreads * kUnrollF8;
            const int kMain = (slice_f8 / kStride) * kStride;
            for (int i = wg_tid; i < kMain; i += kStride) {
                #pragma unroll
                for (int u = 0; u < kUnrollF8; ++u) {
                    const int li = i + u * kWGThreads;
                    vbuf[u] = from_input ? ld_nc_global(in_f8 + li) : ld_nc_global(recv_f8 + li);
                }
                #pragma unroll
                for (int u = 0; u < kUnrollF8; ++u) {
                    const int li = i + u * kWGThreads;
                    if (write_output) {
                        st_na_global(out_f8 + li, vbuf[u]);
                    }
                    if (will_nvl_fwd) {
                        st_na_global(nvl_f8 + li, vbuf[u]);
                    }
                    if constexpr (!kSingleNode) {
                        if (do_rdma_stage) {
                            st_na_global(rdma_f8 + li, vbuf[u]);
                        }
                    }
                }
            }
            for (int li = kMain + wg_tid; li < slice_f8; li += kWGThreads) {
                const float8 val = from_input ? ld_nc_global(in_f8 + li) : ld_nc_global(recv_f8 + li);
                if (write_output) {
                    st_na_global(out_f8 + li, val);
                }
                if (will_nvl_fwd) {
                    st_na_global(nvl_f8 + li, val);
                }
                if constexpr (!kSingleNode) {
                    if (do_rdma_stage) {
                        st_na_global(rdma_f8 + li, val);
                    }
                }
            }
        } else if constexpr (kSingleTensor && kAligned16) {
            // 128-bit int4 vectorized path (16B aligned pointers & tensor_bytes % 16 == 0).
            constexpr int kUnrollI4 = 8;
            const uint64_t tensor_bytes = single_tensor_bytes;
            const int4* in_f4 = reinterpret_cast<const int4*>(
                reinterpret_cast<const uint8_t*>(single_input_ptr)
                + ((kImap == kAgImapFp32ToBf16)
                       ? f4_slice_start * (2 * sizeof(int4))
                       : f4_slice_start * sizeof(int4)));
            int4* out_f4 = reinterpret_cast<int4*>(
                reinterpret_cast<uint8_t*>(single_output_ptr)
                + static_cast<uint64_t>(src_rank) * tensor_bytes
                + f4_slice_start * sizeof(int4));

            int4 vbuf[kUnrollI4];
            constexpr int kStride = kWGThreads * kUnrollI4;
            const int kMain = (slice_f4_len / kStride) * kStride;
            for (int i = wg_tid; i < kMain; i += kStride) {
                #pragma unroll
                for (int u = 0; u < kUnrollI4; ++u) {
                    const int li = i + u * kWGThreads;
                    if (from_input) {
                        if constexpr (kImap == kAgImapFp32ToBf16) {
                            const int4 f_lo = ld_nc_global(in_f4 + 2 * li);
                            const int4 f_hi = ld_nc_global(in_f4 + 2 * li + 1);
                            vbuf[u] = fp32x8_to_bf16x8(f_lo, f_hi);
                        } else {
                            vbuf[u] = ld_nc_global(in_f4 + li);
                        }
                    } else {
                        vbuf[u] = ld_nc_global(recv_buf + li);
                    }
                }
                #pragma unroll
                for (int u = 0; u < kUnrollI4; ++u) {
                    const int li = i + u * kWGThreads;
                    if (write_output) {
                        st_na_global(out_f4 + li, vbuf[u]);
                    }
                    if (will_nvl_fwd) {
                        st_na_global(nvl_fwd_dst + li, vbuf[u]);
                    }
                    if constexpr (!kSingleNode) {
                        if (do_rdma_stage) {
                            st_na_global(rdma_send_dst + li, vbuf[u]);
                        }
                    }
                }
            }
            for (int li = kMain + wg_tid; li < slice_f4_len; li += kWGThreads) {
                int4 val;
                if (from_input) {
                    if constexpr (kImap == kAgImapFp32ToBf16) {
                        const int4 f_lo = ld_nc_global(in_f4 + 2 * li);
                        const int4 f_hi = ld_nc_global(in_f4 + 2 * li + 1);
                        val = fp32x8_to_bf16x8(f_lo, f_hi);
                    } else {
                        val = ld_nc_global(in_f4 + li);
                    }
                } else {
                    val = ld_nc_global(recv_buf + li);
                }
                if (write_output) {
                    st_na_global(out_f4 + li, val);
                }
                if (will_nvl_fwd) {
                    st_na_global(nvl_fwd_dst + li, val);
                }
                if constexpr (!kSingleNode) {
                    if (do_rdma_stage) {
                        st_na_global(rdma_send_dst + li, val);
                    }
                }
            }
        } else if constexpr (kSingleTensor) {
            // Single-tensor unaligned or non-16B-multiple length (e.g., 65537 FP32 elements).
            const uint64_t tensor_bytes = single_tensor_bytes;
            const uint8_t* in_base_storage = reinterpret_cast<const uint8_t*>(single_input_ptr)
                + ((kImap == kAgImapFp32ToBf16)
                       ? f4_slice_start * (2 * sizeof(int4))
                       : f4_slice_start * sizeof(int4));
            uint8_t* out_base = reinterpret_cast<uint8_t*>(single_output_ptr)
                + static_cast<uint64_t>(src_rank) * tensor_bytes
                + f4_slice_start * sizeof(int4);
            const uint64_t comm_byte_off_base = f4_slice_start * sizeof(int4);

            for (int li = wg_tid; li < slice_f4_len; li += kWGThreads) {
                const uint64_t comm_byte_off = comm_byte_off_base + static_cast<uint64_t>(li) * sizeof(int4);
                const int valid_comm_bytes = static_cast<int>(ag_min<uint64_t>(
                    static_cast<uint64_t>(sizeof(int4)),
                    tensor_bytes - ag_min<uint64_t>(comm_byte_off, tensor_bytes)));
                if (valid_comm_bytes <= 0) break;
                int4 val;
                if (from_input) {
                    const uint8_t* in_p = in_base_storage
                        + ((kImap == kAgImapFp32ToBf16)
                               ? static_cast<uint64_t>(li) * (2 * sizeof(int4))
                               : static_cast<uint64_t>(li) * sizeof(int4));
                    val = load_input_int4<kImap>(in_p, valid_comm_bytes);
                } else {
                    val = ld_nc_global(recv_buf + li);
                }
                if (write_output) {
                    store_int4_partial(out_base + static_cast<uint64_t>(li) * sizeof(int4), val, valid_comm_bytes);
                }
                if (will_nvl_fwd) {
                    st_na_global(nvl_fwd_dst + li, val);
                }
                if constexpr (!kSingleNode) {
                    if (do_rdma_stage) {
                        st_na_global(rdma_send_dst + li, val);
                    }
                }
            }
        } else {
            // Multi-tensor path (up to 256 tensors, arbitrary sizes & alignments).
            int t_init = 0;
            uint64_t lb_init = 0, bound_init = 0;
            find_tensor(f4_slice_start, t_init, lb_init, bound_init);
            for (int li = wg_tid; li < slice_f4_len; li += kWGThreads) {
                const uint64_t f4idx = f4_slice_start + static_cast<uint64_t>(li);
                int my_t = t_init;
                uint64_t my_lb = lb_init, my_bound = bound_init;
                while (f4idx >= my_bound && my_t + 1 < num_tensors) {
                    ++my_t;
                    my_lb = my_bound;
                    my_bound = s_prefix_aligned_f4[my_t];
                }
                if (f4idx >= my_bound) break;
                const uint64_t comm_byte_off = (f4idx - my_lb) * sizeof(int4);
                const uint64_t tensor_bytes = s_tensor_bytes[my_t];
                const int valid_comm_bytes = static_cast<int>(ag_min<uint64_t>(
                    static_cast<uint64_t>(sizeof(int4)),
                    tensor_bytes - ag_min<uint64_t>(comm_byte_off, tensor_bytes)));
                if (valid_comm_bytes <= 0) continue;
                int4 val;
                if (from_input) {
                    const uint8_t* in_p_storage = reinterpret_cast<const uint8_t*>(s_input_ptrs[my_t])
                        + ((kImap == kAgImapFp32ToBf16) ? comm_byte_off * 2ull : comm_byte_off);
                    val = load_input_int4<kImap>(in_p_storage, valid_comm_bytes);
                } else {
                    val = ld_nc_global(recv_buf + li);
                }
                if (write_output) {
                    uint8_t* out_p = reinterpret_cast<uint8_t*>(s_output_ptrs[my_t])
                        + static_cast<uint64_t>(src_rank) * tensor_bytes
                        + comm_byte_off;
                    store_int4_partial(out_p, val, valid_comm_bytes);
                }
                if (will_nvl_fwd) {
                    st_na_global(nvl_fwd_dst + li, val);
                }
                if constexpr (!kSingleNode) {
                    if (do_rdma_stage) {
                        st_na_global(rdma_send_dst + li, val);
                    }
                }
            }
        }
    };

    // Special case: num_ranks == 1 (pure local copy).
    if constexpr (kNumRanks == 1) {
        for (uint64_t s = 0; s < total_slots_for_sm; ++s) {
            const uint64_t slot_f4_local =
                (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull);
            if (slot_f4_local == 0) continue;
            copy_slice(/*from_input=*/true, /*src_rank=*/0,
                       smf4start + s * kSlotF4, static_cast<int>(slot_f4_local),
                       nullptr, nullptr, nullptr, false, false);
        }
        return;
    }

    const int rdma_next_node = (node_id + 1) % kNumNodes;
    const int rdma_prev_node = (node_id + kNumNodes - 1) % kNumNodes;
    const int rdma_next_rank = rdma_next_node * kNumLocalRanks + local_rank;
    const int rdma_prev_rank = rdma_prev_node * kNumLocalRanks + local_rank;

    // Buffers & signals for this (SM, WG).
    SmBufferLayout<kSingleNode, kNumLocalRanks, kNvlRing, kRdmaRing, kSlotBytes> buf(gin_buffer, sm_id);

    // ======================================================================
    // NVL Hypernode Hotspot-Free Uniform Distribution:
    // O(1)-Memory CTA-Rotated Latin-Square 1-Hop Direct-Push (Send WG=0, Recv WG=1)
    // ======================================================================
    if constexpr (kUseHypernodeDirect && kNumLocalRanks >= 2) {
        static_assert(!(kUseHypernodeDirect && kNumLocalRanks >= 2) || kWG == 2,
                      "Hypernode Direct-Push ThreadCopy requires kWG == 2 (Send WG=0, Recv WG=1)");
        constexpr uint64_t kPeersPerStep = static_cast<uint64_t>(kNumLocalRanks - 1);
        uint64_t* my_direct_sigs = nvl_direct_sig_block_local<kNumLocalRanks, kNvlRing>(signal_buffer, sm_id);
        const uint32_t r_data_sig_0 = rdma_data_sig_idx(sm_id, 0u);
        const uint32_t r_ack_sig_0 = rdma_ack_sig_idx(sm_id, 0u);

        for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
            base_slot, total_slots_for_sm,
            [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
                const int slot_f4_local = static_cast<int>(
                    (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull));
                const uint64_t f4_slice_start = smf4start + s * kSlotF4;
                const int src_node = (node_id - n + kNumNodes) % kNumNodes;

                if (wg == 0) {
                    // Send WG (512 threads): self output + RDMA stage + 1-hop Direct-Push to all peers.
                    const bool from_rdma = (!kSingleNode) && (n >= 1);
                    const bool do_rdma_stage = (!kSingleNode) && (n < kNumNodes - 1);
                    const int my_src_rank = src_node * kNumLocalRanks + local_rank;

                    bool need_rdma_sync = false;
                    if constexpr (!kSingleNode) {
                        if (from_rdma) {
                            need_rdma_sync = true;
                            if (wg_tid == 0) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_data_sig_0, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                        }
                        if (do_rdma_stage && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                            need_rdma_sync = true;
                            if (wg_tid == kAckWaitLane) {
                                ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                    gin, r_ack_sig_0, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                    rdma_next_rank, "rdma_ack",
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                        }
                    }
                    if (need_rdma_sync) {
                        wg_sync();
                    }

                    const int4* recv_buf = nullptr;
                    int4* rdma_send_dst = nullptr;
                    if constexpr (!kSingleNode) {
                        if (from_rdma) {
                            recv_buf = reinterpret_cast<const int4*>(
                                buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing)));
                        }
                        if (do_rdma_stage) {
                            rdma_send_dst = reinterpret_cast<int4*>(
                                buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing)));
                        }
                    }

                    for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                        const uint64_t gstep = nvl_step * kPeersPerStep + static_cast<uint64_t>(k);
                        const uint64_t m = gstep % static_cast<uint64_t>(kNvlRing);
                        const uint64_t ep = gstep / static_cast<uint64_t>(kNvlRing) + 1ull;
                        const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                        const int dst_local = (local_rank + d) % kNumLocalRanks;
                        uint64_t* dst_sigs = nvl_p2p_u64(my_direct_sigs, buf.gin_base, s_p2p, dst_local);
                        if (ep > 1ull) {
                            if (wg_tid == 0) {
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    ep - 1ull, dst_sigs + m * 2ull + 1ull,
                                    node_id * kNumLocalRanks + dst_local,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                            wg_sync();
                        }
                        int4* nvl_fwd_dst = reinterpret_cast<int4*>(
                            nvl_p2p_ptr(buf.nvl_recv_slot(m), buf.gin_base, s_p2p, dst_local));
                        const bool first_k = (k == 0);
                        const bool stage_rdma_now = first_k && do_rdma_stage;
                        copy_slice(/*from_input=*/(n == 0), my_src_rank, f4_slice_start, slot_f4_local,
                                   recv_buf, nvl_fwd_dst, rdma_send_dst,
                                   /*will_nvl_fwd=*/true, stage_rdma_now, /*write_output=*/first_k);
                        if constexpr (!kSingleNode) {
                            if (stage_rdma_now) {
                                __threadfence_system();
                            }
                        }
                        wg_sync();
                        if (wg_tid == 0) {
                            st_release_sys_global(dst_sigs + m * 2ull + 0ull, ep);
                            if constexpr (!kSingleNode) {
                                if (stage_rdma_now) {
                                    ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                                    ncclTeam world = ncclTeamWorld(dev_comm);
                                    if (slot_f4_local > 0) {
                                        const uint64_t rslot = rdma_push_seq % static_cast<uint64_t>(kRdmaRing);
                                        gin.put(world, rdma_next_rank,
                                                gin_win, buf.rdma_recv_offset(rslot, 0),
                                                gin_win, buf.rdma_send_offset(rslot, 0),
                                                static_cast<size_t>(slot_f4_local) * sizeof(int4),
                                                ncclGin_SignalInc{r_data_sig_0});
                                    } else {
                                        gin.signal(world, rdma_next_rank, ncclGin_SignalInc{r_data_sig_0});
                                    }
                                }
                            }
                        }
                    }

                    if constexpr (!kSingleNode) {
                        if (from_rdma && wg_tid == 0) {
                            ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                            ncclTeam world = ncclTeamWorld(dev_comm);
                            gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig_0});
                        }
                    }
                } else {
                    // Recv WG (512 threads): wait my_data_sig[m] >= ep, copy to output[src_rank], release my_slot_free[m].
                    for (int k = 0; k < kNumLocalRanks - 1; ++k) {
                        const uint64_t gstep = nvl_step * kPeersPerStep + static_cast<uint64_t>(k);
                        const uint64_t m = gstep % static_cast<uint64_t>(kNvlRing);
                        const uint64_t ep = gstep / static_cast<uint64_t>(kNvlRing) + 1ull;
                        const int d = hypernode_shift<kNumLocalRanks>(sm_id, 0, k);
                        const int src_local = (local_rank - d + kNumLocalRanks) % kNumLocalRanks;
                        const int src_rank = src_node * kNumLocalRanks + src_local;

                        if (wg_tid == 0) {
                            wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                ep, my_direct_sigs + m * 2ull + 0ull,
                                node_id * kNumLocalRanks + src_local,
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                        wg_sync();

                        const int4* recv_buf = reinterpret_cast<const int4*>(buf.nvl_recv_slot(m));
                        copy_slice(/*from_input=*/false, src_rank, f4_slice_start, slot_f4_local,
                                   recv_buf, nullptr, nullptr, false, false, true);
                        wg_sync();

                        if (wg_tid == 0) {
                            st_release_sys_global(my_direct_sigs + m * 2ull + 1ull, ep);
                        }
                    }
                }
            });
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

    const uint64_t wg_buf_f4_off = static_cast<uint64_t>(wg) * kSubSlotF4;
    const size_t wg_buf_byte_off = static_cast<size_t>(wg) * kSubSlotBytes;

    uint64_t* local_sigs = nvl_sig_block_local<kNumLocalRanks>(signal_buffer, sm_id);
    const int primary_sig = wg * kSigStride;
    uint64_t* my_nvl_data_sig = local_sigs + primary_sig * 2 + 0;
    uint64_t* my_nvl_ack_sig = local_sigs + primary_sig * 2 + 1;
    uint64_t* nvl_data_at_next = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(my_nvl_data_sig, buf.gin_base, s_p2p, nvl_next_local) : nullptr;
    uint64_t* nvl_ack_at_prev_base = (kNumLocalRanks > 1)
        ? nvl_p2p_u64(local_sigs, buf.gin_base, s_p2p, nvl_prev_local) : nullptr;
    uint64_t* my_nvl_ack_at_prev = (kNumLocalRanks > 1)
        ? (nvl_ack_at_prev_base + primary_sig * 2 + 1) : nullptr;

    const uint32_t r_data_sig = rdma_data_sig_idx(sm_id, static_cast<uint32_t>(wg));
    const uint32_t r_ack_sig = rdma_ack_sig_idx(sm_id, static_cast<uint32_t>(wg));

    (void)base_slot;
    const uint64_t sm_base_slot = __ldg(ag_ring_gstart_ptr(signal_buffer, sm_id));

    constexpr uint64_t kNvlPushesPerNodeStep = static_cast<uint64_t>(kNumLocalRanks - 1);
    constexpr uint64_t kNvlPushesPerSlot = static_cast<uint64_t>(kNumNodes) * kNvlPushesPerNodeStep;
    const uint64_t nvl_base_push = sm_base_slot * kNvlPushesPerSlot;

    for_each_sn<kSingleNode, kNumNodes, kRdmaRing>(
        sm_base_slot, total_slots_for_sm,
        [&](uint64_t s, int n, uint64_t rdma_push_seq, uint64_t rdma_recv_seq, uint64_t nvl_step) {
            const int slot_f4_local = static_cast<int>(
                (s < unrolled_times) ? kSlotF4 : ((s == unrolled_times) ? tail_f4 : 0ull));

            // Split slot_f4_local across kWG warp groups in 32B (2 int4) units.
            int wg_f4_start = 0;
            int wg_f4_len = slot_f4_local;
            if constexpr (kWG > 1) {
                const int total_slot_pairs = (slot_f4_local + 1) >> 1;
                int p_start = 0, p_end = 0;
                get_work_range<int>(total_slot_pairs, kWG, wg, p_start, p_end);
                wg_f4_start = ag_min<int>(p_start * 2, slot_f4_local);
                const int wg_f4_end = ag_min<int>(p_end * 2, slot_f4_local);
                wg_f4_len = wg_f4_end - wg_f4_start;
            }
            const uint64_t f4_slice_start = smf4start + s * kSlotF4 + static_cast<uint64_t>(wg_f4_start);

            const int src_node = (node_id - n + kNumNodes) % kNumNodes;
            const bool will_rdma_node = (!kSingleNode) && (n < kNumNodes - 1);

            for (int k = 0; k < kNumLocalRanks; ++k) {
                const bool from_input = (n == 0) && (k == 0);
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

                // Overlap incoming data wait (lane 0) and outgoing ack wait (lane 32).
                bool need_wait_sync = false;
                if (from_rdma) {
                    need_wait_sync = true;
                    if constexpr (!kSingleNode) {
                        if (wg_tid == 0) {
                            ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                            wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                gin, r_data_sig, rdma_recv_seq + 1ull, rdma_prev_rank, "rdma_data",
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                    }
                } else if constexpr (kNumLocalRanks > 1) {
                    if (from_nvl) {
                        need_wait_sync = true;
                        if (wg_tid == 0) {
                            wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                nvl_recv_seq + 1ull, my_nvl_data_sig, nvl_prev_rank,
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                    }
                }

                if constexpr (kNumLocalRanks > 1) {
                    if (will_nvl_fwd && (nvl_push_seq + 1ull > static_cast<uint64_t>(kNvlRing))) {
                        need_wait_sync = true;
                        if (wg_tid == kAckWaitLane) {
                            const uint64_t ack_target = nvl_push_seq + 1ull - static_cast<uint64_t>(kNvlRing);
                            if constexpr (kSingleNode && kSigStride > 1) {
                                if (ack_target <= nvl_base_push) {
                                    #pragma unroll
                                    for (int d = 0; d < kSigStride; ++d) {
                                        wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                            ack_target, local_sigs + (primary_sig + d) * 2 + 1, nvl_next_rank,
                                            dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                    }
                                } else {
                                    wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                        ack_target, my_nvl_ack_sig, nvl_next_rank,
                                        dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                                }
                            } else {
                                wait_nvl_sig<kSingleNode, kNumLocalRanks, kNumNodes>(
                                    ack_target, my_nvl_ack_sig, nvl_next_rank,
                                    dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                            }
                        }
                    }
                }

                if constexpr (!kSingleNode) {
                    if (do_rdma_stage && (rdma_push_seq + 1ull > static_cast<uint64_t>(kRdmaRing))) {
                        need_wait_sync = true;
                        if (wg_tid == kAckWaitLane) {
                            ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                            wait_rdma_sig<kNumLocalRanks, kNumNodes>(
                                gin, r_ack_sig, rdma_push_seq + 1ull - static_cast<uint64_t>(kRdmaRing),
                                rdma_next_rank, "rdma_ack",
                                dev_comm, arrival_sig_base, round_n, rank, sm_id, cuda_device_id);
                        }
                    }
                }

                if (need_wait_sync) {
                    wg_sync();
                }

                // Compute buffer pointers for this WG's sub-slot.
                const int4* recv_buf = nullptr;
                if constexpr (!kSingleNode) {
                    if (from_rdma) {
                        recv_buf = reinterpret_cast<const int4*>(
                            buf.rdma_recv_slot(rdma_recv_seq % static_cast<uint64_t>(kRdmaRing)))
                            + wg_buf_f4_off;
                    }
                }
                if constexpr (kNumLocalRanks > 1) {
                    if (from_nvl) {
                        recv_buf = reinterpret_cast<const int4*>(
                            buf.nvl_recv_slot(nvl_recv_seq % static_cast<uint64_t>(kNvlRing)))
                            + wg_buf_f4_off;
                    }
                }

                int4* nvl_fwd_dst = nullptr;
                if constexpr (kNumLocalRanks > 1) {
                    if (will_nvl_fwd) {
                        uint8_t* local_equiv = buf.nvl_recv_slot(nvl_push_seq % static_cast<uint64_t>(kNvlRing));
                        nvl_fwd_dst = reinterpret_cast<int4*>(
                            nvl_p2p_ptr(local_equiv, buf.gin_base, s_p2p, nvl_next_local))
                            + wg_buf_f4_off;
                    }
                }

                int4* rdma_send_dst = nullptr;
                if constexpr (!kSingleNode) {
                    if (do_rdma_stage) {
                        rdma_send_dst = reinterpret_cast<int4*>(
                            buf.rdma_send_slot(rdma_push_seq % static_cast<uint64_t>(kRdmaRing)))
                            + wg_buf_f4_off;
                    }
                }

                const int src_local = ring_src_local<kNumLocalRanks>(local_rank, k, dir);
                const int src_rank = src_node * kNumLocalRanks + src_local;

                copy_slice(from_input, src_rank, f4_slice_start, wg_f4_len,
                           recv_buf, nvl_fwd_dst, rdma_send_dst, will_nvl_fwd, do_rdma_stage);

                // Single-node NVLink uses wg_sync() + st_release_sys_global (no slow __threadfence_system()).
                // Multi-node emits a single-thread fence.acq_rel.sys after wg_sync() before NIC RDMA gin.put.
                wg_sync();

                if (wg_tid == 0) {
                    if constexpr (!kSingleNode) {
                        if (do_rdma_stage) {
                            fence_acq_rel_sys();
                            ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                            ncclTeam world = ncclTeamWorld(dev_comm);
                            if constexpr (kWG > 1) gin_lock(&s_gin_lock);
                            if (wg_f4_len > 0) {
                                const uint64_t rslot = rdma_push_seq % static_cast<uint64_t>(kRdmaRing);
                                gin.put(world, rdma_next_rank,
                                        gin_win, buf.rdma_recv_offset(rslot, wg_buf_byte_off),
                                        gin_win, buf.rdma_send_offset(rslot, wg_buf_byte_off),
                                        static_cast<size_t>(wg_f4_len) * sizeof(int4),
                                        ncclGin_SignalInc{r_data_sig});
                            } else {
                                gin.signal(world, rdma_next_rank, ncclGin_SignalInc{r_data_sig});
                            }
                            if constexpr (kWG > 1) gin_unlock(&s_gin_lock);
                        }
                    }
                    if constexpr (kNumLocalRanks > 1) {
                        if (will_nvl_fwd) {
                            st_release_sys_global(nvl_data_at_next, nvl_push_seq + 1ull);
                        }
                    }
                    if constexpr (!kSingleNode) {
                        if (from_rdma) {
                            ncclGin gin{dev_comm, static_cast<int>(sm_id)};
                            ncclTeam world = ncclTeamWorld(dev_comm);
                            if constexpr (kWG > 1) gin_lock(&s_gin_lock);
                            gin.signal(world, rdma_prev_rank, ncclGin_SignalInc{r_ack_sig});
                            if constexpr (kWG > 1) gin_unlock(&s_gin_lock);
                        }
                    }
                    if constexpr (kNumLocalRanks > 1) {
                        if (from_nvl) {
                            st_release_sys_global(my_nvl_ack_at_prev, nvl_recv_seq + 1ull);
                        }
                    }
                }
            }
        });

    if constexpr (kSingleNode && kNumLocalRanks > 1 && kSigStride > 1) {
        if (wg_tid == 0) {
            const uint64_t final_nvl_acks = (sm_base_slot + total_slots_for_sm) * kNvlPushesPerSlot;
            #pragma unroll
            for (int d = 1; d < kSigStride; ++d) {
                st_release_sys_global(nvl_ack_at_prev_base + (primary_sig + d) * 2 + 1, final_nvl_acks);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        st_na_global(ag_ring_gstart_ptr(signal_buffer, sm_id), sm_base_slot + total_slots_for_sm);
    }
}
