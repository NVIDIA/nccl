#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>

#include <cuda.h>
#include <cuda_runtime.h>

#include "collective/rs/rs.cuh"
#include "jit/pace_jit.hpp"
#include "util/error.hpp"

namespace pace {

namespace {

bool resolve_rs_multimem(void* multimem_ptr, int num_local_ranks, size_t full_slot_bytes, int nvl_ring) {
    if (multimem_ptr == nullptr || num_local_ranks < 2 || nvl_ring < 1) {
        return false;
    }
    const size_t sub_bytes = (full_slot_bytes / static_cast<size_t>(num_local_ranks)) & ~size_t(15);
    if (sub_bytes < 256ULL) {
        return false;
    }
    const char* env = std::getenv("PACE_RS_MULTIMEM");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return num_local_ranks >= 8;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

bool resolve_rs_hypernode_direct(int num_local_ranks, int num_nodes, int nvl_ring, bool in_is_bf16, bool out_is_bf16, bool tma_eligible) {
    if (num_local_ranks < 2) {
        return false;
    }
    // Only ThreadCopy and multi-node Mode 4 Direct-Push need an extra NVL slot for
    // FP32->BF16 scratch accumulation; single-node TMA Mode 2 accumulates in registers.
    const bool need_scratch_acc =
        (!tma_eligible || num_nodes > 1) && (!in_is_bf16 && out_is_bf16) && (num_nodes > 1 || num_local_ranks > 2);
    if (need_scratch_acc && nvl_ring < 2) {
        return false;
    }
    // Default policy when unset or "auto": auto-enable 1-hop per-peer Direct-Push
    // for single-node hypernodes (num_local_ranks > 8) when NVLS Multimem is unavailable/disabled.
    const char* env = std::getenv("PACE_RS_HYPERNODE_DIRECT");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return (num_nodes == 1) && (num_local_ranks > 8);
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

std::string build_rs_cfg_preamble(
    bool in_is_bf16,
    bool wire_bf16,
    bool use_mul,
    int out_mode,
    bool aligned,
    bool single_tensor,
    int num_local_ranks,
    int num_ranks,
    int num_nodes,
    bool use_wg,
    int wg,
    int active_wg,
    int tma_wg,
    int nvl_ring,
    int rdma_ring,
    size_t slot_bytes,
    int chunk_bytes,
    int stages,
    bool use_f8,
    bool direct16,
    bool use_hypernode_direct,
    int alloc_sms) {
    return std::format(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#define PACE_RS_HAS_HYPERNODE_DIRECT 1\n"
        "#define PACE_RS_HAS_ACTIVE_WG 1\n"
        "#define PACE_RS_HAS_ALLOC_SMS 1\n"
        "namespace pace_rs_cfg {{\n"
        "constexpr bool kInIsBF16 = {};\n"
        "constexpr bool kWireBF16 = {};\n"
        "constexpr bool kMul = {};\n"
        "constexpr int kOutMode = {};\n"
        "constexpr bool kAligned = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kUseWG = {};\n"
        "constexpr int kWG = {};\n"
        "constexpr int kActiveWG = {};\n"
        "constexpr int kTmaWG = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ULL;\n"
        "constexpr int kChunkBytes = {};\n"
        "constexpr int kStages = {};\n"
        "constexpr bool kUseF8 = {};\n"
        "constexpr bool kDirect16 = {};\n"
        "constexpr bool kUseHypernodeDirect = {};\n"
        "constexpr int kAllocSms = {};\n"
        "}}  // namespace pace_rs_cfg\n",
        in_is_bf16 ? "true" : "false",
        wire_bf16 ? "true" : "false",
        use_mul ? "true" : "false",
        out_mode,
        aligned ? "true" : "false",
        single_tensor ? "true" : "false",
        num_local_ranks,
        num_ranks,
        num_nodes,
        use_wg ? "true" : "false",
        wg,
        active_wg,
        tma_wg,
        nvl_ring,
        rdma_ring,
        slot_bytes,
        chunk_bytes,
        stages,
        use_f8 ? "true" : "false",
        direct16 ? "true" : "false",
        use_hypernode_direct ? "true" : "false",
        alloc_sms);
}

}  // namespace

void reduce_scatter_func(const int& type, const int& red_op,
    const float extra_mul, const float extra_post_mul, const int& out_cast_type,
    const int& rdma_unroll,
    uint64_t *args_cpu, uint64_t *args, size_t nargs,
    void *out_ptr, ncclWindow_t gin_win, void *gin_win_ptr,
    int *gmem_barrier, const int nvl_ring, const int rdma_ring,
    int round_n, bool use_wg, int rank, int num_local_ranks, int num_ranks,
    ncclDevComm devComm, const int num_sms, cudaStream_t stream,
    int arrival_sig_base, int cuda_device_id,
    int kernel_backend,
    void* multimem_ptr, size_t buffer_bytes)
{
    if (nargs == 0) {
        return;
    }

    HOST_ASSERT(type == RS_TYPE_FLOAT32 || type == RS_TYPE_BFLOAT16);
    HOST_ASSERT(num_local_ranks > 0 && num_ranks > 0 && (num_ranks % num_local_ranks) == 0);
    HOST_ASSERT(num_sms > 0);

    const bool in_is_bf16 = (type == RS_TYPE_BFLOAT16);
    const bool out_is_bf16 = (out_cast_type == RS_OUT_CAST_BF16);
    const bool wire_bf16 = in_is_bf16 && out_is_bf16;
    const bool use_mul = (extra_mul != 1.0f) || (extra_post_mul != 1.0f);
    const int num_nodes = num_ranks / num_local_ranks;
    HOST_ASSERT(num_local_ranks == 1 || nvl_ring > 0);
    HOST_ASSERT(num_nodes == 1 || rdma_ring > 0);

    int out_mode = RS_OUT_MODE_DIRECT;
    if (red_op == RS_RED_OP_SUM && out_cast_type == RS_OUT_CAST_NONE) {
        out_mode = RS_OUT_MODE_DIRECT;
    } else if (red_op == RS_RED_OP_AVG && out_cast_type == RS_OUT_CAST_NONE) {
        out_mode = RS_OUT_MODE_AVG;
    } else if (red_op == RS_RED_OP_SUM && out_cast_type == RS_OUT_CAST_BF16) {
        out_mode = RS_OUT_MODE_CAST_BF16;
    } else {
        out_mode = RS_OUT_MODE_AVG_CAST_BF16;
    }

    const size_t in_elem_bytes = in_is_bf16 ? 2ULL : 4ULL;
    const size_t out_elem_bytes = out_is_bf16 ? 2ULL : 4ULL;
    const size_t ptr_align = in_is_bf16 ? 8ULL : 16ULL;

    bool data_aligned = true;
    for (size_t i = 0; i < nargs; ++i) {
        if ((args_cpu[4 * i] % ptr_align) != 0 || (args_cpu[4 * i + 2] % 4ULL) != 0) {
            data_aligned = false;
            break;
        }
    }

    const bool single_tensor = (nargs == 1);
    bool no_tail_pad = false;
    uint64_t single_in_addr = 0;
    size_t single_per_rank_elems = 0;
    size_t single_in_per_rank_bytes = 0;
    size_t single_out_per_rank_bytes = 0;
    if (single_tensor) {
        single_in_addr = args_cpu[0];
        const uint64_t chunks = args_cpu[1];
        const uint64_t chunk_elements = args_cpu[2];
        no_tail_pad = (chunks % static_cast<uint64_t>(num_ranks)) == 0;
        if (no_tail_pad) {
            single_per_rank_elems = static_cast<size_t>((chunks / static_cast<uint64_t>(num_ranks)) * chunk_elements);
            single_in_per_rank_bytes = single_per_rank_elems * in_elem_bytes;
            single_out_per_rank_bytes = single_per_rank_elems * out_elem_bytes;
        }
    }

    // Check TMA 16B alignment & zero-tail-padding across ALL nargs tensors (single or multi-tensor).
    bool all_tma_aligned = data_aligned && (nargs <= 256);
    size_t total_tma_per_rank_elems = 0;
    if (all_tma_aligned) {
        for (size_t i = 0; i < nargs; ++i) {
            const uint64_t in_addr_i = args_cpu[4 * i + 0];
            const uint64_t chunks_i = args_cpu[4 * i + 1];
            const uint64_t chunk_elems_i = args_cpu[4 * i + 2];
            if ((chunks_i % static_cast<uint64_t>(num_ranks)) != 0) {
                all_tma_aligned = false;
                break;
            }
            const size_t per_rank_i = static_cast<size_t>((chunks_i / static_cast<uint64_t>(num_ranks)) * chunk_elems_i);
            const size_t in_bytes_i = per_rank_i * in_elem_bytes;
            const size_t out_bytes_i = per_rank_i * out_elem_bytes;
            if (((in_addr_i % 16ULL) != 0) || ((in_bytes_i % 16ULL) != 0) || ((out_bytes_i % 16ULL) != 0)) {
                all_tma_aligned = false;
                break;
            }
            total_tma_per_rank_elems += per_rank_i;
        }
    }

    const int active_sms = num_sms;
    const int active_wg = (num_nodes > 1 && use_wg) ? 2 : (use_wg ? kRSRingWarpGroups : 1);

    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);
    const size_t slot_bytes = static_cast<size_t>(rdma_unroll) * static_cast<size_t>(GIN_CTA_THREADS) * 16ULL;
    constexpr int kChunkBytes = 16384;
    constexpr int kTmaWgThreads = 128;

    auto& rt = pace::jit::get_runtime();
    const auto backend = pace::jit::resolve_kernel_backend(kernel_backend);
    const auto [arch_major, arch_minor] = pace::jit::get_device_arch();
    (void)arch_minor;

    constexpr size_t kRsMultimemSigOffset = 2ULL * 1024ULL * 1024ULL;
    constexpr int kRsMultimemThreads = 256;
    const size_t full_slot_bytes = (use_wg ? static_cast<size_t>(kRSRingWarpGroups) : 1ULL) * slot_bytes;
    const size_t mm_per_sm_sig_bytes =
        (((static_cast<size_t>(std::max(0, nvl_ring)) * 2ULL * sizeof(uint32_t) + 2ULL * sizeof(uint64_t)) + 127ULL) / 128ULL) * 128ULL;
    const bool mm_sig_fits =
        (kRsMultimemSigOffset + static_cast<size_t>(num_sms) * mm_per_sm_sig_bytes)
        <= (4ULL * 1024ULL * 1024ULL);

    const bool use_multimem =
        resolve_rs_multimem(multimem_ptr, num_local_ranks, full_slot_bytes, nvl_ring) &&
        mm_sig_fits &&
        (arch_major >= 9) &&
        all_tma_aligned &&
        (total_tma_per_rank_elems > 0) &&
        ((out_addr % 16ULL) == 0) &&
        (buffer_bytes > 0);

    if (use_multimem) {
        const std::string tag = std::format(
            "pace_rs_mm_v3_in{}_w{}_m{}_o{}_s{}_nl{}_nr{}_wg{}_nvr{}_rr{}_sb{}",
            in_is_bf16 ? 1 : 0, wire_bf16 ? 1 : 0, use_mul ? 1 : 0, out_mode,
            single_tensor ? 1 : 0, num_local_ranks, num_ranks, use_wg ? 1 : 0,
            nvl_ring, rdma_ring, slot_bytes);

        std::string source = build_rs_cfg_preamble(
            in_is_bf16, wire_bf16, use_mul, out_mode,
            /*aligned=*/true, single_tensor,
            num_local_ranks, num_ranks, num_nodes,
            use_wg, kRSRingWarpGroups, /*active_wg=*/1, /*tma_wg=*/1, nvl_ring, rdma_ring,
            slot_bytes, kChunkBytes, /*stages=*/0,
            /*use_f8=*/false, /*direct16=*/false, /*use_hypernode_direct=*/false, num_sms);
        source += "#include <pace_jit/rs/rs_multimem_kernel.cuh>\n";

        const auto kernel = rt.compile(tag, source);
        const void* in_ptr_arg = reinterpret_cast<const void*>(single_in_addr);
        const unsigned int rs_mm_threads = (num_nodes == 1 && nvl_ring >= 2 && num_local_ranks > 4) ? 512u : static_cast<unsigned int>(kRsMultimemThreads);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(num_sms), 1, 1),
                .block_dim = dim3(rs_mm_threads, 1, 1),
            },
            extra_mul,
            extra_post_mul,
            in_ptr_arg,
            single_per_rank_elems,
            args,
            nargs,
            out_ptr,
            gin_win,
            gin_win_ptr,
            gmem_barrier,
            multimem_ptr,
            buffer_bytes,
            round_n,
            rank,
            devComm,
            arrival_sig_base,
            cuda_device_id);
        return;
    }

    const bool tma_eligible =
        (backend == pace::jit::KernelBackend::TMA) &&
        (arch_major >= 9) &&
        all_tma_aligned &&
        (total_tma_per_rank_elems > 0) &&
        ((out_addr % 16ULL) == 0) &&
        (slot_bytes >= static_cast<size_t>(kChunkBytes));

    const bool use_hypernode_direct = resolve_rs_hypernode_direct(
        num_local_ranks, num_nodes, nvl_ring, in_is_bf16, out_is_bf16, tma_eligible);
    if (use_hypernode_direct) {
        const size_t table_bytes = ((static_cast<size_t>(num_local_ranks) * sizeof(uint64_t) + 127ULL) / 128ULL) * 128ULL;
        const size_t header = std::max<size_t>(1024ULL, table_bytes);
        const size_t need_bytes = header
            + (static_cast<size_t>(num_sms) * static_cast<size_t>(kRSRingWarpGroups) * static_cast<size_t>(nvl_ring) * 2ULL
               + static_cast<size_t>(num_sms) * static_cast<size_t>(kRSRingWarpGroups)) * sizeof(uint64_t);
        HOST_ASSERT(need_bytes <= 1ULL * 1024ULL * 1024ULL);
        if (num_nodes == 1) {
            const size_t peer_need_bytes =
                static_cast<size_t>(num_sms) * (2ULL * static_cast<size_t>(num_local_ranks) + 1ULL) * sizeof(uint64_t);
            HOST_ASSERT(peer_need_bytes <= 1ULL * 1024ULL * 1024ULL);
        }
    }

    if (tma_eligible) {
        const int device_smem = pace::jit::get_device_smem_bytes();
        const bool direct_active = use_hypernode_direct && (num_local_ranks >= 2);
        const int in_chunk_bytes = (in_is_bf16 && !wire_bf16 && !direct_active) ? (kChunkBytes / 2) : kChunkBytes;
        const int stage_bytes = kChunkBytes + in_chunk_bytes;
        const int static_smem_reserve = single_tensor ? 4096 : (4096 + 8192);
        const int usable_smem = device_smem > static_smem_reserve ? (device_smem - static_smem_reserve) : device_smem;

        int tma_num_wg = (use_wg && num_ranks > 1) ? 2 : 1;
        if (tma_num_wg == 2 && (usable_smem / 2 - 256) < 2 * stage_bytes) {
            tma_num_wg = 1;
        }
        const int max_stages = (usable_smem / tma_num_wg - 256) / stage_bytes;
        const bool half_in_chunk = (in_chunk_bytes == (kChunkBytes / 2));
        const int target_stages = (tma_num_wg == 2)
                                      ? (half_in_chunk ? 4 : 3)
                                      : (half_in_chunk ? 8 : 6);
        const int stages = std::max(2, std::min(target_stages, max_stages));
        const int smem_bytes = tma_num_wg * (256 + stages * stage_bytes);
        const int tma_cta_threads = tma_num_wg * kTmaWgThreads;

        const std::string tag = std::format(
            "pace_rs_tma_in{}_w{}_m{}_o{}_s{}_nl{}_nr{}_wg{}_twg{}_nvr{}_rr{}_sb{}_st{}_hd{}_nsm{}",
            in_is_bf16 ? 1 : 0, wire_bf16 ? 1 : 0, use_mul ? 1 : 0, out_mode,
            single_tensor ? 1 : 0, num_local_ranks, num_ranks, use_wg ? 1 : 0, tma_num_wg,
            nvl_ring, rdma_ring, slot_bytes, stages, use_hypernode_direct ? 1 : 0, num_sms);

        std::string source = build_rs_cfg_preamble(
            in_is_bf16, wire_bf16, use_mul, out_mode,
            /*aligned=*/true, single_tensor,
            num_local_ranks, num_ranks, num_nodes,
            use_wg, kRSRingWarpGroups, active_wg, tma_num_wg, nvl_ring, rdma_ring,
            slot_bytes, kChunkBytes, stages,
            /*use_f8=*/false, /*direct16=*/false, use_hypernode_direct, num_sms);
        source += "#include <pace_jit/rs/rs_tma_ring_kernel.cuh>\n";

        const auto kernel = rt.compile(tag, source);
        const void* in_ptr_arg = reinterpret_cast<const void*>(single_in_addr);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = smem_bytes,
                .grid_dim = dim3(static_cast<unsigned int>(active_sms), 1, 1),
                .block_dim = dim3(static_cast<unsigned int>(tma_cta_threads), 1, 1),
            },
            extra_mul,
            extra_post_mul,
            in_ptr_arg,
            single_per_rank_elems,
            args,
            nargs,
            out_ptr,
            gin_win,
            gin_win_ptr,
            gmem_barrier,
            round_n,
            rank,
            devComm,
            arrival_sig_base,
            cuda_device_id);
        return;
    }

    // ThreadCopy JIT kernel (sm_120 / RTX 5090 / RTX PRO 6000, < sm_90, or unaligned/tail-padded fallback)
    const size_t f8_in_align = (in_is_bf16 && !wire_bf16) ? 16ULL : 32ULL;
    const size_t f8_out_align = (!in_is_bf16 && out_is_bf16) ? 16ULL : 32ULL;
    const size_t f8_unit_elems = wire_bf16 ? 16ULL : 8ULL;
    const bool use_f8 =
        (arch_major >= 10) &&
        single_tensor &&
        data_aligned &&
        no_tail_pad &&
        (single_per_rank_elems > 0) &&
        ((single_per_rank_elems % f8_unit_elems) == 0) &&
        ((single_in_addr % f8_in_align) == 0) &&
        ((out_addr % f8_out_align) == 0) &&
        ((single_in_per_rank_bytes % f8_in_align) == 0) &&
        ((single_out_per_rank_bytes % f8_out_align) == 0);

    const size_t v16_in_align = (in_is_bf16 && !wire_bf16) ? 8ULL : 16ULL;
    const size_t v16_out_align = (!in_is_bf16 && out_is_bf16) ? 8ULL : 16ULL;
    const size_t v16_unit_elems = wire_bf16 ? 8ULL : 4ULL;
    const bool direct16 =
        (!use_f8) &&
        single_tensor &&
        data_aligned &&
        no_tail_pad &&
        (single_per_rank_elems > 0) &&
        ((single_per_rank_elems % v16_unit_elems) == 0) &&
        ((single_in_addr % v16_in_align) == 0) &&
        ((out_addr % v16_out_align) == 0) &&
        ((single_in_per_rank_bytes % v16_in_align) == 0) &&
        ((single_out_per_rank_bytes % v16_out_align) == 0);

    const std::string tag = std::format(
        "pace_rs_thr_in{}_w{}_m{}_o{}_a{}_s{}_f8{}_d16{}_nl{}_nr{}_wg{}_awg{}_nvr{}_rr{}_sb{}_hd{}_nsm{}",
        in_is_bf16 ? 1 : 0, wire_bf16 ? 1 : 0, use_mul ? 1 : 0, out_mode,
        data_aligned ? 1 : 0, single_tensor ? 1 : 0, use_f8 ? 1 : 0, direct16 ? 1 : 0,
        num_local_ranks, num_ranks, use_wg ? 1 : 0, active_wg, nvl_ring, rdma_ring, slot_bytes,
        use_hypernode_direct ? 1 : 0, num_sms);

    std::string source = build_rs_cfg_preamble(
        in_is_bf16, wire_bf16, use_mul, out_mode,
        data_aligned, single_tensor,
        num_local_ranks, num_ranks, num_nodes,
        use_wg, kRSRingWarpGroups, active_wg, /*tma_wg=*/1, nvl_ring, rdma_ring,
        slot_bytes, kChunkBytes, /*stages=*/0,
        use_f8, direct16, use_hypernode_direct, num_sms);
    source += "#include <pace_jit/rs/rs_thread_ring_kernel.cuh>\n";

    const auto kernel = rt.compile(tag, source);
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .grid_dim = dim3(static_cast<unsigned int>(active_sms), 1, 1),
            .block_dim = dim3(GIN_CTA_THREADS, 1, 1),
        },
        extra_mul,
        extra_post_mul,
        args,
        nargs,
        out_ptr,
        gin_win,
        gin_win_ptr,
        gmem_barrier,
        round_n,
        rank,
        devComm,
        arrival_sig_base,
        cuda_device_id);
}

}  // namespace pace
