#include "collective/ag/ag_ring.cuh"
#include "jit/pace_jit.hpp"
#include "util/error.hpp"
#include "util/math.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <format>
#include <string>

namespace pace {

namespace {

constexpr int kRingMaxTensors = 256;
constexpr int kTmaChunkBytes = 16384;  // 16 KB TMA chunk (tuned plateau on Hopper/Blackwell)
constexpr size_t kAgSignalBufferBytes = 4ull * 1024ull * 1024ull;
constexpr size_t kAgRingGstartOffset = 1ull * 1024ull * 1024ull;
constexpr size_t kAgMultimemSigOffset = 2ull * 1024ull * 1024ull;
constexpr size_t kAgDirectPeerSigOffset = 3ull * 1024ull * 1024ull;
static_assert(kAgRingGstartOffset < kAgMultimemSigOffset,
              "kAgRingGstartOffset must precede kAgMultimemSigOffset");
static_assert(kAgMultimemSigOffset < kAgDirectPeerSigOffset
              && kAgDirectPeerSigOffset < kAgSignalBufferBytes,
              "kAgDirectPeerSigOffset must lie in (2 MiB, 4 MiB)");

bool ag_tma_direct_slot_fits(int num_local_ranks, int nvl_ring, size_t slot_bytes) {
    if (num_local_ranks < 2 || nvl_ring < 1) {
        return false;
    }
    const size_t nvl_recv_area = static_cast<size_t>(nvl_ring) * slot_bytes;
    const size_t sub1 = (nvl_recv_area / static_cast<size_t>(num_local_ranks)) & ~size_t(31);
    const size_t eff_sub = std::min(sub1, slot_bytes);
    return eff_sub >= 16384ull;
}

bool resolve_ag_multimem(void* multimem_ptr, int num_local_ranks, size_t slot_bytes, int nvl_ring) {
    if (multimem_ptr == nullptr || num_local_ranks < 2 || nvl_ring < 1) {
        return false;
    }
    const size_t sub_bytes = (slot_bytes / static_cast<size_t>(num_local_ranks)) & ~size_t(15);
    if (sub_bytes < 256ull) {
        return false;
    }
    const char* env = std::getenv("PACE_AG_MULTIMEM");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return num_local_ranks >= 8;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

std::string build_multimem_source(
    int num_local_ranks, int num_ranks, int num_nodes, bool single_node,
    bool single_tensor, int imap, int nvl_ring, int rdma_ring, size_t slot_bytes)
{
    return std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_MM_IMAP {}\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kSingleNode = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "#include <pace_jit/ag/ag_multimem_kernel.cuh>\n",
        imap,
        num_local_ranks,
        num_ranks,
        num_nodes,
        single_node ? "true" : "false",
        single_tensor ? "true" : "false",
        nvl_ring,
        rdma_ring,
        slot_bytes);
}

bool resolve_ag_hypernode_direct(int num_local_ranks, bool use_tma) {
    if (num_local_ranks < 2) {
        return false;
    }
    const char* env = std::getenv("PACE_AG_HYPERNODE_DIRECT");
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        // 1-hop per-peer Direct-Push TMA outperforms multi-hop Ring across all
        // NVLink domain sizes (Nlr >= 2, both single-node and multi-node NVL+IB)
        // whenever buffer slots fit; ThreadCopy stays on Ring unless explicitly opted in.
        return use_tma;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0
        || std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

void select_tma_config(int device_smem_bytes, int num_ranks, int& out_tma_wg, int& out_stages) {
    if (num_ranks == 1) {
        out_tma_wg = 1;
        if (device_smem_bytes >= 170 * 1024) {
            out_stages = 10;
        } else if (device_smem_bytes >= 136 * 1024) {
            out_stages = 8;
        } else {
            out_stages = 4;
        }
        return;
    }
    // 2 independent TMA WGs per CTA (4 warps = 128 threads): hides wait_group 0 & peer wait latency.
    out_tma_wg = 2;
    if (device_smem_bytes >= 200 * 1024) {
        out_stages = 6;   // 2 * 6 * 16 KB = 192 KB (fits 227 KB opt-in smem on H100/H200/B200/B300/GB300)
    } else if (device_smem_bytes >= 136 * 1024) {
        out_stages = 4;   // 2 * 4 * 16 KB = 128 KB
    } else {
        out_stages = 2;   // 2 * 2 * 16 KB = 64 KB
    }
}

std::string build_tma_source(
    int num_local_ranks, int num_ranks, int num_nodes, bool single_node,
    bool single_tensor, int nvl_ring, int rdma_ring, size_t slot_bytes,
    int chunk_bytes, int stages, int tma_wg, bool use_bidirectional,
    bool use_hypernode_direct)
{
    return std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_HAS_SINGLE_TENSOR 1\n"
        "#define PACE_AG_HAS_HYPERNODE_DIRECT 1\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kSingleNode = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "constexpr int kChunkBytes = {};\n"
        "constexpr int kStages = {};\n"
        "constexpr int kTmaWG = {};\n"
        "constexpr bool kUseBidirectional = {};\n"
        "constexpr bool kUseHypernodeDirect = {};\n"
        "#include <pace_jit/ag/ag_tma_ring_kernel.cuh>\n",
        num_local_ranks,
        num_ranks,
        num_nodes,
        single_node ? "true" : "false",
        single_tensor ? "true" : "false",
        nvl_ring,
        rdma_ring,
        slot_bytes,
        chunk_bytes,
        stages,
        tma_wg,
        use_bidirectional ? "true" : "false",
        use_hypernode_direct ? "true" : "false");
}

std::string build_thread_source(
    int num_local_ranks, int num_ranks, int num_nodes, bool single_node,
    bool single_tensor, int imap, int nvl_ring, int rdma_ring,
    size_t slot_bytes, bool aligned16, bool use_f8, bool use_bidirectional, int wg,
    bool use_hypernode_direct)
{
    return std::format(
        "#include <cstddef>\n"
        "#define PACE_AG_HAS_HYPERNODE_DIRECT 1\n"
        "constexpr int kNumLocalRanks = {};\n"
        "constexpr int kNumRanks = {};\n"
        "constexpr int kNumNodes = {};\n"
        "constexpr bool kSingleNode = {};\n"
        "constexpr bool kSingleTensor = {};\n"
        "constexpr int kImap = {};\n"
        "constexpr int kNvlRing = {};\n"
        "constexpr int kRdmaRing = {};\n"
        "constexpr size_t kSlotBytes = {}ull;\n"
        "constexpr bool kAligned16 = {};\n"
        "constexpr bool kUseF8 = {};\n"
        "constexpr bool kUseBidirectional = {};\n"
        "constexpr int kWG = {};\n"
        "constexpr bool kUseHypernodeDirect = {};\n"
        "#include <pace_jit/ag/ag_thread_ring_kernel.cuh>\n",
        num_local_ranks,
        num_ranks,
        num_nodes,
        single_node ? "true" : "false",
        single_tensor ? "true" : "false",
        imap,
        nvl_ring,
        rdma_ring,
        slot_bytes,
        aligned16 ? "true" : "false",
        use_f8 ? "true" : "false",
        use_bidirectional ? "true" : "false",
        wg,
        use_hypernode_direct ? "true" : "false");
}

}  // namespace

void allgather_ring_func(
    uint64_t* args_cpu, uint64_t* args_gpu, int num_tensors,
    ncclWindow_t gin_win, void* gin_buffer, void* signal_buffer,
    int unroll, int nvl_ring, int rdma_ring, size_t& total_send_slots,
    int capture_round_n, int input_dtype_mapping,
    int rank, int num_local_ranks, int num_ranks,
    ncclDevComm dev_comm,
    int num_sms, cudaStream_t stream,
    int arrival_sig_base, int cuda_device_id,
    int kernel_backend,
    void* multimem_ptr, size_t buffer_bytes)
{
    HOST_ASSERT(num_local_ranks >= 1);
    HOST_ASSERT(num_ranks >= 1 && (num_ranks % num_local_ranks) == 0);
    const int num_nodes = num_ranks / num_local_ranks;
    HOST_ASSERT(num_nodes >= 1);
    HOST_ASSERT(nvl_ring >= 1);
    HOST_ASSERT(num_local_ranks <= 2 || nvl_ring >= 2);
    HOST_ASSERT(num_nodes == 1 || rdma_ring >= 1);
    HOST_ASSERT(num_nodes <= 2 || rdma_ring >= 2);
    HOST_ASSERT(unroll >= 1);
    HOST_ASSERT(num_tensors > 0 && num_tensors <= kRingMaxTensors);

    // Compute per-SM virtual int4 slice and slot count (matches device 32B pair partitioning).
    size_t total_aligned_bytes = 0;
    for (int i = 0; i < num_tensors; ++i) {
        total_aligned_bytes += align_up<size_t>(
            static_cast<size_t>(args_cpu[4 * i + 1]), sizeof(int4));
    }
    const size_t total_f4 = total_aligned_bytes / sizeof(int4);
    if (total_f4 == 0) {
        return;
    }

    const int num_blocks = std::max(1, num_sms);
    const size_t slot_f4 = static_cast<size_t>(GIN_CTA_THREADS) * static_cast<size_t>(unroll);
    const size_t slot_bytes = slot_f4 * sizeof(int4);

    const size_t total_pairs = ceil_div<size_t>(total_f4, 2ull);
    const size_t per_sm_f4_max = ceil_div<size_t>(total_pairs, static_cast<size_t>(num_blocks)) * 2ull;
    const size_t max_slots_per_sm = ceil_div<size_t>(per_sm_f4_max, slot_f4);
    const uint64_t base_slot = static_cast<uint64_t>(total_send_slots);

    const bool single_node = (num_nodes == 1);
    const bool single_tensor = (num_tensors == 1);

    const size_t ring_sig_end =
        align_up<size_t>(static_cast<size_t>(num_local_ranks) * sizeof(void*), 64ull)
        + static_cast<size_t>(num_blocks) * static_cast<size_t>(AG_RING_MAX_WG) * 2ull * sizeof(uint64_t);
    HOST_ASSERT(ring_sig_end <= kAgRingGstartOffset);
    const size_t ring_gstart_end =
        kAgRingGstartOffset + static_cast<size_t>(num_blocks) * sizeof(uint64_t);
    HOST_ASSERT(ring_gstart_end <= kAgMultimemSigOffset);

    const uint64_t single_in_ptr = single_tensor ? args_cpu[0] : 0ull;
    const uint64_t single_tensor_bytes = single_tensor ? args_cpu[1] : 0ull;
    const uint64_t single_out_ptr = single_tensor ? args_cpu[2] : 0ull;

    const bool aligned16 = single_tensor
        && ((single_in_ptr & 0xFu) == 0u)
        && ((single_out_ptr & 0xFu) == 0u)
        && ((single_tensor_bytes & 0xFu) == 0u);

    bool all_aligned16 = true;
    for (int i = 0; i < num_tensors; ++i) {
        const uint64_t in_p = args_cpu[4 * i + 0];
        const uint64_t t_bytes = args_cpu[4 * i + 1];
        const uint64_t out_p = args_cpu[4 * i + 2];
        if (((in_p & 0xFu) != 0u) || ((out_p & 0xFu) != 0u) || ((t_bytes & 0xFu) != 0u)) {
            all_aligned16 = false;
            break;
        }
    }

    auto& rt = pace::jit::get_runtime();
    const auto backend = pace::jit::resolve_kernel_backend(kernel_backend);
    const auto [arch_major, arch_minor] = pace::jit::get_device_arch();
    (void)arch_minor;

    constexpr int kAgMultimemThreads = 256;
    const size_t mm_per_sm_sig_bytes = align_up<size_t>(
        static_cast<size_t>(nvl_ring) * 2ull * sizeof(uint32_t) + sizeof(uint64_t), 128ull);
    const bool mm_sig_fits =
        (kAgMultimemSigOffset + static_cast<size_t>(num_blocks) * mm_per_sm_sig_bytes)
        <= kAgDirectPeerSigOffset;

    const bool use_multimem =
        resolve_ag_multimem(multimem_ptr, num_local_ranks, slot_bytes, nvl_ring) &&
        mm_sig_fits &&
        (arch_major >= 9) &&
        (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE ||
         input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_FP32_TO_BF16) &&
        all_aligned16 &&
        (total_aligned_bytes > 0) &&
        (buffer_bytes > 0);

    if (use_multimem) {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        const std::string tag = std::format(
            "pace_ag_multimem_v3_nl{}_nr{}_st{}_im{}_r{}_{}_sb{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, input_dtype_mapping,
            nvl_ring, rdma_ring, slot_bytes);
        const std::string src = build_multimem_source(
            num_local_ranks, num_ranks, num_nodes, single_node, single_tensor,
            input_dtype_mapping, nvl_ring, rdma_ring, slot_bytes);
        const auto kernel = rt.compile(tag, src);
        const unsigned int mm_threads = (single_node && nvl_ring >= 2) ? 512u : static_cast<unsigned int>(kAgMultimemThreads);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(num_blocks), 1, 1),
                .block_dim = dim3(mm_threads, 1, 1),
                .cooperative = false,
            },
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            args_gpu,
            num_tensors,
            gin_win,
            gin_buffer,
            signal_buffer,
            multimem_ptr,
            buffer_bytes,
            rank,
            dev_comm,
            arrival_sig_base,
            capture_round_n,
            cuda_device_id);
        return;
    }

    const bool use_tma = (backend == pace::jit::KernelBackend::TMA)
        && (arch_major >= 9)
        && (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE)
        && all_aligned16
        && (total_aligned_bytes > 0);

    bool use_hypernode_direct = resolve_ag_hypernode_direct(num_local_ranks, use_tma);
    if (use_tma && use_hypernode_direct) {
        const size_t direct_peer_per_sm = align_up<size_t>(
            (static_cast<size_t>(num_local_ranks) * 2ull + 1ull) * sizeof(uint64_t), 128ull);
        const size_t direct_peer_end =
            kAgDirectPeerSigOffset + static_cast<size_t>(num_blocks) * direct_peer_per_sm;
        if (!ag_tma_direct_slot_fits(num_local_ranks, nvl_ring, slot_bytes)
            || direct_peer_end > kAgSignalBufferBytes) {
            use_hypernode_direct = false;
        } else {
            HOST_ASSERT(direct_peer_end <= kAgSignalBufferBytes);
        }
    } else if (!use_tma && use_hypernode_direct) {
        const size_t direct_sig_bytes =
            align_up<size_t>(static_cast<size_t>(num_local_ranks) * sizeof(void*), 128ull)
            + static_cast<size_t>(num_blocks) * static_cast<size_t>(nvl_ring) * 2ull * sizeof(uint64_t);
        HOST_ASSERT(direct_sig_bytes <= kAgRingGstartOffset);
    }

    const bool use_bidirectional = (!use_hypernode_direct) && (num_blocks >= 2) && (num_local_ranks >= 2);

    if (use_tma) {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        int tma_wg = 2;
        int stages = 6;
        const int static_smem_reserve = single_tensor ? 0 : (12 * 1024);
        const int avail_smem = std::max(0, pace::jit::get_device_smem_bytes() - static_smem_reserve);
        select_tma_config(avail_smem, num_ranks, tma_wg, stages);
        const int smem_bytes = tma_wg * stages * kTmaChunkBytes;

        const int active_sms = num_blocks;
        const uint64_t eff_slot_f4 = static_cast<uint64_t>(slot_f4);

        const std::string tag = std::format(
            "pace_ag_tma_ring_v2_nl{}_nr{}_st{}_r{}_{}_sb{}_stg{}_wg{}_bi{}_hd{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, nvl_ring, rdma_ring, slot_bytes,
            stages, tma_wg, use_bidirectional ? 1 : 0, use_hypernode_direct ? 1 : 0);
        const std::string src = build_tma_source(
            num_local_ranks, num_ranks, num_nodes, single_node, single_tensor,
            nvl_ring, rdma_ring, slot_bytes, kTmaChunkBytes, stages, tma_wg,
            use_bidirectional, use_hypernode_direct);
        const auto kernel = rt.compile(tag, src);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = smem_bytes,
                .grid_dim = dim3(static_cast<unsigned int>(active_sms), 1, 1),
                .block_dim = dim3(static_cast<unsigned int>(tma_wg * 64), 1, 1),
                .cooperative = false,
            },
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            args_gpu,
            num_tensors,
            gin_win,
            gin_buffer,
            signal_buffer,
            eff_slot_f4,
            rank,
            dev_comm,
            arrival_sig_base,
            capture_round_n,
            cuda_device_id);
    } else {
        if (!single_tensor) {
            CUDACHECK(cudaMemcpyAsync(args_gpu, args_cpu,
                                      sizeof(uint64_t) * static_cast<size_t>(num_tensors) * 4,
                                      cudaMemcpyHostToDevice, stream));
        }
        const bool use_f8 = aligned16
            && (input_dtype_mapping == AGCOMM_INPUT_DTYPE_MAPPING_NONE)
            && (arch_major >= 10)
            && ((single_in_ptr & 0x1Fu) == 0u)
            && ((single_out_ptr & 0x1Fu) == 0u)
            && ((single_tensor_bytes & 0x1Fu) == 0u);
        // Hypernode Direct-Push: kWG=2 (Send WG=0 512T + Recv WG=1 512T concurrent full-duplex).
        // Single-node Ring: kWG=4 (256 threads/WG) hides NVLink latency across 4 pipelines/SM.
        // Multi-node Ring: kWG=2 (512 threads/WG) overlaps RDMA & NVLink and matches TMA kTmaWG=2.
        const int wg = (num_ranks == 1)
            ? 1
            : (use_hypernode_direct ? 2 : (single_node ? 4 : 2));

        const std::string tag = std::format(
            "pace_ag_thread_ring_v2_nl{}_nr{}_st{}_im{}_r{}_{}_sb{}_a{}_f8{}_bi{}_wg{}_hd{}",
            num_local_ranks, num_ranks, single_tensor ? 1 : 0, input_dtype_mapping,
            nvl_ring, rdma_ring, slot_bytes,
            aligned16 ? 1 : 0, use_f8 ? 1 : 0, use_bidirectional ? 1 : 0, wg,
            use_hypernode_direct ? 1 : 0);
        const std::string src = build_thread_source(
            num_local_ranks, num_ranks, num_nodes, single_node,
            single_tensor, input_dtype_mapping, nvl_ring, rdma_ring,
            slot_bytes, aligned16, use_f8, use_bidirectional, wg,
            use_hypernode_direct);
        const auto kernel = rt.compile(tag, src);
        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = 0,
                .grid_dim = dim3(static_cast<unsigned int>(num_blocks), 1, 1),
                .block_dim = dim3(GIN_CTA_THREADS, 1, 1),
                .cooperative = false,
            },
            args_gpu,
            single_in_ptr,
            single_out_ptr,
            single_tensor_bytes,
            num_tensors,
            gin_win,
            gin_buffer,
            signal_buffer,
            base_slot,
            rank,
            dev_comm,
            arrival_sig_base,
            capture_round_n,
            cuda_device_id);
        if (use_hypernode_direct) {
            total_send_slots += max_slots_per_sm;
        }
    }
}

}  // namespace pace
