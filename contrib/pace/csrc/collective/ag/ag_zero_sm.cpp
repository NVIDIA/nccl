#include "collective/ag/ag_zero_sm.cuh"
#include "jit/pace_jit.hpp"
#include "runtime/zero_sm_host_cord.hpp"
#include "util/error.hpp"
#include "util/math.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <nccl.h>
#include <nccl_device.h>
#include <unordered_map>
#include <vector>

namespace pace {

// ============================================================================
// CUDA Graph Cache for AllGather with BatchMemOp Node Tracking
// ============================================================================

static size_t ag_zero_sm_slot_bytes(int unroll) {
    return sizeof(int4) * GIN_CTA_THREADS * static_cast<size_t>(unroll);
}

static int ag_zero_sm_send_times(uint64_t* args_cpu, int num_tensors, int unroll) {
    size_t total_size = 0;
    for (int i = 0; i < num_tensors; ++i) {
        total_size += align_up<size_t>(static_cast<size_t>(args_cpu[4 * i + 1]), sizeof(int4));
    }
    return static_cast<int>(ceil_div<size_t>(total_size, ag_zero_sm_slot_bytes(unroll)));
}

static int estimate_ag_zero_sm_graph_nodes(
    uint64_t* args_cpu, int num_tensors,
    int unroll, int num_local_ranks, int num_ranks,
    int send_times, bool d2d_over_p2p) {
    const bool is_single_node = (num_local_ranks == num_ranks);
    const size_t slot_bytes = ag_zero_sm_slot_bytes(unroll);

    int pieces = 0;
    if (num_tensors > 0) {
        int tidx = 0;
        size_t tensor_remain_bytes = static_cast<size_t>(args_cpu[1]);
        size_t aligned_t_remain = align_up<size_t>(tensor_remain_bytes, sizeof(int4));
        for (int st = 0; st < send_times && tidx < num_tensors; ++st) {
            size_t work_remain = slot_bytes;
            while (work_remain > 0 && tidx < num_tensors) {
                const size_t this_work = std::min(work_remain, aligned_t_remain);
                const size_t this_bytes = work_remain >= aligned_t_remain
                                            ? tensor_remain_bytes : work_remain;
                pieces += 1;
                work_remain -= this_work;
                aligned_t_remain -= this_work;
                tensor_remain_bytes -= this_bytes;
                if (tensor_remain_bytes == 0) {
                    tidx += 1;
                    if (tidx < num_tensors) {
                        tensor_remain_bytes = static_cast<size_t>(args_cpu[tidx * 4 + 1]);
                        aligned_t_remain = align_up<size_t>(tensor_remain_bytes, sizeof(int4));
                    }
                }
            }
        }
    }

    const int batch_per_slot = is_single_node ? 4 : 6;
    const int memcpys_per_piece = num_ranks + 1 + (d2d_over_p2p ? num_ranks / num_local_ranks : 0);
    const int cord = is_single_node ? 0 : 1;
    return cord + send_times * batch_per_slot + pieces * memcpys_per_piece;
}

static std::shared_ptr<deep_jit::cuda::Kernel> compile_ag_zero_sm_cord_kernel() {
    auto& rt = pace::jit::get_runtime();
    return rt.compile(
        "pace_ag_zero_sm_cord",
        "#include <pace_jit/ag/ag_zero_sm_cord_kernel.cuh>\n");
}

static void launch_ag_zero_sm_cord_kernel(
    const std::shared_ptr<deep_jit::cuda::Kernel>& kernel,
    cudaStream_t stream,
    ncclWindow_t gin_win,
    void* signal_buffer,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t current_slot,
    int send_times,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    bool use_ring) {
    auto& rt = pace::jit::get_runtime();
    const size_t work_slots = static_cast<size_t>(send_times);
    const int use_ring_i = use_ring ? 1 : 0;
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .num_smem_bytes = 0,
            .grid_dim = dim3(1, 1, 1),
            .block_dim = dim3(128, 1, 1),
            .cooperative = false,
        },
        gin_win,
        signal_buffer,
        unroll,
        nvl_ring,
        rdma_ring,
        current_slot,
        work_slots,
        capture_round_n,
        rank,
        num_local_ranks,
        num_ranks,
        dev_comm,
        use_ring_i);
}

struct AGZeroSmGraphKey {
    void* signal_buffer;
    void* peer_scratch;
    int num_tensors;
    int unroll;
    int nvl_ring;
    int rdma_ring;
    int num_local_ranks;
    int num_ranks;
    bool use_ring;
    bool uses_host_cord;
    std::vector<size_t> tensor_bytes;

    bool operator==(const AGZeroSmGraphKey& o) const {
        return signal_buffer == o.signal_buffer
            && peer_scratch == o.peer_scratch
            && num_tensors == o.num_tensors
            && unroll == o.unroll
            && nvl_ring == o.nvl_ring
            && rdma_ring == o.rdma_ring
            && num_local_ranks == o.num_local_ranks
            && num_ranks == o.num_ranks
            && use_ring == o.use_ring
            && uses_host_cord == o.uses_host_cord
            && tensor_bytes == o.tensor_bytes;
    }
};

struct AGZeroSmGraphKeyHash {
    static void mix(size_t& h, size_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 12) + (h >> 4);
    }
    size_t operator()(const AGZeroSmGraphKey& k) const {
        size_t h = std::hash<void*>()(k.signal_buffer);
        mix(h, std::hash<void*>()(k.peer_scratch));
        mix(h, std::hash<int>()(k.num_tensors));
        mix(h, std::hash<int>()(k.unroll));
        mix(h, std::hash<int>()(k.nvl_ring));
        mix(h, std::hash<int>()(k.rdma_ring));
        mix(h, std::hash<int>()(k.num_local_ranks));
        mix(h, std::hash<int>()(k.num_ranks));
        mix(h, std::hash<bool>()(k.use_ring));
        mix(h, std::hash<bool>()(k.uses_host_cord));
        for (size_t b : k.tensor_bytes) mix(h, std::hash<size_t>()(b));
        return h;
    }
};

struct AGZeroSmGraphCache {
    CUgraph graph = nullptr;
    CUgraphExec exec = nullptr;

    CUgraph cord_graph = nullptr;
    CUgraphExec cord_exec = nullptr;
    // Keep the JIT CUlibrary alive as long as cord_graph / cord_exec reference its CUfunction.
    std::shared_ptr<deep_jit::cuda::Kernel> cord_kernel;

    // Auxiliary 0SM host-coordinator relay graphs (used when ib_verbs backend & nvl > 1).
    CUgraph host_sync_graph = nullptr;
    CUgraphExec host_sync_exec = nullptr;
    std::vector<CUgraphNode> host_sync_nodes;

    CUgraph ack_relay_graph = nullptr;
    CUgraphExec ack_relay_exec = nullptr;
    std::vector<CUgraphNode> ack_relay_nodes;

    CUgraph recv_relay_graph = nullptr;
    CUgraphExec recv_relay_exec = nullptr;
    std::vector<CUgraphNode> recv_relay_nodes;

    std::vector<CUgraphNode> copy_nodes;
    CUgraphNode cord_node = nullptr;

    ~AGZeroSmGraphCache() {
        if (exec) cuGraphExecDestroy(exec);
        if (graph) cuGraphDestroy(graph);
        if (cord_exec) cuGraphExecDestroy(cord_exec);
        if (cord_graph) cuGraphDestroy(cord_graph);
        if (host_sync_exec) cuGraphExecDestroy(host_sync_exec);
        if (host_sync_graph) cuGraphDestroy(host_sync_graph);
        if (ack_relay_exec) cuGraphExecDestroy(ack_relay_exec);
        if (ack_relay_graph) cuGraphDestroy(ack_relay_graph);
        if (recv_relay_exec) cuGraphExecDestroy(recv_relay_exec);
        if (recv_relay_graph) cuGraphDestroy(recv_relay_graph);
    }
};

static std::unordered_map<AGZeroSmGraphKey, std::shared_ptr<AGZeroSmGraphCache>, AGZeroSmGraphKeyHash> g_ag_zero_sm_graph_cache;
static std::mutex g_ag_zero_sm_graph_cache_mutex;

static AGZeroSmGraphKey make_ag_zero_sm_graph_key(
    uint64_t* args_cpu, int num_tensors, void* signal_buffer,
    int unroll, int nvl_ring, int rdma_ring,
    int num_local_ranks, int num_ranks, bool use_ring, void* peer_scratch,
    bool uses_host_cord) {
    AGZeroSmGraphKey key;
    key.peer_scratch = peer_scratch;
    key.signal_buffer = signal_buffer;
    key.num_tensors = num_tensors;
    key.unroll = unroll;
    key.nvl_ring = nvl_ring;
    key.rdma_ring = rdma_ring;
    key.num_local_ranks = num_local_ranks;
    key.num_ranks = num_ranks;
    key.use_ring = use_ring;
    key.uses_host_cord = uses_host_cord;
    key.tensor_bytes.resize(num_tensors);
    for (int i = 0; i < num_tensors; ++i) {
        key.tensor_bytes[i] = static_cast<size_t>(args_cpu[4 * i + 1]);
    }
    return key;
}

static void execute_ag_zero_sm_without_graph(
    uint64_t* args_cpu, int num_tensors,
    ncclWindow_t gin_win, void* peer_scratch, void* signal_buffer, void** p2p_ptrs,
    int unroll, int nvl_ring, int rdma_ring, size_t& total_send_slots,
    int capture_round_n, int rank, int num_local_ranks, int num_ranks,
    CUstreamBatchMemOpParams* mparam, ncclDevComm dev_comm,
    cudaStream_t stream, cudaStream_t copy_stream, bool use_ring,
    ZeroSmHostCord* host_cord, cudaStream_t host_sync_stream,
    cudaStream_t ack_relay_stream, cudaStream_t recv_relay_stream);

class mem_layout {
    void** ptrs;
    const int ring;
    const size_t slot_bytes;
    size_t data_bytes, sig_offset;
    const int rank, num_local_ranks, num_ranks;
    int local_rank, node_id, num_nodes;
public:
    mem_layout(void** p2p_ptrs, int nvl_ring, int rdma_ring, size_t slot_bytes,
               int rank, int num_local_ranks, int num_ranks)
        : ptrs(p2p_ptrs),
          ring(nvl_ring > rdma_ring ? nvl_ring : rdma_ring),
          slot_bytes(slot_bytes),
          rank(rank),
          num_local_ranks(num_local_ranks),
          num_ranks(num_ranks) {
        num_nodes = num_ranks / num_local_ranks;
        local_rank = rank % num_local_ranks;
        node_id = rank / num_local_ranks;
        data_bytes = slot_bytes * static_cast<size_t>(ring) * static_cast<size_t>(num_nodes);
        sig_offset = static_cast<size_t>(num_local_ranks) * sizeof(void*);
    }

    template <typename T>
    T* local_rdma_send_ptr(const size_t& slot) {
        return reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(ptrs[local_rank])
            + slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(node_id)
                            + slot % static_cast<size_t>(ring)));
    }

    template <typename T>
    T* peer_rdma_send_ptr(const int& nvl_peer, const size_t& slot) {
        HOST_ASSERT(nvl_peer < num_local_ranks && nvl_peer >= 0);
        return reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(ptrs[nvl_peer])
            + slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(node_id)
                            + slot % static_cast<size_t>(ring)));
    }

    template <typename T>
    T* peer_rdma_recv_ptr(const int& src_node, const int& src_peer, const size_t& slot) {
        return reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(ptrs[src_peer])
            + slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(src_node)
                            + slot % static_cast<size_t>(ring)));
    }

    uint64_t* signal_base(const int& nvl_peer) {
        return reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint8_t*>(ptrs[nvl_peer]) + data_bytes + sig_offset);
    }

    uint64_t* c1_ready_rw() {
        return signal_base(local_rank);
    }
    uint64_t* c1_done_rw(const int& nvl_peer) {
        return signal_base(nvl_peer) + 1;
    }
    uint64_t* c2_ready_r(const int& nvl_peer) {
        return signal_base(nvl_peer) + 1;
    }
    uint64_t* c3_ready_rw(const int& nvl_peer) {
        return signal_base(nvl_peer) + 2;
    }
    uint64_t* c2_done_w(const int& nvl_peer) {
        return signal_base(nvl_peer) + 3 + local_rank;
    }
    uint64_t* c2_done_r(const int& nvl_peer) {
        return signal_base(local_rank) + 3 + nvl_peer;
    }
    uint64_t* c3_done_w(const int& nvl_peer) {
        return signal_base(nvl_peer) + 3 + num_local_ranks + local_rank;
    }
    uint64_t* c3_done_r(const int& nvl_peer) {
        return signal_base(local_rank) + 3 + num_local_ranks + nvl_peer;
    }
};

static AGZeroSmGraphCache* capture_ag_zero_sm_graph(
    uint64_t* args_cpu, int num_tensors,
    ncclWindow_t gin_win, void* peer_scratch, void* signal_buffer, void** p2p_ptrs,
    int unroll, int nvl_ring, int rdma_ring, size_t& total_send_slots,
    int capture_round_n, int rank, int num_local_ranks, int num_ranks,
    CUstreamBatchMemOpParams* mparam, ncclDevComm dev_comm,
    cudaStream_t stream, cudaStream_t copy_stream, bool use_ring,
    ZeroSmHostCord* host_cord, cudaStream_t host_sync_stream,
    cudaStream_t ack_relay_stream, cudaStream_t recv_relay_stream);

static CUresult update_ag_zero_sm_exec(
    uint64_t* args_cpu, int num_tensors,
    void* peer_scratch, void* signal_buffer, void** p2p_ptrs, int unroll, int nvl_ring,
    int rdma_ring, size_t base_slot, int send_times, int capture_round_n,
    int rank, int num_local_ranks, int num_ranks,
    ncclWindow_t gin_win, ncclDevComm dev_comm, bool use_ring,
    AGZeroSmGraphCache* cache, CUcontext ctx,
    CUstreamBatchMemOpParams* mparam, ZeroSmHostCord* host_cord);

void allgather_zero_sm_func(
    uint64_t* args_cpu, int num_tensors, ncclWindow_t gin_win, void* gin_buffer,
    void* signal_buffer, void** p2p_ptrs, int unroll, int nvl_ring, int rdma_ring,
    size_t& total_send_slots, int capture_round_n, int rank, int num_local_ranks,
    int num_ranks, CUstreamBatchMemOpParams* mparam, ncclDevComm dev_comm,
    cudaStream_t stream, cudaStream_t copy_stream, bool use_ring, bool use_graph,
    bool force_graph_capture, int min_graph_nodes, void* peer_scratch,
    ZeroSmHostCord* host_cord, cudaStream_t host_sync_stream,
    cudaStream_t ack_relay_stream, cudaStream_t recv_relay_stream) {
    (void)gin_buffer;
    const int send_times = ag_zero_sm_send_times(args_cpu, num_tensors, unroll);
    if (send_times <= 0) return;

    const bool is_single_node = (num_local_ranks == num_ranks);
    const bool use_host_cord = (host_cord != nullptr) && !is_single_node;
    const int est_nodes = estimate_ag_zero_sm_graph_nodes(
        args_cpu, num_tensors, unroll, num_local_ranks, num_ranks,
        send_times, peer_scratch != nullptr);
    const bool can_use_graph = use_graph && (est_nodes >= min_graph_nodes);
    AGZeroSmGraphKey key;
    std::shared_ptr<AGZeroSmGraphCache> active;
    cudaStreamCaptureStatus cs_status;

    if (!can_use_graph) {
        goto default_call;
    }
    CUDACHECK(cudaStreamIsCapturing(stream, &cs_status));
    if (cs_status != cudaStreamCaptureStatusNone) goto default_call;
    CUDACHECK(cudaStreamIsCapturing(copy_stream, &cs_status));
    if (cs_status != cudaStreamCaptureStatusNone) goto default_call;
    if (use_host_cord && num_local_ranks > 1) {
        CUDACHECK(cudaStreamIsCapturing(host_sync_stream, &cs_status));
        if (cs_status != cudaStreamCaptureStatusNone) goto default_call;
        CUDACHECK(cudaStreamIsCapturing(ack_relay_stream, &cs_status));
        if (cs_status != cudaStreamCaptureStatusNone) goto default_call;
        CUDACHECK(cudaStreamIsCapturing(recv_relay_stream, &cs_status));
        if (cs_status != cudaStreamCaptureStatusNone) goto default_call;
    }

    if (force_graph_capture) {
        AGZeroSmGraphCache* fresh = capture_ag_zero_sm_graph(
            args_cpu, num_tensors, gin_win, peer_scratch, signal_buffer, p2p_ptrs,
            unroll, nvl_ring, rdma_ring, total_send_slots, capture_round_n, rank,
            num_local_ranks, num_ranks, mparam, dev_comm, stream, copy_stream, use_ring,
            host_cord, host_sync_stream, ack_relay_stream, recv_relay_stream);
        if (!fresh) goto default_call;
        active.reset(fresh);
    } else {
        key = make_ag_zero_sm_graph_key(
            args_cpu, num_tensors, signal_buffer, unroll, nvl_ring, rdma_ring,
            num_local_ranks, num_ranks, use_ring, peer_scratch, use_host_cord);
        {
            std::lock_guard<std::mutex> lock(g_ag_zero_sm_graph_cache_mutex);
            auto it = g_ag_zero_sm_graph_cache.find(key);
            if (it != g_ag_zero_sm_graph_cache.end()) active = it->second;
        }

        if (!active) {
            AGZeroSmGraphCache* fresh = capture_ag_zero_sm_graph(
                args_cpu, num_tensors, gin_win, peer_scratch, signal_buffer, p2p_ptrs,
                unroll, nvl_ring, rdma_ring, total_send_slots, capture_round_n, rank,
                num_local_ranks, num_ranks, mparam, dev_comm, stream, copy_stream, use_ring,
                host_cord, host_sync_stream, ack_relay_stream, recv_relay_stream);
            if (!fresh) goto default_call;
            std::shared_ptr<AGZeroSmGraphCache> ours(fresh);
            std::lock_guard<std::mutex> lock(g_ag_zero_sm_graph_cache_mutex);
            auto [it, inserted] = g_ag_zero_sm_graph_cache.try_emplace(key, std::move(ours));
            active = it->second;
        } else {
            CUcontext cur_ctx = nullptr;
            CUresult res = cuCtxGetCurrent(&cur_ctx);
            if (res == CUDA_SUCCESS) {
                res = update_ag_zero_sm_exec(
                    args_cpu, num_tensors, peer_scratch, signal_buffer, p2p_ptrs,
                    unroll, nvl_ring, rdma_ring, total_send_slots, send_times,
                    capture_round_n, rank, num_local_ranks, num_ranks, gin_win,
                    dev_comm, use_ring, active.get(), cur_ctx, mparam, host_cord);
            }
            if (res != CUDA_SUCCESS) {
                std::lock_guard<std::mutex> lock(g_ag_zero_sm_graph_cache_mutex);
                auto it = g_ag_zero_sm_graph_cache.find(key);
                if (it != g_ag_zero_sm_graph_cache.end() && it->second == active) {
                    g_ag_zero_sm_graph_cache.erase(it);
                }
                active.reset();
                goto default_call;
            }
        }
    }

    if (use_host_cord) {
        host_cord->enqueue_ag_op(AgHostOp{
            total_send_slots, send_times, ag_zero_sm_slot_bytes(unroll), use_ring});
        if (num_local_ranks > 1) {
            CUCHECK(cuGraphLaunch(active->host_sync_exec, host_sync_stream));
            CUCHECK(cuGraphLaunch(active->ack_relay_exec, ack_relay_stream));
            CUCHECK(cuGraphLaunch(active->recv_relay_exec, recv_relay_stream));
        }
    } else if (!is_single_node) {
        CUCHECK(cuGraphLaunch(active->cord_exec, stream));
    }
    CUCHECK(cuGraphLaunch(active->exec, copy_stream));
    total_send_slots += static_cast<size_t>(send_times);
    return;

default_call:
    execute_ag_zero_sm_without_graph(
        args_cpu, num_tensors, gin_win, peer_scratch, signal_buffer, p2p_ptrs,
        unroll, nvl_ring, rdma_ring, total_send_slots, capture_round_n, rank,
        num_local_ranks, num_ranks, mparam, dev_comm, stream, copy_stream, use_ring,
        host_cord, host_sync_stream, ack_relay_stream, recv_relay_stream);
}

struct AgZeroSmWorkPiece {
    int tensor_idx;
    size_t offset_in_tensor;
    size_t slot_offset;
    size_t bytes;
    const uint8_t* input_ptr;
};

static std::vector<std::vector<AgZeroSmWorkPiece>> ag_zero_sm_pack_slot_work(
    const uint64_t* args_cpu, int num_tensors, size_t slot_bytes, int send_times,
    const std::vector<size_t>& tensor_sizes) {
    std::vector<std::vector<AgZeroSmWorkPiece>> slot_work(send_times);
    int tidx = 0;
    size_t tensor_remain_bytes = static_cast<size_t>(args_cpu[1]);
    size_t aligned_t_remain = align_up<size_t>(tensor_remain_bytes, sizeof(int4));
    const uint8_t* tensor_remain_ptr = reinterpret_cast<const uint8_t*>(args_cpu[0]);
    for (int st = 0; st < send_times; ++st) {
        size_t work_remain = slot_bytes;
        while (work_remain > 0 && tidx < num_tensors) {
            const size_t this_work = std::min(work_remain, aligned_t_remain);
            const size_t this_bytes = work_remain >= aligned_t_remain ? tensor_remain_bytes : work_remain;
            const size_t start_offset = slot_bytes - work_remain;
            const size_t offset_in_tensor = tensor_sizes[tidx] - tensor_remain_bytes;
            slot_work[st].push_back({tidx, offset_in_tensor, start_offset, this_bytes, tensor_remain_ptr});
            work_remain -= this_work;
            aligned_t_remain -= this_work;
            tensor_remain_bytes -= this_bytes;
            tensor_remain_ptr += this_bytes;
            if (tensor_remain_bytes == 0) {
                tidx += 1;
                if (tidx < num_tensors) {
                    tensor_remain_bytes = static_cast<size_t>(args_cpu[tidx * 4 + 1]);
                    aligned_t_remain = align_up<size_t>(tensor_remain_bytes, sizeof(int4));
                    tensor_remain_ptr = reinterpret_cast<const uint8_t*>(args_cpu[tidx * 4]);
                }
            }
        }
    }
    return slot_work;
}

template <typename AddrFn>
static void ag_zero_sm_build_wait_mparam(
    CUstreamBatchMemOpParams* mparam, int count, AddrFn addr, uint64_t value) {
    memset(mparam, 0, sizeof(CUstreamBatchMemOpParams) * static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        mparam[i].operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
        mparam[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
        mparam[i].waitValue.address = addr(i);
        mparam[i].waitValue.value64 = value;
        mparam[i].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
    }
}

template <typename AddrFn>
static void ag_zero_sm_build_write_mparam(
    CUstreamBatchMemOpParams* mparam, int count, AddrFn addr, uint64_t value) {
    memset(mparam, 0, sizeof(CUstreamBatchMemOpParams) * static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        mparam[i].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
        mparam[i].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
        mparam[i].writeValue.address = addr(i);
        mparam[i].writeValue.value64 = value;
        mparam[i].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    }
}

struct AgZeroSmEmit {
    cudaStream_t copy_stream;
    CUstreamBatchMemOpParams* mparam;

    template <class AddrFn>
    CUresult wait_batch(int count, AddrFn addr, uint64_t value) {
        ag_zero_sm_build_wait_mparam(mparam, count, addr, value);
        CUCHECK(cuStreamBatchMemOp(copy_stream, count, mparam, 0));
        return CUDA_SUCCESS;
    }
    CUresult wait_single(CUdeviceptr addr, uint64_t value) {
        CUCHECK(cuStreamWaitValue64(copy_stream, addr, value, CU_STREAM_WAIT_VALUE_GEQ));
        return CUDA_SUCCESS;
    }
    template <class AddrFn>
    CUresult write_batch(int count, AddrFn addr, uint64_t value) {
        ag_zero_sm_build_write_mparam(mparam, count, addr, value);
        CUCHECK(cuStreamBatchMemOp(copy_stream, count, mparam, 0));
        return CUDA_SUCCESS;
    }
    CUresult write_single(CUdeviceptr addr, uint64_t value) {
        CUCHECK(cuStreamWriteValue64(copy_stream, addr, value, CU_STREAM_WRITE_VALUE_DEFAULT));
        return CUDA_SUCCESS;
    }
    CUresult copy(void* dst, const void* src, size_t bytes) {
        CUDACHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, copy_stream));
        return CUDA_SUCCESS;
    }
};

struct AgZeroSmPatch {
    CUgraphExec exec;
    const std::vector<CUgraphNode>* copy_nodes;
    size_t copy_idx;
    CUcontext ctx;
    CUstreamBatchMemOpParams* mparam;

    CUresult set_batch(int count) {
        if (copy_idx >= copy_nodes->size()) return CUDA_ERROR_INVALID_VALUE;
        CUDA_BATCH_MEM_OP_NODE_PARAMS p = {ctx, static_cast<unsigned>(count), mparam, 0};
        return cuGraphExecBatchMemOpNodeSetParams(exec, (*copy_nodes)[copy_idx++], &p);
    }
    template <class AddrFn>
    CUresult wait_batch(int count, AddrFn addr, uint64_t value) {
        ag_zero_sm_build_wait_mparam(mparam, count, addr, value);
        return set_batch(count);
    }
    CUresult wait_single(CUdeviceptr addr, uint64_t value) {
        ag_zero_sm_build_wait_mparam(mparam, 1, [&](int) { return addr; }, value);
        return set_batch(1);
    }
    template <class AddrFn>
    CUresult write_batch(int count, AddrFn addr, uint64_t value) {
        ag_zero_sm_build_write_mparam(mparam, count, addr, value);
        return set_batch(count);
    }
    CUresult write_single(CUdeviceptr addr, uint64_t value) {
        ag_zero_sm_build_write_mparam(mparam, 1, [&](int) { return addr; }, value);
        return set_batch(1);
    }
    CUresult copy(void* dst, const void* src, size_t bytes) {
        if (copy_idx >= copy_nodes->size()) return CUDA_ERROR_INVALID_VALUE;
        CUDA_MEMCPY3D p;
        memset(&p, 0, sizeof(p));
        p.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        p.srcDevice = reinterpret_cast<CUdeviceptr>(src);
        p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        p.dstDevice = reinterpret_cast<CUdeviceptr>(dst);
        p.WidthInBytes = bytes;
        p.Height = 1;
        p.Depth = 1;
        return cuGraphExecMemcpyNodeSetParams(exec, (*copy_nodes)[copy_idx++], &p, ctx);
    }
};

template <class B>
static CUresult ag_zero_sm_walk_host_sync(
    B& b, mem_layout& layout, ZeroSmHostCord* host_cord,
    size_t base_slot, int send_times, int num_local_ranks) {
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    for (int st = 0; st < send_times; ++st) {
        const uint64_t val = base_slot + static_cast<size_t>(st) + 1;
        CUresult r = b.wait_batch(num_local_ranks, [&](int i) { return D(layout.c2_done_r(i)); }, val);
        if (r != CUDA_SUCCESS) return r;
        r = b.write_single(static_cast<CUdeviceptr>(host_cord->dev_ag_c2_all_done()), val);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

template <class B>
static CUresult ag_zero_sm_walk_ack_relay(
    B& b, mem_layout& layout, ZeroSmHostCord* host_cord,
    size_t base_slot, int send_times, int num_local_ranks) {
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    for (int st = 0; st < send_times; ++st) {
        const uint64_t val = base_slot + static_cast<size_t>(st) + 1;
        CUresult r = b.wait_batch(num_local_ranks, [&](int i) { return D(layout.c3_done_r(i)); }, val);
        if (r != CUDA_SUCCESS) return r;
        r = b.write_single(static_cast<CUdeviceptr>(host_cord->dev_ag_c3_all_done()), val);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

template <class B>
static CUresult ag_zero_sm_walk_recv_relay(
    B& b, mem_layout& layout, ZeroSmHostCord* host_cord,
    size_t base_slot, int send_times, int node_id, int local_rank, int num_nodes) {
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    const int n_remote = num_nodes - 1;
    for (int st = 0; st < send_times; ++st) {
        const uint64_t val = base_slot + static_cast<size_t>(st) + 1;
        CUresult r = b.wait_batch(
            n_remote,
            [&](int idx) {
                const int N = (idx < node_id) ? idx : (idx + 1);
                return static_cast<CUdeviceptr>(host_cord->dev_ag_c3_ready(N));
            },
            val);
        if (r != CUDA_SUCCESS) return r;
        r = b.write_single(D(layout.c3_ready_rw(local_rank)), val);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

template <class B>
static CUresult ag_zero_sm_walk_schedule(
    B& b, uint64_t* args_cpu, int num_tensors,
    int unroll, int nvl_ring, int rdma_ring, size_t base_slot, int send_times,
    int rank, int num_local_ranks, int num_ranks, void** p2p_ptrs, void* peer_scratch,
    ZeroSmHostCord* host_cord) {

    const size_t slot_bytes = ag_zero_sm_slot_bytes(unroll);
    const int local_rank = rank % num_local_ranks;
    const int node_id = rank / num_local_ranks;
    const int num_nodes = num_ranks / num_local_ranks;
    const bool is_single_node = (num_local_ranks == num_ranks);
    const bool use_host_cord = (host_cord != nullptr) && !is_single_node;
    mem_layout layout(p2p_ptrs, nvl_ring, rdma_ring, slot_bytes, rank, num_local_ranks, num_ranks);

    std::vector<size_t> tensor_sizes(num_tensors);
    std::vector<void*> tensor_output_ptrs(num_tensors);
    for (int i = 0; i < num_tensors; ++i) {
        tensor_sizes[i] = static_cast<size_t>(args_cpu[i * 4 + 1]);
        tensor_output_ptrs[i] = reinterpret_cast<void*>(args_cpu[i * 4 + 2]);
    }
    auto slot_work = ag_zero_sm_pack_slot_work(args_cpu, num_tensors, slot_bytes, send_times, tensor_sizes);
    auto out_ptr = [&](int src_rank, int tensor_idx, size_t offset_in_tensor) {
        return reinterpret_cast<uint8_t*>(tensor_output_ptrs[tensor_idx])
             + static_cast<size_t>(src_rank) * tensor_sizes[tensor_idx] + offset_in_tensor;
    };
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };

    auto do_c1c2 = [&](int st, size_t gslot) -> CUresult {
        CUresult r;
        const uint64_t wait_value = (gslot >= static_cast<size_t>(nvl_ring))
            ? (gslot + 1 - static_cast<size_t>(nvl_ring)) : 0;
        if (is_single_node) {
            r = b.wait_batch(num_local_ranks, [&](int i) { return D(layout.c2_done_r(i)); }, wait_value);
        } else if (use_host_cord) {
            r = b.wait_single(static_cast<CUdeviceptr>(host_cord->dev_ag_c1_ready()), wait_value);
        } else {
            r = b.wait_single(D(layout.c1_ready_rw()), wait_value);
        }
        if (r != CUDA_SUCCESS) return r;
        for (const auto& w : slot_work[st]) {
            const void* src = w.input_ptr;
            if (peer_scratch) {
                r = b.copy(peer_scratch, src, w.bytes);
                if (r != CUDA_SUCCESS) return r;
                src = peer_scratch;
            }
            r = b.copy(layout.local_rdma_send_ptr<uint8_t>(gslot) + w.slot_offset, src, w.bytes);
            if (r != CUDA_SUCCESS) return r;
            r = b.copy(out_ptr(rank, w.tensor_idx, w.offset_in_tensor), src, w.bytes);
            if (r != CUDA_SUCCESS) return r;
        }
        if (use_host_cord && num_local_ranks == 1) {
            return b.write_batch(
                2,
                [&](int idx) {
                    return static_cast<CUdeviceptr>(
                        idx == 0 ? host_cord->dev_ag_c1_done() : host_cord->dev_ag_c2_all_done());
                },
                gslot + 1);
        }
        if (use_host_cord) {
            r = b.write_batch(
                2,
                [&](int idx) {
                    return idx == 0 ? D(layout.c1_done_rw(local_rank))
                                    : static_cast<CUdeviceptr>(host_cord->dev_ag_c1_done());
                },
                gslot + 1);
        } else {
            r = b.write_single(D(layout.c1_done_rw(local_rank)), gslot + 1);
        }
        if (r != CUDA_SUCCESS) return r;

        r = b.wait_batch(num_local_ranks, [&](int i) { return D(layout.c2_ready_r(i)); }, gslot + 1);
        if (r != CUDA_SUCCESS) return r;
        for (const auto& w : slot_work[st]) {
            for (int peer_iter = 0; peer_iter < num_local_ranks; ++peer_iter) {
                int peer = (peer_iter + local_rank) % num_local_ranks;
                if (peer == local_rank) continue;
                int target_rank = node_id * num_local_ranks + peer;
                r = b.copy(out_ptr(target_rank, w.tensor_idx, w.offset_in_tensor),
                           layout.peer_rdma_send_ptr<uint8_t>(peer, gslot) + w.slot_offset, w.bytes);
                if (r != CUDA_SUCCESS) return r;
            }
        }
        return b.write_batch(num_local_ranks, [&](int i) { return D(layout.c2_done_w(i)); }, gslot + 1);
    };

    auto do_c3 = [&](int st, size_t gslot) -> CUresult {
        CUresult r;
        if (use_host_cord && num_local_ranks == 1) {
            const int n_remote = num_nodes - 1;
            r = b.wait_batch(
                n_remote,
                [&](int idx) {
                    const int N = (idx < node_id) ? idx : (idx + 1);
                    return static_cast<CUdeviceptr>(host_cord->dev_ag_c3_ready(N));
                },
                gslot + 1);
        } else {
            r = b.wait_batch(num_local_ranks, [&](int i) { return D(layout.c3_ready_rw(i)); }, gslot + 1);
        }
        if (r != CUDA_SUCCESS) return r;
        for (const auto& w : slot_work[st]) {
            for (int peer_iter = 0; peer_iter < num_local_ranks; ++peer_iter) {
                int peer = (peer_iter + local_rank) % num_local_ranks;
                for (int node = 0; node < num_nodes; ++node) {
                    if (node == node_id) continue;
                    int target_rank = node * num_local_ranks + peer;
                    const void* src = layout.peer_rdma_recv_ptr<uint8_t>(node, peer, gslot) + w.slot_offset;
                    if (peer_scratch && peer == local_rank) {
                        r = b.copy(peer_scratch, src, w.bytes);
                        if (r != CUDA_SUCCESS) return r;
                        src = peer_scratch;
                    }
                    r = b.copy(out_ptr(target_rank, w.tensor_idx, w.offset_in_tensor), src, w.bytes);
                    if (r != CUDA_SUCCESS) return r;
                }
            }
        }
        if (use_host_cord && num_local_ranks == 1) {
            return b.write_single(static_cast<CUdeviceptr>(host_cord->dev_ag_c3_all_done()), gslot + 1);
        }
        return b.write_batch(num_local_ranks, [&](int i) { return D(layout.c3_done_w(i)); }, gslot + 1);
    };

    const int c3_lag = is_single_node ? 0 : std::min(send_times, nvl_ring) - 1;
    for (int st = 0; st < send_times; ++st) {
        CUresult r = do_c1c2(st, base_slot + static_cast<size_t>(st));
        if (r != CUDA_SUCCESS) return r;
        if (!is_single_node && st >= c3_lag) {
            int c3_st = st - c3_lag;
            r = do_c3(c3_st, base_slot + static_cast<size_t>(c3_st));
            if (r != CUDA_SUCCESS) return r;
        }
    }
    if (!is_single_node) {
        for (int c3_st = send_times - c3_lag; c3_st < send_times; ++c3_st) {
            CUresult r = do_c3(c3_st, base_slot + static_cast<size_t>(c3_st));
            if (r != CUDA_SUCCESS) return r;
        }
    }
    return CUDA_SUCCESS;
}

static void execute_ag_zero_sm_core(
    uint64_t* args_cpu, int num_tensors,
    ncclWindow_t gin_win, void* peer_scratch, void* signal_buffer, void** p2p_ptrs,
    int unroll, int nvl_ring, int rdma_ring, size_t base_slot, int send_times,
    int capture_round_n, int rank, int num_local_ranks, int num_ranks,
    CUstreamBatchMemOpParams* mparam, ncclDevComm dev_comm,
    cudaStream_t stream, cudaStream_t copy_stream, bool launch_cord_kernel, bool use_ring,
    ZeroSmHostCord* host_cord, cudaStream_t host_sync_stream,
    cudaStream_t ack_relay_stream, cudaStream_t recv_relay_stream) {

    const bool is_single_node = (num_local_ranks == num_ranks);
    const bool use_host_cord = (host_cord != nullptr) && !is_single_node;

    if (launch_cord_kernel && !is_single_node) {
        if (use_host_cord) {
            const size_t slot_bytes = ag_zero_sm_slot_bytes(unroll);
            host_cord->enqueue_ag_op(AgHostOp{base_slot, send_times, slot_bytes, use_ring});
            if (num_local_ranks > 1) {
                mem_layout layout(p2p_ptrs, nvl_ring, rdma_ring, slot_bytes, rank, num_local_ranks, num_ranks);
                const int local_rank = rank % num_local_ranks;
                const int node_id = rank / num_local_ranks;
                const int num_nodes = num_ranks / num_local_ranks;
                AgZeroSmEmit emit_sync{host_sync_stream, mparam};
                (void)ag_zero_sm_walk_host_sync(emit_sync, layout, host_cord, base_slot, send_times, num_local_ranks);
                AgZeroSmEmit emit_ack{ack_relay_stream, mparam};
                (void)ag_zero_sm_walk_ack_relay(emit_ack, layout, host_cord, base_slot, send_times, num_local_ranks);
                AgZeroSmEmit emit_recv{recv_relay_stream, mparam};
                (void)ag_zero_sm_walk_recv_relay(emit_recv, layout, host_cord, base_slot, send_times, node_id, local_rank, num_nodes);
            }
        } else {
            const auto cord_kernel = compile_ag_zero_sm_cord_kernel();
            launch_ag_zero_sm_cord_kernel(
                cord_kernel, stream, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring,
                base_slot, send_times, capture_round_n, rank, num_local_ranks, num_ranks,
                dev_comm, use_ring);
        }
    }

    AgZeroSmEmit backend{copy_stream, mparam};
    (void)ag_zero_sm_walk_schedule(
        backend, args_cpu, num_tensors, unroll, nvl_ring, rdma_ring,
        base_slot, send_times, rank, num_local_ranks, num_ranks, p2p_ptrs, peer_scratch,
        host_cord);
}

static CUresult update_ag_zero_sm_exec(
    uint64_t* args_cpu, int num_tensors,
    void* peer_scratch, void* signal_buffer, void** p2p_ptrs, int unroll, int nvl_ring,
    int rdma_ring, size_t base_slot, int send_times, int capture_round_n,
    int rank, int num_local_ranks, int num_ranks,
    ncclWindow_t gin_win, ncclDevComm dev_comm, bool use_ring,
    AGZeroSmGraphCache* cache, CUcontext ctx,
    CUstreamBatchMemOpParams* mparam, ZeroSmHostCord* host_cord) {

    const bool is_single_node = (num_local_ranks == num_ranks);
    const bool use_host_cord = (host_cord != nullptr) && !is_single_node;

    if (!is_single_node && !use_host_cord && cache->cord_exec) {
        CUDA_KERNEL_NODE_PARAMS kp;
        CUresult r = cuGraphKernelNodeGetParams(cache->cord_node, &kp);
        if (r != CUDA_SUCCESS) return r;
        ncclWindow_t l_gin_win = gin_win;
        void* l_signal_buffer = signal_buffer;
        int l_unroll = unroll;
        int l_nvl_ring = nvl_ring;
        int l_rdma_ring = rdma_ring;
        size_t l_current_slot = base_slot;
        size_t l_work_slots = static_cast<size_t>(send_times);
        int l_round_n = capture_round_n;
        int l_rank = rank;
        int l_num_local_ranks = num_local_ranks;
        int l_num_ranks = num_ranks;
        ncclDevComm l_dev_comm = dev_comm;
        int l_use_ring = use_ring ? 1 : 0;
        void* args[] = {
            &l_gin_win, &l_signal_buffer, &l_unroll, &l_nvl_ring, &l_rdma_ring,
            &l_current_slot, &l_work_slots, &l_round_n, &l_rank,
            &l_num_local_ranks, &l_num_ranks, &l_dev_comm, &l_use_ring,
        };
        kp.kernelParams = args;
        r = cuGraphExecKernelNodeSetParams(cache->cord_exec, cache->cord_node, &kp);
        if (r != CUDA_SUCCESS) return r;
    }

    if (use_host_cord && num_local_ranks > 1) {
        const size_t slot_bytes = ag_zero_sm_slot_bytes(unroll);
        mem_layout layout(p2p_ptrs, nvl_ring, rdma_ring, slot_bytes, rank, num_local_ranks, num_ranks);
        const int local_rank = rank % num_local_ranks;
        const int node_id = rank / num_local_ranks;
        const int num_nodes = num_ranks / num_local_ranks;
        {
            AgZeroSmPatch ps{cache->host_sync_exec, &cache->host_sync_nodes, 0, ctx, mparam};
            CUresult r = ag_zero_sm_walk_host_sync(ps, layout, host_cord, base_slot, send_times, num_local_ranks);
            if (r != CUDA_SUCCESS || ps.copy_idx != cache->host_sync_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
        }
        {
            AgZeroSmPatch pa{cache->ack_relay_exec, &cache->ack_relay_nodes, 0, ctx, mparam};
            CUresult r = ag_zero_sm_walk_ack_relay(pa, layout, host_cord, base_slot, send_times, num_local_ranks);
            if (r != CUDA_SUCCESS || pa.copy_idx != cache->ack_relay_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
        }
        {
            AgZeroSmPatch pr{cache->recv_relay_exec, &cache->recv_relay_nodes, 0, ctx, mparam};
            CUresult r = ag_zero_sm_walk_recv_relay(pr, layout, host_cord, base_slot, send_times, node_id, local_rank, num_nodes);
            if (r != CUDA_SUCCESS || pr.copy_idx != cache->recv_relay_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
        }
    }

    AgZeroSmPatch backend{cache->exec, &cache->copy_nodes, 0, ctx, mparam};
    CUresult r = ag_zero_sm_walk_schedule(
        backend, args_cpu, num_tensors, unroll, nvl_ring, rdma_ring,
        base_slot, send_times, rank, num_local_ranks, num_ranks, p2p_ptrs, peer_scratch,
        host_cord);
    if (r != CUDA_SUCCESS) return r;
    if (backend.copy_idx != cache->copy_nodes.size()) return CUDA_ERROR_INVALID_VALUE;

    return CUDA_SUCCESS;
}

static AGZeroSmGraphCache* capture_ag_zero_sm_graph(
    uint64_t* args_cpu, int num_tensors,
    ncclWindow_t gin_win, void* peer_scratch, void* signal_buffer, void** p2p_ptrs,
    int unroll, int nvl_ring, int rdma_ring, size_t& total_send_slots,
    int capture_round_n, int rank, int num_local_ranks, int num_ranks,
    CUstreamBatchMemOpParams* mparam, ncclDevComm dev_comm,
    cudaStream_t stream, cudaStream_t copy_stream, bool use_ring,
    ZeroSmHostCord* host_cord, cudaStream_t host_sync_stream,
    cudaStream_t ack_relay_stream, cudaStream_t recv_relay_stream) {

    auto cache = std::make_unique<AGZeroSmGraphCache>();
    const bool is_single_node = (num_local_ranks == num_ranks);
    const bool use_host_cord = (host_cord != nullptr) && !is_single_node;
    const int send_times = ag_zero_sm_send_times(args_cpu, num_tensors, unroll);

    if (!is_single_node && !use_host_cord) {
        // Compile the JIT cord kernel BEFORE beginning stream capture so NVCC /
        // cuLibraryLoadData never run while a stream is in capture mode.
        cache->cord_kernel = compile_ag_zero_sm_cord_kernel();

        static thread_local cudaStream_t cap_stream = nullptr;
        if (!cap_stream) {
            CUDACHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        }
        CUDACHECK(cudaGraphCreate(&cache->cord_graph, 0));
        CUDACHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed));
        launch_ag_zero_sm_cord_kernel(
            cache->cord_kernel, cap_stream, gin_win, signal_buffer, unroll,
            nvl_ring, rdma_ring, total_send_slots, send_times, capture_round_n,
            rank, num_local_ranks, num_ranks, dev_comm, use_ring);
        CUDACHECK(cudaStreamEndCapture(cap_stream, &cache->cord_graph));
    }

    if (use_host_cord && num_local_ranks > 1) {
        const size_t slot_bytes = ag_zero_sm_slot_bytes(unroll);
        mem_layout layout(p2p_ptrs, nvl_ring, rdma_ring, slot_bytes, rank, num_local_ranks, num_ranks);
        const int local_rank = rank % num_local_ranks;
        const int node_id = rank / num_local_ranks;
        const int num_nodes = num_ranks / num_local_ranks;

        CUDACHECK(cudaStreamBeginCapture(host_sync_stream, cudaStreamCaptureModeRelaxed));
        {
            AgZeroSmEmit emit_sync{host_sync_stream, mparam};
            (void)ag_zero_sm_walk_host_sync(emit_sync, layout, host_cord, total_send_slots, send_times, num_local_ranks);
        }
        CUDACHECK(cudaStreamEndCapture(host_sync_stream, &cache->host_sync_graph));

        CUDACHECK(cudaStreamBeginCapture(ack_relay_stream, cudaStreamCaptureModeRelaxed));
        {
            AgZeroSmEmit emit_ack{ack_relay_stream, mparam};
            (void)ag_zero_sm_walk_ack_relay(emit_ack, layout, host_cord, total_send_slots, send_times, num_local_ranks);
        }
        CUDACHECK(cudaStreamEndCapture(ack_relay_stream, &cache->ack_relay_graph));

        CUDACHECK(cudaStreamBeginCapture(recv_relay_stream, cudaStreamCaptureModeRelaxed));
        {
            AgZeroSmEmit emit_recv{recv_relay_stream, mparam};
            (void)ag_zero_sm_walk_recv_relay(emit_recv, layout, host_cord, total_send_slots, send_times, node_id, local_rank, num_nodes);
        }
        CUDACHECK(cudaStreamEndCapture(recv_relay_stream, &cache->recv_relay_graph));
    }

    CUDACHECK(cudaGraphCreate(&cache->graph, 0));
    CUDACHECK(cudaStreamBeginCapture(copy_stream, cudaStreamCaptureModeRelaxed));

    execute_ag_zero_sm_core(
        args_cpu, num_tensors, gin_win, peer_scratch, signal_buffer, p2p_ptrs,
        unroll, nvl_ring, rdma_ring, total_send_slots, send_times, capture_round_n,
        rank, num_local_ranks, num_ranks, mparam, dev_comm, stream, copy_stream,
        false /* launch_cord_kernel */, use_ring,
        host_cord, host_sync_stream, ack_relay_stream, recv_relay_stream);

    CUDACHECK(cudaStreamEndCapture(copy_stream, &cache->graph));
    if (cache->graph) {
        CUDACHECK(cudaGraphInstantiate(&cache->exec, cache->graph, nullptr, nullptr, 0));
        size_t n = 0;
        CUCHECK(cuGraphGetNodes(cache->graph, nullptr, &n));
        cache->copy_nodes.resize(n);
        CUCHECK(cuGraphGetNodes(cache->graph, cache->copy_nodes.data(), &n));

        if (!is_single_node && !use_host_cord) {
            CUDACHECK(cudaGraphInstantiate(&cache->cord_exec, cache->cord_graph, nullptr, nullptr, 0));
            size_t cn = 0;
            CUCHECK(cuGraphGetNodes(cache->cord_graph, nullptr, &cn));
            if (cn != 1) return nullptr;
            CUCHECK(cuGraphGetNodes(cache->cord_graph, &cache->cord_node, &cn));
        }
        if (use_host_cord && num_local_ranks > 1) {
            if (!cache->host_sync_graph || !cache->ack_relay_graph || !cache->recv_relay_graph) return nullptr;
            CUDACHECK(cudaGraphInstantiate(&cache->host_sync_exec, cache->host_sync_graph, nullptr, nullptr, 0));
            size_t hn = 0;
            CUCHECK(cuGraphGetNodes(cache->host_sync_graph, nullptr, &hn));
            cache->host_sync_nodes.resize(hn);
            if (hn > 0) CUCHECK(cuGraphGetNodes(cache->host_sync_graph, cache->host_sync_nodes.data(), &hn));

            CUDACHECK(cudaGraphInstantiate(&cache->ack_relay_exec, cache->ack_relay_graph, nullptr, nullptr, 0));
            size_t an = 0;
            CUCHECK(cuGraphGetNodes(cache->ack_relay_graph, nullptr, &an));
            cache->ack_relay_nodes.resize(an);
            if (an > 0) CUCHECK(cuGraphGetNodes(cache->ack_relay_graph, cache->ack_relay_nodes.data(), &an));

            CUDACHECK(cudaGraphInstantiate(&cache->recv_relay_exec, cache->recv_relay_graph, nullptr, nullptr, 0));
            size_t rn = 0;
            CUCHECK(cuGraphGetNodes(cache->recv_relay_graph, nullptr, &rn));
            cache->recv_relay_nodes.resize(rn);
            if (rn > 0) CUCHECK(cuGraphGetNodes(cache->recv_relay_graph, cache->recv_relay_nodes.data(), &rn));
        }
        return cache.release();
    }
    return nullptr;
}

void clear_ag_zero_sm_graph_cache() {
    std::lock_guard<std::mutex> lock(g_ag_zero_sm_graph_cache_mutex);
    g_ag_zero_sm_graph_cache.clear();
}

static void execute_ag_zero_sm_without_graph(
    uint64_t* args_cpu, int num_tensors,
    ncclWindow_t gin_win, void* peer_scratch, void* signal_buffer, void** p2p_ptrs,
    int unroll, int nvl_ring, int rdma_ring, size_t& total_send_slots,
    int capture_round_n, int rank, int num_local_ranks, int num_ranks,
    CUstreamBatchMemOpParams* mparam, ncclDevComm dev_comm,
    cudaStream_t stream, cudaStream_t copy_stream, bool use_ring,
    ZeroSmHostCord* host_cord, cudaStream_t host_sync_stream,
    cudaStream_t ack_relay_stream, cudaStream_t recv_relay_stream) {

    const int send_times = ag_zero_sm_send_times(args_cpu, num_tensors, unroll);

    execute_ag_zero_sm_core(
        args_cpu, num_tensors, gin_win, peer_scratch, signal_buffer, p2p_ptrs,
        unroll, nvl_ring, rdma_ring, total_send_slots, send_times, capture_round_n,
        rank, num_local_ranks, num_ranks, mparam, dev_comm, stream, copy_stream,
        true /* launch_cord_kernel */, use_ring,
        host_cord, host_sync_stream, ack_relay_stream, recv_relay_stream);
    total_send_slots += static_cast<size_t>(send_times);
}

}  // namespace pace
