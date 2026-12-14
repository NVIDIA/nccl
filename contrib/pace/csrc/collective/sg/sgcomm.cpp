
#include <cassert>
#include <cstddef>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDADataType.h>
#include <c10/cuda/CUDAGuard.h>
#include <nccl.h>
#include <optional>
#include <pybind11/functional.h>
#include <torch/python.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>
#include "runtime/gincomm.hpp"
#include "util/error.hpp"
#include "collective/sg/sg.cuh"
#include "device/configs.cuh"
#include "util/math.hpp"
#include "services/event.hpp"
#include <unistd.h>
#include <fcntl.h>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
#include "collective/sg/tensor_layout.hpp"

// Signal buffer layout for SG kernel args:
// [p2p_ptrs area: num_local_ranks * sizeof(void*)] - existing
// [signal slots area] - existing
// [SG kernel args area: at offset SG_ARGS_OFFSET]
//   - in_args: SG_MAX_TENSORS * 4 * sizeof(uint64_t)
//   - out_args: SG_MAX_TENSORS * 4 * sizeof(uint64_t)
//   - p2p_ptrs_dev: NUM_MAX_NVL_PEERS * sizeof(void*)
#define SG_ARGS_OFFSET (512 * 1024)  // 512KB offset into signal buffer for SG args

namespace pace {

SGComm::SGComm(int rank, int num_ranks, int num_local_ranks, int unroll, int nvl_ring, int rdma_ring, int num_sms, std::vector<int> topo_key, bool use_graph, bool force_graph_capture, int min_graph_nodes, bool d2d_over_p2p, int kernel_backend, int p2p_domain_size, int zero_sm_rdma_backend): comm(rank, num_ranks, num_local_ranks, unroll, nvl_ring, rdma_ring, num_sms, std::move(topo_key), true, kernel_backend, p2p_domain_size), use_graph(use_graph), force_graph_capture(force_graph_capture), min_graph_nodes(min_graph_nodes), d2d_over_p2p(d2d_over_p2p) {
    comm.transport.zero_sm_rdma_backend_req = static_cast<ZeroSmRdmaBackend>(zero_sm_rdma_backend);
    // Defer buffer/gin_sigs sizing to post_connect_fn (see AGComm rationale).
    comm.post_connect_fn = [this, unroll, nvl_ring, rdma_ring, num_sms, d2d_over_p2p]() {
        const int num_nodes = comm.topo.num_ranks / comm.topo.nvl_local_ranks;
        // R = max(nvl_ring, rdma_ring) is the actual ring depth used by the
        // push-based SG p2p protocol (slot % R). The send_area must be sized
        // for R slots, not nvl_ring, otherwise rdma_ring > nvl_ring would
        // overflow the send buffer.
        const int R = std::max(1, std::max(nvl_ring, rdma_ring));
        if (comm.launch.nvl_ring == 0 && comm.launch.rdma_ring == 0) {
            comm.launch.rdma_ring = R;
        }
        const size_t slot_bytes = sizeof(float4) * GIN_CTA_THREADS * unroll * std::max(num_sms, 1);
        const size_t batch_slot_bytes = slot_bytes * comm.topo.nvl_local_ranks;
        const size_t send_area = batch_slot_bytes * R * num_nodes;
        const size_t recv_area = (num_nodes == 1) ? 0 : batch_slot_bytes * R * num_nodes;
        comm.buffer.buffer_bytes = send_area + recv_area;
        if (num_sms == 0) {
            comm.transport.host_cord_mode = ZeroSmHostCordMode::SG;
            comm.transport.host_cord_slot_bytes = slot_bytes;
        }
        if (num_sms == 0 && d2d_over_p2p) {
            if (comm.topo.nvl_local_ranks > 1) {
                comm.buffer.scratch_bytes = slot_bytes;
            } else if (comm.topo.rank == 0) {
                printf("[rank %d]: SGComm disabling d2d_over_p2p because effective p2p_domain_size=%d (no local P2P peer)\n",
                       comm.topo.rank, comm.topo.nvl_local_ranks);
            }
        }
        comm.transport.gin_sigs = num_nodes * 2 * std::max(1, num_sms);
        comm.transport.gin_qps = std::max(GIN_QPS, num_sms);

        const size_t nlr = static_cast<size_t>(comm.topo.nvl_local_ranks);
        const size_t nn = static_cast<size_t>(num_nodes);
        if (num_sms > 0) {
            const size_t sms = static_cast<size_t>(num_sms);
            const size_t p2p_bytes = align_up(nlr * sizeof(void*), static_cast<size_t>(128));
            const size_t sig_base_off = (p2p_bytes > 1024) ? p2p_bytes : 1024;
            const size_t sig_u64s =
                2 * nlr * sms + sms + 2 * sms * nn * nlr + 2 * sms * nn;
            const size_t sig_used_bytes = sig_base_off + sig_u64s * sizeof(uint64_t);
            HOST_ASSERT(sig_used_bytes <= SIGNAL_BYTES);
        } else {
            const size_t sig_used_bytes =
                nlr * sizeof(void*) + (2 * nn * nlr + 2 * nn) * sizeof(uint64_t);
            HOST_ASSERT(sig_used_bytes <= SIGNAL_BYTES);
        }
    };
}

SGComm::~SGComm() {
    clear_sg_zero_sm_graph_cache();
}

std::tuple<std::vector<torch::Tensor>, std::optional<EventHandle>> SGComm::ScatterGather(const std::vector<torch::Tensor>& src, const int scatter_dim, const int gather_dim, std::optional<EventHandle>& previous_event, const bool async, const std::optional<std::vector<torch::Tensor>>& out) {
    // Serializes the host-side critical section (args buffer fill, mparam
    // upload, kernel launch). pybind releases the GIL for this call, so absent
    // this lock two Python threads sharing one SGComm would race on
    // args_host_buffer and mparam.
    std::lock_guard<std::mutex> guard(lock);
    const int num_tensors = src.size();
    std::optional<EventHandle> event;
    std::vector<TensorLayout> layouts(num_tensors), rlayouts(num_tensors);
    HOST_ASSERT(num_tensors <= kMaxArgs);
    constexpr int64_t numel_align = 8; // float4 alignment for kernel output
    auto compute_stream = at::cuda::getCurrentCUDAStream();
    const bool use_kernel = (comm.launch.num_sms > 0);
    auto launch_stream = (use_kernel && !async && !previous_event.has_value())
        ? compute_stream
        : comm.launch.kstream;
    int capture_round_n = comm.buffer.round_n;
    comm.buffer.round_n += 1;
    if (launch_stream != compute_stream) {
        if (previous_event.has_value()) {
            stream_wait(launch_stream, previous_event.value());
        } else {
            stream_wait(launch_stream, compute_stream);
        }
    }
    comm.SerializeCrossStream(launch_stream);
    std::vector<torch::Tensor> results(num_tensors);
    size_t total_chunk_bytes = 0;
    // Create host tensor for args (to keep reference and prevent early release)
    // Format: [in_args + out_args interleaved: (in_ptr, in_X, in_Y, in_Z, out_ptr, out_X, out_Y, out_Z) * num_tensors]
    uint64_t *args_host = comm.launch.args_host_buffer;
    size_t size2 = 0, esize = 0;
    if (out.has_value()) {
        HOST_ASSERT(static_cast<int>(out->size()) == num_tensors);
    }
    // Adopt a caller-provided out[i] (validated against the computed result
    // shape/dtype/alignment) or allocate a fresh result tensor.
    auto alloc_or_adopt = [&](int i, std::initializer_list<int64_t> out_shape) -> torch::Tensor {
        if (!out.has_value()) {
            return torch::empty(out_shape, dtype(src[i].scalar_type()).device(torch::kCUDA));
        }
        const torch::Tensor& o = (*out)[i];
        HOST_ASSERT(o.device().is_cuda() && o.is_contiguous());
        HOST_ASSERT(o.scalar_type() == src[i].scalar_type());
        HOST_ASSERT(o.sizes() == torch::IntArrayRef(out_shape));
        HOST_ASSERT((reinterpret_cast<int64_t>(o.data_ptr()) % sizeof(int4)) == 0);
        return o;
    };
    std::vector<torch::Tensor> src_eff(num_tensors);
    for (int i = 0; i < num_tensors; ++i) {
        HOST_ASSERT(src[i].dim() == 3);
        if (size2 == 0) {
            size2 = src[i].size(2);
            esize = src[i].element_size();
            HOST_ASSERT((size2 * esize) % sizeof(float4) == 0);
        } else {
            HOST_ASSERT(src[i].size(2) == size2);
            HOST_ASSERT(src[i].element_size() == esize);
        }
        // General 3D (S, H, D) strided contract: innermost D is contiguous and
        // 16B-aligned; both stride(0) and stride(1) are non-negative (strictly
        // positive when the corresponding extent > 1) and 16B-aligned; data_ptr
        // is 16B-aligned. Covers contiguous, strided-S, strided-H, strided-S+H,
        // and transposed (H, S, D).transpose(0, 1) views.
        HOST_ASSERT(src[i].stride(2) == 1);
        HOST_ASSERT(src[i].stride(1) >= 0 && (src[i].size(1) <= 1 || src[i].stride(1) > 0));
        HOST_ASSERT((src[i].stride(1) * esize) % sizeof(float4) == 0);
        HOST_ASSERT(src[i].stride(0) >= 0 && (src[i].size(0) <= 1 || src[i].stride(0) > 0));
        HOST_ASSERT((src[i].stride(0) * esize) % sizeof(float4) == 0);
        HOST_ASSERT((reinterpret_cast<uintptr_t>(src[i].data_ptr()) % sizeof(float4)) == 0);

        const bool zero_sm_strided_s_ok =
            (src[i].stride(1) == src[i].size(2)) &&
            (src[i].stride(0) >= src[i].size(1) * src[i].size(2));
        if (comm.launch.num_sms == 0 && !zero_sm_strided_s_ok) {
            c10::cuda::CUDAStreamGuard stream_guard(launch_stream);
            src_eff[i] = src[i].contiguous();
            src_eff[i].record_stream(launch_stream);
            src_eff[i].record_stream(comm.launch.c1_stream);
        } else {
            src_eff[i] = src[i];
        }

        std::vector<size_t> shape(4);
        if (scatter_dim == 0) {
            shape[0] = uint64_t(comm.topo.num_ranks);
            shape[1] = uint64_t(src_eff[i].size(0) / comm.topo.num_ranks);
            shape[2] = uint64_t(src_eff[i].size(1));
            shape[3] = uint64_t(src_eff[i].size(2));
            results[i] = alloc_or_adopt(i, {src_eff[i].size(0) / comm.topo.num_ranks, src_eff[i].size(1) * comm.topo.num_ranks, src_eff[i].size(2)});
            rlayouts[i] = TensorLayout(results[i].data_ptr(), {uint64_t(src_eff[i].size(0) / comm.topo.num_ranks), uint64_t(comm.topo.num_ranks), uint64_t(src_eff[i].size(1)), uint64_t(src_eff[i].size(2))}, results[i].element_size(), gather_dim);
        } else {
            shape[0] = uint64_t(src_eff[i].size(0));
            shape[1] = uint64_t(comm.topo.num_ranks);
            shape[2] = uint64_t(src_eff[i].size(1) / comm.topo.num_ranks);
            shape[3] = uint64_t(src_eff[i].size(2));
            results[i] = alloc_or_adopt(i, {src_eff[i].size(0) * comm.topo.num_ranks, src_eff[i].size(1) / comm.topo.num_ranks, src_eff[i].size(2)});
            rlayouts[i] = TensorLayout(results[i].data_ptr(), {uint64_t(comm.topo.num_ranks), uint64_t(src_eff[i].size(0)), uint64_t(src_eff[i].size(1) / comm.topo.num_ranks), uint64_t(src_eff[i].size(2))}, results[i].element_size(), gather_dim);
        }
        layouts[i] = TensorLayout(src_eff[i].data_ptr(), shape, src_eff[i].element_size(), scatter_dim);
        // Calculate total chunk bytes for kernel version
        total_chunk_bytes += align_up(layouts[i].get_total_bytes() / comm.topo.num_ranks, sizeof(int4));
    }
    // Fill in args data: interleaved [in_ptr, in_X, in_stride_s, in_Z, out_ptr, out_X, in_stride_h, out_Z] per tensor
    for (int i = 0; i < num_tensors; ++i) {
        // Input: [base_ptr, X, in_stride_s_bytes, Z (in bytes)].
        // Output slot +6 (formerly redundant out_Y == num_ranks) carries
        // per-tensor in_stride_h_bytes = stride(1) * esize.
        args_host[i * 8 + 0] = reinterpret_cast<uint64_t>(layouts[i].get_base_ptr());
        args_host[i * 8 + 1] = static_cast<uint64_t>(layouts[i].get_X());
        args_host[i * 8 + 2] = static_cast<uint64_t>(src_eff[i].stride(0)) * esize;
        args_host[i * 8 + 3] = static_cast<uint64_t>(layouts[i].get_Z());

        // Output: [base_ptr, X, in_stride_h_bytes, Z (in bytes)]
        args_host[i * 8 + 4] = reinterpret_cast<uint64_t>(rlayouts[i].get_base_ptr());
        args_host[i * 8 + 5] = static_cast<uint64_t>(rlayouts[i].get_X());
        args_host[i * 8 + 6] = static_cast<uint64_t>(src_eff[i].stride(1)) * esize;
        args_host[i * 8 + 7] = static_cast<uint64_t>(rlayouts[i].get_Z());
    }
    // Device pointer in signal buffer (at SG_ARGS_OFFSET)
    // p2p_ptrs is already in signal_buffer, no need to copy
    uint64_t *args_dev = comm.launch.args_gpu;

    if (comm.launch.num_sms > 0) {
        // Copy args to device (single memcpy for both in and out args)
        const auto u64s = num_tensors * 8;
        comm.FillArgs(u64s);
        CUCHECK(cuStreamBatchMemOp(launch_stream, u64s, comm.launch.mparam, 0));
    }
    if (use_kernel) {
        scattergather_kernel_func(
            args_host, args_dev, num_tensors,
            comm.buffer.gin_win, comm.buffer.data_buffer, comm.buffer.signal_buffer, nullptr,
            comm.launch.unroll, comm.launch.nvl_ring, comm.launch.rdma_ring, capture_round_n,
            comm.topo.rank, comm.topo.nvl_local_ranks, comm.topo.num_ranks,
            comm.transport.dev_comm, comm.launch.num_sms > 0 ? comm.launch.num_sms : 16, launch_stream,
            scatter_dim, comm.launch.kernel_backend, static_cast<uint64_t>(size2 * esize));
    } else {
        void* peer_scratch = nullptr;
        if (comm.buffer.scratch_bytes != 0 && comm.topo.nvl_local_ranks > 1) {
            const int next = (comm.topo.rank + 1) % comm.topo.nvl_local_ranks;
            peer_scratch = static_cast<uint8_t*>(comm.buffer.p2p_ptrs[next])
                         + comm.buffer.buffer_bytes + SIGNAL_BYTES;
        }
        stream_wait(comm.launch.c1_stream, launch_stream);
        if (peer_scratch == nullptr) {
            stream_wait(comm.launch.c2_stream, launch_stream);
        }
        std::vector<uint64_t> src_row_strides(num_tensors);
        for (int i = 0; i < num_tensors; ++i) {
            src_row_strides[i] = static_cast<uint64_t>(src_eff[i].stride(0)) * esize;
        }
        scattergatherfunc(
            layouts, rlayouts, comm.buffer.gin_win, comm.buffer.data_buffer,
            comm.buffer.signal_buffer, comm.buffer.p2p_ptrs, comm.launch.unroll,
            comm.launch.nvl_ring, comm.launch.rdma_ring, comm.buffer.send_slots,
            capture_round_n, comm.topo.rank, comm.topo.nvl_local_ranks, comm.topo.num_ranks,
            comm.launch.mparam, comm.transport.dev_comm, comm.launch.num_sms,
            launch_stream, comm.launch.c1_stream, comm.launch.c2_stream, src_row_strides,
            use_graph, force_graph_capture, min_graph_nodes, peer_scratch,
            comm.transport.zero_sm_uses_ib_verbs ? comm.transport.host_cord.get() : nullptr,
            comm.launch.host_sync_stream, comm.launch.c2_ack_relay_stream);
        stream_wait(launch_stream, comm.launch.c1_stream);
        if (peer_scratch == nullptr) {
            stream_wait(launch_stream, comm.launch.c2_stream);
        }
    }
    comm.RecordLaunchStream(launch_stream);
    if (async) {
        event = EventHandle(launch_stream);
    } else if (launch_stream != compute_stream) {
        stream_wait(compute_stream, launch_stream);
    }
    // Return args_cpu to keep reference (prevents early release of pinned memory)
    return {results, event};
}

}
