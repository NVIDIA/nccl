#ifndef PACE_KERNELS_INCLUDE_SG_CUH
#define PACE_KERNELS_INCLUDE_SG_CUH

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#include "device/common.cuh"
#include "collective/sg/tensor_layout.hpp"

namespace pace {

class ZeroSmHostCord;

void clear_sg_zero_sm_graph_cache();

void scattergatherfunc(
    std::vector<TensorLayout> layouts,
    std::vector<TensorLayout> rlayouts,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    void** p2p_ptrs,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t& total_send_slots,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    CUstreamBatchMemOpParams* mparam,
    ncclDevComm dev_comm,
    int num_sms,
    cudaStream_t stream,
    cudaStream_t c1_stream,
    cudaStream_t c2_stream,
    const std::vector<uint64_t>& src_row_strides,
    bool use_graph = false,
    bool force_graph_capture = false,
    int min_graph_nodes = 32,
    void* peer_scratch = nullptr,
    ZeroSmHostCord* host_cord = nullptr,
    cudaStream_t host_sync_stream = nullptr,
    cudaStream_t c2_ack_relay_stream = nullptr);

void scattergather_kernel_func(
    uint64_t* args_host,
    uint64_t* args_dev,
    int num_tensors,
    ncclWindow_t gin_win,
    void* gin_buffer,
    void* signal_buffer,
    uint64_t* debug_buf,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    int num_sms,
    cudaStream_t stream,
    int scatter_dim,
    int kernel_backend = 0,
    uint64_t in_D_bytes = 0);

}  // namespace pace

#endif
