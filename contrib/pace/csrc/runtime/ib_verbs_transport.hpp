#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef PACE_IB_NO_CUDA_NCCL
#include <cuda_runtime_api.h>
#include <nccl.h>
#endif

namespace pace {

// Pure-C++ one-sided RDMA transport interface (RDMA_WRITE + RDMA_ATOMIC_FETCH_ADD,
// matching NCCL device verbs semantics with zero two-sided ibv_post_recv / recv_cq).
// Consumed by ZeroSmHostCord (AG/SG), and mockable
// in host-only unit tests without CUDA or libibverbs.
class RdmaTransportInterface {
public:
    virtual ~RdmaTransportInterface() = default;

    // Post a plain one-sided RDMA Write (without signal). Used e.g. for
    // sub-chunks preceding a final signaled RDMA Write + Atomic Fetch-Add.
    virtual bool post_rdma_write(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) = 0;

    // Post a one-sided RDMA Write (if bytes > 0) chained in a single doorbell
    // with an RDMA Atomic Fetch-and-Add (+add_val) on remote signal index
    // remote_sig_idx. Guarantees remote data delivery before the atomic lands
    // on the same RC QP. Consumes 2 SQ WRs when bytes > 0, or 1 when bytes == 0.
    virtual bool post_rdma_write_atomic_fa(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        size_t remote_sig_idx,
        uint64_t add_val,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) = 0;

    // Post a standalone one-sided RDMA Atomic Fetch-and-Add (+add_val) on
    // remote signal index remote_sig_idx (used for low-latency ACKs / signals).
    virtual bool post_atomic_fa(
        int peer_idx,
        size_t remote_sig_idx,
        uint64_t add_val,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) = 0;

    // Post a standalone 8-byte inline RDMA Write of `sig_val` to remote host
    // signal slot `remote_sig_idx` (used for single-writer monotonic ACKs where
    // no GPU Data-Direct write precedes the signal). Default fallback calls
    // post_atomic_fa(..., 1) for mock compatibility.
    virtual bool post_signal_inline(
        int peer_idx,
        size_t remote_sig_idx,
        uint64_t sig_val,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) {
        (void)sig_val;
        return post_atomic_fa(peer_idx, remote_sig_idx, 1ULL, wr_id, signaled, qp_hint);
    }

    // Wait-free acquire load of local signal slot sig_idx (updated directly by
    // remote peers' one-sided RDMA Atomic Fetch-and-Add or inline writes).
    virtual uint64_t read_signal(size_t sig_idx) const = 0;

    // Drain up to max_wc send completions, writing user wr_ids into out_wr_ids
    // (out_wr_ids may be nullptr). Returns number of completions polled, or -1 on error.
    virtual int poll_send_cq(uint64_t* out_wr_ids, int max_wc) = 0;

    // Optional GPUDirect RDMA PCIe posted-write flush so received data at
    // gpu_off is guaranteed visible in GPU HBM before waking GPU stream waits.
    virtual void flush_gpu_recv(size_t gpu_off) = 0;

    // Non-blocking pipelined GDR flush: posts a 4-byte loopback RDMA Read on
    // flush_qp tagged with wr_id.
    // Returns 1 if async flush posted, 0 if disabled/done synchronously, -1 if SQ full.
    virtual int post_flush_gpu_recv_async(size_t gpu_off, uint64_t wr_id) {
        (void)wr_id;
        flush_gpu_recv(gpu_off);
        return 0;
    }

    // Non-blocking poll of async flush completions. Returns count of completed wr_ids.
    virtual int poll_flush_cq(uint64_t* out_wr_ids, int max_wc) {
        (void)out_wr_ids;
        (void)max_wc;
        return 0;
    }

    // Number of send WR slots currently available on (peer_idx, qp_hint).
    // Note: post_rdma_write_atomic_fa with bytes > 0 requires >= 2 slots.
    virtual int sq_available(int peer_idx, int qp_hint = 0) const = 0;

    virtual int num_qps_per_peer() const = 0;

    // Optional sysfs NUMA cpulist string for the selected NIC (for thread affinity).
    virtual std::string nic_local_cpulist() const { return ""; }
};

#ifndef PACE_IB_NO_CUDA_NCCL

// Dynamically-loaded libibverbs one-sided GPUDirect RDMA transport (zero
// -libverbs link dependency). Uses RDMA_WRITE + RDMA_ATOMIC_FETCH_ADD with
// strict-ordered pinned host signal MR and ConnectX Data-Direct DMA-BUF GPU MR.
// Reusable across AG/SG rail peers and inter-domain peer meshes.
class IbVerbsTransport final : public RdmaTransportInterface {
public:
    IbVerbsTransport();
    ~IbVerbsTransport() override;

    IbVerbsTransport(const IbVerbsTransport&) = delete;
    IbVerbsTransport& operator=(const IbVerbsTransport&) = delete;

    // Returns true if libibverbs.so.1 can be dlopen'd and at least one IB/RoCE
    // device exists on this host.
    static bool is_available();

    // Select best HCA & active port for cuda_device_id (honoring PACE_IB_HCA /
    // NCCL_IB_HCA, mlx5dv Data-Direct PCIe sysfs affinity, and atomic_cap),
    // open context, and allocate PD.
    bool init_device(int cuda_device_id);

    // Register a GPU memory range for GPUDirect RDMA (Data-Direct DMA-BUF
    // primary, standard DMA-BUF secondary, ibv_reg_mr / nvidia-peermem fallback).
    bool register_gpu_mr(void* ptr, size_t size);

    // Allocate and register a symmetric zero-initialized array of num_signals
    // uint64_t values in pinned mapped host memory (cudaHostAllocMapped) with
    // strict PCIe ordering (NO relaxed ordering) and IBV_ACCESS_REMOTE_ATOMIC.
    // Must be called BEFORE connect_rail_peers() / connect_peers().
    bool allocate_signal_buffer(size_t num_signals);

    // Connect RC QPs to all rail peers (n * nvl_local_ranks + local_rank for
    // n = 0..num_nodes-1, n != node_id). Logical peer_idx == peer_node.
    // Performs collective consensus checks over nccl_comm so all ranks agree.
    bool connect_rail_peers(
        ncclComm_t nccl_comm,
        cudaStream_t stream,
        int my_rank,
        int num_ranks,
        int nvl_local_ranks);

    // Connect RC QPs to an arbitrary list of world ranks (entries == -1 are
    // skipped, preserving logical peer indexing). Exchanges data MR, signal MR,
    // and QP metadata via ncclAllGather over nccl_comm.
    bool connect_peers(
        ncclComm_t nccl_comm,
        cudaStream_t stream,
        int my_rank,
        int num_ranks,
        const std::vector<int>& peer_world_ranks);

    void shutdown();

    bool post_rdma_write(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    bool post_rdma_write_atomic_fa(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        size_t remote_sig_idx,
        uint64_t add_val,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    bool post_atomic_fa(
        int peer_idx,
        size_t remote_sig_idx,
        uint64_t add_val,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    bool post_signal_inline(
        int peer_idx,
        size_t remote_sig_idx,
        uint64_t sig_val,
        uint64_t wr_id,
        bool signaled,
        int qp_hint = 0) override;

    uint64_t read_signal(size_t sig_idx) const override;

    int poll_send_cq(uint64_t* out_wr_ids, int max_wc) override;

    void flush_gpu_recv(size_t gpu_off) override;

    int post_flush_gpu_recv_async(size_t gpu_off, uint64_t wr_id) override;

    int poll_flush_cq(uint64_t* out_wr_ids, int max_wc) override;

    int sq_available(int peer_idx, int qp_hint = 0) const override;

    int num_qps_per_peer() const override;

    std::string nic_local_cpulist() const override;

    uint64_t* local_signal_host_ptr() const;
    uint64_t local_signal_dev_addr() const;
    size_t num_signals() const;

    bool gdr_flush_enabled() const;
    bool used_dmabuf() const;
    bool used_data_direct() const;
    const std::string& hca_name() const;
    int port_num() const;
    const std::string& last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif  // PACE_IB_NO_CUDA_NCCL

}  // namespace pace
