#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace pace {

class RdmaTransportInterface;

enum class ZeroSmHostCordMode : int {
    None = 0,
    AG = 1,
    SG = 2,
};

struct AgHostOp {
    uint64_t base_slot = 0;
    int send_times = 0;
    size_t slot_bytes = 0;
    bool use_ring = true;
};

struct SgHostOp {
    uint64_t base_slot = 0;
    int send_times = 0;
    size_t last_slot_bytes = 0;
};

struct ZeroSmHostCordConfig {
    ZeroSmHostCordMode mode = ZeroSmHostCordMode::None;
    int rank = 0;
    int num_local_ranks = 1;
    int num_ranks = 1;
    int ring = 1;
    size_t slot_bytes = 0;
    bool ag_use_ring = true;
};

// Dedicated low-latency host progress thread + pinned host-mapped flag memory
// for true 0SM multi-node AG and SG (zero coordinator CUDA kernels).
class ZeroSmHostCord {
public:
    ZeroSmHostCord(const ZeroSmHostCordConfig& cfg, std::shared_ptr<RdmaTransportInterface> transport);
    ~ZeroSmHostCord();

    ZeroSmHostCord(const ZeroSmHostCord&) = delete;
    ZeroSmHostCord& operator=(const ZeroSmHostCord&) = delete;

    // Symmetric one-sided RDMA signal layout per rank:
    //   data_sig(src_node, slot) = src_node * R + (slot % R)             in [0, N*R)
    //   ack_sig(peer_node, slot) = N * R + peer_node * R + (slot % R)    in [N*R, 2*N*R)
    static size_t required_signals(int num_nodes, int ring) {
        const size_t n = static_cast<size_t>(num_nodes > 0 ? num_nodes : 1);
        const size_t r = static_cast<size_t>(ring > 0 ? ring : 1);
        return 2 * n * r;
    }

    static size_t data_signal_idx(int src_node, size_t slot, int ring) {
        const size_t r = static_cast<size_t>(ring > 0 ? ring : 1);
        return static_cast<size_t>(src_node) * r + (slot % r);
    }

    static size_t ack_signal_idx(int peer_node, size_t slot, int num_nodes, int ring) {
        const size_t n = static_cast<size_t>(num_nodes > 0 ? num_nodes : 1);
        const size_t r = static_cast<size_t>(ring > 0 ? ring : 1);
        return n * r + static_cast<size_t>(peer_node) * r + (slot % r);
    }

    // Allocate pinned host-mapped flags (cudaHostAllocMapped) and launch the
    // dedicated background progress thread.
    bool start();

    // Wait until all enqueued ops, sends, relays, and ACKs have completed.
    void drain();

    // Stop the background thread and release pinned host-mapped flags.
    void stop();

    // Lock-free SPSC enqueue called right before launching GPU stream/graph ops.
    void enqueue_ag_op(const AgHostOp& op);
    void enqueue_sg_op(const SgHostOp& op);

    bool has_error() const;
    std::string error_message() const;

    // Device-accessible addresses (for cuStreamWriteValue64 / cuStreamWaitValue64).
    // Returned as uint64_t (compatible with CUdeviceptr without pulling cuda.h here).
    uint64_t dev_ag_c1_done() const;
    uint64_t dev_ag_c2_all_done() const;
    uint64_t dev_ag_c3_all_done() const;
    uint64_t dev_ag_c1_ready() const;
    uint64_t dev_ag_c3_ready(int node) const;

    uint64_t dev_sg_c2_all_got(int node) const;
    uint64_t dev_sg_c3_ack(int node) const;
    uint64_t dev_sg_c2_ack(int node) const;
    uint64_t dev_sg_c3_signal(int node) const;

    // Host pointers to the pinned host-mapped flags (for host tests / diagnostics).
    uint64_t* host_ag_c1_done();
    uint64_t* host_ag_c2_all_done();
    uint64_t* host_ag_c3_all_done();
    uint64_t* host_ag_c1_ready();
    uint64_t* host_ag_c3_ready(int node);

    uint64_t* host_sg_c2_all_got(int node);
    uint64_t* host_sg_c3_ack(int node);
    uint64_t* host_sg_c2_ack(int node);
    uint64_t* host_sg_c3_signal(int node);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace pace
