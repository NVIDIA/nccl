#include "runtime/zero_sm_host_cord.hpp"

#include "runtime/ib_verbs_transport.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef PACE_HOST_CORD_NO_CUDA
#include <cuda_runtime.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace pace {

namespace {

constexpr size_t kCacheLine = 64;
constexpr size_t kSpscCapacity = 1024;  // power of 2
constexpr size_t kSlotWindow = 256;     // power of 2

inline size_t align_up_64(size_t n) {
    return (n + kCacheLine - 1) & ~(kCacheLine - 1);
}

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline uint64_t load_acquire_u64(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

inline void store_release_u64(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

enum class SendWrKind : uint64_t {
    Ack = 0,
    AgOwnData = 1,
    AgRelayData = 2,
    SgData = 3,
};

inline uint64_t encode_cord_wr_id(SendWrKind kind, int node, uint64_t slot) {
    return (static_cast<uint64_t>(kind) << 62) |
           ((static_cast<uint64_t>(static_cast<uint32_t>(node)) & 0x3FFFu) << 48) |
           (slot & 0xFFFFFFFFFFFFULL);
}

inline void decode_cord_wr_id(uint64_t wr_id, SendWrKind* kind, int* node, uint64_t* slot) {
    *kind = static_cast<SendWrKind>(wr_id >> 62);
    *node = static_cast<int>((wr_id >> 48) & 0x3FFFu);
    *slot = wr_id & 0xFFFFFFFFFFFFULL;
}

struct ContigTracker {
    uint64_t contig = 0;
    uint64_t mask = 0;
    std::set<uint64_t> overflow;

    bool mark(uint64_t slot) {
        if (slot <= contig) return false;
        const uint64_t diff = slot - contig;
        if (diff <= 64) {
            mask |= (1ULL << (diff - 1));
        } else {
            overflow.insert(slot);
        }
        bool advanced = false;
        while (true) {
            if (mask & 1ULL) {
                ++contig;
                mask >>= 1;
                advanced = true;
                while (!overflow.empty() && *overflow.begin() <= contig + 64) {
                    const uint64_t s = *overflow.begin();
                    overflow.erase(overflow.begin());
                    if (s > contig) {
                        mask |= (1ULL << (s - contig - 1));
                    }
                }
            } else {
                break;
            }
        }
        return advanced;
    }
};

template <typename T, size_t Cap>
class SpscRing {
    static_assert((Cap & (Cap - 1)) == 0, "Cap must be power of two");
    alignas(kCacheLine) std::atomic<size_t> head_{0};
    alignas(kCacheLine) std::atomic<size_t> tail_{0};
    std::array<T, Cap> buf_{};

public:
    bool try_push(const T& item) {
        const size_t t = tail_.load(std::memory_order_relaxed);
        const size_t next = t + 1;
        if (next - head_.load(std::memory_order_acquire) > Cap) {
            return false;
        }
        buf_[t & (Cap - 1)] = item;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) {
        const size_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        out = buf_[h & (Cap - 1)];
        head_.store(h + 1, std::memory_order_release);
        return true;
    }

    bool empty() const {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }
};

struct FlagOffsets {
    size_t ag_c1_done = 0;
    size_t ag_c2_all_done = 0;
    size_t ag_c3_all_done = 0;
    size_t ag_c1_ready = 0;
    size_t ag_c3_ready = 0;
    size_t sg_c2_all_got = 0;
    size_t sg_c3_ack = 0;
    size_t sg_c2_ack = 0;
    size_t sg_c3_signal = 0;
    size_t total_bytes = 0;

    static FlagOffsets compute(int num_nodes) {
        FlagOffsets o;
        size_t off = 0;
        o.ag_c1_done = off;     off += kCacheLine;
        o.ag_c2_all_done = off; off += kCacheLine;
        o.ag_c3_all_done = off; off += kCacheLine;
        o.ag_c1_ready = off;    off += kCacheLine;
        const size_t per_node = align_up_64(static_cast<size_t>(std::max(1, num_nodes)) * sizeof(uint64_t));
        o.ag_c3_ready = off;    off += per_node;
        o.sg_c2_all_got = off;  off += per_node;
        o.sg_c3_ack = off;      off += per_node;
        o.sg_c2_ack = off;      off += per_node;
        o.sg_c3_signal = off;   off += per_node;
        o.total_bytes = off;
        return o;
    }
};

struct AgPendingRelay {
    int orig_node = 0;
    uint64_t slot = 0;
};

#if defined(__linux__)
void maybe_set_worker_affinity(const std::string& nic_cpulist) {
    const char* env_cpu = std::getenv("PACE_HOST_CORD_CPU");
    if (env_cpu != nullptr && env_cpu[0] != '\0') {
        int cpu = std::atoi(env_cpu);
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        return;
    }
    const char* env_aff = std::getenv("PACE_HOST_CORD_AFFINITY");
    if (env_aff != nullptr && std::strcmp(env_aff, "0") == 0) {
        return;
    }
    if (nic_cpulist.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int added = 0;
    std::stringstream ss(nic_cpulist);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        auto dash = tok.find('-');
        if (dash == std::string::npos) {
            int c = std::atoi(tok.c_str());
            if (c >= 0 && c < CPU_SETSIZE) {
                CPU_SET(c, &set);
                ++added;
            }
        } else {
            int lo = std::atoi(tok.substr(0, dash).c_str());
            int hi = std::atoi(tok.substr(dash + 1).c_str());
            for (int c = lo; c <= hi && c < CPU_SETSIZE; ++c) {
                if (c >= 0) {
                    CPU_SET(c, &set);
                    ++added;
                }
            }
        }
    }
    if (added > 0) {
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
}
#endif

}  // namespace

struct ZeroSmHostCord::Impl {
    ZeroSmHostCordConfig cfg;
    std::shared_ptr<RdmaTransportInterface> transport;

    int num_nodes = 1;
    int node_id = 0;
    int local_rank = 0;
    int next_node = 0;
    int prev_node = 0;
    size_t batch_slot_bytes = 0;
    size_t sg_send_area_bytes = 0;

    FlagOffsets offsets;
    uint8_t* host_flags = nullptr;
    uint64_t dev_flags = 0;

    struct TaggedAgOp {
        AgHostOp op{};
        uint64_t seq = 0;
    };
    struct TaggedSgOp {
        SgHostOp op{};
        uint64_t seq = 0;
    };

    SpscRing<TaggedAgOp, kSpscCapacity> ag_queue;
    SpscRing<TaggedSgOp, kSpscCapacity> sg_queue;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> running{false};
    std::atomic<bool> error_flag{false};
    std::atomic<bool> worker_sleeping{false};
    std::atomic<uint64_t> enqueued_seq{0};
    std::atomic<uint64_t> drained_seq{0};
    uint64_t last_popped_seq = 0;
    std::mutex wake_mu;
    std::condition_variable wake_cv;
    std::mutex err_mu;
    std::string error_msg;
    std::thread worker;

    // Shared in-flight send count (owned exclusively by worker thread).
    int inflight_sends = 0;

    // AG state (owned exclusively by worker thread).
    struct AgState {
        uint64_t total_enqueued_slots = 0;
        uint64_t next_own_send_slot = 1;
        uint64_t next_ack_send_slot = 1;
        uint64_t next_c1_ready_slot = 1;
        int bcast_send_next_peer = 0;
        int bcast_ack_next_peer = 0;
        size_t slot_bytes = 0;
        bool use_ring = true;

        std::vector<ContigTracker> data_recv;
        std::vector<ContigTracker> ack_recv;
        std::vector<std::vector<uint64_t>> data_sig_seen;
        std::vector<std::vector<uint64_t>> ack_sig_seen;
        ContigTracker own_send_done;
        ContigTracker all_relays_done;
        std::array<uint32_t, kSlotWindow> own_sends_remaining{};
        std::array<uint32_t, kSlotWindow> relays_done{};
        std::deque<AgPendingRelay> pending_relays;
    } ag;

    // SG state (owned exclusively by worker thread).
    struct SgState {
        uint64_t total_enqueued_slots = 0;
        std::deque<SgHostOp> pending_ops;
        std::vector<uint64_t> next_send;
        std::vector<uint64_t> next_ack_send;
        std::vector<uint64_t> c2_ack_published;
        std::vector<ContigTracker> data_recv;
        std::vector<ContigTracker> ack_recv;
        std::vector<std::vector<uint64_t>> data_sig_seen;
        std::vector<std::vector<uint64_t>> ack_sig_seen;
        std::vector<ContigTracker> send_done;
    } sg;

    Impl(const ZeroSmHostCordConfig& c, std::shared_ptr<RdmaTransportInterface> t)
        : cfg(c), transport(std::move(t)) {
        num_nodes = std::max(1, cfg.num_ranks / std::max(1, cfg.num_local_ranks));
        node_id = cfg.rank / std::max(1, cfg.num_local_ranks);
        local_rank = cfg.rank % std::max(1, cfg.num_local_ranks);
        next_node = (node_id + 1) % num_nodes;
        prev_node = (node_id + num_nodes - 1) % num_nodes;
        batch_slot_bytes = cfg.slot_bytes * static_cast<size_t>(cfg.num_local_ranks);
        sg_send_area_bytes = batch_slot_bytes * static_cast<size_t>(cfg.ring) * static_cast<size_t>(num_nodes);
        offsets = FlagOffsets::compute(num_nodes);

        const size_t R = static_cast<size_t>(std::max(1, cfg.ring));
        ag.slot_bytes = cfg.slot_bytes;
        ag.use_ring = cfg.ag_use_ring;
        ag.data_recv.resize(static_cast<size_t>(num_nodes));
        ag.ack_recv.resize(static_cast<size_t>(num_nodes));
        ag.data_sig_seen.assign(static_cast<size_t>(num_nodes), std::vector<uint64_t>(R, 0));
        ag.ack_sig_seen.assign(static_cast<size_t>(num_nodes), std::vector<uint64_t>(R, 0));

        sg.next_send.assign(static_cast<size_t>(num_nodes), 1);
        sg.next_ack_send.assign(static_cast<size_t>(num_nodes), 1);
        sg.c2_ack_published.assign(static_cast<size_t>(num_nodes), 0);
        sg.data_recv.resize(static_cast<size_t>(num_nodes));
        sg.ack_recv.resize(static_cast<size_t>(num_nodes));
        sg.data_sig_seen.assign(static_cast<size_t>(num_nodes), std::vector<uint64_t>(R, 0));
        sg.ack_sig_seen.assign(static_cast<size_t>(num_nodes), std::vector<uint64_t>(R, 0));
        sg.send_done.resize(static_cast<size_t>(num_nodes));
    }

    size_t data_sig_idx(int src_node, size_t slot_mod_r) const {
        return ZeroSmHostCord::data_signal_idx(src_node, slot_mod_r, cfg.ring);
    }

    size_t ack_sig_idx(int peer_node, size_t slot_mod_r) const {
        return ZeroSmHostCord::ack_signal_idx(peer_node, slot_mod_r, num_nodes, cfg.ring);
    }

    uint64_t* ptr_u64(size_t off, int idx = 0) const {
        return reinterpret_cast<uint64_t*>(host_flags + off) + idx;
    }

    uint64_t dev_u64(size_t off, int idx = 0) const {
        return dev_flags + static_cast<uint64_t>(off) + static_cast<uint64_t>(idx) * sizeof(uint64_t);
    }

    size_t ag_send_offset(uint64_t zero_based_slot) const {
        const size_t R = static_cast<size_t>(cfg.ring);
        return ag.slot_bytes * (R * static_cast<size_t>(node_id) + (zero_based_slot % R));
    }

    size_t ag_recv_offset(int src_node, uint64_t zero_based_slot) const {
        const size_t R = static_cast<size_t>(cfg.ring);
        return ag.slot_bytes * (R * static_cast<size_t>(src_node) + (zero_based_slot % R));
    }

    size_t sg_send_offset(int dst_node, uint64_t zero_based_slot) const {
        const size_t R = static_cast<size_t>(cfg.ring);
        return static_cast<size_t>(dst_node) * R * batch_slot_bytes +
               batch_slot_bytes * (zero_based_slot % R);
    }

    size_t sg_recv_offset(int src_node, uint64_t zero_based_slot) const {
        const size_t R = static_cast<size_t>(cfg.ring);
        return sg_send_area_bytes +
               batch_slot_bytes * (R * static_cast<size_t>(src_node) + (zero_based_slot % R));
    }

    void record_error(const std::string& msg) {
        {
            std::lock_guard<std::mutex> g(err_mu);
            if (error_msg.empty()) error_msg = msg;
        }
        error_flag.store(true, std::memory_order_release);
    }

    bool ag_all_peers_acked(uint64_t slot) const {
        if (ag.use_ring) {
            return ag.ack_recv[next_node].contig >= slot;
        }
        for (int n = 0; n < num_nodes; ++n) {
            if (n == node_id) continue;
            if (ag.ack_recv[n].contig < slot) return false;
        }
        return true;
    }

    bool ag_is_drained() const {
        return ag_queue.empty() &&
               ag.pending_relays.empty() &&
               ag.next_own_send_slot > ag.total_enqueued_slots &&
               ag.next_ack_send_slot > ag.total_enqueued_slots &&
               ag.next_c1_ready_slot > ag.total_enqueued_slots &&
               inflight_sends == 0;
    }

    bool sg_is_drained() const {
        if (!sg_queue.empty() || inflight_sends != 0) return false;
        for (int n = 0; n < num_nodes; ++n) {
            if (n == node_id) continue;
            if (sg.next_send[n] <= sg.total_enqueued_slots) return false;
            if (sg.next_ack_send[n] <= sg.total_enqueued_slots) return false;
            if (sg.c2_ack_published[n] < sg.total_enqueued_slots) return false;
        }
        return true;
    }

    bool step_ag() {
        bool did_work = false;
        const int Q = std::max(1, transport->num_qps_per_peer());
        const uint64_t R = static_cast<uint64_t>(cfg.ring);

        // 1. Pop newly enqueued AG ops.
        TaggedAgOp top{};
        while (ag_queue.try_pop(top)) {
            ag.total_enqueued_slots = top.op.base_slot + static_cast<uint64_t>(top.op.send_times);
            ag.use_ring = top.op.use_ring;
            if (top.op.slot_bytes > 0) ag.slot_bytes = top.op.slot_bytes;
            last_popped_seq = top.seq;
            did_work = true;
        }

        // 2. Poll send CQ.
        uint64_t send_wrs[32];
        int n_send = transport->poll_send_cq(send_wrs, 32);
        if (n_send < 0) {
            record_error("ZeroSmHostCord(AG): poll_send_cq failed");
            return false;
        }
        for (int i = 0; i < n_send; ++i) {
            did_work = true;
            if (inflight_sends > 0) --inflight_sends;
            SendWrKind kind;
            int peer = 0;
            uint64_t slot = 0;
            decode_cord_wr_id(send_wrs[i], &kind, &peer, &slot);
            if (kind == SendWrKind::AgOwnData) {
                uint32_t& rem = ag.own_sends_remaining[slot & (kSlotWindow - 1)];
                if (rem > 0) --rem;
                if (rem == 0) {
                    ag.own_send_done.mark(slot);
                }
            } else if (kind == SendWrKind::AgRelayData) {
                uint32_t& done = ag.relays_done[slot & (kSlotWindow - 1)];
                ++done;
                if (done >= static_cast<uint32_t>(num_nodes - 2)) {
                    done = 0;
                    ag.all_relays_done.mark(slot);
                }
            }
        }

        // 3. Poll one-sided data & ACK signals directly in pinned host memory.
        for (int n = 0; n < num_nodes; ++n) {
            if (n == node_id) continue;
            for (size_t r = 0; r < R; ++r) {
                const uint64_t dval = transport->read_signal(data_sig_idx(n, r));
                while (ag.data_sig_seen[n][r] < dval) {
                    ++ag.data_sig_seen[n][r];
                    const uint64_t round = ag.data_sig_seen[n][r];
                    const uint64_t slot = (round - 1) * R + static_cast<uint64_t>(r) + 1;
                    transport->flush_gpu_recv(ag_recv_offset(n, slot - 1));
                    if (ag.use_ring && n != next_node) {
                        ag.pending_relays.push_back(AgPendingRelay{n, slot});
                    }
                    if (ag.data_recv[n].mark(slot)) {
                        store_release_u64(ptr_u64(offsets.ag_c3_ready, n), ag.data_recv[n].contig);
                    }
                    did_work = true;
                }
                const uint64_t aval = transport->read_signal(ack_sig_idx(n, r));
                while (ag.ack_sig_seen[n][r] < aval) {
                    ++ag.ack_sig_seen[n][r];
                    const uint64_t round = ag.ack_sig_seen[n][r];
                    const uint64_t slot = (round - 1) * R + static_cast<uint64_t>(r) + 1;
                    ag.ack_recv[n].mark(slot);
                    did_work = true;
                }
            }
        }

        const int data_need_wrs = (ag.slot_bytes > 0) ? 2 : 1;

        // 4. Issue pending ring relays.
        if (!ag.pending_relays.empty()) {
            for (auto it = ag.pending_relays.begin(); it != ag.pending_relays.end(); ) {
                const uint64_t s = it->slot;
                const bool ack_ok = (s <= R) || (ag.ack_recv[next_node].contig >= s - R);
                const int qp_hint = static_cast<int>((s - 1) % static_cast<uint64_t>(Q));
                if (ack_ok && transport->sq_available(next_node, qp_hint) >= data_need_wrs) {
                    const size_t off = ag_recv_offset(it->orig_node, s - 1);
                    const size_t sig = data_sig_idx(it->orig_node, static_cast<size_t>((s - 1) % R));
                    const uint64_t wr_id = encode_cord_wr_id(SendWrKind::AgRelayData, it->orig_node, s);
                    if (!transport->post_rdma_write_atomic_fa(
                            next_node, off, off, ag.slot_bytes, sig, 1ULL, wr_id, true, qp_hint)) {
                        record_error("ZeroSmHostCord(AG): post_rdma_write_atomic_fa(relay) failed");
                        return false;
                    }
                    ++inflight_sends;
                    it = ag.pending_relays.erase(it);
                    did_work = true;
                } else {
                    ++it;
                }
            }
        }

        // 5. Issue own RDMA send(s) for next_own_send_slot.
        while (ag.next_own_send_slot <= ag.total_enqueued_slots) {
            const uint64_t s = ag.next_own_send_slot;
            if (load_acquire_u64(ptr_u64(offsets.ag_c1_done)) < s) break;
            if (s > R && !ag_all_peers_acked(s - R)) break;
            if (s - ag.next_c1_ready_slot >= kSlotWindow) break;

            const int qp_hint = static_cast<int>((s - 1) % static_cast<uint64_t>(Q));
            const size_t local_off = ag_send_offset(s - 1);
            const size_t remote_off = ag_recv_offset(node_id, s - 1);
            const size_t sig = data_sig_idx(node_id, static_cast<size_t>((s - 1) % R));

            if (ag.use_ring) {
                if (transport->sq_available(next_node, qp_hint) < data_need_wrs) break;
                ag.own_sends_remaining[s & (kSlotWindow - 1)] = 1;
                const uint64_t wr_id = encode_cord_wr_id(SendWrKind::AgOwnData, next_node, s);
                if (!transport->post_rdma_write_atomic_fa(
                        next_node, local_off, remote_off, ag.slot_bytes, sig, 1ULL, wr_id, true, qp_hint)) {
                    record_error("ZeroSmHostCord(AG): post_rdma_write_atomic_fa(own ring) failed");
                    return false;
                }
                ++inflight_sends;
                ++ag.next_own_send_slot;
                did_work = true;
            } else {
                if (ag.bcast_send_next_peer == 0) {
                    ag.own_sends_remaining[s & (kSlotWindow - 1)] = static_cast<uint32_t>(num_nodes - 1);
                }
                bool stalled = false;
                while (ag.bcast_send_next_peer < num_nodes) {
                    const int dst = ag.bcast_send_next_peer;
                    if (dst == node_id) {
                        ++ag.bcast_send_next_peer;
                        continue;
                    }
                    if (transport->sq_available(dst, qp_hint) < data_need_wrs) {
                        stalled = true;
                        break;
                    }
                    const uint64_t wr_id = encode_cord_wr_id(SendWrKind::AgOwnData, dst, s);
                    if (!transport->post_rdma_write_atomic_fa(
                            dst, local_off, remote_off, ag.slot_bytes, sig, 1ULL, wr_id, true, qp_hint)) {
                        record_error("ZeroSmHostCord(AG): post_rdma_write_atomic_fa(own bcast) failed");
                        return false;
                    }
                    ++inflight_sends;
                    ++ag.bcast_send_next_peer;
                    did_work = true;
                }
                if (stalled) break;
                ag.bcast_send_next_peer = 0;
                ++ag.next_own_send_slot;
            }
        }

        // 6. Send RDMA ACKs when local c3 is done (and relays finished in ring mode).
        while (ag.next_ack_send_slot <= ag.total_enqueued_slots) {
            const uint64_t s = ag.next_ack_send_slot;
            if (load_acquire_u64(ptr_u64(offsets.ag_c3_all_done)) < s) break;
            if (ag.use_ring && num_nodes > 2 && ag.all_relays_done.contig < s) break;

            const int qp_hint = static_cast<int>((s - 1) % static_cast<uint64_t>(Q));
            const size_t sig = ack_sig_idx(node_id, static_cast<size_t>((s - 1) % R));

            if (ag.use_ring) {
                if (transport->sq_available(prev_node, qp_hint) < 1) break;
                const uint64_t wr_id = encode_cord_wr_id(SendWrKind::Ack, prev_node, s);
                if (!transport->post_atomic_fa(prev_node, sig, 1ULL, wr_id, true, qp_hint)) {
                    record_error("ZeroSmHostCord(AG): post_atomic_fa(ring ack) failed");
                    return false;
                }
                ++inflight_sends;
                ++ag.next_ack_send_slot;
                did_work = true;
            } else {
                bool stalled = false;
                while (ag.bcast_ack_next_peer < num_nodes) {
                    const int dst = ag.bcast_ack_next_peer;
                    if (dst == node_id) {
                        ++ag.bcast_ack_next_peer;
                        continue;
                    }
                    if (transport->sq_available(dst, qp_hint) < 1) {
                        stalled = true;
                        break;
                    }
                    const uint64_t wr_id = encode_cord_wr_id(SendWrKind::Ack, dst, s);
                    if (!transport->post_atomic_fa(dst, sig, 1ULL, wr_id, true, qp_hint)) {
                        record_error("ZeroSmHostCord(AG): post_atomic_fa(bcast ack) failed");
                        return false;
                    }
                    ++inflight_sends;
                    ++ag.bcast_ack_next_peer;
                    did_work = true;
                }
                if (stalled) break;
                ag.bcast_ack_next_peer = 0;
                ++ag.next_ack_send_slot;
            }
        }

        // 7. Advance h_c1_ready when local c2 + local own send + remote ACKs are all done.
        while (ag.next_c1_ready_slot <= ag.total_enqueued_slots) {
            const uint64_t t = ag.next_c1_ready_slot;
            if (load_acquire_u64(ptr_u64(offsets.ag_c2_all_done)) < t) break;
            if (ag.own_send_done.contig < t) break;
            if (!ag_all_peers_acked(t)) break;
            store_release_u64(ptr_u64(offsets.ag_c1_ready), t);
            ++ag.next_c1_ready_slot;
            did_work = true;
        }

        return did_work;
    }

    size_t sg_sub_bytes_for_slot(uint64_t slot, bool* is_partial) const {
        for (const auto& op : sg.pending_ops) {
            const uint64_t end_slot = op.base_slot + static_cast<uint64_t>(op.send_times);
            if (slot > op.base_slot && slot <= end_slot) {
                if (slot == end_slot && op.last_slot_bytes > 0 && op.last_slot_bytes < cfg.slot_bytes) {
                    *is_partial = true;
                    return op.last_slot_bytes;
                }
                *is_partial = false;
                return cfg.slot_bytes;
            }
        }
        *is_partial = false;
        return cfg.slot_bytes;
    }

    bool step_sg() {
        bool did_work = false;
        const int Q = std::max(1, transport->num_qps_per_peer());
        const uint64_t R = static_cast<uint64_t>(cfg.ring);

        // 1. Pop newly enqueued SG ops.
        TaggedSgOp top{};
        while (sg_queue.try_pop(top)) {
            sg.pending_ops.push_back(top.op);
            sg.total_enqueued_slots = top.op.base_slot + static_cast<uint64_t>(top.op.send_times);
            last_popped_seq = top.seq;
            did_work = true;
        }

        // 2. Poll send CQ.
        uint64_t send_wrs[32];
        int n_send = transport->poll_send_cq(send_wrs, 32);
        if (n_send < 0) {
            record_error("ZeroSmHostCord(SG): poll_send_cq failed");
            return false;
        }
        for (int i = 0; i < n_send; ++i) {
            did_work = true;
            if (inflight_sends > 0) --inflight_sends;
            SendWrKind kind;
            int dst = 0;
            uint64_t slot = 0;
            decode_cord_wr_id(send_wrs[i], &kind, &dst, &slot);
            if (kind == SendWrKind::SgData && dst >= 0 && dst < num_nodes) {
                sg.send_done[dst].mark(slot);
            }
        }

        // 3. Poll one-sided data & ACK signals directly in pinned host memory.
        for (int peer = 0; peer < num_nodes; ++peer) {
            if (peer == node_id) continue;
            for (size_t r = 0; r < R; ++r) {
                const uint64_t dval = transport->read_signal(data_sig_idx(peer, r));
                while (sg.data_sig_seen[peer][r] < dval) {
                    ++sg.data_sig_seen[peer][r];
                    const uint64_t round = sg.data_sig_seen[peer][r];
                    const uint64_t slot = (round - 1) * R + static_cast<uint64_t>(r) + 1;
                    transport->flush_gpu_recv(sg_recv_offset(peer, slot - 1));
                    if (sg.data_recv[peer].mark(slot)) {
                        store_release_u64(ptr_u64(offsets.sg_c3_signal, peer), sg.data_recv[peer].contig);
                    }
                    did_work = true;
                }
                const uint64_t aval = transport->read_signal(ack_sig_idx(peer, r));
                while (sg.ack_sig_seen[peer][r] < aval) {
                    ++sg.ack_sig_seen[peer][r];
                    const uint64_t round = sg.ack_sig_seen[peer][r];
                    const uint64_t slot = (round - 1) * R + static_cast<uint64_t>(r) + 1;
                    sg.ack_recv[peer].mark(slot);
                    did_work = true;
                }
            }
        }

        // 4. Issue RDMA sends for each remote node N != node_id.
        uint64_t min_next_send = UINT64_MAX;
        for (int n = 0; n < num_nodes; ++n) {
            if (n == node_id) continue;
            while (sg.next_send[n] <= sg.total_enqueued_slots) {
                const uint64_t s = sg.next_send[n];
                if (load_acquire_u64(ptr_u64(offsets.sg_c2_all_got, n)) < s) break;
                if (s > R && sg.ack_recv[n].contig < s - R) break;

                bool is_partial = false;
                const size_t sub_bytes = sg_sub_bytes_for_slot(s, &is_partial);
                const int qp_hint = static_cast<int>((s - 1) % static_cast<uint64_t>(Q));
                const int need_wrs = is_partial
                    ? (cfg.num_local_ranks + (sub_bytes > 0 ? 1 : 0))
                    : ((batch_slot_bytes > 0) ? 2 : 1);
                if (transport->sq_available(n, qp_hint) < need_wrs) break;

                const size_t src_base = sg_send_offset(n, s - 1);
                const size_t dst_base = sg_recv_offset(node_id, s - 1);
                const size_t sig = data_sig_idx(node_id, static_cast<size_t>((s - 1) % R));
                const uint64_t wr_id = encode_cord_wr_id(SendWrKind::SgData, n, s);

                if (!is_partial) {
                    if (!transport->post_rdma_write_atomic_fa(
                            n, src_base, dst_base, batch_slot_bytes, sig, 1ULL, wr_id, true, qp_hint)) {
                        record_error("ZeroSmHostCord(SG): post_rdma_write_atomic_fa(full) failed");
                        return false;
                    }
                } else {
                    for (int p = 0; p < cfg.num_local_ranks; ++p) {
                        const size_t sub_off = static_cast<size_t>(p) * cfg.slot_bytes;
                        if (p + 1 < cfg.num_local_ranks) {
                            if (!transport->post_rdma_write(n, src_base + sub_off, dst_base + sub_off, sub_bytes, 0, false, qp_hint)) {
                                record_error("ZeroSmHostCord(SG): post_rdma_write(partial) failed");
                                return false;
                            }
                        } else {
                            if (!transport->post_rdma_write_atomic_fa(
                                    n, src_base + sub_off, dst_base + sub_off, sub_bytes, sig, 1ULL, wr_id, true, qp_hint)) {
                                record_error("ZeroSmHostCord(SG): post_rdma_write_atomic_fa(partial tail) failed");
                                return false;
                            }
                        }
                    }
                }
                ++inflight_sends;
                ++sg.next_send[n];
                did_work = true;
            }
            min_next_send = std::min(min_next_send, sg.next_send[n]);
        }

        while (!sg.pending_ops.empty()) {
            const auto& front = sg.pending_ops.front();
            if (min_next_send > front.base_slot + static_cast<uint64_t>(front.send_times)) {
                sg.pending_ops.pop_front();
            } else {
                break;
            }
        }

        // 5. Publish h_sg_c2_ack[N] when both remote ACK and local send CQ completed.
        for (int n = 0; n < num_nodes; ++n) {
            if (n == node_id) continue;
            const uint64_t ready = std::min(sg.ack_recv[n].contig, sg.send_done[n].contig);
            if (ready > sg.c2_ack_published[n]) {
                store_release_u64(ptr_u64(offsets.sg_c2_ack, n), ready);
                sg.c2_ack_published[n] = ready;
                did_work = true;
            }
        }

        // 6. Send RDMA ACKs when local c3 finishes draining slot s from node N.
        for (int n = 0; n < num_nodes; ++n) {
            if (n == node_id) continue;
            while (sg.next_ack_send[n] <= sg.total_enqueued_slots) {
                const uint64_t s = sg.next_ack_send[n];
                if (load_acquire_u64(ptr_u64(offsets.sg_c3_ack, n)) < s) break;
                const int qp_hint = static_cast<int>((s - 1) % static_cast<uint64_t>(Q));
                if (transport->sq_available(n, qp_hint) < 1) break;
                const size_t sig = ack_sig_idx(node_id, static_cast<size_t>((s - 1) % R));
                const uint64_t wr_id = encode_cord_wr_id(SendWrKind::Ack, n, s);
                if (!transport->post_atomic_fa(n, sig, 1ULL, wr_id, true, qp_hint)) {
                    record_error("ZeroSmHostCord(SG): post_atomic_fa(ack) failed");
                    return false;
                }
                ++inflight_sends;
                ++sg.next_ack_send[n];
                did_work = true;
            }
        }

        return did_work;
    }

    void worker_loop() {
#if defined(__linux__)
        if (transport) {
            maybe_set_worker_affinity(transport->nic_local_cpulist());
        }
#endif
        int idle_spins = 0;
        while (!stop_flag.load(std::memory_order_acquire) && !error_flag.load(std::memory_order_acquire)) {
            bool did_work = false;
            if (cfg.mode == ZeroSmHostCordMode::AG) {
                did_work = step_ag();
            } else if (cfg.mode == ZeroSmHostCordMode::SG) {
                did_work = step_sg();
            }

            const bool drained = (cfg.mode == ZeroSmHostCordMode::AG) ? ag_is_drained() : sg_is_drained();
            if (drained) {
                if (drained_seq.load(std::memory_order_relaxed) != last_popped_seq) {
                    drained_seq.store(last_popped_seq, std::memory_order_release);
                    std::lock_guard<std::mutex> g(wake_mu);
                    wake_cv.notify_all();
                }
            }

            if (did_work) {
                idle_spins = 0;
            } else {
                ++idle_spins;
                if (idle_spins < 2000) {
                    cpu_pause();
                } else if (!drained) {
                    std::this_thread::yield();
                } else {
                    // Truly idle: brief wait so early incoming packets from peers
                    // are still picked up promptly while burning ~0% CPU when quiet.
                    std::unique_lock<std::mutex> lk(wake_mu);
                    worker_sleeping.store(true, std::memory_order_release);
                    wake_cv.wait_for(lk, std::chrono::microseconds(50), [&]() {
                        return stop_flag.load(std::memory_order_acquire) ||
                               !ag_queue.empty() || !sg_queue.empty();
                    });
                    worker_sleeping.store(false, std::memory_order_release);
                    idle_spins = 0;
                }
            }
        }
        // Wake any waiter blocked in drain().
        {
            std::lock_guard<std::mutex> g(wake_mu);
            wake_cv.notify_all();
        }
    }
};

ZeroSmHostCord::ZeroSmHostCord(const ZeroSmHostCordConfig& cfg, std::shared_ptr<RdmaTransportInterface> transport)
    : impl_(std::make_unique<Impl>(cfg, std::move(transport))) {}

ZeroSmHostCord::~ZeroSmHostCord() {
    stop();
}

bool ZeroSmHostCord::start() {
    if (impl_->running.load(std::memory_order_acquire)) return true;
    if (!impl_->transport) {
        impl_->record_error("ZeroSmHostCord::start called with null transport");
        return false;
    }

#ifdef PACE_HOST_CORD_NO_CUDA
    void* raw = nullptr;
    if (posix_memalign(&raw, kCacheLine, impl_->offsets.total_bytes) != 0 || !raw) {
        impl_->record_error("ZeroSmHostCord: posix_memalign failed");
        return false;
    }
    impl_->host_flags = static_cast<uint8_t*>(raw);
    std::memset(impl_->host_flags, 0, impl_->offsets.total_bytes);
    impl_->dev_flags = reinterpret_cast<uint64_t>(impl_->host_flags);
#else
    void* raw = nullptr;
    cudaError_t err = cudaHostAlloc(&raw, impl_->offsets.total_bytes, cudaHostAllocMapped);
    if (err != cudaSuccess || !raw) {
        impl_->record_error(std::string("ZeroSmHostCord: cudaHostAllocMapped failed: ") + cudaGetErrorString(err));
        return false;
    }
    std::memset(raw, 0, impl_->offsets.total_bytes);
    void* dev_ptr = nullptr;
    err = cudaHostGetDevicePointer(&dev_ptr, raw, 0);
    if (err != cudaSuccess || !dev_ptr) {
        cudaFreeHost(raw);
        impl_->record_error(std::string("ZeroSmHostCord: cudaHostGetDevicePointer failed: ") + cudaGetErrorString(err));
        return false;
    }
    impl_->host_flags = static_cast<uint8_t*>(raw);
    impl_->dev_flags = reinterpret_cast<uint64_t>(dev_ptr);
#endif

    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->running.store(true, std::memory_order_release);
    impl_->worker = std::thread([this]() { impl_->worker_loop(); });
    return true;
}

void ZeroSmHostCord::drain() {
    if (!impl_->running.load(std::memory_order_acquire)) return;
    const uint64_t target = impl_->enqueued_seq.load(std::memory_order_acquire);
    std::unique_lock<std::mutex> lk(impl_->wake_mu);
    impl_->wake_cv.wait(lk, [&]() {
        return impl_->drained_seq.load(std::memory_order_acquire) >= target ||
               impl_->stop_flag.load(std::memory_order_acquire) ||
               impl_->error_flag.load(std::memory_order_acquire);
    });
}

void ZeroSmHostCord::stop() {
    if (impl_->running.exchange(false, std::memory_order_acq_rel)) {
        impl_->stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> g(impl_->wake_mu);
            impl_->wake_cv.notify_all();
        }
        if (impl_->worker.joinable()) {
            impl_->worker.join();
        }
    }
    if (impl_->host_flags != nullptr) {
#ifdef PACE_HOST_CORD_NO_CUDA
        free(impl_->host_flags);
#else
        cudaFreeHost(impl_->host_flags);
#endif
        impl_->host_flags = nullptr;
        impl_->dev_flags = 0;
    }
}

void ZeroSmHostCord::enqueue_ag_op(const AgHostOp& op) {
    if (op.send_times <= 0) return;
    const uint64_t seq = impl_->enqueued_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    Impl::TaggedAgOp tagged{op, seq};
    while (!impl_->ag_queue.try_push(tagged)) {
        cpu_pause();
    }
    if (impl_->worker_sleeping.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> g(impl_->wake_mu);
        impl_->wake_cv.notify_one();
    }
}

void ZeroSmHostCord::enqueue_sg_op(const SgHostOp& op) {
    if (op.send_times <= 0) return;
    const uint64_t seq = impl_->enqueued_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
    Impl::TaggedSgOp tagged{op, seq};
    while (!impl_->sg_queue.try_push(tagged)) {
        cpu_pause();
    }
    if (impl_->worker_sleeping.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> g(impl_->wake_mu);
        impl_->wake_cv.notify_one();
    }
}

bool ZeroSmHostCord::has_error() const {
    return impl_->error_flag.load(std::memory_order_acquire);
}

std::string ZeroSmHostCord::error_message() const {
    std::lock_guard<std::mutex> g(impl_->err_mu);
    return impl_->error_msg;
}

uint64_t ZeroSmHostCord::dev_ag_c1_done() const { return impl_->dev_u64(impl_->offsets.ag_c1_done); }
uint64_t ZeroSmHostCord::dev_ag_c2_all_done() const { return impl_->dev_u64(impl_->offsets.ag_c2_all_done); }
uint64_t ZeroSmHostCord::dev_ag_c3_all_done() const { return impl_->dev_u64(impl_->offsets.ag_c3_all_done); }
uint64_t ZeroSmHostCord::dev_ag_c1_ready() const { return impl_->dev_u64(impl_->offsets.ag_c1_ready); }
uint64_t ZeroSmHostCord::dev_ag_c3_ready(int node) const { return impl_->dev_u64(impl_->offsets.ag_c3_ready, node); }

uint64_t ZeroSmHostCord::dev_sg_c2_all_got(int node) const { return impl_->dev_u64(impl_->offsets.sg_c2_all_got, node); }
uint64_t ZeroSmHostCord::dev_sg_c3_ack(int node) const { return impl_->dev_u64(impl_->offsets.sg_c3_ack, node); }
uint64_t ZeroSmHostCord::dev_sg_c2_ack(int node) const { return impl_->dev_u64(impl_->offsets.sg_c2_ack, node); }
uint64_t ZeroSmHostCord::dev_sg_c3_signal(int node) const { return impl_->dev_u64(impl_->offsets.sg_c3_signal, node); }

uint64_t* ZeroSmHostCord::host_ag_c1_done() { return impl_->ptr_u64(impl_->offsets.ag_c1_done); }
uint64_t* ZeroSmHostCord::host_ag_c2_all_done() { return impl_->ptr_u64(impl_->offsets.ag_c2_all_done); }
uint64_t* ZeroSmHostCord::host_ag_c3_all_done() { return impl_->ptr_u64(impl_->offsets.ag_c3_all_done); }
uint64_t* ZeroSmHostCord::host_ag_c1_ready() { return impl_->ptr_u64(impl_->offsets.ag_c1_ready); }
uint64_t* ZeroSmHostCord::host_ag_c3_ready(int node) { return impl_->ptr_u64(impl_->offsets.ag_c3_ready, node); }

uint64_t* ZeroSmHostCord::host_sg_c2_all_got(int node) { return impl_->ptr_u64(impl_->offsets.sg_c2_all_got, node); }
uint64_t* ZeroSmHostCord::host_sg_c3_ack(int node) { return impl_->ptr_u64(impl_->offsets.sg_c3_ack, node); }
uint64_t* ZeroSmHostCord::host_sg_c2_ack(int node) { return impl_->ptr_u64(impl_->offsets.sg_c2_ack, node); }
uint64_t* ZeroSmHostCord::host_sg_c3_signal(int node) { return impl_->ptr_u64(impl_->offsets.sg_c3_signal, node); }

}  // namespace pace
