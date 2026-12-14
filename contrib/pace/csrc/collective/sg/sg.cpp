#include "collective/sg/sg.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#include "collective/sg/tensor_layout.hpp"
#include "jit/pace_jit.hpp"
#include "runtime/zero_sm_host_cord.hpp"
#include "util/error.hpp"
#include "util/math.hpp"

namespace pace {

namespace {

// ============================================================================
// Host-side Memory Layout for 0-SM SG (mirrors SgCordMemLayout in device code)
// ============================================================================
class SgHostMemLayout {
    void** ptrs;
    const int nvl_ring, rdma_ring, R;
    const size_t slot_bytes;
    const size_t batch_slot_bytes;
    size_t send_area_bytes, recv_area_bytes, data_bytes, sig_offset;
    const int rank, num_local_ranks, num_ranks;
    int local_rank, node_id, num_nodes;

public:
    SgHostMemLayout(void** p2p_ptrs, int nvl_ring_, int rdma_ring_, size_t slot_bytes_,
                    int rank_, int num_local_ranks_, int num_ranks_)
        : ptrs(p2p_ptrs),
          nvl_ring(nvl_ring_),
          rdma_ring(rdma_ring_),
          R(std::max(nvl_ring_, rdma_ring_)),
          slot_bytes(slot_bytes_),
          batch_slot_bytes(slot_bytes_ * static_cast<size_t>(num_local_ranks_)),
          rank(rank_),
          num_local_ranks(num_local_ranks_),
          num_ranks(num_ranks_) {
        num_nodes = num_ranks / num_local_ranks;
        local_rank = rank % num_local_ranks;
        node_id = rank / num_local_ranks;
        send_area_bytes = batch_slot_bytes * static_cast<size_t>(R) * static_cast<size_t>(num_nodes);
        recv_area_bytes = (num_ranks != num_local_ranks)
            ? batch_slot_bytes * static_cast<size_t>(R) * static_cast<size_t>(num_nodes)
            : 0;
        data_bytes = send_area_bytes + recv_area_bytes;
        sig_offset = static_cast<size_t>(num_local_ranks) * sizeof(void*);
    }

    template <typename T>
    T* peer_send_st_ptr(int dst_rank, size_t slot) const {
        HOST_ASSERT(dst_rank < num_ranks && dst_rank >= 0);
        const int dst_node = dst_rank / num_local_ranks;
        const int dst_local = dst_rank % num_local_ranks;
        return reinterpret_cast<T*>(
            reinterpret_cast<uint8_t*>(ptrs[dst_local]) +
            static_cast<size_t>(dst_node) * static_cast<size_t>(R) * batch_slot_bytes +
            batch_slot_bytes * (slot % static_cast<size_t>(R)) +
            slot_bytes * static_cast<size_t>(local_rank));
    }

    template <typename T>
    T* my_send_ld_ptr(size_t slot, int src_local) const {
        HOST_ASSERT(src_local < num_local_ranks && src_local >= 0);
        return reinterpret_cast<T*>(
            reinterpret_cast<uint8_t*>(ptrs[local_rank]) +
            static_cast<size_t>(node_id) * static_cast<size_t>(R) * batch_slot_bytes +
            batch_slot_bytes * (slot % static_cast<size_t>(R)) +
            slot_bytes * static_cast<size_t>(src_local));
    }

    template <typename T>
    T* my_recv_ptr(int src_node, int src_local, size_t slot) const {
        return reinterpret_cast<T*>(
            reinterpret_cast<uint8_t*>(ptrs[local_rank]) + send_area_bytes +
            batch_slot_bytes * (static_cast<size_t>(R) * static_cast<size_t>(src_node) + (slot % static_cast<size_t>(R))) +
            slot_bytes * static_cast<size_t>(src_local));
    }

    uint64_t* bsig(int nvl_peer) const {
        return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(ptrs[nvl_peer]) + data_bytes + sig_offset);
    }

    uint64_t* c1_done_st_ptr(int N, int dst_peer) const {
        return bsig(dst_peer) + N * num_local_ranks + local_rank;
    }

    uint64_t* c2_got_ld_ptr(int N, int src_peer) const {
        return bsig(local_rank) + N * num_local_ranks + src_peer;
    }

    uint64_t* c2_ack_st_ptr(int N, int src_peer) const {
        return bsig(src_peer) + num_nodes * num_local_ranks + N * num_local_ranks + local_rank;
    }

    uint64_t* c1_picked_ld_ptr(int N, int dst_peer) const {
        return bsig(local_rank) + num_nodes * num_local_ranks + N * num_local_ranks + dst_peer;
    }

    uint64_t* c3_signal_ptr(int N) const {
        return bsig(local_rank) + 2 * num_nodes * num_local_ranks + N;
    }

    uint64_t* c3_ack_ptr(int N) const {
        return bsig(local_rank) + 2 * num_nodes * num_local_ranks + num_nodes + N;
    }

    int get_R() const { return R; }
};

// ============================================================================
// SG 0-SM Copy Schedule + Emit / Patch Backends + CUDA Graph Cache
// ============================================================================
struct SGCopyOp {
    uint8_t* dst;
    const uint8_t* src;
    size_t dpitch;
    size_t spitch;
    size_t width;
    size_t height;
    bool is_2d;
};

struct SGZeroSmSchedule {
    // When single_node_dual_stream == true, c1/c2 are organized per-(slot, peer)
    // so each peer is signaled & drained immediately as soon as its push lands.
    bool is_single_node = true;
    bool dual_stream = true;
    int send_times = 0;
    int R = 1;
    int local_rank = 0;
    int node_id = 0;
    int num_local_ranks = 1;
    int num_nodes = 1;
    size_t total_chunk_bytes = 0;
    size_t last_slot_bytes = 0;

    std::vector<SGCopyOp> self_ops;
    // Used in single-node dual-stream mode: [slot][peer]
    std::vector<std::vector<std::vector<SGCopyOp>>> c1_peer_ops;
    std::vector<std::vector<std::vector<SGCopyOp>>> c2_peer_ops;
    // Used in multi-node dual-stream mode (remote-first to start IB ASAP): [slot]
    std::vector<std::vector<SGCopyOp>> c1_remote_ops;
    std::vector<std::vector<SGCopyOp>> c1_local_ops;
    // Used in single-stream (d2d_over_p2p) mode, and c2/c3 in multi-node: [slot]
    std::vector<std::vector<SGCopyOp>> c1_ops;
    std::vector<std::vector<SGCopyOp>> c2_ops;
    std::vector<std::vector<SGCopyOp>> c3_ops;
};

static void append_1d(std::vector<SGCopyOp>& out, uint8_t* dst, const uint8_t* src, size_t bytes) {
    out.push_back({dst, src, 0, 0, bytes, 1, false});
}

static void append_2d(std::vector<SGCopyOp>& out, uint8_t* dst, size_t dpitch,
                      const uint8_t* src, size_t spitch, size_t width, size_t height) {
    out.push_back({dst, src, dpitch, spitch, width, height, true});
}

static SGZeroSmSchedule build_sg_zero_sm_schedule(
    const std::vector<TensorLayout>& layouts,
    const std::vector<TensorLayout>& rlayouts,
    const std::vector<uint64_t>& src_row_strides,
    const SgHostMemLayout& ml,
    size_t slot_bytes,
    size_t base_gslot,
    int rank,
    int num_local_ranks,
    int num_ranks,
    void* peer_scratch) {
    SGZeroSmSchedule sched;
    const int num_tensors = static_cast<int>(layouts.size());
    sched.local_rank = rank % num_local_ranks;
    sched.node_id = rank / num_local_ranks;
    sched.num_local_ranks = num_local_ranks;
    sched.num_nodes = num_ranks / num_local_ranks;
    sched.is_single_node = (num_local_ranks == num_ranks);
    sched.dual_stream = (peer_scratch == nullptr);
    sched.R = ml.get_R();

    size_t total_chunk_bytes = 0;
    for (int i = 0; i < num_tensors; ++i) {
        total_chunk_bytes += align_up(layouts[i].get_total_bytes() / static_cast<size_t>(num_ranks), sizeof(int4));
    }
    sched.total_chunk_bytes = total_chunk_bytes;
    sched.send_times = (total_chunk_bytes == 0) ? 0 : static_cast<int>(ceil_div(total_chunk_bytes, slot_bytes));
    if (sched.send_times == 0) return sched;
    sched.last_slot_bytes = total_chunk_bytes - static_cast<size_t>(sched.send_times - 1) * slot_bytes;

    const bool sn_dual = sched.is_single_node && sched.dual_stream;
    const bool mn_dual = !sched.is_single_node && sched.dual_stream;
    if (sn_dual) {
        sched.c1_peer_ops.resize(sched.send_times);
        sched.c2_peer_ops.resize(sched.send_times);
        for (int st = 0; st < sched.send_times; ++st) {
            sched.c1_peer_ops[st].resize(num_local_ranks);
            sched.c2_peer_ops[st].resize(num_local_ranks);
        }
    } else if (mn_dual) {
        sched.c1_remote_ops.resize(sched.send_times);
        sched.c1_local_ops.resize(sched.send_times);
        sched.c2_ops.resize(sched.send_times);
        sched.c3_ops.resize(sched.send_times);
    } else {
        sched.c1_ops.resize(sched.send_times);
        sched.c2_ops.resize(sched.send_times);
        sched.c3_ops.resize(sched.send_times);
    }

    uint8_t* scratch = static_cast<uint8_t*>(peer_scratch);

    // Helper: append a c1 copy (input -> forwarder's send buf), routing through
    // peer_scratch if peer == local_rank (multi-node self-rail) and scratch != nullptr.
    auto emit_c1_2d = [&](std::vector<SGCopyOp>& dst_vec, uint8_t* dst, const uint8_t* src,
                          size_t common_bytes, size_t src_stride, size_t blocks,
                          bool src_piecewise, bool src_strided, int peer) {
        const size_t total_bytes = blocks * common_bytes;
        if (scratch != nullptr && peer == sched.local_rank) {
            if (src_piecewise || src_strided) {
                append_2d(dst_vec, scratch, common_bytes, src, src_stride, common_bytes, blocks);
            } else {
                append_1d(dst_vec, scratch, src, total_bytes);
            }
            append_1d(dst_vec, dst, scratch, total_bytes);
        } else {
            if (src_piecewise || src_strided) {
                append_2d(dst_vec, dst, common_bytes, src, src_stride, common_bytes, blocks);
            } else {
                append_1d(dst_vec, dst, src, total_bytes);
            }
        }
    };

    auto emit_c1_frag = [&](std::vector<SGCopyOp>& dst_vec, uint8_t* dst, const uint8_t* src,
                            size_t bytes, int peer) {
        if (scratch != nullptr && peer == sched.local_rank) {
            append_1d(dst_vec, scratch, src, bytes);
            append_1d(dst_vec, dst, scratch, bytes);
        } else {
            append_1d(dst_vec, dst, src, bytes);
        }
    };

    // Helper: append a c2/c3 copy (own send/recv buf -> local output), routing
    // through peer_scratch whenever scratch != nullptr (eliminating local D2D).
    auto emit_local_drain_2d = [&](std::vector<SGCopyOp>& dst_vec, uint8_t* dst, const uint8_t* src,
                                   size_t common_bytes, size_t dst_stride, size_t blocks,
                                   bool src_piecewise) {
        const size_t total_bytes = blocks * common_bytes;
        const uint8_t* read_src = src;
        if (scratch != nullptr) {
            append_1d(dst_vec, scratch, src, total_bytes);
            read_src = scratch;
        }
        if (src_piecewise) {
            append_1d(dst_vec, dst, read_src, total_bytes);
        } else {
            append_2d(dst_vec, dst, dst_stride, read_src, common_bytes, common_bytes, blocks);
        }
    };

    auto emit_local_drain_frag = [&](std::vector<SGCopyOp>& dst_vec, uint8_t* dst, const uint8_t* src,
                                     size_t bytes) {
        const uint8_t* read_src = src;
        if (scratch != nullptr) {
            append_1d(dst_vec, scratch, src, bytes);
            read_src = scratch;
        }
        append_1d(dst_vec, dst, read_src, bytes);
    };

    // Walk tensors across slots (identical packing math to original sg.cu).
    int tidx = 0;
    size_t common_bytes = 0, most_blocks = 0, most_massive = 0, src_stride = 0, dst_stride = 0;
    size_t src_X = 0, src_Z = 0, dst_X = 0, dst_Z = 0, src_x = 0, src_z = 0, dst_x = 0, dst_z = 0;
    bool src_piecewise = false;
    bool src_strided = false;
    size_t src_row_stride = 0, src_rows_per_rank = 0;

    auto src_ptr = [&](int dst_rank) -> uint8_t* {
        uint8_t* base = layouts[tidx].get_base_ptr();
        if (src_strided) {
            if (src_piecewise) {
                return base + src_x * src_row_stride + static_cast<size_t>(dst_rank) * src_Z + src_z;
            }
            const size_t row = static_cast<size_t>(dst_rank) * src_rows_per_rank + src_z / dst_Z;
            return base + row * src_row_stride + (src_z % dst_Z);
        }
        return base + src_x * static_cast<size_t>(num_ranks) * src_Z + static_cast<size_t>(dst_rank) * src_Z + src_z;
    };

    auto dst_ptr = [&](int src_rank) -> uint8_t* {
        return rlayouts[tidx].get_base_ptr() + dst_x * static_cast<size_t>(num_ranks) * dst_Z +
               static_cast<size_t>(src_rank) * dst_Z + dst_z;
    };

    auto update_tensor_meta = [&]() -> bool {
        if (layouts[tidx].get_total_bytes() == 0 || rlayouts[tidx].get_total_bytes() == 0) return false;
        src_X = layouts[tidx].get_X();
        src_Z = layouts[tidx].get_Z();
        dst_X = rlayouts[tidx].get_X();
        dst_Z = rlayouts[tidx].get_Z();
        src_piecewise = src_Z < dst_Z;
        common_bytes = std::min(src_Z, dst_Z);
        most_blocks = std::max(src_Z, dst_Z) / common_bytes;
        most_massive = std::min(src_X, dst_X);
        src_row_stride = src_row_strides[tidx];
        const size_t dense_row_pitch = src_piecewise ? (static_cast<size_t>(num_ranks) * src_Z) : dst_Z;
        src_strided = (src_row_stride != dense_row_pitch);
        src_rows_per_rank = src_Z / dst_Z;
        src_stride = src_strided ? src_row_stride : ((src_piecewise ? layouts[tidx].get_Y() : 1) * common_bytes);
        dst_stride = (src_piecewise ? 1 : rlayouts[tidx].get_Y()) * common_bytes;
        src_x = 0;
        src_z = 0;
        dst_x = 0;
        dst_z = 0;
        return true;
    };

    while (tidx < num_tensors && !update_tensor_meta()) {
        tidx += 1;
    }

    size_t work_remain = 0;
    auto tensor_proceed = [&](size_t bytes) {
        work_remain -= bytes;
        src_z += bytes;
        dst_z += bytes;
        src_x += src_z / src_Z;
        dst_x += dst_z / dst_Z;
        src_z %= src_Z;
        dst_z %= dst_Z;
    };

    for (int st = 0; st < sched.send_times; ++st) {
        const size_t gslot = base_gslot + static_cast<size_t>(st);
        work_remain = slot_bytes;

        auto record_copy2d = [&](size_t wr, size_t blocks) {
            const size_t slot_off = slot_bytes - wr;
            for (int _peer = 0; _peer < num_local_ranks; ++_peer) {
                const int peer = (_peer + sched.local_rank) % num_local_ranks;
                for (int node = 0; node < sched.num_nodes; ++node) {
                    const int target_rank = node * num_local_ranks + peer;
                    if (target_rank == rank) continue;
                    const uint8_t* iptr = src_ptr(target_rank);
                    uint8_t* optr = dst_ptr(target_rank);
                    uint8_t* c1_dst = ml.peer_send_st_ptr<uint8_t>(target_rank, gslot) + slot_off;
                    if (sn_dual) {
                        emit_c1_2d(sched.c1_peer_ops[st][peer], c1_dst, iptr,
                                   common_bytes, src_stride, blocks, src_piecewise, src_strided, peer);
                        const uint8_t* c2_src = ml.my_send_ld_ptr<uint8_t>(gslot, peer) + slot_off;
                        emit_local_drain_2d(sched.c2_peer_ops[st][peer], optr, c2_src,
                                            common_bytes, dst_stride, blocks, src_piecewise);
                    } else {
                        auto& c1_vec = mn_dual
                            ? ((node == sched.node_id) ? sched.c1_local_ops[st] : sched.c1_remote_ops[st])
                            : sched.c1_ops[st];
                        emit_c1_2d(c1_vec, c1_dst, iptr,
                                   common_bytes, src_stride, blocks, src_piecewise, src_strided, peer);
                        if (node == sched.node_id) {
                            const uint8_t* c2_src = ml.my_send_ld_ptr<uint8_t>(gslot, peer) + slot_off;
                            emit_local_drain_2d(sched.c2_ops[st], optr, c2_src,
                                                common_bytes, dst_stride, blocks, src_piecewise);
                        } else {
                            const uint8_t* c3_src = ml.my_recv_ptr<uint8_t>(node, peer, gslot) + slot_off;
                            emit_local_drain_2d(sched.c3_ops[st], optr, c3_src,
                                                common_bytes, dst_stride, blocks, src_piecewise);
                        }
                    }
                }
            }
        };

        auto record_copy_frag = [&](size_t work_bytes) {
            const size_t slot_off = slot_bytes - work_remain;
            for (int _peer = 0; _peer < num_local_ranks; ++_peer) {
                const int peer = (_peer + sched.local_rank) % num_local_ranks;
                for (int node = 0; node < sched.num_nodes; ++node) {
                    const int target_rank = node * num_local_ranks + peer;
                    if (target_rank == rank) continue;
                    const uint8_t* iptr = src_ptr(target_rank);
                    uint8_t* optr = dst_ptr(target_rank);
                    uint8_t* c1_dst = ml.peer_send_st_ptr<uint8_t>(target_rank, gslot) + slot_off;
                    if (sn_dual) {
                        emit_c1_frag(sched.c1_peer_ops[st][peer], c1_dst, iptr, work_bytes, peer);
                        const uint8_t* c2_src = ml.my_send_ld_ptr<uint8_t>(gslot, peer) + slot_off;
                        emit_local_drain_frag(sched.c2_peer_ops[st][peer], optr, c2_src, work_bytes);
                    } else {
                        auto& c1_vec = mn_dual
                            ? ((node == sched.node_id) ? sched.c1_local_ops[st] : sched.c1_remote_ops[st])
                            : sched.c1_ops[st];
                        emit_c1_frag(c1_vec, c1_dst, iptr, work_bytes, peer);
                        if (node == sched.node_id) {
                            const uint8_t* c2_src = ml.my_send_ld_ptr<uint8_t>(gslot, peer) + slot_off;
                            emit_local_drain_frag(sched.c2_ops[st], optr, c2_src, work_bytes);
                        } else {
                            const uint8_t* c3_src = ml.my_recv_ptr<uint8_t>(node, peer, gslot) + slot_off;
                            emit_local_drain_frag(sched.c3_ops[st], optr, c3_src, work_bytes);
                        }
                    }
                }
            }
        };

        while (work_remain > 0 && tidx < num_tensors) {
            const size_t bytes_in_block = src_z % common_bytes;
            if (bytes_in_block != 0) {
                const size_t work_bytes = std::min(work_remain, common_bytes - bytes_in_block);
                record_copy_frag(work_bytes);
                tensor_proceed(work_bytes);
            }
            if (work_remain == 0) break;
            const size_t block_idx = (src_piecewise ? dst_z : src_z) / common_bytes;
            if (block_idx != 0) {
                const size_t proceed_blocks = std::min(work_remain / common_bytes, most_blocks - block_idx);
                if (proceed_blocks > 0) {
                    record_copy2d(work_remain, proceed_blocks);
                    tensor_proceed(proceed_blocks * common_bytes);
                }
            }
            if (work_remain == 0) break;
            const size_t massive_idx = src_piecewise ? dst_x : src_x;
            const size_t proceed_massives = std::min(work_remain / common_bytes / most_blocks, most_massive - massive_idx);
            for (size_t m = 0; m < proceed_massives; ++m) {
                record_copy2d(work_remain, most_blocks);
                tensor_proceed(most_blocks * common_bytes);
            }
            if (src_x == src_X) {
                tidx += 1;
                while (tidx < num_tensors && !update_tensor_meta()) {
                    tidx += 1;
                }
                continue;
            }
            const size_t proceed_blocks = std::min(work_remain / common_bytes, most_blocks);
            if (proceed_blocks > 0) {
                record_copy2d(work_remain, proceed_blocks);
                tensor_proceed(proceed_blocks * common_bytes);
            }
            const size_t work_bytes = std::min(work_remain, common_bytes);
            if (work_bytes > 0) {
                record_copy_frag(work_bytes);
                tensor_proceed(work_bytes);
            }
        }
    }

    // Build self-copy ops (target_rank == rank). When peer_scratch != nullptr,
    // chunk by slot_bytes and stage through peer_scratch so zero D2D occurs.
    for (int t = 0; t < num_tensors; ++t) {
        const size_t t_src_Z = layouts[t].get_Z();
        const size_t t_dst_Z = rlayouts[t].get_Z();
        HOST_ASSERT((t_src_Z == 0) == (t_dst_Z == 0));
        if (layouts[t].get_total_bytes() == 0 || t_src_Z == 0) continue;
        const size_t copy_block_size = std::min(t_src_Z, t_dst_Z);
        const size_t blocks = std::max(t_src_Z, t_dst_Z) / copy_block_size;
        const uint8_t* sptr = layouts[t].get_base_ptr() + static_cast<size_t>(rank) * t_src_Z;
        uint8_t* dptr = rlayouts[t].get_base_ptr() + static_cast<size_t>(rank) * t_dst_Z;
        size_t sstride = (t_src_Z == copy_block_size) ? (copy_block_size * static_cast<size_t>(num_ranks)) : copy_block_size;
        const size_t dstride = (t_dst_Z == copy_block_size) ? (copy_block_size * static_cast<size_t>(num_ranks)) : copy_block_size;
        const size_t row_stride = src_row_strides[t];
        if (row_stride != sstride) {
            sstride = row_stride;
            if (t_src_Z != copy_block_size) {
                sptr = layouts[t].get_base_ptr() + static_cast<size_t>(rank) * (t_src_Z / copy_block_size) * row_stride;
            }
        }
        if (scratch == nullptr) {
            if (blocks == 1 || (sstride == copy_block_size && dstride == copy_block_size)) {
                append_1d(sched.self_ops, dptr, sptr, copy_block_size * blocks);
            } else {
                append_2d(sched.self_ops, dptr, dstride, sptr, sstride, copy_block_size, blocks);
            }
        } else {
            if (copy_block_size <= slot_bytes) {
                const size_t chunk_blocks = std::max<size_t>(1, slot_bytes / copy_block_size);
                for (size_t b = 0; b < blocks; b += chunk_blocks) {
                    const size_t nb = std::min(chunk_blocks, blocks - b);
                    const uint8_t* sp = sptr + b * sstride;
                    uint8_t* dp = dptr + b * dstride;
                    if (nb == 1 || sstride == copy_block_size) {
                        append_1d(sched.self_ops, scratch, sp, nb * copy_block_size);
                    } else {
                        append_2d(sched.self_ops, scratch, copy_block_size, sp, sstride, copy_block_size, nb);
                    }
                    if (nb == 1 || dstride == copy_block_size) {
                        append_1d(sched.self_ops, dp, scratch, nb * copy_block_size);
                    } else {
                        append_2d(sched.self_ops, dp, dstride, scratch, copy_block_size, copy_block_size, nb);
                    }
                }
            } else {
                for (size_t b = 0; b < blocks; ++b) {
                    for (size_t off = 0; off < copy_block_size; off += slot_bytes) {
                        const size_t nb = std::min(slot_bytes, copy_block_size - off);
                        append_1d(sched.self_ops, scratch, sptr + b * sstride + off, nb);
                        append_1d(sched.self_ops, dptr + b * dstride + off, scratch, nb);
                    }
                }
            }
        }
    }

    return sched;
}

template <typename AddrFn>
static void sg_build_wait_mparam(CUstreamBatchMemOpParams* mparam, int count, AddrFn addr, uint64_t value) {
    std::memset(mparam, 0, sizeof(CUstreamBatchMemOpParams) * static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        mparam[i].operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
        mparam[i].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_64;
        mparam[i].waitValue.address = addr(i);
        mparam[i].waitValue.value64 = value;
        mparam[i].waitValue.flags = CU_STREAM_WAIT_VALUE_GEQ;
    }
}

template <typename AddrFn>
static void sg_build_write_mparam(CUstreamBatchMemOpParams* mparam, int count, AddrFn addr, uint64_t value) {
    std::memset(mparam, 0, sizeof(CUstreamBatchMemOpParams) * static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        mparam[i].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
        mparam[i].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
        mparam[i].writeValue.address = addr(i);
        mparam[i].writeValue.value64 = value;
        mparam[i].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    }
}

struct SGZeroSmEmit {
    cudaStream_t stream;
    CUstreamBatchMemOpParams* mparam;

    template <class AddrFn>
    CUresult wait_batch(int count, AddrFn addr, uint64_t value) {
        if (count <= 0) return CUDA_SUCCESS;
        sg_build_wait_mparam(mparam, count, addr, value);
        CUCHECK(cuStreamBatchMemOp(stream, static_cast<unsigned>(count), mparam, 0));
        return CUDA_SUCCESS;
    }
    CUresult wait_single(CUdeviceptr addr, uint64_t value) {
        CUCHECK(cuStreamWaitValue64(stream, addr, value, CU_STREAM_WAIT_VALUE_GEQ));
        return CUDA_SUCCESS;
    }
    template <class AddrFn>
    CUresult write_batch(int count, AddrFn addr, uint64_t value) {
        if (count <= 0) return CUDA_SUCCESS;
        sg_build_write_mparam(mparam, count, addr, value);
        CUCHECK(cuStreamBatchMemOp(stream, static_cast<unsigned>(count), mparam, 0));
        return CUDA_SUCCESS;
    }
    CUresult write_single(CUdeviceptr addr, uint64_t value) {
        CUCHECK(cuStreamWriteValue64(stream, addr, value, CU_STREAM_WRITE_VALUE_DEFAULT));
        return CUDA_SUCCESS;
    }
    CUresult copy(const SGCopyOp& op) {
        if (op.is_2d) {
            CUDACHECK(cudaMemcpy2DAsync(op.dst, op.dpitch, op.src, op.spitch, op.width, op.height,
                                        cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDACHECK(cudaMemcpyAsync(op.dst, op.src, op.width, cudaMemcpyDeviceToDevice, stream));
        }
        return CUDA_SUCCESS;
    }
};

struct SGZeroSmPatch {
    CUgraphExec exec;
    const std::vector<CUgraphNode>* nodes;
    size_t idx;
    CUcontext ctx;
    CUstreamBatchMemOpParams* mparam;

    CUresult set_batch(int count) {
        if (idx >= nodes->size()) return CUDA_ERROR_INVALID_VALUE;
        CUDA_BATCH_MEM_OP_NODE_PARAMS p = {ctx, static_cast<unsigned>(count), mparam, 0};
        return cuGraphExecBatchMemOpNodeSetParams(exec, (*nodes)[idx++], &p);
    }
    template <class AddrFn>
    CUresult wait_batch(int count, AddrFn addr, uint64_t value) {
        if (count <= 0) return CUDA_SUCCESS;
        sg_build_wait_mparam(mparam, count, addr, value);
        return set_batch(count);
    }
    CUresult wait_single(CUdeviceptr addr, uint64_t value) {
        sg_build_wait_mparam(mparam, 1, [&](int) { return addr; }, value);
        return set_batch(1);
    }
    template <class AddrFn>
    CUresult write_batch(int count, AddrFn addr, uint64_t value) {
        if (count <= 0) return CUDA_SUCCESS;
        sg_build_write_mparam(mparam, count, addr, value);
        return set_batch(count);
    }
    CUresult write_single(CUdeviceptr addr, uint64_t value) {
        sg_build_write_mparam(mparam, 1, [&](int) { return addr; }, value);
        return set_batch(1);
    }
    CUresult copy(const SGCopyOp& op) {
        if (idx >= nodes->size()) return CUDA_ERROR_INVALID_VALUE;
        CUDA_MEMCPY3D p;
        std::memset(&p, 0, sizeof(p));
        p.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        p.srcDevice = reinterpret_cast<CUdeviceptr>(op.src);
        p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        p.dstDevice = reinterpret_cast<CUdeviceptr>(op.dst);
        p.WidthInBytes = op.width;
        p.Depth = 1;
        if (op.is_2d) {
            p.srcPitch = op.spitch;
            p.dstPitch = op.dpitch;
            p.Height = op.height;
        } else {
            p.Height = 1;
        }
        return cuGraphExecMemcpyNodeSetParams(exec, (*nodes)[idx++], &p, ctx);
    }
};

struct SGZeroSmCount {
    int nodes = 0;

    template <class AddrFn>
    CUresult wait_batch(int count, AddrFn, uint64_t) {
        if (count > 0) ++nodes;
        return CUDA_SUCCESS;
    }
    CUresult wait_single(CUdeviceptr, uint64_t) {
        ++nodes;
        return CUDA_SUCCESS;
    }
    template <class AddrFn>
    CUresult write_batch(int count, AddrFn, uint64_t) {
        if (count > 0) ++nodes;
        return CUDA_SUCCESS;
    }
    CUresult write_single(CUdeviceptr, uint64_t) {
        ++nodes;
        return CUDA_SUCCESS;
    }
    CUresult copy(const SGCopyOp&) {
        ++nodes;
        return CUDA_SUCCESS;
    }
};

template <class B>
static CUresult sg_walk_host_sync(
    B& b,
    const SGZeroSmSchedule& s,
    const SgHostMemLayout& ml,
    ZeroSmHostCord* host_cord,
    size_t base_gslot) {
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    for (int st = 0; st < s.send_times; ++st) {
        const uint64_t val = base_gslot + static_cast<size_t>(st) + 1;
        for (int N = 0; N < s.num_nodes; ++N) {
            if (N == s.node_id) continue;
            CUresult r = b.wait_batch(
                s.num_local_ranks,
                [&](int src) { return D(ml.c2_got_ld_ptr(N, src)); },
                val);
            if (r != CUDA_SUCCESS) return r;
            r = b.write_single(static_cast<CUdeviceptr>(host_cord->dev_sg_c2_all_got(N)), val);
            if (r != CUDA_SUCCESS) return r;
        }
    }
    return CUDA_SUCCESS;
}

template <class B>
static CUresult sg_walk_c2_ack_relay(
    B& b,
    const SGZeroSmSchedule& s,
    const SgHostMemLayout& ml,
    ZeroSmHostCord* host_cord,
    size_t base_gslot) {
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    for (int st = 0; st < s.send_times; ++st) {
        const uint64_t val = base_gslot + static_cast<size_t>(st) + 1;
        for (int N = 0; N < s.num_nodes; ++N) {
            if (N == s.node_id) continue;
            CUresult r = b.wait_single(static_cast<CUdeviceptr>(host_cord->dev_sg_c2_ack(N)), val);
            if (r != CUDA_SUCCESS) return r;
            r = b.write_batch(
                s.num_local_ranks,
                [&](int src) { return D(ml.c2_ack_st_ptr(N, src)); },
                val);
            if (r != CUDA_SUCCESS) return r;
        }
    }
    return CUDA_SUCCESS;
}

// Walk c1_stream ops (all ops if !dual_stream; c1-only ops if dual_stream).
template <class B>
static CUresult sg_walk_c1_stream(
    B& b,
    const SGZeroSmSchedule& s,
    const SgHostMemLayout& ml,
    size_t base_gslot,
    ZeroSmHostCord* host_cord) {
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    const int R = s.R;
    const bool use_host_cord = (host_cord != nullptr) && !s.is_single_node;

    if (s.dual_stream) {
        if (s.is_single_node) {
            // Single-node dual-stream: per-peer wait/push/signal so c2_stream can
            // drain peer k immediately while c1_stream pushes to peer k+1.
            for (int st = 0; st < s.send_times; ++st) {
                const size_t gslot = base_gslot + static_cast<size_t>(st);
                const uint64_t wait_val = (gslot >= static_cast<size_t>(R)) ? (gslot + 1 - static_cast<size_t>(R)) : 0;
                for (int step = 1; step < s.num_local_ranks; ++step) {
                    const int peer = (s.local_rank + step) % s.num_local_ranks;
                    CUresult r = b.wait_single(D(ml.c1_picked_ld_ptr(0, peer)), wait_val);
                    if (r != CUDA_SUCCESS) return r;
                    for (const auto& op : s.c1_peer_ops[st][peer]) {
                        r = b.copy(op);
                        if (r != CUDA_SUCCESS) return r;
                    }
                    r = b.write_single(D(ml.c1_done_st_ptr(0, peer)), gslot + 1);
                    if (r != CUDA_SUCCESS) return r;
                }
            }
        } else {
            // Multi-node dual-stream: push remote-node c1 FIRST and signal
            // immediately so IB RDMA starts without waiting for local NVL c1.
            const int n_remote_entries = (s.num_nodes - 1) * s.num_local_ranks;
            auto remote_node_of = [&](int r_idx) {
                return (r_idx < s.node_id) ? r_idx : (r_idx + 1);
            };
            for (int st = 0; st < s.send_times; ++st) {
                const size_t gslot = base_gslot + static_cast<size_t>(st);
                const uint64_t wait_val = (gslot >= static_cast<size_t>(R)) ? (gslot + 1 - static_cast<size_t>(R)) : 0;
                CUresult r = b.wait_batch(
                    n_remote_entries,
                    [&](int idx) {
                        const int N = remote_node_of(idx / s.num_local_ranks);
                        if (use_host_cord && s.num_local_ranks == 1) {
                            return static_cast<CUdeviceptr>(host_cord->dev_sg_c2_ack(N));
                        }
                        return D(ml.c1_picked_ld_ptr(N, idx % s.num_local_ranks));
                    },
                    wait_val);
                if (r != CUDA_SUCCESS) return r;
                for (const auto& op : s.c1_remote_ops[st]) {
                    r = b.copy(op);
                    if (r != CUDA_SUCCESS) return r;
                }
                r = b.write_batch(
                    n_remote_entries,
                    [&](int idx) {
                        const int N = remote_node_of(idx / s.num_local_ranks);
                        if (use_host_cord && s.num_local_ranks == 1) {
                            return static_cast<CUdeviceptr>(host_cord->dev_sg_c2_all_got(N));
                        }
                        return D(ml.c1_done_st_ptr(N, idx % s.num_local_ranks));
                    },
                    gslot + 1);
                if (r != CUDA_SUCCESS) return r;

                r = b.wait_batch(
                    s.num_local_ranks,
                    [&](int dst) { return D(ml.c1_picked_ld_ptr(s.node_id, dst)); },
                    wait_val);
                if (r != CUDA_SUCCESS) return r;
                for (const auto& op : s.c1_local_ops[st]) {
                    r = b.copy(op);
                    if (r != CUDA_SUCCESS) return r;
                }
                r = b.write_batch(
                    s.num_local_ranks,
                    [&](int dst) { return D(ml.c1_done_st_ptr(s.node_id, dst)); },
                    gslot + 1);
                if (r != CUDA_SUCCESS) return r;
            }
        }
        return CUDA_SUCCESS;
    }

    // Single-stream mode (d2d_over_p2p / peer_scratch != nullptr): run c1, c2,
    // lagged c3, and self-copy serially on c1_stream so peer_scratch needs zero
    // cross-stream synchronization.
    const int K = s.is_single_node ? 0 : std::min(s.send_times, R);
    auto do_c3 = [&](int c3_st) -> CUresult {
        const size_t c3_gslot = base_gslot + static_cast<size_t>(c3_st);
        const int n_remote = s.num_nodes - 1;
        CUresult r = b.wait_batch(
            n_remote,
            [&](int idx) {
                const int N = (idx < s.node_id) ? idx : (idx + 1);
                return use_host_cord
                    ? static_cast<CUdeviceptr>(host_cord->dev_sg_c3_signal(N))
                    : D(ml.c3_signal_ptr(N));
            },
            c3_gslot + 1);
        if (r != CUDA_SUCCESS) return r;
        for (const auto& op : s.c3_ops[c3_st]) {
            r = b.copy(op);
            if (r != CUDA_SUCCESS) return r;
        }
        return b.write_batch(
            n_remote,
            [&](int idx) {
                const int N = (idx < s.node_id) ? idx : (idx + 1);
                return use_host_cord
                    ? static_cast<CUdeviceptr>(host_cord->dev_sg_c3_ack(N))
                    : D(ml.c3_ack_ptr(N));
            },
            c3_gslot + 1);
    };

    for (int st = 0; st < s.send_times; ++st) {
        const size_t gslot = base_gslot + static_cast<size_t>(st);
        const uint64_t wait_val = (gslot >= static_cast<size_t>(R)) ? (gslot + 1 - static_cast<size_t>(R)) : 0;
        CUresult r = CUDA_SUCCESS;
        if (s.is_single_node) {
            const int n_peers = s.num_local_ranks - 1;
            r = b.wait_batch(
                n_peers,
                [&](int idx) {
                    const int p = (idx < s.local_rank) ? idx : (idx + 1);
                    return D(ml.c1_picked_ld_ptr(0, p));
                },
                wait_val);
            if (r != CUDA_SUCCESS) return r;
            for (const auto& op : s.c1_ops[st]) {
                r = b.copy(op);
                if (r != CUDA_SUCCESS) return r;
            }
            r = b.write_batch(
                n_peers,
                [&](int idx) {
                    const int p = (idx < s.local_rank) ? idx : (idx + 1);
                    return D(ml.c1_done_st_ptr(0, p));
                },
                gslot + 1);
            if (r != CUDA_SUCCESS) return r;
            r = b.wait_batch(
                n_peers,
                [&](int idx) {
                    const int p = (idx < s.local_rank) ? idx : (idx + 1);
                    return D(ml.c2_got_ld_ptr(0, p));
                },
                gslot + 1);
            if (r != CUDA_SUCCESS) return r;
            for (const auto& op : s.c2_ops[st]) {
                r = b.copy(op);
                if (r != CUDA_SUCCESS) return r;
            }
            r = b.write_batch(
                n_peers,
                [&](int idx) {
                    const int p = (idx < s.local_rank) ? idx : (idx + 1);
                    return D(ml.c2_ack_st_ptr(0, p));
                },
                gslot + 1);
            if (r != CUDA_SUCCESS) return r;
        } else {
            const int n_entries = s.num_nodes * s.num_local_ranks;
            r = b.wait_batch(
                n_entries,
                [&](int idx) {
                    const int N = idx / s.num_local_ranks;
                    if (use_host_cord && s.num_local_ranks == 1 && N != s.node_id) {
                        return static_cast<CUdeviceptr>(host_cord->dev_sg_c2_ack(N));
                    }
                    return D(ml.c1_picked_ld_ptr(N, idx % s.num_local_ranks));
                },
                wait_val);
            if (r != CUDA_SUCCESS) return r;
            for (const auto& op : s.c1_ops[st]) {
                r = b.copy(op);
                if (r != CUDA_SUCCESS) return r;
            }
            r = b.write_batch(
                n_entries,
                [&](int idx) {
                    const int N = idx / s.num_local_ranks;
                    if (use_host_cord && s.num_local_ranks == 1 && N != s.node_id) {
                        return static_cast<CUdeviceptr>(host_cord->dev_sg_c2_all_got(N));
                    }
                    return D(ml.c1_done_st_ptr(N, idx % s.num_local_ranks));
                },
                gslot + 1);
            if (r != CUDA_SUCCESS) return r;
            r = b.wait_batch(
                s.num_local_ranks,
                [&](int src) { return D(ml.c2_got_ld_ptr(s.node_id, src)); },
                gslot + 1);
            if (r != CUDA_SUCCESS) return r;
            for (const auto& op : s.c2_ops[st]) {
                r = b.copy(op);
                if (r != CUDA_SUCCESS) return r;
            }
            r = b.write_batch(
                s.num_local_ranks,
                [&](int src) { return D(ml.c2_ack_st_ptr(s.node_id, src)); },
                gslot + 1);
            if (r != CUDA_SUCCESS) return r;
            if (K > 0 && st >= K - 1) {
                r = do_c3(st - (K - 1));
                if (r != CUDA_SUCCESS) return r;
            }
        }
    }
    for (int i = 0; i < K - 1; ++i) {
        CUresult r = do_c3(s.send_times - (K - 1) + i);
        if (r != CUDA_SUCCESS) return r;
    }
    for (const auto& op : s.self_ops) {
        CUresult r = b.copy(op);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

// Walk c2_stream ops (used only when dual_stream == true): self-copy first
// (overlaps with slot-0 c1 pushes), then c2 drains (and lagged c3 for multi-node).
template <class B>
static CUresult sg_walk_c2_stream(
    B& b,
    const SGZeroSmSchedule& s,
    const SgHostMemLayout& ml,
    size_t base_gslot,
    ZeroSmHostCord* host_cord) {
    if (!s.dual_stream) return CUDA_SUCCESS;
    auto D = [](void* p) { return reinterpret_cast<CUdeviceptr>(p); };
    const bool use_host_cord = (host_cord != nullptr) && !s.is_single_node;

    // Issue self-copy right at the start to overlap with slot-0 c1 NVL pushes.
    for (const auto& op : s.self_ops) {
        CUresult r = b.copy(op);
        if (r != CUDA_SUCCESS) return r;
    }

    if (s.is_single_node) {
        for (int st = 0; st < s.send_times; ++st) {
            const size_t gslot = base_gslot + static_cast<size_t>(st);
            for (int step = 1; step < s.num_local_ranks; ++step) {
                const int src_peer = (s.local_rank + s.num_local_ranks - step) % s.num_local_ranks;
                CUresult r = b.wait_single(D(ml.c2_got_ld_ptr(0, src_peer)), gslot + 1);
                if (r != CUDA_SUCCESS) return r;
                for (const auto& op : s.c2_peer_ops[st][src_peer]) {
                    r = b.copy(op);
                    if (r != CUDA_SUCCESS) return r;
                }
                r = b.write_single(D(ml.c2_ack_st_ptr(0, src_peer)), gslot + 1);
                if (r != CUDA_SUCCESS) return r;
            }
        }
        return CUDA_SUCCESS;
    }

    const int K = std::min(s.send_times, std::min(s.R, 2));
    auto do_c3 = [&](int c3_st) -> CUresult {
        const size_t c3_gslot = base_gslot + static_cast<size_t>(c3_st);
        const int n_remote = s.num_nodes - 1;
        CUresult r = b.wait_batch(
            n_remote,
            [&](int idx) {
                const int N = (idx < s.node_id) ? idx : (idx + 1);
                return use_host_cord
                    ? static_cast<CUdeviceptr>(host_cord->dev_sg_c3_signal(N))
                    : D(ml.c3_signal_ptr(N));
            },
            c3_gslot + 1);
        if (r != CUDA_SUCCESS) return r;
        for (const auto& op : s.c3_ops[c3_st]) {
            r = b.copy(op);
            if (r != CUDA_SUCCESS) return r;
        }
        return b.write_batch(
            n_remote,
            [&](int idx) {
                const int N = (idx < s.node_id) ? idx : (idx + 1);
                return use_host_cord
                    ? static_cast<CUdeviceptr>(host_cord->dev_sg_c3_ack(N))
                    : D(ml.c3_ack_ptr(N));
            },
            c3_gslot + 1);
    };

    for (int st = 0; st < s.send_times; ++st) {
        const size_t gslot = base_gslot + static_cast<size_t>(st);
        CUresult r = b.wait_batch(
            s.num_local_ranks,
            [&](int src) { return D(ml.c2_got_ld_ptr(s.node_id, src)); },
            gslot + 1);
        if (r != CUDA_SUCCESS) return r;
        for (const auto& op : s.c2_ops[st]) {
            r = b.copy(op);
            if (r != CUDA_SUCCESS) return r;
        }
        r = b.write_batch(
            s.num_local_ranks,
            [&](int src) { return D(ml.c2_ack_st_ptr(s.node_id, src)); },
            gslot + 1);
        if (r != CUDA_SUCCESS) return r;
        if (K > 0 && st >= K - 1) {
            r = do_c3(st - (K - 1));
            if (r != CUDA_SUCCESS) return r;
        }
    }
    for (int i = 0; i < K - 1; ++i) {
        CUresult r = do_c3(s.send_times - (K - 1) + i);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

struct SGZeroSmGraphKey {
    void* signal_buffer = nullptr;
    void* peer_scratch = nullptr;
    int num_tensors = 0;
    int unroll = 0;
    int nvl_ring = 0;
    int rdma_ring = 0;
    int num_local_ranks = 0;
    int num_ranks = 0;
    bool uses_host_cord = false;
    // Per-tensor geometry: [src_X, src_Y, src_Z, dst_X, dst_Y, dst_Z, src_row_stride]
    std::vector<size_t> geom;

    bool operator==(const SGZeroSmGraphKey& o) const {
        return signal_buffer == o.signal_buffer &&
               peer_scratch == o.peer_scratch &&
               num_tensors == o.num_tensors &&
               unroll == o.unroll &&
               nvl_ring == o.nvl_ring &&
               rdma_ring == o.rdma_ring &&
               num_local_ranks == o.num_local_ranks &&
               num_ranks == o.num_ranks &&
               uses_host_cord == o.uses_host_cord &&
               geom == o.geom;
    }
};

struct SGZeroSmGraphKeyHash {
    static void mix(size_t& h, size_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 12) + (h >> 4);
    }
    size_t operator()(const SGZeroSmGraphKey& k) const {
        size_t h = std::hash<void*>()(k.signal_buffer);
        mix(h, std::hash<void*>()(k.peer_scratch));
        mix(h, std::hash<int>()(k.num_tensors));
        mix(h, std::hash<int>()(k.unroll));
        mix(h, std::hash<int>()(k.nvl_ring));
        mix(h, std::hash<int>()(k.rdma_ring));
        mix(h, std::hash<int>()(k.num_local_ranks));
        mix(h, std::hash<int>()(k.num_ranks));
        mix(h, std::hash<bool>()(k.uses_host_cord));
        for (size_t g : k.geom) mix(h, std::hash<size_t>()(g));
        return h;
    }
};

struct SGZeroSmGraphCache {
    CUgraph c1_graph = nullptr;
    CUgraphExec c1_exec = nullptr;
    std::vector<CUgraphNode> c1_nodes;

    CUgraph c2_graph = nullptr;
    CUgraphExec c2_exec = nullptr;
    std::vector<CUgraphNode> c2_nodes;

    CUgraph cord_graph = nullptr;
    CUgraphExec cord_exec = nullptr;
    CUgraphNode cord_node = nullptr;
    std::shared_ptr<deep_jit::cuda::Kernel> cord_kernel;

    // Auxiliary 0SM host-coordinator relay graphs (used when ib_verbs backend & nvl > 1).
    CUgraph host_sync_graph = nullptr;
    CUgraphExec host_sync_exec = nullptr;
    std::vector<CUgraphNode> host_sync_nodes;

    CUgraph c2_ack_relay_graph = nullptr;
    CUgraphExec c2_ack_relay_exec = nullptr;
    std::vector<CUgraphNode> c2_ack_relay_nodes;

    ~SGZeroSmGraphCache() {
        if (c1_exec) cuGraphExecDestroy(c1_exec);
        if (c1_graph) cuGraphDestroy(c1_graph);
        if (c2_exec) cuGraphExecDestroy(c2_exec);
        if (c2_graph) cuGraphDestroy(c2_graph);
        if (cord_exec) cuGraphExecDestroy(cord_exec);
        if (cord_graph) cuGraphDestroy(cord_graph);
        if (host_sync_exec) cuGraphExecDestroy(host_sync_exec);
        if (host_sync_graph) cuGraphDestroy(host_sync_graph);
        if (c2_ack_relay_exec) cuGraphExecDestroy(c2_ack_relay_exec);
        if (c2_ack_relay_graph) cuGraphDestroy(c2_ack_relay_graph);
    }
};

static std::unordered_map<SGZeroSmGraphKey, std::shared_ptr<SGZeroSmGraphCache>, SGZeroSmGraphKeyHash>
    g_sg_zero_sm_graph_cache;
static std::mutex g_sg_zero_sm_graph_cache_mutex;

static SGZeroSmGraphKey make_sg_zero_sm_graph_key(
    const std::vector<TensorLayout>& layouts,
    const std::vector<TensorLayout>& rlayouts,
    const std::vector<uint64_t>& src_row_strides,
    void* signal_buffer,
    void* peer_scratch,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    int num_local_ranks,
    int num_ranks,
    bool uses_host_cord) {
    SGZeroSmGraphKey key;
    key.signal_buffer = signal_buffer;
    key.peer_scratch = peer_scratch;
    key.num_tensors = static_cast<int>(layouts.size());
    key.unroll = unroll;
    key.nvl_ring = nvl_ring;
    key.rdma_ring = rdma_ring;
    key.num_local_ranks = num_local_ranks;
    key.num_ranks = num_ranks;
    key.uses_host_cord = uses_host_cord;
    key.geom.reserve(static_cast<size_t>(key.num_tensors) * 7);
    for (int i = 0; i < key.num_tensors; ++i) {
        key.geom.push_back(layouts[i].get_X());
        key.geom.push_back(layouts[i].get_Y());
        key.geom.push_back(layouts[i].get_Z());
        key.geom.push_back(rlayouts[i].get_X());
        key.geom.push_back(rlayouts[i].get_Y());
        key.geom.push_back(rlayouts[i].get_Z());
        key.geom.push_back(static_cast<size_t>(src_row_strides[i]));
    }
    return key;
}

static std::shared_ptr<deep_jit::cuda::Kernel> compile_sg_zero_sm_cord_kernel() {
    auto& rt = pace::jit::get_runtime();
    return rt.compile(
        "pace_sg_zero_sm_cord",
        "#include <pace_jit/sg/sg_zero_sm_cord_kernel.cuh>\n");
}

static void launch_sg_zero_sm_cord_kernel(
    const std::shared_ptr<deep_jit::cuda::Kernel>& kernel,
    cudaStream_t stream,
    ncclWindow_t gin_win,
    void* signal_buffer,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t current_slot,
    size_t work_slots,
    size_t last_slot_bytes,
    int round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm) {
    auto& rt = pace::jit::get_runtime();
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .grid_dim = dim3(1, 1, 1),
            .block_dim = dim3(128, 1, 1),
        },
        gin_win,
        signal_buffer,
        unroll,
        nvl_ring,
        rdma_ring,
        current_slot,
        work_slots,
        last_slot_bytes,
        round_n,
        rank,
        num_local_ranks,
        num_ranks,
        dev_comm);
}

static SGZeroSmGraphCache* capture_sg_zero_sm_graph(
    const SGZeroSmSchedule& sched,
    const SgHostMemLayout& ml,
    ncclWindow_t gin_win,
    void* signal_buffer,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t base_gslot,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    CUstreamBatchMemOpParams* mparam,
    ncclDevComm dev_comm,
    cudaStream_t c1_stream,
    cudaStream_t c2_stream,
    ZeroSmHostCord* host_cord,
    cudaStream_t host_sync_stream,
    cudaStream_t c2_ack_relay_stream) {
    auto cache = std::make_unique<SGZeroSmGraphCache>();
    const bool use_host_cord = (host_cord != nullptr) && !sched.is_single_node;

    // Compile cord kernel BEFORE entering CUDA stream capture (gin_cord fallback only).
    if (!sched.is_single_node && !use_host_cord) {
        cache->cord_kernel = compile_sg_zero_sm_cord_kernel();
        static thread_local cudaStream_t cap_stream = nullptr;
        if (!cap_stream) {
            CUDACHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
        }
        CUDACHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed));
        launch_sg_zero_sm_cord_kernel(
            cache->cord_kernel, cap_stream, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring,
            base_gslot, static_cast<size_t>(sched.send_times), sched.last_slot_bytes,
            capture_round_n, rank, num_local_ranks, num_ranks, dev_comm);
        CUDACHECK(cudaStreamEndCapture(cap_stream, &cache->cord_graph));
    }

    if (use_host_cord && num_local_ranks > 1) {
        CUDACHECK(cudaStreamBeginCapture(host_sync_stream, cudaStreamCaptureModeRelaxed));
        {
            SGZeroSmEmit emit_sync{host_sync_stream, mparam};
            (void)sg_walk_host_sync(emit_sync, sched, ml, host_cord, base_gslot);
        }
        CUDACHECK(cudaStreamEndCapture(host_sync_stream, &cache->host_sync_graph));

        CUDACHECK(cudaStreamBeginCapture(c2_ack_relay_stream, cudaStreamCaptureModeRelaxed));
        {
            SGZeroSmEmit emit_ack{c2_ack_relay_stream, mparam};
            (void)sg_walk_c2_ack_relay(emit_ack, sched, ml, host_cord, base_gslot);
        }
        CUDACHECK(cudaStreamEndCapture(c2_ack_relay_stream, &cache->c2_ack_relay_graph));
    }

    // Capture c1_stream graph
    CUDACHECK(cudaStreamBeginCapture(c1_stream, cudaStreamCaptureModeRelaxed));
    {
        SGZeroSmEmit emit1{c1_stream, mparam};
        (void)sg_walk_c1_stream(emit1, sched, ml, base_gslot, host_cord);
    }
    CUDACHECK(cudaStreamEndCapture(c1_stream, &cache->c1_graph));

    // Capture c2_stream graph (dual-stream mode only)
    if (sched.dual_stream) {
        CUDACHECK(cudaStreamBeginCapture(c2_stream, cudaStreamCaptureModeRelaxed));
        {
            SGZeroSmEmit emit2{c2_stream, mparam};
            (void)sg_walk_c2_stream(emit2, sched, ml, base_gslot, host_cord);
        }
        CUDACHECK(cudaStreamEndCapture(c2_stream, &cache->c2_graph));
    }

    if (!cache->c1_graph) return nullptr;
    CUDACHECK(cudaGraphInstantiate(&cache->c1_exec, cache->c1_graph, nullptr, nullptr, 0));
    {
        size_t n = 0;
        CUCHECK(cuGraphGetNodes(cache->c1_graph, nullptr, &n));
        cache->c1_nodes.resize(n);
        if (n > 0) CUCHECK(cuGraphGetNodes(cache->c1_graph, cache->c1_nodes.data(), &n));
    }

    if (sched.dual_stream) {
        if (!cache->c2_graph) return nullptr;
        CUDACHECK(cudaGraphInstantiate(&cache->c2_exec, cache->c2_graph, nullptr, nullptr, 0));
        size_t n = 0;
        CUCHECK(cuGraphGetNodes(cache->c2_graph, nullptr, &n));
        cache->c2_nodes.resize(n);
        if (n > 0) CUCHECK(cuGraphGetNodes(cache->c2_graph, cache->c2_nodes.data(), &n));
    }

    if (!sched.is_single_node && !use_host_cord) {
        if (!cache->cord_graph) return nullptr;
        CUDACHECK(cudaGraphInstantiate(&cache->cord_exec, cache->cord_graph, nullptr, nullptr, 0));
        size_t cn = 0;
        CUCHECK(cuGraphGetNodes(cache->cord_graph, nullptr, &cn));
        if (cn != 1) return nullptr;
        CUCHECK(cuGraphGetNodes(cache->cord_graph, &cache->cord_node, &cn));
    }

    if (use_host_cord && num_local_ranks > 1) {
        if (!cache->host_sync_graph || !cache->c2_ack_relay_graph) return nullptr;
        CUDACHECK(cudaGraphInstantiate(&cache->host_sync_exec, cache->host_sync_graph, nullptr, nullptr, 0));
        size_t hn = 0;
        CUCHECK(cuGraphGetNodes(cache->host_sync_graph, nullptr, &hn));
        cache->host_sync_nodes.resize(hn);
        if (hn > 0) CUCHECK(cuGraphGetNodes(cache->host_sync_graph, cache->host_sync_nodes.data(), &hn));

        CUDACHECK(cudaGraphInstantiate(&cache->c2_ack_relay_exec, cache->c2_ack_relay_graph, nullptr, nullptr, 0));
        size_t an = 0;
        CUCHECK(cuGraphGetNodes(cache->c2_ack_relay_graph, nullptr, &an));
        cache->c2_ack_relay_nodes.resize(an);
        if (an > 0) CUCHECK(cuGraphGetNodes(cache->c2_ack_relay_graph, cache->c2_ack_relay_nodes.data(), &an));
    }

    return cache.release();
}

static CUresult update_sg_zero_sm_exec(
    const SGZeroSmSchedule& sched,
    const SgHostMemLayout& ml,
    ncclWindow_t gin_win,
    void* signal_buffer,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t base_gslot,
    int capture_round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    SGZeroSmGraphCache* cache,
    CUcontext ctx,
    CUstreamBatchMemOpParams* mparam,
    ZeroSmHostCord* host_cord) {
    const bool use_host_cord = (host_cord != nullptr) && !sched.is_single_node;

    if (!sched.is_single_node && !use_host_cord && cache->cord_exec) {
        CUDA_KERNEL_NODE_PARAMS kp;
        CUresult r = cuGraphKernelNodeGetParams(cache->cord_node, &kp);
        if (r != CUDA_SUCCESS) return r;
        ncclWindow_t l_gin_win = gin_win;
        void* l_signal_buffer = signal_buffer;
        int l_unroll = unroll;
        int l_nvl_ring = nvl_ring;
        int l_rdma_ring = rdma_ring;
        size_t l_current_slot = base_gslot;
        size_t l_work_slots = static_cast<size_t>(sched.send_times);
        size_t l_last_slot_bytes = sched.last_slot_bytes;
        int l_round_n = capture_round_n;
        int l_rank = rank;
        int l_num_local_ranks = num_local_ranks;
        int l_num_ranks = num_ranks;
        ncclDevComm l_dev_comm = dev_comm;
        void* args[] = {
            &l_gin_win, &l_signal_buffer, &l_unroll, &l_nvl_ring, &l_rdma_ring,
            &l_current_slot, &l_work_slots, &l_last_slot_bytes, &l_round_n,
            &l_rank, &l_num_local_ranks, &l_num_ranks, &l_dev_comm,
        };
        kp.kernelParams = args;
        r = cuGraphExecKernelNodeSetParams(cache->cord_exec, cache->cord_node, &kp);
        if (r != CUDA_SUCCESS) return r;
    }

    if (use_host_cord && num_local_ranks > 1) {
        {
            SGZeroSmPatch ps{cache->host_sync_exec, &cache->host_sync_nodes, 0, ctx, mparam};
            CUresult r = sg_walk_host_sync(ps, sched, ml, host_cord, base_gslot);
            if (r != CUDA_SUCCESS || ps.idx != cache->host_sync_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
        }
        {
            SGZeroSmPatch pa{cache->c2_ack_relay_exec, &cache->c2_ack_relay_nodes, 0, ctx, mparam};
            CUresult r = sg_walk_c2_ack_relay(pa, sched, ml, host_cord, base_gslot);
            if (r != CUDA_SUCCESS || pa.idx != cache->c2_ack_relay_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
        }
    }

    {
        SGZeroSmPatch patch1{cache->c1_exec, &cache->c1_nodes, 0, ctx, mparam};
        CUresult r = sg_walk_c1_stream(patch1, sched, ml, base_gslot, host_cord);
        if (r != CUDA_SUCCESS) return r;
        if (patch1.idx != cache->c1_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
    }

    if (sched.dual_stream) {
        SGZeroSmPatch patch2{cache->c2_exec, &cache->c2_nodes, 0, ctx, mparam};
        CUresult r = sg_walk_c2_stream(patch2, sched, ml, base_gslot, host_cord);
        if (r != CUDA_SUCCESS) return r;
        if (patch2.idx != cache->c2_nodes.size()) return CUDA_ERROR_INVALID_VALUE;
    }

    return CUDA_SUCCESS;
}

static void execute_sg_zero_sm_direct(
    const SGZeroSmSchedule& sched,
    const SgHostMemLayout& ml,
    ncclWindow_t gin_win,
    void* signal_buffer,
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
    cudaStream_t stream,
    cudaStream_t c1_stream,
    cudaStream_t c2_stream,
    ZeroSmHostCord* host_cord,
    cudaStream_t host_sync_stream,
    cudaStream_t c2_ack_relay_stream) {
    const size_t base_gslot = total_send_slots;
    const bool use_host_cord = (host_cord != nullptr) && !sched.is_single_node;
    if (!sched.is_single_node) {
        if (use_host_cord) {
            host_cord->enqueue_sg_op(SgHostOp{base_gslot, sched.send_times, sched.last_slot_bytes});
            if (num_local_ranks > 1) {
                SGZeroSmEmit emit_sync{host_sync_stream, mparam};
                (void)sg_walk_host_sync(emit_sync, sched, ml, host_cord, base_gslot);
                SGZeroSmEmit emit_ack{c2_ack_relay_stream, mparam};
                (void)sg_walk_c2_ack_relay(emit_ack, sched, ml, host_cord, base_gslot);
            }
        } else {
            auto cord_kernel = compile_sg_zero_sm_cord_kernel();
            launch_sg_zero_sm_cord_kernel(
                cord_kernel, stream, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring,
                base_gslot, static_cast<size_t>(sched.send_times), sched.last_slot_bytes,
                capture_round_n, rank, num_local_ranks, num_ranks, dev_comm);
        }
    }
    SGZeroSmEmit emit1{c1_stream, mparam};
    (void)sg_walk_c1_stream(emit1, sched, ml, base_gslot, host_cord);
    if (sched.dual_stream) {
        SGZeroSmEmit emit2{c2_stream, mparam};
        (void)sg_walk_c2_stream(emit2, sched, ml, base_gslot, host_cord);
    }
    total_send_slots += static_cast<size_t>(sched.send_times);
}

}  // namespace

void clear_sg_zero_sm_graph_cache() {
    std::lock_guard<std::mutex> lock(g_sg_zero_sm_graph_cache_mutex);
    g_sg_zero_sm_graph_cache.clear();
}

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
    bool use_graph,
    bool force_graph_capture,
    int min_graph_nodes,
    void* peer_scratch,
    ZeroSmHostCord* host_cord,
    cudaStream_t host_sync_stream,
    cudaStream_t c2_ack_relay_stream) {
    (void)gin_buffer;
    if (num_sms > 0) {
        printf("[rank %d]: scattergatherfunc num_sms > 0 is not implemented yet\n", rank);
        return;
    }
    if (layouts.empty()) return;

    const size_t slot_bytes = sizeof(int4) * GIN_CTA_THREADS * static_cast<size_t>(unroll);
    SgHostMemLayout ml(p2p_ptrs, nvl_ring, rdma_ring, slot_bytes, rank, num_local_ranks, num_ranks);

    const size_t base_gslot = total_send_slots;
    SGZeroSmSchedule sched = build_sg_zero_sm_schedule(
        layouts, rlayouts, src_row_strides, ml, slot_bytes, base_gslot,
        rank, num_local_ranks, num_ranks, peer_scratch);
    if (sched.send_times == 0) return;

    const bool use_host_cord = (host_cord != nullptr) && !sched.is_single_node;

    // Count estimated graph nodes using the exact schedule walkers.
    SGZeroSmCount counter;
    (void)sg_walk_c1_stream(counter, sched, ml, base_gslot, host_cord);
    if (sched.dual_stream) {
        (void)sg_walk_c2_stream(counter, sched, ml, base_gslot, host_cord);
    }
    const int est_nodes = counter.nodes + (sched.is_single_node ? 0 : 1);
    const bool can_use_graph = use_graph && (est_nodes >= min_graph_nodes);

    if (!can_use_graph) {
        execute_sg_zero_sm_direct(
            sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
            capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
            stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
        return;
    }

    cudaStreamCaptureStatus cs_status = cudaStreamCaptureStatusNone;
    CUDACHECK(cudaStreamIsCapturing(stream, &cs_status));
    if (cs_status != cudaStreamCaptureStatusNone) {
        execute_sg_zero_sm_direct(
            sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
            capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
            stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
        return;
    }
    CUDACHECK(cudaStreamIsCapturing(c1_stream, &cs_status));
    if (cs_status != cudaStreamCaptureStatusNone) {
        execute_sg_zero_sm_direct(
            sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
            capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
            stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
        return;
    }
    if (sched.dual_stream) {
        CUDACHECK(cudaStreamIsCapturing(c2_stream, &cs_status));
        if (cs_status != cudaStreamCaptureStatusNone) {
            execute_sg_zero_sm_direct(
                sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
            return;
        }
    }
    if (use_host_cord && num_local_ranks > 1) {
        CUDACHECK(cudaStreamIsCapturing(host_sync_stream, &cs_status));
        if (cs_status != cudaStreamCaptureStatusNone) {
            execute_sg_zero_sm_direct(
                sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
            return;
        }
        CUDACHECK(cudaStreamIsCapturing(c2_ack_relay_stream, &cs_status));
        if (cs_status != cudaStreamCaptureStatusNone) {
            execute_sg_zero_sm_direct(
                sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
            return;
        }
    }

    std::shared_ptr<SGZeroSmGraphCache> active;
    if (force_graph_capture) {
        SGZeroSmGraphCache* fresh = capture_sg_zero_sm_graph(
            sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, base_gslot,
            capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
            c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
        if (!fresh) {
            execute_sg_zero_sm_direct(
                sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
            return;
        }
        active.reset(fresh);
    } else {
        SGZeroSmGraphKey key = make_sg_zero_sm_graph_key(
            layouts, rlayouts, src_row_strides, signal_buffer, peer_scratch,
            unroll, nvl_ring, rdma_ring, num_local_ranks, num_ranks, use_host_cord);
        {
            std::lock_guard<std::mutex> lock(g_sg_zero_sm_graph_cache_mutex);
            auto it = g_sg_zero_sm_graph_cache.find(key);
            if (it != g_sg_zero_sm_graph_cache.end()) active = it->second;
        }
        if (!active) {
            SGZeroSmGraphCache* fresh = capture_sg_zero_sm_graph(
                sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, base_gslot,
                capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
            if (!fresh) {
                execute_sg_zero_sm_direct(
                    sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                    capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                    stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
                return;
            }
            std::shared_ptr<SGZeroSmGraphCache> ours(fresh);
            std::lock_guard<std::mutex> lock(g_sg_zero_sm_graph_cache_mutex);
            auto [it, inserted] = g_sg_zero_sm_graph_cache.try_emplace(key, std::move(ours));
            active = it->second;
            if (!inserted) {
                // Another thread populated the cache first; patch it for this call.
                CUcontext cur_ctx = nullptr;
                CUresult res = cuCtxGetCurrent(&cur_ctx);
                if (res == CUDA_SUCCESS) {
                    res = update_sg_zero_sm_exec(
                        sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, base_gslot,
                        capture_round_n, rank, num_local_ranks, num_ranks, dev_comm,
                        active.get(), cur_ctx, mparam, host_cord);
                }
                if (res != CUDA_SUCCESS) {
                    execute_sg_zero_sm_direct(
                        sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                        capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                        stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
                    return;
                }
            }
        } else {
            CUcontext cur_ctx = nullptr;
            CUresult res = cuCtxGetCurrent(&cur_ctx);
            if (res == CUDA_SUCCESS) {
                res = update_sg_zero_sm_exec(
                    sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, base_gslot,
                    capture_round_n, rank, num_local_ranks, num_ranks, dev_comm,
                    active.get(), cur_ctx, mparam, host_cord);
            }
            if (res != CUDA_SUCCESS) {
                {
                    std::lock_guard<std::mutex> lock(g_sg_zero_sm_graph_cache_mutex);
                    auto it = g_sg_zero_sm_graph_cache.find(key);
                    if (it != g_sg_zero_sm_graph_cache.end() && it->second == active) {
                        g_sg_zero_sm_graph_cache.erase(it);
                    }
                }
                active.reset();
                execute_sg_zero_sm_direct(
                    sched, ml, gin_win, signal_buffer, unroll, nvl_ring, rdma_ring, total_send_slots,
                    capture_round_n, rank, num_local_ranks, num_ranks, mparam, dev_comm,
                    stream, c1_stream, c2_stream, host_cord, host_sync_stream, c2_ack_relay_stream);
                return;
            }
        }
    }

    if (use_host_cord) {
        host_cord->enqueue_sg_op(SgHostOp{base_gslot, sched.send_times, sched.last_slot_bytes});
        if (num_local_ranks > 1) {
            CUCHECK(cuGraphLaunch(active->host_sync_exec, static_cast<CUstream>(host_sync_stream)));
            CUCHECK(cuGraphLaunch(active->c2_ack_relay_exec, static_cast<CUstream>(c2_ack_relay_stream)));
        }
    } else if (!sched.is_single_node) {
        CUCHECK(cuGraphLaunch(active->cord_exec, static_cast<CUstream>(stream)));
    }
    CUCHECK(cuGraphLaunch(active->c1_exec, static_cast<CUstream>(c1_stream)));
    if (sched.dual_stream) {
        CUCHECK(cuGraphLaunch(active->c2_exec, static_cast<CUstream>(c2_stream)));
    }
    total_send_slots += static_cast<size_t>(sched.send_times);
}

// ============================================================================
// SM-Resident SG DeepJIT Dispatcher (3D TMA / 1D TMA / ThreadCopy P2P / Multi-Node)
// ============================================================================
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
    int kernel_backend,
    uint64_t in_D_bytes) {
    if (num_tensors == 0) return;

    const int num_nodes = num_ranks / num_local_ranks;
    const bool is_single_node = (num_nodes == 1);
    void** p2p_ptrs_dev = reinterpret_cast<void**>(signal_buffer);
    const size_t rdma_unroll = static_cast<size_t>(unroll);

    int flat_mode = 3;
    bool f4_aligned = true;
    bool f8_aligned = true;
    bool all_dense = true;
    bool any_general_strided_h = false;
    size_t total_f4_host = 0;

    for (int i = 0; i < num_tensors; ++i) {
        const uint64_t in_ptr = args_host[8 * i + 0];
        const uint64_t in_X = args_host[8 * i + 1];
        const uint64_t in_stride_s = args_host[8 * i + 2];
        const uint64_t in_Z = args_host[8 * i + 3];
        const uint64_t out_ptr = args_host[8 * i + 4];
        const uint64_t out_X = args_host[8 * i + 5];
        const uint64_t in_stride_h = args_host[8 * i + 6];
        const uint64_t out_Z = args_host[8 * i + 7];

        const int this_tensor_flat = (in_X == 1 ? 1 : 0) | ((out_X == 1 ? 1 : 0) << 1);
        flat_mode &= this_tensor_flat;

        f4_aligned &= (in_ptr % 16 == 0);
        f4_aligned &= (in_Z % 16 == 0);
        f4_aligned &= (out_ptr % 16 == 0);
        f4_aligned &= (out_Z % 16 == 0);
        f4_aligned &= (in_stride_s % 16 == 0);
        f4_aligned &= (in_stride_h % 16 == 0);

        f8_aligned &= (in_ptr % 32 == 0);
        f8_aligned &= (in_Z % 32 == 0);
        f8_aligned &= (out_ptr % 32 == 0);
        f8_aligned &= (out_Z % 32 == 0);

        const uint64_t row_bytes = (scatter_dim == 0) ? out_Z : (in_Z * static_cast<uint64_t>(num_ranks));
        const uint64_t S_i = (scatter_dim == 0) ? (out_X * static_cast<uint64_t>(num_ranks)) : in_X;
        const uint64_t H_i = (in_D_bytes > 0)
            ? ((scatter_dim == 0) ? (out_Z / in_D_bytes) : ((in_Z / in_D_bytes) * static_cast<uint64_t>(num_ranks)))
            : 1;
        const bool general_strided_h =
            (in_D_bytes > 0) &&
            ((H_i > 1 && in_stride_h != in_D_bytes) || (S_i > 1 && in_stride_s < row_bytes));
        if (general_strided_h) {
            any_general_strided_h = true;
            all_dense = false;
            f8_aligned = false;
        } else if (S_i > 1 && in_stride_s != row_bytes) {
            all_dense = false;
            f8_aligned = false;
        }
        total_f4_host += static_cast<size_t>(in_X * in_Z / sizeof(float4));
    }
    if (any_general_strided_h) {
        flat_mode &= ~1;
    }
    HOST_ASSERT(f4_aligned);
    if (total_f4_host == 0) return;

    auto& rt = pace::jit::get_runtime();
    const auto backend = pace::jit::resolve_kernel_backend(kernel_backend);

    // ------------------------------------------------------------------------
    // Path 0: Hardware 3D TMA Any-Topology Kernel (single-rank, NVL hypernode,
    //         pure-RDMA p2p_domain_size=1, hierarchical multi-node NVL+RDMA;
    //         contiguous OR arbitrary non-contiguous 3D (S, H, D); multi-tensor)
    // ------------------------------------------------------------------------
    if (backend == pace::jit::KernelBackend::TMA &&
        num_local_ranks >= 1 &&
        num_nodes >= 1 &&
        in_D_bytes >= 16 &&
        (in_D_bytes % 16) == 0 &&
        (in_D_bytes / 8) <= 256 &&
        rdma_unroll >= 1) {
        constexpr size_t kTma3dChunkBytes = 16384;
        const size_t slot_bytes = rdma_unroll * GIN_CTA_THREADS * sizeof(float4);
        const int device_smem = pace::jit::get_device_smem_bytes();
        const int ack_prog_bytes = (num_nodes > 1 && num_local_ranks >= 2)
            ? (num_nodes * static_cast<int>(sizeof(uint32_t)))
            : 0;
        const int meta_pad_bytes = static_cast<int>(
            align_up(static_cast<size_t>(512 + ack_prog_bytes), static_cast<size_t>(1024)));

        // Self copy is folded into Recv Load/Store warps reusing recv_smem (0 extra self stages),
        // freeing 32 KiB SMEM so Hopper/Blackwell reaches kStages=7 (224 KiB + 1 KiB meta <= 227 KiB).
        int tma3d_stages = 0;
        int smem_bytes = 0;
        for (int cand : {7, 6, 5, 4, 2}) {
            const int need = meta_pad_bytes + (2 * cand) * static_cast<int>(kTma3dChunkBytes);
            if (need <= device_smem) {
                tma3d_stages = cand;
                smem_bytes = need;
                break;
            }
        }

        if (tma3d_stages >= 2) {
            struct Tma3dTensorPlan {
                bool empty = true;
                CUtensorMap in_tmap{};
                CUtensorMap out_tmap{};
                uint8_t* out_ptr = nullptr;
                size_t S_chunk = 0;
                size_t H_chunk = 0;
                size_t box_H = 0;
                size_t box_S = 0;
                size_t tile_row_bytes = 0;
                size_t tile_bytes = 0;
                bool out_use_3d = true;
            };

            std::vector<Tma3dTensorPlan> plans(static_cast<size_t>(num_tensors));
            bool all_tma3d_ok = true;
            const uint64_t D_u64 = in_D_bytes / 8;
            constexpr uint64_t kMaxTmaStride = (1ULL << 40);
            constexpr uint64_t kMaxTmaDim = 0xFFFFFFFFULL;

            for (int i = 0; i < num_tensors; ++i) {
                const uint64_t in_X_i = args_host[8 * i + 1];
                const uint64_t in_Z_i = args_host[8 * i + 3];
                if (in_X_i == 0 || in_Z_i == 0) {
                    continue;
                }
                const uint64_t S_chunk = (scatter_dim == 0) ? args_host[8 * i + 5] : args_host[8 * i + 1];
                const uint64_t H_chunk = ((scatter_dim == 0) ? args_host[8 * i + 7] : args_host[8 * i + 3]) / in_D_bytes;
                const uint64_t S_full = (scatter_dim == 0) ? (S_chunk * static_cast<uint64_t>(num_ranks)) : S_chunk;
                const uint64_t H_full = (scatter_dim == 1) ? (H_chunk * static_cast<uint64_t>(num_ranks)) : H_chunk;
                const uint64_t out_H_full = (scatter_dim == 0) ? (H_chunk * static_cast<uint64_t>(num_ranks)) : H_chunk;
                const uint64_t out_S_full = (scatter_dim == 1) ? (S_chunk * static_cast<uint64_t>(num_ranks)) : S_chunk;
                const uint64_t in_stride_s = args_host[8 * i + 2];
                const uint64_t in_stride_h = args_host[8 * i + 6];

                const size_t max_box_H = std::min<size_t>(
                    static_cast<size_t>(H_chunk),
                    std::min<size_t>(256, kTma3dChunkBytes / static_cast<size_t>(in_D_bytes)));
                size_t box_H = 0;
                if (H_chunk <= max_box_H) {
                    box_H = static_cast<size_t>(H_chunk);
                } else {
                    for (size_t d = max_box_H; d >= 1; --d) {
                        if (H_chunk % d == 0) {
                            box_H = d;
                            break;
                        }
                    }
                }
                const size_t tile_row_bytes = box_H * static_cast<size_t>(in_D_bytes);
                const size_t max_box_S = (tile_row_bytes > 0)
                    ? std::min<size_t>(
                          static_cast<size_t>(S_chunk),
                          std::min<size_t>(256, kTma3dChunkBytes / tile_row_bytes))
                    : 0;
                size_t box_S = max_box_S;
                const bool out_use_3d = (scatter_dim == 0) || (box_H < H_chunk);
                if (scatter_dim == 1 && box_H < H_chunk) {
                    box_S = 0;
                    for (size_t d = max_box_S; d >= 1; --d) {
                        if (S_chunk % d == 0) {
                            box_S = d;
                            break;
                        }
                    }
                }
                const size_t tile_bytes = box_S * tile_row_bytes;

                const uint64_t in_stride_h_safe = (in_stride_h > 0) ? in_stride_h : in_D_bytes;
                const uint64_t in_stride_s_safe = (in_stride_s > 0)
                    ? in_stride_s
                    : std::max<uint64_t>(in_D_bytes, H_full * in_stride_h_safe);
                const uint64_t out_stride_s = out_H_full * in_D_bytes;

                const bool tma3d_geom_ok =
                    (S_chunk >= 1 && H_chunk >= 1) &&
                    (box_H >= 1 && box_S >= 1) &&
                    (tile_bytes >= 16 && tile_bytes <= kTma3dChunkBytes && tile_bytes <= slot_bytes) &&
                    (H_full <= kMaxTmaDim && S_full <= kMaxTmaDim) &&
                    (out_H_full <= kMaxTmaDim && out_S_full <= kMaxTmaDim) &&
                    (in_stride_h_safe < kMaxTmaStride && in_stride_s_safe < kMaxTmaStride) &&
                    (!out_use_3d || out_stride_s < kMaxTmaStride);

                if (!tma3d_geom_ok) {
                    all_tma3d_ok = false;
                    break;
                }

                auto& plan = plans[static_cast<size_t>(i)];
                const cuuint64_t in_dims[3] = {D_u64, H_full, S_full};
                const cuuint64_t in_strides[2] = {in_stride_h_safe, in_stride_s_safe};
                const cuuint32_t box_dims[3] = {
                    static_cast<cuuint32_t>(D_u64),
                    static_cast<cuuint32_t>(box_H),
                    static_cast<cuuint32_t>(box_S),
                };
                const cuuint32_t elem_strides[3] = {1u, 1u, 1u};

                CUresult tmap_res = deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
                    &plan.in_tmap,
                    CU_TENSOR_MAP_DATA_TYPE_UINT64,
                    3u,
                    reinterpret_cast<void*>(args_host[8 * i + 0]),
                    in_dims,
                    in_strides,
                    box_dims,
                    elem_strides,
                    CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_NONE,
                    CU_TENSOR_MAP_L2_PROMOTION_NONE,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

                if (tmap_res == CUDA_SUCCESS && out_use_3d) {
                    const cuuint64_t out_dims[3] = {D_u64, out_H_full, out_S_full};
                    const cuuint64_t out_strides[2] = {in_D_bytes, out_stride_s};
                    tmap_res = deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
                        &plan.out_tmap,
                        CU_TENSOR_MAP_DATA_TYPE_UINT64,
                        3u,
                        reinterpret_cast<void*>(args_host[8 * i + 4]),
                        out_dims,
                        out_strides,
                        box_dims,
                        elem_strides,
                        CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_NONE,
                        CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                }

                if (tmap_res != CUDA_SUCCESS) {
                    all_tma3d_ok = false;
                    break;
                }

                plan.empty = false;
                plan.out_ptr = reinterpret_cast<uint8_t*>(args_host[8 * i + 4]);
                plan.S_chunk = static_cast<size_t>(S_chunk);
                plan.H_chunk = static_cast<size_t>(H_chunk);
                plan.box_H = box_H;
                plan.box_S = box_S;
                plan.tile_row_bytes = tile_row_bytes;
                plan.tile_bytes = tile_bytes;
                plan.out_use_3d = out_use_3d;
            }

            if (all_tma3d_ok) {
                const unsigned block_threads = (num_nodes > 1 && num_local_ranks >= 2) ? 192u : 128u;
                int* gmem_barrier = reinterpret_cast<int*>(signal_buffer);
                int signal_batch_override = 0;
                if (const char* env_sb = std::getenv("PACE_SG_SIGNAL_BATCH"); env_sb != nullptr && env_sb[0] != '\0') {
                    const int parsed = std::atoi(env_sb);
                    if (parsed > 0) signal_batch_override = parsed;
                }
                for (int i = 0; i < num_tensors; ++i) {
                    const auto& plan = plans[static_cast<size_t>(i)];
                    if (plan.empty) continue;

                    std::ostringstream tag;
                    tag << "pace_sg_tma3d_4w_nlr" << num_local_ranks
                        << "_nn" << num_nodes
                        << "_sd" << scatter_dim
                        << "_o3d" << (plan.out_use_3d ? 1 : 0)
                        << "_s" << tma3d_stages;
                    if (signal_batch_override > 0) {
                        tag << "_sb" << signal_batch_override;
                    }
                    std::ostringstream src;
                    src << "#define PACE_SG_TMA3D_NLR " << num_local_ranks << "\n"
                        << "#define PACE_SG_TMA3D_NUM_NODES " << num_nodes << "\n"
                        << "#define PACE_SG_TMA3D_SCATTER_DIM " << scatter_dim << "\n"
                        << "#define PACE_SG_TMA3D_OUT_USE_3D " << (plan.out_use_3d ? 1 : 0) << "\n"
                        << "#define PACE_SG_TMA3D_STAGES " << tma3d_stages << "\n"
                        << "#define PACE_SG_TMA3D_SIGNAL_BATCH " << signal_batch_override << "\n"
                        << "#include <pace_jit/sg/sg_tma_3d_kernel.cuh>\n";

                    const auto kernel = rt.compile(tag.str(), src.str());
                    rt.launch(
                        kernel,
                        deep_jit::cuda::LaunchOptions{
                            .stream = static_cast<CUstream>(stream),
                            .num_smem_bytes = smem_bytes,
                            .grid_dim = dim3(static_cast<unsigned>(num_sms), 1, 1),
                            .block_dim = dim3(block_threads, 1, 1),
                        },
                        plan.in_tmap,
                        plan.out_tmap,
                        plan.out_ptr,
                        plan.S_chunk,
                        plan.H_chunk,
                        plan.box_H,
                        plan.box_S,
                        plan.tile_row_bytes,
                        plan.tile_bytes,
                        gin_buffer,
                        p2p_ptrs_dev,
                        gmem_barrier,
                        nvl_ring,
                        rdma_ring,
                        rdma_unroll,
                        rank,
                        gin_win,
                        dev_comm,
                        capture_round_n);
                }
                return;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Path 1: TMA 1D Any-Topology Kernel (fallback when D_bytes > 2048 B, dense)
    // ------------------------------------------------------------------------
    if (backend == pace::jit::KernelBackend::TMA &&
        all_dense &&
        num_local_ranks >= 1 &&
        num_nodes >= 1 &&
        rdma_unroll >= 1) {
        const int device_smem = pace::jit::get_device_smem_bytes();
        const int ack_prog_bytes = (num_nodes > 1 && num_local_ranks >= 2)
            ? (num_nodes * static_cast<int>(sizeof(uint32_t)))
            : 0;
        const int meta_pad_bytes = static_cast<int>(
            align_up(static_cast<size_t>(512 + ack_prog_bytes), static_cast<size_t>(1024)));

        int flat_stages = 0;
        int smem_bytes = 0;
        for (int cand : {6, 5, 4, 2}) {
            const int need = meta_pad_bytes + 2 * cand * 16384;
            if (need <= device_smem) {
                flat_stages = cand;
                smem_bytes = need;
                break;
            }
        }

        if (flat_stages >= 2) {
            int* gmem_barrier = reinterpret_cast<int*>(signal_buffer);
            for (int i = 0; i < num_tensors; ++i) {
                const uint64_t in_X_i = args_host[8 * i + 1];
                const uint64_t in_Z_i = args_host[8 * i + 3];
                if (in_X_i == 0 || in_Z_i == 0) continue;

                const size_t num_rows = static_cast<size_t>((scatter_dim == 0) ? args_host[8 * i + 5] : args_host[8 * i + 1]);
                const size_t row_bytes = static_cast<size_t>((scatter_dim == 0) ? args_host[8 * i + 7] : args_host[8 * i + 3]);
                const bool use_hybrid = is_single_node && (num_rows > 1) && (row_bytes < 16384);
                const int tma_mode = use_hybrid ? 1 : 0;
                const unsigned block_threads = (num_nodes > 1 && num_local_ranks >= 2)
                    ? 192u
                    : ((tma_mode == 0) ? 128u : 256u);

                std::ostringstream tag;
                tag << "pace_sg_tma_nlr" << num_local_ranks
                    << "_nn" << num_nodes
                    << "_sd" << scatter_dim
                    << "_m" << tma_mode
                    << "_s" << flat_stages;
                std::ostringstream src;
                src << "#define PACE_SG_TMA_NLR " << num_local_ranks << "\n"
                    << "#define PACE_SG_TMA_NUM_NODES " << num_nodes << "\n"
                    << "#define PACE_SG_TMA_SCATTER_DIM " << scatter_dim << "\n"
                    << "#define PACE_SG_TMA_MODE " << tma_mode << "\n"
                    << "#define PACE_SG_TMA_FLAT_STAGES " << flat_stages << "\n"
                    << "#include <pace_jit/sg/sg_tma_kernel.cuh>\n";

                const auto kernel = rt.compile(tag.str(), src.str());
                const uint8_t* in_ptr = reinterpret_cast<const uint8_t*>(args_host[8 * i + 0]);
                uint8_t* out_ptr = reinterpret_cast<uint8_t*>(args_host[8 * i + 4]);

                rt.launch(
                    kernel,
                    deep_jit::cuda::LaunchOptions{
                        .stream = static_cast<CUstream>(stream),
                        .num_smem_bytes = smem_bytes,
                        .grid_dim = dim3(static_cast<unsigned>(num_sms), 1, 1),
                        .block_dim = dim3(block_threads, 1, 1),
                    },
                    in_ptr,
                    out_ptr,
                    num_rows,
                    row_bytes,
                    gin_buffer,
                    p2p_ptrs_dev,
                    gmem_barrier,
                    nvl_ring,
                    rdma_ring,
                    rdma_unroll,
                    rank,
                    gin_win,
                    dev_comm,
                    capture_round_n);
            }
            return;
        }
    }

    // ------------------------------------------------------------------------
    // Path 2: ThreadCopy Single-Node P2P Subgroup Kernel (any Nlr in [2..8])
    // ------------------------------------------------------------------------
    if (is_single_node && num_local_ranks >= 2 && num_local_ranks <= 8) {
        const int p2p_wp = 32 / (2 * num_local_ranks - 1);
        const int p2p_threads = p2p_wp * (2 * num_local_ranks - 1) * 32;
        const int p2p_kunroll = 4;

        const size_t slot_f4_host = rdma_unroll * GIN_CTA_THREADS;
        const size_t per_sm_f4 = (num_sms > 0) ? (total_f4_host / static_cast<size_t>(num_sms)) : total_f4_host;
        const size_t avg_slots_per_tensor_per_sm =
            per_sm_f4 / static_cast<size_t>(num_tensors) / slot_f4_host;
        const bool p2p_unified_view = !(num_tensors == 1 || avg_slots_per_tensor_per_sm >= 3);

        bool p2p_log_z = true;
        for (int i = 0; i < num_tensors; ++i) {
            const uint64_t src_Z = args_host[8 * i + 3];
            const uint64_t dst_Z = args_host[8 * i + 7];
            if (src_Z == 0 || (src_Z & (src_Z - 1)) != 0 ||
                dst_Z == 0 || (dst_Z & (dst_Z - 1)) != 0) {
                p2p_log_z = false;
                break;
            }
        }

        std::ostringstream tag;
        tag << "pace_sg_p2p_nlr" << num_local_ranks
            << "_wp" << p2p_wp
            << "_u" << p2p_kunroll
            << "_f8_" << (f8_aligned ? 1 : 0)
            << "_fl" << flat_mode
            << "_uv" << (p2p_unified_view ? 1 : 0)
            << "_lz" << (p2p_log_z ? 1 : 0)
            << "_sd" << scatter_dim
            << "_gsh" << (any_general_strided_h ? 1 : 0);

        std::ostringstream src;
        src << "#define PACE_SG_NLR " << num_local_ranks << "\n"
            << "#define PACE_SG_WP " << p2p_wp << "\n"
            << "#define PACE_SG_UNROLL " << p2p_kunroll << "\n"
            << "#define PACE_SG_F8 " << (f8_aligned ? 1 : 0) << "\n"
            << "#define PACE_SG_FLAT " << flat_mode << "\n"
            << "#define PACE_SG_UNIFIED_VIEW " << (p2p_unified_view ? 1 : 0) << "\n"
            << "#define PACE_SG_LOG_Z " << (p2p_log_z ? 1 : 0) << "\n"
            << "#define PACE_SG_SCATTER_DIM " << scatter_dim << "\n"
            << "#define PACE_SG_GENERAL_STRIDED_H " << (any_general_strided_h ? 1 : 0) << "\n"
            << "#include <pace_jit/sg/sg_thread_p2p_kernel.cuh>\n";

        const auto kernel = rt.compile(tag.str(), src.str());
        int* gmem_barrier = reinterpret_cast<int*>(signal_buffer);
        const size_t nargs = static_cast<size_t>(num_tensors);

        rt.launch(
            kernel,
            deep_jit::cuda::LaunchOptions{
                .stream = static_cast<CUstream>(stream),
                .grid_dim = dim3(static_cast<unsigned>(num_sms), 1, 1),
                .block_dim = dim3(static_cast<unsigned>(p2p_threads), 1, 1),
            },
            args_dev,
            nargs,
            gin_buffer,
            p2p_ptrs_dev,
            gmem_barrier,
            debug_buf,
            gin_win,
            nvl_ring,
            rdma_ring,
            rdma_unroll,
            capture_round_n,
            rank,
            num_ranks,
            dev_comm,
            scatter_dim,
            in_D_bytes);
        return;
    }

    // ------------------------------------------------------------------------
    // Path 3: ThreadCopy Multi-Node / Fallback Kernel
    // ------------------------------------------------------------------------
    const int c1_warps = is_single_node ? 16 : 12;
    const int cord_warps = is_single_node ? 0 : 4;
    const int c_warps = is_single_node ? 16 : 16;

    bool mn_log_z = true;
    for (int i = 0; i < num_tensors; ++i) {
        const uint64_t src_Z = args_host[8 * i + 3];
        const uint64_t dst_Z = args_host[8 * i + 7];
        if (src_Z == 0 || (src_Z & (src_Z - 1)) != 0 ||
            dst_Z == 0 || (dst_Z & (dst_Z - 1)) != 0) {
            mn_log_z = false;
            break;
        }
    }

    std::ostringstream tag;
    tag << "pace_sg_mn_sn" << (is_single_node ? 1 : 0)
        << "_f8_" << (f8_aligned ? 1 : 0)
        << "_fl" << flat_mode
        << "_lz" << (mn_log_z ? 1 : 0)
        << "_sd" << scatter_dim
        << "_gsh" << (any_general_strided_h ? 1 : 0);

    std::ostringstream src;
    src << "#define PACE_SG_F8 " << (f8_aligned ? 1 : 0) << "\n"
        << "#define PACE_SG_SINGLE_NODE " << (is_single_node ? 1 : 0) << "\n"
        << "#define PACE_SG_FLAT " << flat_mode << "\n"
        << "#define PACE_SG_LOG_Z " << (mn_log_z ? 1 : 0) << "\n"
        << "#define PACE_SG_SCATTER_DIM " << scatter_dim << "\n"
        << "#define PACE_SG_GENERAL_STRIDED_H " << (any_general_strided_h ? 1 : 0) << "\n"
        << "#define PACE_SG_UNROLL_FACTOR 4\n"
        << "#include <pace_jit/sg/sg_thread_multinode_kernel.cuh>\n";

    const auto kernel = rt.compile(tag.str(), src.str());
    int* gmem_barrier = reinterpret_cast<int*>(signal_buffer);
    const size_t nargs = static_cast<size_t>(num_tensors);

    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .grid_dim = dim3(static_cast<unsigned>(num_sms), 1, 1),
            .block_dim = dim3(static_cast<unsigned>(GIN_CTA_THREADS), 1, 1),
        },
        args_dev,
        nargs,
        gin_buffer,
        p2p_ptrs_dev,
        gmem_barrier,
        debug_buf,
        gin_win,
        nvl_ring,
        rdma_ring,
        rdma_unroll,
        capture_round_n,
        rank,
        num_local_ranks,
        num_ranks,
        dev_comm,
        c1_warps,
        cord_warps,
        c_warps,
        scatter_dim,
        in_D_bytes);
}

}  // namespace pace
