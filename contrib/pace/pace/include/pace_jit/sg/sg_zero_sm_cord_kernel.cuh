#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <pace_jit/comm.cuh>
#include <pace_jit/common.cuh>
#include <pace_jit/configs.cuh>
#include <pace_jit/math.cuh>
#include <pace_jit/mem.cuh>

namespace pace_sg_cord {

class SgCordMemLayout {
    void** ptrs;
    const int R;
    const size_t slot_bytes;
    const size_t batch_slot_bytes;
    size_t send_area_bytes, recv_area_bytes, data_bytes, sig_offset;
    const int num_local_ranks;
    int local_rank, node_id, num_nodes;

public:
    __device__ SgCordMemLayout(void** p2p_ptrs, int nvl_ring, int rdma_ring, size_t slot_bytes_,
                               int rank, int num_local_ranks_, int num_ranks)
        : ptrs(p2p_ptrs),
          R(nvl_ring > rdma_ring ? nvl_ring : rdma_ring),
          slot_bytes(slot_bytes_),
          batch_slot_bytes(slot_bytes_ * num_local_ranks_),
          num_local_ranks(num_local_ranks_) {
        num_nodes = num_ranks / num_local_ranks_;
        local_rank = rank % num_local_ranks_;
        node_id = rank / num_local_ranks_;
        send_area_bytes = batch_slot_bytes * R * num_nodes;
        recv_area_bytes = (num_ranks != num_local_ranks_) ? batch_slot_bytes * R * num_nodes : 0;
        data_bytes = send_area_bytes + recv_area_bytes;
        sig_offset = num_local_ranks_ * sizeof(void*);
    }

    __device__ uint64_t rdma_send_offset(int dst_node, size_t slot) const {
        return dst_node * R * batch_slot_bytes + batch_slot_bytes * (slot % R);
    }

    __device__ uint64_t rdma_recv_offset(int src_node, size_t slot) const {
        return send_area_bytes + batch_slot_bytes * (R * src_node + (slot % R));
    }

    __device__ uint64_t* bsig(int nvl_peer) const {
        return reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(ptrs[nvl_peer]) + data_bytes + sig_offset);
    }

    __device__ uint64_t* c2_got_ld_ptr(int N, int src_peer) const {
        return bsig(local_rank) + N * num_local_ranks + src_peer;
    }

    __device__ uint64_t* c2_ack_st_ptr(int N, int src_peer) const {
        return bsig(src_peer) + num_nodes * num_local_ranks + N * num_local_ranks + local_rank;
    }

    __device__ uint64_t* c3_signal_ptr(int N) const {
        return bsig(local_rank) + 2 * num_nodes * num_local_ranks + N;
    }

    __device__ uint64_t* c3_ack_ptr(int N) const {
        return bsig(local_rank) + 2 * num_nodes * num_local_ranks + num_nodes + N;
    }
};

}  // namespace pace_sg_cord

extern "C" __global__ void __launch_bounds__(128, 1)
pace_sg_zero_sm_cord_kernel(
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
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    ncclGin gin{dev_comm, lane_id & (GIN_QPS - 1)};
    ncclTeam world = ncclTeamWorld(dev_comm);
    const size_t slot_bytes = sizeof(int4) * GIN_CTA_THREADS * static_cast<size_t>(unroll);
    pace_sg_cord::SgCordMemLayout ml(
        reinterpret_cast<void**>(signal_buffer), nvl_ring, rdma_ring, slot_bytes,
        rank, num_local_ranks, num_ranks);
    const int node_id = rank / num_local_ranks;
    const int local_rank = rank % num_local_ranks;
    const int num_nodes = num_ranks / num_local_ranks;

    if (warp_id == 0) {
        // Warp A: c2_got (min across src) -> gin.put (exact byte count on last slot to avoid IB padding).
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t pending_slot = current_slot + slot + 1;
            const bool is_last_slot = (slot + 1 == work_slots);
            const size_t valid_sub_bytes = (is_last_slot && last_slot_bytes > 0 && last_slot_bytes < slot_bytes)
                ? align_up(last_slot_bytes, static_cast<size_t>(GIN_QPS) * 16)
                : slot_bytes;
            const size_t clamped_sub_bytes = (valid_sub_bytes < slot_bytes) ? valid_sub_bytes : slot_bytes;

            for (int N = 0; N < num_nodes; ++N) {
                if (N == node_id) continue;
                auto start_t = clock64();
                uint64_t reduced;
                do {
                    uint64_t min_val = UINT64_MAX;
                    if (lane_id < num_local_ranks) {
                        min_val = ld_acquire_sys_global(ml.c2_got_ld_ptr(N, lane_id));
                    }
                    reduced = warp_reduce_min(min_val);
                    if (reduced < pending_slot && clock64() - start_t > NUM_TIMEOUT_CYCLES) {
                        if (lane_id == 0) {
                            printf("[rank %d cord A]: timeout N=%d slot=%lu pending=%lu min=%lu\n",
                                   rank, N, static_cast<unsigned long>(slot),
                                   static_cast<unsigned long>(pending_slot),
                                   static_cast<unsigned long>(reduced));
                        }
                        __trap();
                    }
                } while (reduced < pending_slot);

                if (lane_id < GIN_QPS) {
                    const int target = N * num_local_ranks + local_rank;
                    const uint64_t dst_base = ml.rdma_recv_offset(node_id, pending_slot - 1);
                    const uint64_t src_base = ml.rdma_send_offset(N, pending_slot - 1);
                    if (clamped_sub_bytes >= slot_bytes) {
                        const size_t batch_bytes = slot_bytes * num_local_ranks;
                        const size_t per_qp_bytes = batch_bytes / GIN_QPS;
                        const size_t qp_offset = static_cast<size_t>(lane_id) * per_qp_bytes;
                        gin.put(world, target, gin_win, dst_base + qp_offset,
                                gin_win, src_base + qp_offset, per_qp_bytes,
                                ncclGin_SignalInc{static_cast<uint32_t>(node_id)});
                    } else {
                        const size_t per_qp_bytes = clamped_sub_bytes / GIN_QPS;
                        const size_t qp_offset = static_cast<size_t>(lane_id) * per_qp_bytes;
                        for (int s = 0; s < num_local_ranks; ++s) {
                            const uint64_t sub_off = static_cast<uint64_t>(s) * slot_bytes + qp_offset;
                            if (s < num_local_ranks - 1) {
                                gin.put(world, target, gin_win, dst_base + sub_off,
                                        gin_win, src_base + sub_off, per_qp_bytes, ncclGin_None{});
                            } else {
                                gin.put(world, target, gin_win, dst_base + sub_off,
                                        gin_win, src_base + sub_off, per_qp_bytes,
                                        ncclGin_SignalInc{static_cast<uint32_t>(node_id)});
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_id == 1) {
        // Warp B: GIN rdma_picked (remote ack) -> c2_ack broadcast to sources.
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t wait_slot = current_slot + slot + 1;
            if (lane_id < GIN_QPS) {
                for (int N = 0; N < num_nodes; ++N) {
                    if (N == node_id) continue;
                    LOOP_READ_GIN_SIGNAL_64GE(wait_slot, gin.readSignal(num_nodes + N),
                                              N * num_local_ranks + local_rank, lane_id);
                }
            }
            __syncwarp();
            if (lane_id < num_local_ranks) {
                for (int N = 0; N < num_nodes; ++N) {
                    if (N == node_id) continue;
                    st_release_sys_global(ml.c2_ack_st_ptr(N, lane_id), wait_slot);
                }
            }
            __syncwarp();
        }
    } else if (warp_id == 2) {
        // Warp C: GIN rdma_ready (arrival) -> c3_signal (local write).
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t wait_slot = current_slot + slot + 1;
            if (lane_id < GIN_QPS) {
                for (int N = 0; N < num_nodes; ++N) {
                    if (N == node_id) continue;
                    LOOP_READ_GIN_SIGNAL_64GE(wait_slot, gin.readSignal(N),
                                              N * num_local_ranks + local_rank, lane_id);
                }
            }
            __syncwarp();
            if (elect_one_sync()) {
                for (int N = 0; N < num_nodes; ++N) {
                    if (N == node_id) continue;
                    st_release_sys_global(ml.c3_signal_ptr(N), wait_slot);
                }
            }
            __syncwarp();
        }
    } else {
        // Warp D: c3_ack (local, written by host c3) -> gin.signal ack to remote.
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t wait_slot = current_slot + slot + 1;
            if (elect_one_sync()) {
                for (int N = 0; N < num_nodes; ++N) {
                    if (N == node_id) continue;
                    LL_READ_64GE(wait_slot, ml.c3_ack_ptr(N), N * num_local_ranks + local_rank);
                }
            }
            __syncwarp();
            if (lane_id < GIN_QPS) {
                for (int N = 0; N < num_nodes; ++N) {
                    if (N == node_id) continue;
                    gin.signal(world, N * num_local_ranks + local_rank,
                               ncclGin_SignalInc{static_cast<uint32_t>(num_nodes + node_id)});
                }
            }
            __syncwarp();
        }
    }
}
