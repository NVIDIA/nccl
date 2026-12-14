#pragma once

#include <cstddef>
#include <cstdint>
#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device/coop.h>
#include <nccl_device/core.h>
#include <nccl_device/gin.h>
#include <pace_jit/configs.cuh>
#include <pace_jit/common.cuh>
#include <pace_jit/mem.cuh>
#include <pace_jit/comm.cuh>

namespace pace_jit::ag {

// Device-side layout mirror of ag_zero_sm.cpp's mem_layout.
struct AgZeroSmCordLayout {
    void** ptrs;
    int ring;
    size_t slot_bytes;
    size_t data_bytes;
    size_t sig_offset;
    int rank;
    int num_local_ranks;
    int num_ranks;
    int local_rank;
    int node_id;
    int num_nodes;

    __device__ __forceinline__ AgZeroSmCordLayout(
        void** p2p_ptrs, int nvl_ring, int rdma_ring, size_t slot_bytes_,
        int rank_, int num_local_ranks_, int num_ranks_)
        : ptrs(p2p_ptrs),
          ring(nvl_ring > rdma_ring ? nvl_ring : rdma_ring),
          slot_bytes(slot_bytes_),
          rank(rank_),
          num_local_ranks(num_local_ranks_),
          num_ranks(num_ranks_) {
        num_nodes = num_ranks / num_local_ranks;
        local_rank = rank % num_local_ranks;
        node_id = rank / num_local_ranks;
        data_bytes = slot_bytes * static_cast<size_t>(ring) * static_cast<size_t>(num_nodes);
        sig_offset = static_cast<size_t>(num_local_ranks) * sizeof(void*);
    }

    __device__ __forceinline__ uint64_t rdma_send_offset(const size_t& slot) const {
        return slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(node_id)
                             + slot % static_cast<size_t>(ring));
    }

    __device__ __forceinline__ uint64_t rdma_recv_offset(const int& src_node, const size_t& slot) const {
        return slot_bytes * (static_cast<size_t>(ring) * static_cast<size_t>(src_node)
                             + slot % static_cast<size_t>(ring));
    }

    __device__ __forceinline__ uint64_t* signal_base(const int& nvl_peer) const {
        return reinterpret_cast<uint64_t*>(
            reinterpret_cast<uint8_t*>(ptrs[nvl_peer]) + data_bytes + sig_offset);
    }

    __device__ __forceinline__ uint64_t* c1_ready_rw() const {
        return signal_base(local_rank);
    }

    __device__ __forceinline__ uint64_t* c1_done_rw(const int& nvl_peer) const {
        return signal_base(nvl_peer) + 1;
    }

    __device__ __forceinline__ uint64_t* c3_ready_rw(const int& nvl_peer) const {
        return signal_base(nvl_peer) + 2;
    }

    __device__ __forceinline__ uint64_t* c2_done_r(const int& nvl_peer) const {
        return signal_base(local_rank) + 3 + nvl_peer;
    }

    __device__ __forceinline__ uint64_t* c3_done_r(const int& nvl_peer) const {
        return signal_base(local_rank) + 3 + num_local_ranks + nvl_peer;
    }
};

}  // namespace pace_jit::ag

// 1-block x 4-warp RDMA coordination kernel for 0-SM AllGather.
// Parameter list and order must stay exact for cuGraphExecKernelNodeSetParams.
extern "C" __global__ void __launch_bounds__(128, 1)
pace_ag_zero_sm_cord_kernel(
    ncclWindow_t gin_win,
    void* signal_buffer,
    int unroll,
    int nvl_ring,
    int rdma_ring,
    size_t current_slot,
    size_t work_slots,
    int round_n,
    int rank,
    int num_local_ranks,
    int num_ranks,
    ncclDevComm dev_comm,
    int use_ring)
{
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_id = static_cast<int>(threadIdx.x & 31);
    ncclGin gin{dev_comm, lane_id & (GIN_QPS - 1)};
    ncclTeam world = ncclTeamWorld(dev_comm);
    const size_t slot_bytes = sizeof(int4) * GIN_CTA_THREADS * static_cast<size_t>(unroll);
    pace_jit::ag::AgZeroSmCordLayout layout(
        reinterpret_cast<void**>(signal_buffer), nvl_ring, rdma_ring, slot_bytes,
        rank, num_local_ranks, num_ranks);
    const int node_id = rank / num_local_ranks;
    const int local_rank = rank % num_local_ranks;
    const int num_nodes = num_ranks / num_local_ranks;
    const int next_node = (node_id + 1) % num_nodes;

    __shared__ int done_warps;
    if (threadIdx.x == 0) {
        done_warps = 0;
    }
    __syncthreads();

    if (warp_id == 0) {
        // Warp 0: c1_done + RDMA ack (-rdma_ring) + c2_done (-rdma_ring) -> RDMA put.
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t pending_slot = current_slot + slot + 1;
            if (elect_one_sync()) {
                LL_READ_64GE(pending_slot, layout.c1_done_rw(local_rank), rank);
            }
            __syncwarp();
            if (current_slot + slot >= static_cast<size_t>(rdma_ring)) {
                const size_t wait_slot = current_slot + slot + 1 - static_cast<size_t>(rdma_ring);
                if (lane_id < GIN_QPS) {
                    for (int node = 0; node < num_nodes; ++node) {
                        if (node == node_id) continue;
                        LOOP_READ_GIN_SIGNAL_64GE(
                            wait_slot, gin.readSignal(num_nodes + node),
                            node * num_local_ranks + local_rank, lane_id);
                    }
                }
                __syncwarp();
                if (lane_id < num_local_ranks) {
                    LL_READ_64GE(wait_slot, layout.c2_done_r(lane_id), node_id * num_local_ranks + lane_id);
                }
            }
            if (lane_id < GIN_QPS) {
                const size_t per_qp_bytes = slot_bytes / GIN_QPS;
                const size_t qp_offset = static_cast<size_t>(lane_id) * per_qp_bytes;
                if (use_ring) {
                    gin.put(world, next_node * num_local_ranks + local_rank,
                            gin_win, layout.rdma_recv_offset(node_id, pending_slot - 1) + qp_offset,
                            gin_win, layout.rdma_send_offset(pending_slot - 1) + qp_offset,
                            per_qp_bytes, ncclGin_SignalInc{static_cast<uint32_t>(node_id)});
                } else {
                    for (int node = 0; node < num_nodes; ++node) {
                        if (node == node_id) continue;
                        gin.put(world, node * num_local_ranks + local_rank,
                                gin_win, layout.rdma_recv_offset(node_id, pending_slot - 1) + qp_offset,
                                gin_win, layout.rdma_send_offset(pending_slot - 1) + qp_offset,
                                per_qp_bytes, ncclGin_SignalInc{static_cast<uint32_t>(node_id)});
                    }
                }
            }
            __syncwarp();
        }
        if (elect_one_sync()) {
            atomicAdd_block(&done_warps, 1);
        }
        __syncwarp();
    } else if (warp_id == 1) {
        // Warp 1: RDMA recv signal -> (ring relay in hop-distance order) -> c3_ready.
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t wait_slot = current_slot + slot + 1;
            const size_t per_qp_bytes = slot_bytes / GIN_QPS;
            const size_t qp_offset = static_cast<size_t>(lane_id) * per_qp_bytes;
            if (use_ring) {
                // Iterate in ring hop-distance order so each node forwards the 1-hop
                // chunk immediately upon arrival instead of stalling behind (N-1)-hop chunks.
                for (int hop = 1; hop < num_nodes; ++hop) {
                    const int node = (node_id - hop + num_nodes) % num_nodes;
                    if (lane_id < GIN_QPS) {
                        LOOP_READ_GIN_SIGNAL_64GE(
                            wait_slot, gin.readSignal(node),
                            node * num_local_ranks + local_rank, lane_id);
                    }
                    __syncwarp();
                    if (hop < num_nodes - 1) {
                        if (lane_id < GIN_QPS) {
                            gin.put(world, next_node * num_local_ranks + local_rank,
                                    gin_win, layout.rdma_recv_offset(node, wait_slot - 1) + qp_offset,
                                    gin_win, layout.rdma_recv_offset(node, wait_slot - 1) + qp_offset,
                                    per_qp_bytes, ncclGin_SignalInc{static_cast<uint32_t>(node)});
                        }
                        __syncwarp();
                    }
                }
            } else {
                for (int node = 0; node < num_nodes; ++node) {
                    if (node == node_id) continue;
                    if (lane_id < GIN_QPS) {
                        LOOP_READ_GIN_SIGNAL_64GE(
                            wait_slot, gin.readSignal(node),
                            node * num_local_ranks + local_rank, lane_id);
                    }
                    __syncwarp();
                }
            }
            if (elect_one_sync()) {
                st_release_sys_global(layout.c3_ready_rw(local_rank), wait_slot);
            }
            __syncwarp();
        }
        if (elect_one_sync()) {
            atomicAdd_block(&done_warps, 1);
        }
        __syncwarp();
    } else if (warp_id == 2) {
        // Warp 2: RDMA ack (-nvl_ring) + c2_done (-nvl_ring) -> c1_ready.
        for (size_t slot = 0; slot < work_slots; ++slot) {
            if (current_slot + slot >= static_cast<size_t>(nvl_ring)) {
                const size_t wait_slot = current_slot + slot + 1 - static_cast<size_t>(nvl_ring);
                if (lane_id < GIN_QPS) {
                    for (int node = 0; node < num_nodes; ++node) {
                        if (node == node_id) continue;
                        LOOP_READ_GIN_SIGNAL_64GE(
                            wait_slot, gin.readSignal(num_nodes + node),
                            node * num_local_ranks + local_rank, lane_id);
                    }
                }
                __syncwarp();
                if (lane_id < num_local_ranks) {
                    LL_READ_64GE(wait_slot, layout.c2_done_r(lane_id), node_id * num_local_ranks + lane_id);
                }
                __syncwarp();
                if (elect_one_sync()) {
                    st_release_sys_global(layout.c1_ready_rw(), wait_slot);
                }
                __syncwarp();
                if (__shfl_sync(0xffffffff, done_warps, 0) >= 3) {
                    break;
                }
            }
        }
        if (elect_one_sync()) {
            atomicAdd_block(&done_warps, 1);
        }
        __syncwarp();
    } else {
        // Warp 3: c3_done -> RDMA ack.
        for (size_t slot = 0; slot < work_slots; ++slot) {
            const size_t wait_slot = current_slot + slot + 1;
            if (lane_id < num_local_ranks) {
                LL_READ_64GE(wait_slot, layout.c3_done_r(lane_id), node_id * num_local_ranks + lane_id);
            }
            __syncwarp();
            if (lane_id < GIN_QPS) {
                for (int node = 0; node < num_nodes; ++node) {
                    if (node == node_id) continue;
                    gin.signal(world, node * num_local_ranks + local_rank,
                               ncclGin_SignalInc{static_cast<uint32_t>(num_nodes + node_id)});
                }
            }
            __syncwarp();
        }
        if (elect_one_sync()) {
            atomicAdd_block(&done_warps, 1);
        }
        __syncwarp();
    }
}
