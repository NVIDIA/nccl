#pragma once

#include <cstdio>
#include <cstdint>
#include <pace_jit/configs.cuh>
#include <pace_jit/mem.cuh>
#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device/coop.h>
#include <nccl_device/core.h>
#include <nccl_device/gin.h>

#ifndef GIN_STATIC_ASSERT
#define GIN_STATIC_ASSERT(cond, reason) static_assert(cond, reason)
#endif

#ifndef DEVICE_ASSERT
#define DEVICE_ASSERT(cond) \
    do { \
        if (not(cond)) { \
            printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
            asm("trap;"); \
        } \
    } while (0)
#endif

#define INTRA_TAG(n) ((n & 0x3fffffff) | 0x40000000)
#define LL_ENCAP_BASE(round, value) ((static_cast<uint64_t>(round) << 32) | (static_cast<uint64_t>(value) & 0xffffffff))

#define LL_READ_BASE_NO_V(round, ptr, src_rank) { \
    auto l64 = reinterpret_cast<uint64_t*>(ptr); \
    auto start_t = clock64(); \
    while (static_cast<int>(ld_acquire_sys_global(l64) >> 32) != round) { \
        if (clock64() - start_t > (NUM_TIMEOUT_CYCLES)) { \
            printf("[rank %d]: fail to read LL value from rank %d in time, %s:%d \n", rank, src_rank, __FILE__, __LINE__); \
            __trap(); \
        } \
    } \
}

#define LOOP_READ_GIN_SIGNAL_64GE(exp_v, gin_sig_exp, src_rank, qp_id) { \
    auto start_t = clock64(); \
    uint64_t value; \
    while ((value = (gin_sig_exp)) < (exp_v)) { \
        if (clock64() - start_t > (NUM_TIMEOUT_CYCLES)) { \
            printf("[rank %d]: [round 0x%08x] [qp %d] fail to read gin signal value from rank %d in time, %lu !>= %lu, %s:%d \n", rank, round_n, qp_id, (src_rank), value, (exp_v), __FILE__, __LINE__); \
            __trap(); \
        } \
    } \
}

#define LL_READ_BASE(round, ptr, value, src_rank) { \
    auto l64 = reinterpret_cast<uint64_t*>(ptr); \
    auto start_t = clock64(); \
    int64_t r; \
    while (static_cast<int>((r = ld_acquire_sys_global(l64)) >> 32) != round) { \
        if (clock64() - start_t > (NUM_TIMEOUT_CYCLES)) { \
            printf("[rank %d]: fail to read LL value from rank %d in time, %s:%d \n", rank, src_rank, __FILE__, __LINE__); \
            __trap(); \
        } \
    } \
    value = static_cast<int>(r); \
}

#ifndef LL_TIMEOUT_DUMP
#define LL_TIMEOUT_DUMP() ((void)0)
#endif

#define LL_READ_64GE(expect, ptr, src_rank) { \
    auto l64 = reinterpret_cast<uint64_t*>(ptr); \
    auto start_t = clock64(); \
    uint64_t value; \
    while ((value = ld_acquire_sys_global(l64)) < expect) { \
        if (clock64() - start_t > (NUM_TIMEOUT_CYCLES)) { \
            printf("[rank %d sm %d]: fail to read LL value from rank %d in time, %lu !>= %lu %s:%d \n", rank, (int)blockIdx.x, src_rank, value, expect, __FILE__, __LINE__); \
            LL_TIMEOUT_DUMP(); \
            __trap(); \
        } \
    } \
}

#define LL_READ_64GE_STEP(expect, ptr, src_rank, step_desc, step) { \
    auto l64 = reinterpret_cast<uint64_t*>(ptr); \
    auto start_t = clock64(); \
    uint64_t value; \
    while ((value = ld_acquire_sys_global(l64)) < expect) { \
        if (clock64() - start_t > (NUM_TIMEOUT_CYCLES)) { \
            printf("[rank %d dev %d sm %d " step_desc "=%d]: fail to read LL value from rank %d in time, %lu !>= %lu %s:%d \n", rank, cuda_device_id, (int)blockIdx.x, (int)(step), src_rank, value, expect, __FILE__, __LINE__); \
            LL_TIMEOUT_DUMP(); \
            __trap(); \
        } \
    } \
}

#define LL_READ_64GE_STEP2(expect, ptr, src_rank, step1_desc, step1, step2_desc, step2) { \
    auto l64 = reinterpret_cast<uint64_t*>(ptr); \
    auto start_t = clock64(); \
    uint64_t value; \
    while ((value = ld_acquire_sys_global(l64)) < expect) { \
        if (clock64() - start_t > (NUM_TIMEOUT_CYCLES)) { \
            printf("[rank %d dev %d sm %d " step1_desc "=%d " step2_desc "=%d]: fail to read LL value from rank %d in time, %lu !>= %lu %s:%d \n", rank, cuda_device_id, (int)blockIdx.x, (int)(step1), (int)(step2), src_rank, value, expect, __FILE__, __LINE__); \
            LL_TIMEOUT_DUMP(); \
            __trap(); \
        } \
    } \
}

#ifdef PACE_TIMEOUT_DEBUG
__device__ __forceinline__ void dump_arrival_status(
    ncclDevComm devComm, int num_local_ranks, int num_nodes,
    int local_rank, int node_id,
    int arrival_sig_base, int round_n, int my_rank, int sm_id,
    int cuda_device_id) {
    if (num_nodes <= 1) {
        return;
    }
    ncclGin g{devComm, sm_id};
    const uint64_t expected = static_cast<uint64_t>(round_n) + 1ULL;
    uint64_t nvl_mask = (local_rank < 64) ? (1ULL << local_rank) : 0ULL;
    uint64_t rail_mask = (node_id < 64) ? (1ULL << node_id) : 0ULL;
    int nvl_arrived = 1;
    int rail_arrived = 1;
    for (int p = 0; p < num_local_ranks; ++p) {
        if (p == local_rank) continue;
        const int peer = node_id * num_local_ranks + p;
        if (g.readSignal(arrival_sig_base + peer) >= expected) {
            ++nvl_arrived;
            if (p < 64) nvl_mask |= (1ULL << p);
        }
    }
    for (int n = 0; n < num_nodes; ++n) {
        if (n == node_id) continue;
        const int peer = n * num_local_ranks + local_rank;
        if (g.readSignal(arrival_sig_base + peer) >= expected) {
            ++rail_arrived;
            if (n < 64) rail_mask |= (1ULL << n);
        }
    }
    const int nvl_hex = (num_local_ranks < 64) ? ((num_local_ranks + 3) / 4) : 16;
    const int rail_hex = (num_nodes < 64) ? ((num_nodes + 3) / 4) : 16;
    printf("[rank %d dev %d sm %d] arrival round=%d nvl=%d/%d(low64=0x%0*lx) rail=%d/%d(low64=0x%0*lx) "
           "(bit i set = peer at i-th local_rank / i-th node has entered)\n",
           my_rank, cuda_device_id, sm_id, round_n,
           nvl_arrived, num_local_ranks, nvl_hex, (unsigned long)nvl_mask,
           rail_arrived, num_nodes, rail_hex, (unsigned long)rail_mask);
}
#endif
