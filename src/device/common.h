/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_COMMON_H_
#define NCCL_DEVICE_COMMON_H_

#include "collectives.h"
#include "device.h"
#include "op128.h"
#include "reduce_kernel.h"
#include "network/unpack/unpack_defs.h"

#define COLL_UNROLL (ncclCollUnroll())

#if __CUDA_ARCH__ >= 700
// __grid_constant__ appears to break cuda-gdb
#define NCCL_GRID_CONSTANT __grid_constant__
#else
#define NCCL_GRID_CONSTANT
#endif

typedef void (*ncclDevFuncPtr_t)();
#if defined(NCCL_OS_WINDOWS)
/* MSVC C2133: extern array of unknown size needs a complete type; use pointer instead. */
extern __device__ ncclDevFuncPtr_t const* ncclDevFuncTable;
#else
extern __device__ ncclDevFuncPtr_t const ncclDevFuncTable[];
#endif

struct ncclShmemGroup {
  ncclConnInfo* recvConns[NCCL_MAX_ARITY];
  ncclConnInfo* sendConns[NCCL_MAX_ARITY];
  void* userInput;
  void* userOutput;
  void* srcs[NCCL_MAX_ARITY + 1];
  void* dsts[NCCL_MAX_ARITY + 1];
  union {
    unpackGroupShmem unpack;
  } devicePlugin;
  int32_t dstSizes[NCCL_MAX_ARITY + 1];
  uint64_t redOpArgs;
};

struct ncclShmemData {
  struct ncclDevKernelArgs args;
  int channelId;
  int aborted;
  alignas(16) struct ncclKernelComm comm;
  alignas(16) struct ncclDevChannel channel;

  int batchIx, nextBatchIx;
  enum ncclDevWorkType workType;
  uint8_t directMode;
  uint16_t funcId;
  int nWorks;
  int workSize;
  uint64_t workCounter;
  bool profilerEnabled;
  // ncclFunc_t this batch's completions are counted under.
  uint8_t func;
  struct ncclShmemGroup groups[NCCL_MAX_GROUPS];

  alignas(16) char workStorage[ncclMaxDevWorkBatchBytes()];

  alignas(16) union {
    unpackShmem unpack;
  } devicePlugin;
};

extern __shared__ ncclShmemData ncclShmem;
#if __CUDA_ARCH__ >= 700
extern __shared__ ulong2 ncclShmemPerWarp[/*ncclShmemDynamicSize()/sizeof(ulong2)*/];
#else
extern __shared__ ulong2
  ncclShmemPerWarp[ncclShmemScratchWarpSize() * (NCCL_MAX_NTHREADS / WARP_SIZE) / sizeof(ulong2)];
#endif

__device__ inline void* ncclScratchForWarp(int warp) {
  return (char*)ncclShmemPerWarp + warp * ncclShmemScratchWarpSize();
}

__device__ inline void barrier_sync(int name) {
#if 0
  asm volatile("barrier.sync %0;" :: "r"(name) : "memory");
#else
  asm volatile("barrier.sync.aligned %0;" ::"r"(name) : "memory");
#endif
}
__device__ inline void barrier_sync(int name, int nThreads) {
#if 0
  asm volatile("barrier.sync %0, %1;" :: "r"(name), "r"(nThreads) : "memory");
#else
  asm volatile("barrier.sync.aligned %0, %1;" ::"r"(name), "r"(nThreads) : "memory");
#endif
}
__device__ inline void barrier_sync_aligned(int name) {
  asm volatile("barrier.sync.aligned %0;" ::"r"(name) : "memory");
}
__device__ inline void barrier_sync_aligned(int name, int nThreads) {
  asm volatile("barrier.sync.aligned %0, %1;" ::"r"(name), "r"(nThreads) : "memory");
}

// In a grouped launch, a CTA can have 640 threads while only 544 execute one-RPN PAT.
// Use a separate named barrier to wait for just the PAT threads instead of calling __syncthreads().
__device__ __forceinline__ void syncPatThreadsInCta(int nthreads) {
  barrier_sync(NCCL_PAT_SYNC_NTHREADS_BARRIER_ID, nthreads);
}

__device__ inline bool barrier_red_or(bool vote, int name) {
  int ans;
  asm volatile("{ .reg .pred p;"
               "  setp.ne.s32 p, %1, 0;"
               "  barrier.red.or.pred p, %2, p; "
               "  selp.s32 %0, 1, 0, p; }"
               : "=r"(ans)
               : "r"((int)vote), "r"(name)
               : "memory");
  return bool(ans);
}
__device__ inline bool barrier_red_or(bool vote, int name, int nThreads) {
  int ans;
  asm volatile("{ .reg .pred p;"
               "  setp.ne.s32 p, %1, 0;"
               "  barrier.red.or.pred p, %2, %3, p; "
               "  selp.s32 %0, 1, 0, p; }"
               : "=r"(ans)
               : "r"((int)vote), "r"(name), "r"(nThreads)
               : "memory");
  return bool(ans);
}

// Copy 16-byte aligned data. You must call with at least `(bytes+15)/16` threads.
inline __device__ void copyToShmem16(int tid, void* dst, void const* src, int bytes) {
  int offset = 16 * tid;
  if (offset < bytes) {
    uint64_t a = 0, b = 0;
    asm volatile("ld.v2.u64 {%0,%1},[%2];" : "=l"(a), "=l"(b) : "l"((char const*)src + offset) : "memory");
    uint32_t udst = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("st.shared.v2.u64 [%0],{%1,%2};" ::"r"(udst + offset), "l"(a), "l"(b) : "memory");
  }
}

// Must run with at least 64 threads
__device__ __forceinline__ void loadWorkBatchToShmem(int tid, int tn, struct ncclDevKernelArgs const* args,
                                                     int batchIx) {
  int lane = tid % WARP_SIZE;
  int workCursor = 0; // num works written in previous loop iterations.
  while (true) {
    struct ncclDevWorkBatch batch = ((struct ncclDevWorkBatch*)(args + 1))[batchIx];

    // fnsOfBitset[n] = index of n'th set bit in batch.offsetBitset.
    // PTX has instruction "fns" (find n-th set) but it expands to a lot of SASS,
    // since we know all lanes will be querying the same bitmask we can compute
    // much faster using shared memory.
    uint8_t* fnsOfBitset = (uint8_t*)ncclScratchForWarp(threadIdx.x / WARP_SIZE);
    __syncwarp();
    if (uint32_t(batch.offsetBitset) & (1u << lane)) {
      int nWorksBelow = __popc(uint32_t(batch.offsetBitset) & ((1u << lane) - 1));
      fnsOfBitset[nWorksBelow] = lane;
    }
    int nWorksLow32 = __popc(uint32_t(batch.offsetBitset)); // just of low 32 bits
    if (uint32_t(batch.offsetBitset >> 32) & (1u << lane)) {
      int nWorksBelow = nWorksLow32;
      nWorksBelow += __popc(uint32_t(batch.offsetBitset >> 32) & ((1u << lane) - 1));
      fnsOfBitset[nWorksBelow] = 32 + lane;
    }
    int nWorks = nWorksLow32 + __popc(uint32_t(batch.offsetBitset >> 32)); // add high 32 bits
    __syncwarp();

    int workSize;
    int nPacks; // total number of packs loaded, each pack is 16 bytes
    int packInWork; // my pack index within work struct
    int dstWork; // my work index in contiguous destination shmem
    switch (batch.workType) {
    case (int)ncclDevWorkTypeP2p:
      workSize = sizeof(struct ncclDevWorkP2p);
      nPacks = nWorks * (workSize / 16);
      packInWork = tid % (workSize / 16);
      dstWork = tid / (workSize / 16);
      break;
    case (int)ncclDevWorkTypeColl:
      workSize = sizeof(struct ncclDevWorkColl);
      nPacks = nWorks * (workSize / 16);
      packInWork = tid % (workSize / 16);
      dstWork = tid / (workSize / 16);
      break;
    case (int)ncclDevWorkTypeBcast:
      workSize = sizeof(struct ncclDevWorkBcast);
      nPacks = nWorks * (workSize / 16);
      packInWork = tid % (workSize / 16);
      dstWork = tid / (workSize / 16);
      break;
    case (int)ncclDevWorkTypeCollReg:
    default:
      workSize = sizeof(struct ncclDevWorkCollReg);
      nPacks = nWorks * (workSize / 16);
      packInWork = tid % (workSize / 16);
      dstWork = tid / (workSize / 16);
      break;
    }
    if (tid == 0) {
      ncclShmem.workSize = workSize;
    }
    // We deliberately replicate these div and mod calculations into the case
    // blocks above so that they get constant divisor optimizations by the compiler.
    //   packInWork = tid%(workSize/16);
    //   dstWork = tid/(workSize/16);

    // We can only assume we have 64 threads, which means we can read at most 1024 bytes
    // here which is the per batch maximum.
    if (tid < nPacks) {
      int srcWork = fnsOfBitset[dstWork]; // find n'th set bit in batch.offsetBitset
      ulonglong2 tmp;
      // The loads done in these two cases must be kept separate since we are
      // relying on the compiler to use "ld.param" in the first one. The parameter
      // space is not generically addressable, so any attempt to load through
      // a pointer that *might* be parameter space backed will cause the
      // compiler to spill the parameter struct (4K!) to each thread's local space
      // before creating a pointer (to the spill) and decimate perf.
      //
      // An example of what not to do would be the following:
      //
      // if (condition) {
      //   // The compiler could spill parameter_variable to local space and take
      //   // the address of that, since when src is loaded below it could also
      //   // be global space.
      //   src = &parameter_variable;
      // } else {
      //   src = &global_variable;
      // }
      // memcpy(dst, src, n);
      if (ncclShmem.args.workStorageType == ncclDevWorkStorageTypeArgs) {
        char* src = (char*)args + (batch.offsetBase + srcWork * workSize + packInWork * 16);
        tmp = *(ulonglong2*)src; // becomes ld.param.v2.u64
      } else {
        char* src = (char*)ncclShmem.args.workBuf +
                    ((batch.offsetBase + srcWork * workSize + packInWork * 16) & ncclShmem.args.workMask);
        tmp = *(ulonglong2*)src; // becomes ld.v2.u64
      }
      char* dst = ncclShmem.workStorage;
      dst += (workCursor + dstWork) * workSize + packInWork * 16;
      *(ulonglong2*)dst = tmp;
    }
    workCursor += nWorks;

    if (batch.nextExtends) {
      batchIx += batch.nextJump;
      tid -= 64; // Rotate threads so we use the next two warps for next batch struct.
      if (tid < 0) tid += tn;
    } else {
      if (tid == 0) {
        ncclShmem.batchIx = batchIx;
        ncclShmem.nextBatchIx = (batch.nextJump == 0) ? -1 : (int)(batchIx + batch.nextJump);
        ncclShmem.workType = (enum ncclDevWorkType)batch.workType;
        ncclShmem.nWorks = workCursor;
        ncclShmem.funcId = batch.funcId;
        ncclShmem.func = batch.func;
      }
      break;
    }
  }
}

__device__ __forceinline__ unsigned long long int globaltimer() {
  unsigned long long int timer;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer));
  return timer;
}

template <ncclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkColl {
  __device__ void run(int tid, int tn, struct ncclDevWorkColl* work) {
    // Put NOT IMPLEMENTED behavior here.
  }
};

template <ncclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkBatch;

// Specialized for P2p in sendrecv.h
template <typename T, typename RedOp>
struct RunWorkBatch<ncclFuncSendRecv, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE>;

template <typename T, typename RedOp, int Proto>
struct RunWorkBatch<ncclFuncAllGatherV, T, RedOp, NCCL_ALGO_RING, Proto>;

#define START 0
#define STOP 1
#define FINI 2

// These kernels record only KernelCh start/stop. KernelPhase instrumentation is
// symmetric-only: the open/close barriers it measures exist in the symmetric
// kernels, so stamping them here would report boundaries that carry no meaning.
// Items are strided by workSize, not sizeof(ncclDevWorkColl), which is smaller for
// registered collectives. Bcast work carries no profiling bit.
__device__ __forceinline__ bool profilerEnabled(int workItemIdx) {
  char* work = ncclShmem.workStorage + workItemIdx * ncclShmem.workSize;
  if (ncclShmem.workType == ncclDevWorkTypeP2p) return ((struct ncclDevWorkP2p*)work)->profilerEnabled;
  if (ncclShmem.workType == ncclDevWorkTypeBcast) return false;
  return ((struct ncclDevWorkColl*)work)->profilerEnabled;
}

// Specialized here for non-P2p (Coll and CollReg)
template <ncclFunc_t Fn, typename T, typename RedOp, int Algo, int Proto>
struct RunWorkBatch {
  // This __forceinline__ is necessary. The compiler was inserting a function call
  // here from the LL ncclKernel.
  __device__ __forceinline__ void run() {
    int tid = threadIdx.x;
    int tn = blockDim.x;

    if (RedOpArg<RedOp>::ArgUsed) {
      int nWorks = ncclShmem.nWorks;
      for (int w = tid; w < nWorks; w += tn) {
        struct ncclDevWorkColl* work = (ncclDevWorkColl*)(ncclShmem.workStorage + w * ncclShmem.workSize);
        if (work->redOpArgIsPtr) {
          work->redOpArg = RedOpArg<RedOp>::loadArg(reinterpret_cast<void*>(work->redOpArg));
        }
      }
      __syncthreads();
    }

    NVCC_PRAGMA_UNROLL_DISABLED
    for (int w = 0; w < ncclShmem.nWorks; w++) {
      struct ncclDevWorkColl* work = (struct ncclDevWorkColl*)(ncclShmem.workStorage + w * ncclShmem.workSize);
      if (w != 0) {
        struct ncclDevWorkColl* workPrev =
          (struct ncclDevWorkColl*)(ncclShmem.workStorage + (w - 1) * ncclShmem.workSize);
        if (work->nWarps != workPrev->nWarps) __syncthreads();
      }
      int subtn = work->nWarps * WARP_SIZE;
      // Coverity reports a possible thread divergence due to not all threads participating in the collective.
      // However, the code ensures that the participation is on a per-warp basis.
      // coverity[device_thread_diverged:FALSE]
      if (tid < subtn) RunWorkColl<Fn, T, RedOp, Algo, Proto>().run(tid, subtn, work);
    }
  }
};

static_assert(NCCL_NUM_PROGRESS_COUNTERS <= 64, "Progress-counter slots must fit in collOpActive's bitmask");

// Return this batch's progress-counter slot, or -1 for an empty batch.
// START and STOP see the same batch until loadWorkBatchToShmem runs.
__device__ __forceinline__ int progressCounterBatchSlot() {
  if (ncclShmem.nWorks == 0) return -1;
  return (int)ncclShmem.func;
}

// Count completed work owned by this channel at STOP/FINI while workStorage is stable.
__device__ __forceinline__ uint32_t progressCounterScanBatch() {
  uint32_t count = 0;
  if (ncclShmem.workType == ncclDevWorkTypeBcast) {
    // Batched Broadcast completion is owned by channel 0.
    return ncclShmem.channelId == 0 ? (uint32_t)ncclShmem.nWorks : 0;
  }
  if (ncclShmem.nWorks == 1) {
    if (ncclShmem.workType == ncclDevWorkTypeP2p) {
      const ncclDevWorkP2p* work = (const ncclDevWorkP2p*)ncclShmem.workStorage;
      return (int)ncclShmem.channelId == (int)work->channelBase;
    }
    const ncclDevWorkColl* work = (const ncclDevWorkColl*)ncclShmem.workStorage;
    return (int)ncclShmem.channelId == (int)work->channelLo;
  }
  if (ncclShmem.workType == ncclDevWorkTypeP2p) {
    for (int w = 0; w < ncclShmem.nWorks; w++) {
      struct ncclDevWorkP2p* work = (struct ncclDevWorkP2p*)(ncclShmem.workStorage + w * ncclShmem.workSize);
      if ((int)ncclShmem.channelId == (int)work->channelBase) count++;
    }
  } else {
    for (int w = 0; w < ncclShmem.nWorks; w++) {
      struct ncclDevWorkColl* work = (struct ncclDevWorkColl*)(ncclShmem.workStorage + w * ncclShmem.workSize);
      if ((int)ncclShmem.channelId == (int)work->channelLo) count++;
    }
  }
  return count;
}

__device__ __forceinline__ void progressCounterPublishCompletedSlot(uint64_t* counter, uint32_t count) {
  if (count == 0 || counter == nullptr) return;
#if __CUDA_ARCH__ >= 700
  // System-scope relaxed update; no cross-field ordering is required.
  asm volatile("red.relaxed.sys.global.add.u64 [%0], %1;"
               :
               : "l"(cvta_to_global(counter)), "l"((uint64_t)count)
               : "memory");
#else
  asm volatile("red.global.add.u64 [%0], %1;" : : "l"(cvta_to_global(counter)), "l"((uint64_t)count) : "memory");
#endif
}

__device__ __forceinline__ void profiler(int action) {
  if (threadIdx.x == 0) {
    const bool profileBatch = ncclShmem.args.hasProfilerWork;
    int idx = 0;
    uint64_t wc = ncclShmem.channel.workCounter + 1;
    if (action == START) {
      // timestamp+counter share one 16B slot (single cache line), so publishing
      // them together needs no fence.
      // Resolve this batch's progress-counter slot and mark the channel active.
      if (ncclShmem.comm.progressCounters != nullptr) {
        int slot = progressCounterBatchSlot();
        if (slot >= 0)
          st_relaxed_sys_global(&ncclShmem.comm.progressCounters->collOpActive[ncclShmem.channelId], 1ull << slot);
      }
      for (; profileBatch && wc <= ncclShmem.channel.workCounter + ncclShmem.nWorks; wc++) {
        if (!profilerEnabled(idx++)) continue;
        uint64_t ts = globaltimer();
        int slot = wc % MAX_PROFILER_EVENTS_PER_CHANNEL;
        ncclShmem.comm.workStarted[ncclShmem.channelId].data[slot].timestamp = ts;
        ncclShmem.comm.workStarted[ncclShmem.channelId].data[slot].counter = wc;
      }
    } else {
      for (; profileBatch && wc <= ncclShmem.channel.workCounter + ncclShmem.nWorks; wc++) {
        if (!profilerEnabled(idx++)) continue;
        uint64_t ts = globaltimer();
        int slot = wc % MAX_PROFILER_EVENTS_PER_CHANNEL;
        ncclShmem.comm.workCompleted[ncclShmem.channelId].data[slot].timestamp = ts;
        ncclShmem.comm.workCompleted[ncclShmem.channelId].data[slot].counter = wc;
      }
      ncclShmem.channel.workCounter += ncclShmem.nWorks;
      // Do not report aborted work as completed; leave its active mask set.
      struct ncclProgressCountersBlock* counters = ncclShmem.comm.progressCounters;
      if (ncclShmem.aborted == 0 && counters != nullptr) {
        int slot = progressCounterBatchSlot();
        uint32_t completed = progressCounterScanBatch();
        if (slot >= 0) {
          st_relaxed_sys_global(&counters->collOpActive[ncclShmem.channelId], 0);
          progressCounterPublishCompletedSlot(counters->completedWorkCount + slot, completed);
        }
        // No system fence; counter-monitor snapshots are diagnostic and may be stale.
      }
      if (action == FINI)
        ((ncclKernelCommAndChannels*)ncclShmem.args.comm)->channels[ncclShmem.channelId].workCounter =
          ncclShmem.channel.workCounter;
    }
  }
}

template <int SpecializedFnId, typename SpecializedRunWorkBatch>
__device__ __forceinline__ void ncclKernelMain(struct ncclDevKernelArgs const* args) {
  int tid = threadIdx.x;
  int tn = blockDim.x;

  // Copy kernel args to shmem and then only read those. Otherwise the compiler
  // will end up putting the args into thread local stack which is very wasteful.
  if (tid < sizeof(ncclDevKernelArgs) / sizeof(uint32_t)) {
    ((uint32_t*)&ncclShmem.args)[tid] = ((uint32_t*)args)[tid];
  }

  // To map blockId to channelId, we need the n'th set bit of channelMask which
  // is the inverse of counting the number of set bits among the the first n.
  // PTX has the fns instruction which does this but is extremely slow. We can
  // do better when we know all threads are querying the same bitmask.
  if (tid < MAXCHANNELS && (args->channelMask & (1ull << tid))) {
    int n = __popcll(args->channelMask & ((1ull << tid) - 1));
    if (blockIdx.x == n) ncclShmem.channelId = tid;
  }
  __syncthreads(); // publish ncclShmem.{args, channelId}
  /* set abort flag to 0 */
  if (tid == 0) {
    ncclShmem.aborted = 0;
    ncclShmem.channel.workCounter =
      ((ncclKernelCommAndChannels*)ncclShmem.args.comm)->channels[ncclShmem.channelId].workCounter;
  }

  // Use first 2 warps to load comm and channel, and remaining load work batch.
  switch (tid / WARP_SIZE) {
  case 0:
    {
      void* dst = &ncclShmem.comm;
      void* src = ncclShmem.args.comm;
      int bytes = sizeof(ncclKernelComm);
      static_assert(sizeof(ncclKernelComm) <= 16 * WARP_SIZE,
                    "ncclKernelComm cannot be loaded by a single warp in one insn.");
      copyToShmem16(tid, dst, src, bytes);
    }
    break;
  case 1:
    { // Get address of channel without incurring indirect load from ncclKernelComm::channels
      void* dst = &ncclShmem.channel;
      void* src = &((ncclKernelCommAndChannels*)ncclShmem.args.comm)->channels[ncclShmem.channelId];
      int bytes = sizeof(ncclDevChannel);
      static_assert(sizeof(ncclDevChannel) <= 16 * WARP_SIZE,
                    "ncclDevChannel cannot be loaded by a single warp in one insn.");
      copyToShmem16(tid - WARP_SIZE, dst, src, bytes);
    }
    break;
  default:
    {
      int subtid = tid - 2 * WARP_SIZE;
      int subtn = tn - 2 * WARP_SIZE;
      // Coverity reports a possible thread divergence due to not all threads participating in the collective.
      // However, the code ensures that the participation is on a per-warp basis.
      // coverity[device_thread_diverged:FALSE]
      loadWorkBatchToShmem(subtid, subtn, args, /*batchIx=*/blockIdx.x);
    }
    break;
  }
  __syncthreads(); // publish ncclShmem

  while (ncclShmem.aborted == 0) {
    profiler(START);
    if (0 <= SpecializedFnId && ncclShmem.funcId == (unsigned)SpecializedFnId) {
      SpecializedRunWorkBatch().run();
    } else {
      ncclDevFuncTable[ncclShmem.funcId]();
    }

    if (ncclShmem.nextBatchIx == -1) break;
    int batchIx = ncclShmem.nextBatchIx;
    __syncthreads();
    profiler(STOP);
    // Keep workStorage stable until thread 0 finishes counting.
    if (ncclShmem.comm.progressCounters != nullptr) __syncthreads();
    loadWorkBatchToShmem(tid, tn, args, batchIx);
    __syncthreads();
  }
  // profiler(FINI) runs on thread 0 only: wait for every thread to leave the work body before
  // timestamping the last batch's completion and publishing its progress counters.
  if (ncclShmem.comm.progressCounters != nullptr || (ncclShmem.nWorks > 0 && profilerEnabled(0))) __syncthreads();
  profiler(FINI);
}

__global__ void ncclDevKernel_Generic(ncclDevKernelArgs4K NCCL_GRID_CONSTANT const args4K);
__device__ void ncclDevFunc_Nop();

#define DEFINE_ncclDevKernel(suffix, coll, redop, ty, algo, proto, specializedFnId) \
  __global__ void ncclDevKernel_##suffix(ncclDevKernelArgs4K NCCL_GRID_CONSTANT const args4K) { \
    ncclKernelMain<specializedFnId, RunWorkBatch<coll, ty, redop<ty>, algo, proto>>(&args4K.args); \
  }

#define DEFINE_ncclDevKernel_nop(suffix, coll, redop, ty, algo, proto, specializedFnId) \
  __global__ void ncclDevKernel_##suffix(ncclDevKernelArgs4K NCCL_GRID_CONSTANT const args4K) {}

#define DEFINE_ncclDevFunc(suffix, coll, redop, ty, algo, proto) \
  __device__ void ncclDevFunc_##suffix() { \
    RunWorkBatch<coll, ty, redop<ty>, algo, proto>().run(); \
  }

#endif
