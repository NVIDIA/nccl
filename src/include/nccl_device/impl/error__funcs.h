/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_ERROR__FUNCS_H_
#define _NCCL_DEVICE_ERROR__FUNCS_H_
#include "error__types.h"
#include "comm__types.h"

#ifdef __CUDACC__
#include "error_format__types.h"
namespace nccl {
namespace utility {
NCCL_DEVICE_INLINE ncclDevErrorSlot* devErrorReserve(ncclDevAsyncError* asyncError, uint32_t* abortFlag,
                                                     ncclResult_t ret, uint64_t& idx) {
  ncclDevErrorQueue* queue = asyncError->queue;

  cuda::atomic_ref<uint64_t, cuda::thread_scope_device> counter{asyncError->counter};
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> consumed{queue->consumed};
  if (asyncError->blockOnFull) {
    idx = counter.fetch_add(1, cuda::memory_order_relaxed);
    uint32_t steps = 0;
    while (idx - consumed.load(cuda::memory_order_acquire) >= NCCL_DEV_ERROR_SLOTS) {
      if (testAbort(abortFlag, steps)) return nullptr;
    }
  } else {
    while (true) {
      uint64_t head = consumed.load(cuda::memory_order_acquire);
      idx = counter.load(cuda::memory_order_relaxed);
      if (idx - head >= NCCL_DEV_ERROR_SLOTS) {
        cuda::atomic_ref<uint64_t, cuda::thread_scope_system>{queue->dropped}.fetch_add(1, cuda::memory_order_relaxed);
        return nullptr;
      }
      if (counter.compare_exchange_weak(idx, idx + 1, cuda::memory_order_relaxed)) break;
    }
  }

  ncclDevErrorSlot* slot = &queue->slots[idx % NCCL_DEV_ERROR_SLOTS];
  slot->ret = ret;
  slot->block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  slot->thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  return slot;
}

inline __device__ __noinline__ void devErrorReport(ncclDevAsyncError* asyncError, uint32_t* abortFlag, ncclResult_t ret,
                                                   const char* text) {
  uint64_t idx;
  ncclDevErrorSlot* slot = devErrorReserve(asyncError, abortFlag, ret, idx);
  if (slot == nullptr) return;
  DevErrorWriter writer{slot->text, sizeof(slot->text), /*pos=*/0, /*isOk=*/true};
  writer.literal(text);
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system>{slot->seq}.store(idx + 1, cuda::memory_order_release);
}

template <typename... Args>
__device__ __noinline__ void devErrorReportFormat(ncclDevAsyncError* asyncError, uint32_t* abortFlag, ncclResult_t ret,
                                                  const char* format, Args... args) {
  uint64_t idx;
  ncclDevErrorSlot* slot = devErrorReserve(asyncError, abortFlag, ret, idx);
  if (slot == nullptr) return;
  DevErrorWriter writer{slot->text, sizeof(slot->text), /*pos=*/0, /*isOk=*/true};
  writer.format(format);
  writer.args(args...);
  if (!writer.isOk) writer.literal("[invalid or oversized device error format/arguments]");
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system>{slot->seq}.store(idx + 1, cuda::memory_order_release);
}
} // namespace utility
} // namespace nccl

NCCL_DEVICE_INLINE void ncclDeviceAsyncError(ncclDevComm const& comm, ncclResult_t ret, const char* text) {
  if (ret != ncclSuccess) nccl::utility::devErrorReport(comm.asyncError, comm.abortFlag, ret, text);
}

template <typename Arg, typename... Args>
NCCL_DEVICE_INLINE void ncclDeviceAsyncError(ncclDevComm const& comm, ncclResult_t ret, const char* format, Arg arg,
                                             Args... args) {
  if (ret != ncclSuccess) {
    nccl::utility::devErrorReportFormat(comm.asyncError, comm.abortFlag, ret, format, arg, args...);
  }
}
#endif

#endif // _NCCL_DEVICE_ERROR__FUNCS_H_
