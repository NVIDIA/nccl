/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_SYMK_TMA_CUH_
#define NCCL_SYMK_TMA_CUH_

#include "nccl_device/coop.h"
#include <assert.h>
#include <stdint.h>

#ifdef __CUDACC__
#include <cuda/barrier>
#include <cuda/std/utility>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda/ptx>
#define NCCL_TMA_ENABLE 1
#else
#define NCCL_TMA_ENABLE 0
#endif

// Shared-memory state for one batch of in-flight TMA loads. This object must
// reside in shared memory. Independent concurrent batches require independent
// instances.
using ncclTmaBarrier = cuda::barrier<cuda::thread_scope_block>;
struct alignas(16) ncclTmaSmem {
  alignas(ncclTmaBarrier) uint8_t barrierStorage[sizeof(ncclTmaBarrier)];
};

namespace nccl {
namespace tma {
namespace internal {
NCCL_DEVICE_INLINE ncclTmaBarrier& barrier(ncclTmaSmem& tmaSmem) {
  return *reinterpret_cast<ncclTmaBarrier*>(tmaSmem.barrierStorage);
}

NCCL_DEVICE_INLINE void unsupported() {
  assert(false && "TMA device helpers require sm_90 or later and CUDA Toolkit 12.8 or later.");
}
} // namespace internal
} // namespace tma
} // namespace nccl

// All threads in coop must call each function together. Initialize the state
// before its first load and finalize it after the last load has completed.
template <typename Coop>
NCCL_DEVICE_INLINE void ncclTmaInit(Coop coop, ncclTmaSmem& tmaSmem) {
#if NCCL_TMA_ENABLE
  if (coop.thread_rank() == 0) init(&nccl::tma::internal::barrier(tmaSmem), 1);
  coop.sync();
#else
  (void)coop;
  (void)tmaSmem;
  nccl::tma::internal::unsupported();
#endif
}

// Starts a global-to-shared-memory copy. Source and destination must be aligned
// to 16 bytes, and bytes must be a nonzero multiple of 16. Wait before reusing
// tmaSmem or consuming the destination.
template <typename Coop>
NCCL_DEVICE_INLINE void ncclTmaLoadAsync(Coop coop, ncclTmaSmem& tmaSmem, void* smemDestination,
                                         void const* globalSource, uint32_t bytes) {
#if NCCL_TMA_ENABLE
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclTmaBarrier& barrier = nccl::tma::internal::barrier(tmaSmem);
    cuda::device::barrier_expect_tx(barrier, bytes);
    cuda::device::memcpy_async_tx(static_cast<char*>(smemDestination), static_cast<char const*>(globalSource),
                                  cuda::aligned_size_t<16>(bytes), barrier);
  }
#else
  (void)coop;
  (void)tmaSmem;
  (void)smemDestination;
  (void)globalSource;
  (void)bytes;
  nccl::tma::internal::unsupported();
#endif
}

template <typename Coop>
NCCL_DEVICE_INLINE void ncclTmaLoadWait(Coop coop, ncclTmaSmem& tmaSmem) {
#if NCCL_TMA_ENABLE
  if (coop.thread_rank() == 0) {
    ncclTmaBarrier& barrier = nccl::tma::internal::barrier(tmaSmem);
    ncclTmaBarrier::arrival_token token = barrier.arrive();
    barrier.wait(cuda::std::move(token));
  }
  coop.sync();
#else
  (void)coop;
  (void)tmaSmem;
  nccl::tma::internal::unsupported();
#endif
}

// Starts a shared-to-global-memory copy. Source and destination must be aligned
// to 16 bytes, and bytes must be a nonzero multiple of 16. Initialization is
// not required for stores.
template <typename Coop>
NCCL_DEVICE_INLINE void ncclTmaStoreAsync(Coop coop, void* globalDestination, void const* smemSource, uint32_t bytes) {
#if NCCL_TMA_ENABLE
  coop.sync();
  if (coop.thread_rank() == 0) {
    cuda::ptx::cp_async_bulk(cuda::ptx::space_global, cuda::ptx::space_shared, globalDestination, smemSource, bytes);
    cuda::ptx::cp_async_bulk_commit_group();
  }
#else
  (void)coop;
  (void)globalDestination;
  (void)smemSource;
  (void)bytes;
  nccl::tma::internal::unsupported();
#endif
}

// Waits until all previously issued stores have finished reading their shared
// memory sources, allowing those sources to be reused.
template <typename Coop>
NCCL_DEVICE_INLINE void ncclTmaStoreWait(Coop coop) {
#if NCCL_TMA_ENABLE
  if (coop.thread_rank() == 0) cuda::ptx::cp_async_bulk_wait_group_read(cuda::ptx::n32_t<0>());
  coop.sync();
#else
  (void)coop;
  nccl::tma::internal::unsupported();
#endif
}

template <typename Coop>
NCCL_DEVICE_INLINE void ncclTmaFinalize(Coop coop, ncclTmaSmem& tmaSmem) {
#if NCCL_TMA_ENABLE
  coop.sync();
  if (coop.thread_rank() == 0) nccl::tma::internal::barrier(tmaSmem).~ncclTmaBarrier();
#else
  (void)coop;
  (void)tmaSmem;
  nccl::tma::internal::unsupported();
#endif
}

#undef NCCL_TMA_ENABLE

#endif // __CUDACC__

#endif // NCCL_SYMK_TMA_CUH_
