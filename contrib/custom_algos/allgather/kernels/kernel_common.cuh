/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 *************************************************************************/

// kernel_common.cuh
//
// Device-side helpers shared by the three AllGather kernel variants.
// Currently provides:
//   - WARP_SIZE constant
//   - mmStoreChunk(): vectorised multimem store, 8x-unrolled 16-byte warp-striped
//     loads then NVLink multicast stores. Falls back to scalar when src/dst
//     alignment differs. Pattern mirrors NCCL's internal bcastMultimem.

#pragma once

#include <cuda_runtime.h>
#include "nccl_device.h"
#include "nccl_device/impl/multimem__funcs.h"

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

template <typename T>
__device__ __forceinline__ void mmStoreChunk(
    T* localSrc, uintptr_t mmDstBase, size_t nElts, int tn, int t)
{
#if __CUDA_ARCH__ >= 900
  using nccl::utility::BytePack;
  using nccl::utility::multimem_st_global;

  uintptr_t srcAddr = reinterpret_cast<uintptr_t>(localSrc);
  constexpr int BytePerPack = 16, UnrollPacks = 8;
  constexpr int BytePerChunk = UnrollPacks * WARP_SIZE * BytePerPack;
  size_t nBytes = nElts * sizeof(T);

  uint32_t nPreBytes = (BytePerPack - (uint32_t)(srcAddr % BytePerPack)) % BytePerPack;
  nPreBytes = min((size_t)nPreBytes, nBytes);
  uintptr_t nSufBytes;

  if ((srcAddr - mmDstBase) % BytePerPack == 0) {
    // Fast path: matching alignment — 8x-unrolled vectorised path.
    uintptr_t cursor = nPreBytes;
    uint32_t nChunks = (nBytes - cursor) / BytePerChunk;
    uintptr_t cursorAfter = cursor + uintptr_t(nChunks) * BytePerChunk;
    nSufBytes = nBytes - cursorAfter;
    cursor += (t / WARP_SIZE) * UnrollPacks * WARP_SIZE * BytePerPack;
    cursor += (t % WARP_SIZE) * BytePerPack;
    int nIters = nChunks - t / WARP_SIZE;
    #pragma unroll 1
    while (0 < nIters) {
      BytePack<BytePerPack> tmp[UnrollPacks];
      #pragma unroll
      for (int u = 0; u < UnrollPacks; u++)
        tmp[u] = *reinterpret_cast<BytePack<BytePerPack>*>(srcAddr + cursor + u * WARP_SIZE * BytePerPack);
      #pragma unroll
      for (int u = 0; u < UnrollPacks; u++)
        multimem_st_global(mmDstBase + cursor + u * WARP_SIZE * BytePerPack, tmp[u]);
      cursor += tn * UnrollPacks * BytePerPack;
      nIters -= tn / WARP_SIZE;
    }
  } else {
    nPreBytes = 0;
    nSufBytes = nBytes;
  }

  // Prefix + suffix: scalar path
  #pragma unroll 4
  for (uintptr_t i = t * sizeof(T); i < nPreBytes + nSufBytes; i += tn * sizeof(T)) {
    uintptr_t cursor = i < nPreBytes ? i : nBytes - nSufBytes + (i - nPreBytes);
    BytePack<sizeof(T)> val = *reinterpret_cast<BytePack<sizeof(T)>*>(srcAddr + cursor);
    multimem_st_global(mmDstBase + cursor, val);
  }
#endif
}
