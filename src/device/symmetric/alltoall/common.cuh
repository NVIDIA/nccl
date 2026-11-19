/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_SYMMETRIC_ALLTOALL_COMMON_H_
#define NCCL_DEVICE_SYMMETRIC_ALLTOALL_COMMON_H_

#include "order.cuh"

// What the routes (nvl.cuh, hier_nvl_gin.cuh) share with the transport.

// CTA-exclusive GIN contexts allow the cheaper CTA sharing mode; otherwise the GPU-wide mode.
NCCL_DEVICE_INLINE ncclGinResourceSharingMode ncclSymkA2AGinSharingMode(ncclSymkArgsHandler const& handler) {
  return int(handler.comm.ginContextCount) >= int(gridDim.x) ? NCCL_GIN_RESOURCE_SHARING_CTA :
                                                               NCCL_GIN_RESOURCE_SHARING_GPU;
}

// Group `g` of a pull: where its slices go (local) and where they sit in each domain rank's send window.
struct ncclSymkA2APullGroup {
  uint8_t* dst;   // slice of domain rank j goes to dst + j * dstStride
  size_t srcOff;  // byte offset of the slice in j's send window
};

#endif // NCCL_DEVICE_SYMMETRIC_ALLTOALL_COMMON_H_
