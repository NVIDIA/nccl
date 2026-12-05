/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "dev_runtime.h"

// 2.31.0 through 2.32.7 share the same devComm layout, which ends right before asyncError.
#define NCCL_DEV_COMM_SIZE_V23100 248
static_assert(offsetof(struct ncclDevComm, asyncError) == NCCL_DEV_COMM_SIZE_V23100);

ncclResult_t ncclDevCommCopyNewToOld_v23100(ncclComm_t comm, void* oldDevComm, struct ncclDevComm const* newDevComm) {
  memcpy(oldDevComm, newDevComm, NCCL_DEV_COMM_SIZE_V23100);
  return ncclSuccess;
}

ncclResult_t ncclDevCommCopyOldToNew_v23100(ncclComm_t comm, struct ncclDevComm* newDevComm, void const* oldDevComm) {
  memcpy(newDevComm, oldDevComm, NCCL_DEV_COMM_SIZE_V23100);
  return ncclSuccess;
}

// 2.31.0 through 2.32.3: device code strides GIN barrier signals by the team size (see devcomm_v23204.cc).
struct ncclDevCommCompat ncclDevCommCompat_v23100 = {
  NCCL_VERSION(2, 31, 0), // minVersion
  NCCL_VERSION(2, 32, 3), // maxVersion
  nullptr,           // commPropertiesFilter
  nullptr,           // devCommRequirementsFilter
  ncclDevCommCopyNewToOld_v23100, // devCommCopyNewToOld
  ncclDevCommCopyOldToNew_v23100, // devCommCopyOldToNew
  ncclDevCommGinSignalsPerBarrier_v22902, // ginSignalsPerBarrier
};
