/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_ERROR__TYPES_H_
#define _NCCL_DEVICE_ERROR__TYPES_H_
#include "../error.h"
#include "core__types.h"

#define NCCL_DEV_ERROR_SLOTS 64
#define NCCL_DEV_ERROR_SLOT_SIZE 1024

struct ncclDevErrorSlot {
  uint64_t seq; // Written last by the device: equals the slot's queue index + 1 once the entry is complete.
  int32_t ret;
  uint32_t block;
  uint32_t thread;
  char text[NCCL_DEV_ERROR_SLOT_SIZE - 20]; // 20 = offsetof(ncclDevErrorSlot, text)
};

// Lives in mapped host memory, at most one per communicator.
struct ncclDevErrorQueue {
  struct ncclDevErrorSlot slots[NCCL_DEV_ERROR_SLOTS];
  uint64_t consumed; // Written by the host only.
  uint64_t dropped;  // Reports dropped when the queue was full, in drop mode.
};

// Lives in device memory, one per communicator, shared by all its devComms.
struct ncclDevAsyncError {
  struct ncclDevErrorQueue* queue; // Mapped host memory
  uint64_t counter;                // Next queue index to reserve
  uint32_t blockOnFull;            // NCCL_DEV_ERROR_QUEUE_BLOCK; 0 is drop mode
};

#endif // _NCCL_DEVICE_ERROR__TYPES_H_
