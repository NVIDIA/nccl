/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_GIN_GDAKI_DEVICE_HOST_COMMON_H_
#define _NCCL_DEVICE_GIN_GDAKI_DEVICE_HOST_COMMON_H_

#include <linux/types.h>
#include <stdint.h>
#include "doca_gpunetio/common/doca_gpunetio_verbs_def.h"

// Compat with doca-gpunetio device code v2.0.0.
#define NCCL_GIN_GDAKI_VERSION 200

template <typename T>
struct ncclGinGdakiGlobalGPUBufferTable {
  T* buffer;
  __be32* rkeys;
  __be32 lkey;
  unsigned int offset;
};

struct ncclGinGdakiGPUContext {
  struct doca_gpu_dev_verbs_qp* gdqp;
  struct doca_gpu_dev_verbs_qp* companion_gdqp;
  struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> counters_table;
  struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> signals_table;

  // Local buffer we don't consume but is required for some operations.
  __be32 sink_buffer_lkey;
  bool use_mcst; // default true; set false to skip mcst flush
  // True when every rank of this GIN connection agreed to deliver SignalAddSmall with Write with Immediate.
  bool enable_signal_small;

  uint64_t* last_issued_get;  // per-peer (0 = no gets)
  uint64_t* last_visible_get; // per-peer

  // GPUNetIO reset queue for IDs representable by Write with Immediate; empty when SignalAddSmall is disabled.
  struct doca_gpu_dev_verbs_signal_reset_queue signal_reset_queue;
};

struct ncclGinGdakiMemHandle {
  __be32* rkeys;
  __be32 lkey;
};

#endif /* _NCCL_DEVICE_GIN_GDAKI_DEVICE_HOST_COMMON_H_ */
