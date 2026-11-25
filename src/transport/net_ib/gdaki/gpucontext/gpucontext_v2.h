/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef GIN_GDAKI_GPUCONTEXT_V2_H_
#define GIN_GDAKI_GPUCONTEXT_V2_H_

#include <linux/types.h>
#include <stdint.h>
#include "nccl_device/gin/gdaki/gin_gdaki_device_host_common.h"

struct ncclGinGdakiGPUContext_v2 {
  struct doca_gpu_dev_verbs_qp* gdqp;
  struct doca_gpu_dev_verbs_qp* companion_gdqp;
  struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> counters_table;
  struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> signals_table;

  // Local buffer we don't consume but is required for some operations.
  __be32 sink_buffer_lkey;
  bool use_mcst; // default true; set false to skip mcst flush

  uint64_t* last_issued_get;  // per-peer (0 = no gets)
  uint64_t* last_visible_get; // per-peer
};

static_assert(sizeof(ncclGinGdakiGPUContext_v2) == 88);

void ncclGinGdakiGPUContext_v2_init(void* ctxArray, int idx, struct doca_gpu_dev_verbs_qp* gdqp,
                                    struct doca_gpu_dev_verbs_qp* companion_gdqp,
                                    struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> counters_table,
                                    struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> signals_table,
                                    __be32 sink_buffer_lkey, uint64_t* last_issued_get, uint64_t* last_visible_get,
                                    bool use_mcst);

#endif // GIN_GDAKI_GPUCONTEXT_V2_H_
