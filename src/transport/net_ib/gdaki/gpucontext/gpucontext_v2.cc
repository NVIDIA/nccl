/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "gpucontext_v2.h"

void ncclGinGdakiGPUContext_v2_init(void* ctxArray, int idx, struct doca_gpu_dev_verbs_qp* gdqp,
                                    struct doca_gpu_dev_verbs_qp* companion_gdqp,
                                    struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> counters_table,
                                    struct ncclGinGdakiGlobalGPUBufferTable<uint64_t> signals_table,
                                    __be32 sink_buffer_lkey, uint64_t* last_issued_get, uint64_t* last_visible_get,
                                    bool use_mcst) {
  ncclGinGdakiGPUContext_v2* ctx = (ncclGinGdakiGPUContext_v2*)ctxArray + idx;
  ctx->gdqp = gdqp;
  ctx->companion_gdqp = companion_gdqp;
  ctx->counters_table = counters_table;
  ctx->signals_table = signals_table;
  ctx->sink_buffer_lkey = sink_buffer_lkey;
  ctx->last_issued_get = last_issued_get;
  ctx->last_visible_get = last_visible_get;
  ctx->use_mcst = use_mcst;
}
