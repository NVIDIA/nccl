/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_INT_SYM_MODEL_MODEL_H_
#define NCCL_INT_SYM_MODEL_MODEL_H_

#include "../model.h"
#include "selection_cache.h"
#include "sym_kernels.h"
#include "tuning.h"

#include <array>
#include <cstddef>
#include <cstdint>

int ncclSymkModelCtasEnvOverride();

struct ncclSymkLsaEstimate {
  double ctaSelectionTimeUs;
  float timeUs;
  float selectionTimeUs;
};

// A CTA count chosen by ncclSymkLsaModel and the times it reported for that count.
struct ncclSymkLsaCtaChoice {
  int nBlocks;
  float timeUs;
  float selectionTimeUs;
};

// ncclSymkLsaModel choices of one communicator (comm->tuningContext.symkLsaCache), keyed by the per-call values
// the CTA search and the LSA models read. Values fixed for the communicator are not in the key.
using ncclSymkLsaCacheKey = std::array<uint64_t, 12>;
struct ncclSymkLsaCache {
  ncclSymkSelectionCache<ncclSymkLsaCacheKey, ncclSymkLsaCtaChoice> choices;
};

ncclResult_t ncclSymkGinModel(struct ncclTuningInput_t* input, struct ncclTuningResult_t* tuning);
// *maxBlocks, when requested, is the largest CTA count the kernel may run with for this call; it is never
// below *nBlocks.
ncclResult_t ncclSymkLsaModel(struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId, size_t nBytes,
                              float* timeUs, float* selectionTimeUs, int* nBlocks, int* maxBlocks = nullptr);
ncclResult_t ncclSymkLsaBaseModel(struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId, size_t nBytes,
                                  int nBlocks, struct ncclSymkLsaEstimate* estimate, bool* modeled);

ncclResult_t ncclSymkLsaA2AModel(const struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId,
                                 int requestedCtas, float* timeUs, bool* modeled);

#endif // NCCL_INT_SYM_MODEL_MODEL_H_
