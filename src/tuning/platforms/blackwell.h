/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_TUNING_PLATFORM_BLACKWELL_H_
#define NCCL_TUNING_PLATFORM_BLACKWELL_H_

#include "../cost_model.h"

static constexpr ncclHierCeCalibration ncclBlackwellHierCeCalibration = {
  // Overhead columns: base, perNode, perBatch, perTailCopy (us).
  {
    {
      // Eager
      {49.609637, 9.168114, 44.200472, 0.0}, // Direct
      {77.462573, 37.409818, 66.485012, 0.0}, // Pipe
      {94.460908, 33.629123, 58.608061, 0.0}, // Ring
    },
    {
      // Captured
      {76.389813, 10.499158, 44.714155, 0.0}, // Direct
      {79.047313, 42.378427, 20.768704, 13.697034}, // Pipe
      {112.553925, 40.711047, 53.79, 0.0}, // Ring
    },
  },
  /*payloadScale=*/0.963638,
  /*chunkScale=*/1.617276,
  /*maxChunkUs=*/10.994187,
  /*submitUs=*/1.954192,
  /*ctxPenalty=*/0.029135,
  /*pipeIncast=*/0.0028,
};

#endif // NCCL_TUNING_PLATFORM_BLACKWELL_H_
