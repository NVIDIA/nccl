/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "os.h"
#include "debug.h"
#include "nccl_tuner.h"

static ncclTuner_v8_t* ncclTuner_v8;

ncclTuner_t* getNcclTuner_v8(void* lib) {
  ncclTuner_v8 = (ncclTuner_v8_t*)ncclOsDlsym(lib, "ncclTunerPlugin_v8");
  if (ncclTuner_v8) {
    INFO(NCCL_INIT | NCCL_TUNING, "TUNER/Plugin: Using %s (v8)", ncclTuner_v8->name);
    return ncclTuner_v8;
  }
  return NULL;
}
