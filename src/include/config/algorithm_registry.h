/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/
#ifndef NCCL_CONFIG_ALGORITHM_REGISTRY_H_
#define NCCL_CONFIG_ALGORITHM_REGISTRY_H_

#include "nccl.h"
#include "nccl_common.h" // ncclFunc_t
#include "tuning.h"
#include <stdint.h>

// One row per selectable algorithm. name is the selection key, matched as a case-insensitive
// prefix. The mask contains the cost-model tuning id: general ids precede Symk/Genk ids.
struct ncclAlgRegEntry {
  const char* name;
  ncclTuningMask mask;
  uint32_t collMask;   // OR of (1u << ncclFunc_t)
  int16_t algo;        // NCCL_ALGO_* for general rows, else -1
  int16_t proto;       // NCCL_PROTO_* for general rows, else -1
  int16_t symkKernelId; // ncclSymkKernelId for Symk/Genk rows, else -1
};

ncclTuningMask ncclAlgAllBits();                       // OR of all selectable rows (parser '^' base)
ncclTuningMask ncclAlgTagMask(const char* tag);         // case-insensitive name-prefix match; 0 == unknown
ncclTuningMask ncclAlgValidForFuncMask(ncclFunc_t func);
const char* ncclAlgNameForGeneral(int algo, int proto); // introspection (NULL if none)
const char* ncclAlgNameForSymk(int symkKernelId);

#endif
