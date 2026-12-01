/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "dev_runtime.h"

// From 2.33.0, devComm carries asyncError.
struct ncclDevCommCompat ncclDevCommCompat_v23300 = {
  NCCL_VERSION(2, 33, 0), // minVersion
  NCCL_VERSION_CODE,      // maxVersion
  nullptr,           // commPropertiesFilter
  nullptr,           // devCommRequirementsFilter
  nullptr,           // devCommCopyNewToOld
  nullptr,           // devCommCopyOldToNew
  ncclDevCommGinSignalsPerBarrier_v23204, // ginSignalsPerBarrier
};
