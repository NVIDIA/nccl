/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "nccl_net.h"
#include "proxy.h"
#include <dlfcn.h>

static ncclNet_v14_t* ncclNet_v14;
static ncclCollNet_v14_t* ncclCollNet_v14;

ncclNet_t* getNcclNet_v14(void* lib) {
  ncclNet_v14 = (ncclNet_v14_t*)dlsym(lib, "ncclNetPlugin_v14");
  if (ncclNet_v14) {
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v14)", ncclNet_v14->name);
    return (ncclNet_t*)ncclNet_v14;
  }
  return nullptr;
}

ncclCollNet_t* getNcclCollNet_v14(void* lib) {
  ncclCollNet_v14 = (ncclCollNet_v14_t*)dlsym(lib, "ncclCollNetPlugin_v14");
  if (ncclCollNet_v14) {
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v14)", ncclCollNet_v14->name);
    return (ncclCollNet_t*)ncclCollNet_v14;
  }
  return nullptr;
}
