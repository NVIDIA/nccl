/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "nccl_net.h"
#include "proxy.h"
#include <dlfcn.h>

static ncclNet_v13_t* ncclNet_v13;
static ncclCollNet_v13_t* ncclCollNet_v13;

ncclNet_t* getNcclNet_v13(void* lib) {
  ncclNet_v13 = (ncclNet_v13_t*)dlsym(lib, "ncclNetPlugin_v13");
  if (ncclNet_v13) {
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded net plugin %s (v13)", ncclNet_v13->name);
    return (ncclNet_t*)ncclNet_v13;
  }
  return nullptr;
}

ncclCollNet_t* getNcclCollNet_v13(void* lib) {
  ncclCollNet_v13 = (ncclCollNet_v13_t*)dlsym(lib, "ncclCollNetPlugin_v13");
  if (ncclCollNet_v13) {
    INFO(NCCL_INIT | NCCL_NET, "NET/Plugin: Loaded collnet plugin %s (v13)", ncclCollNet_v13->name);
    return (ncclCollNet_t*)ncclCollNet_v13;
  }
  return nullptr;
}
