/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _GIN_HOST_GDAKI_H_
#define _GIN_HOST_GDAKI_H_

#ifndef DOCA_GPUNETIO_USE_CUDA_WRAPPER
#define DOCA_GPUNETIO_USE_CUDA_WRAPPER
#endif

#ifndef DOCA_VERBS_USE_NET_WRAPPER
#define DOCA_VERBS_USE_NET_WRAPPER
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <linux/types.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include "nccl.h"
#include "gin/gin_host.h"

ncclResult_t ncclGinGdakiCheckDeviceSupport(void* collComm);
ncclResult_t ncclGinGdakiDdpCheckDeviceSupport(void* collComm);
ncclResult_t ncclGinGdakiWriteImmCheckSupport();
ncclResult_t ncclGinGdakiCreateContext(void* collComm, ncclGinConfig_t* config, void** outGinCtx,
                                       ncclNetDeviceHandle_t** outDevHandle);
ncclResult_t ncclGinGdakiDestroyContext(void* ginCtx);
ncclResult_t ncclGinGdakiRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags, void** mhandle,
                                  void** ginHandle);
ncclResult_t ncclGinGdakiDeregMrSym(void* collComm, void* mhandle);
ncclResult_t ncclGinGdakiProgress(void* ginCtx);
ncclResult_t ncclGinGdakiQueryLastError(void* ginCtx, bool* hasError);

#endif
