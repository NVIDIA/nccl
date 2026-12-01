/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_ERROR_H_
#define _NCCL_DEVICE_ERROR_H_
#include "impl/core__types.h"

struct ncclDevAsyncError;

#ifdef __CUDACC__
// Reports an error to the host. The host prints `text` (truncated to 1002 bytes) as a WARN and returns `ret` from
// ncclCommGetAsyncError. If the error queue is full, the report is dropped and counted (the count is printed as INFO
// at communicator teardown), or, with NCCL_DEV_ERROR_QUEUE_BLOCK=1, the call blocks until the host consumes entries
// through ncclCommGetAsyncError (it returns without reporting if the communicator is aborted). Does nothing if `ret`
// is ncclSuccess.
NCCL_DEVICE_INLINE void ncclDeviceAsyncError(ncclDevComm const& comm, ncclResult_t ret, const char* text);

// Reports an error with printf-style arguments copied from the device and formatted on the host.
template <typename Arg, typename... Args>
NCCL_DEVICE_INLINE void ncclDeviceAsyncError(ncclDevComm const& comm, ncclResult_t ret, const char* format, Arg arg,
                                             Args... args);
#endif

#endif // _NCCL_DEVICE_ERROR_H_
