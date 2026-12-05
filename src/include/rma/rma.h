/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_RMA_H_
#define _NCCL_RMA_H_

#include "nccl.h"
#include "nccl_common.h"
#include "nccl_device/impl/rma__types.h"
#include "rma/rma_ce.h"
#include "rma/rma_proxy.h"

#define NCCL_RMA_MAX_CONNECTIONS 4

struct ncclRmaArgs {
  ncclFunc_t func;
  int nRmaTasks;
  int nRmaTasksProxy;
  int nRmaTasksCe;
  ncclSignalMode_t signalMode;
};

// Host-side bookkeeping for the device-visible RMA state. Defined in rma_dev.cc.
struct ncclRmaDevStateHost;

struct ncclRmaState {
  struct ncclRmaProxyState rmaProxyState;
  struct ncclRmaCeState rmaCeState;
  struct ncclRmaDevStateHost* rmaDevState;
};

// Translates the public ncclPutSignal / ncclSignal flags into the signal mode
// the task carries. Returns false on unknown bits; the caller reports them.
static inline bool ncclRmaSignalModeFromFlags(unsigned int flags, ncclSignalMode_t* mode) {
  if (flags & ~(unsigned int)NCCL_SIGNAL_DEV_ACCESS) return false;
  *mode = (flags & NCCL_SIGNAL_DEV_ACCESS) ? NCCL_SIGNAL_DEVICE : NCCL_SIGNAL_HOST;
  return true;
}

bool ncclRmaProxyEnabled(struct ncclComm* comm);
bool ncclRmaInitialized(struct ncclComm* comm);

// RMA dev handle state functions
ncclResult_t ncclRmaDevStateCreate(struct ncclComm* comm);
ncclResult_t ncclRmaDevStatePublish(struct ncclComm* comm);
ncclResult_t ncclRmaDevStateDestroy(struct ncclComm* comm);

// Main RMA function declarations
ncclResult_t scheduleRmaTasksToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan);
ncclResult_t ncclLaunchRma(struct ncclComm* comm, struct ncclKernelPlan* plan);
ncclResult_t ncclRmaWaitSignal(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream);
ncclResult_t ncclRmaPut(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream);
#endif
