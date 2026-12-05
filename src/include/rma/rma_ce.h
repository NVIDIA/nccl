/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_RMA_CE_H_
#define _NCCL_RMA_CE_H_

#include "nccl.h"
#include "nccl_common.h"
#include "dev_runtime.h"

struct ncclComm;
struct ncclRmaArgs;

struct ncclRmaCeInitTask {
  struct ncclRmaCeInitTask* next;
  struct ncclComm* comm;
};

struct ncclRmaCeCtx {
  struct ncclComm* comm;

  // CE only targets intra-node (LSA) peers, so all CE signal state is indexed by LSA-local rank.
  // Outgoing non-graph sequence numbers, indexed by (sigIdx, destination LSA rank).
  uint64_t* signalOpSeqsHost;
  // Host expected values for incoming non-graph signals, indexed by (sigIdx, source LSA rank).
  uint64_t* signalsHost;
  // Device staging slots for non-graph signal values. Indexed by signal op
  // within the current CE batch chunk, with capacity comm->nRanks.
  uint64_t* signalSeqStagingDev;
  // Outgoing sequences for kernel-consumed signals; sends are still host-initiated.
  uint64_t* kernelSignalOpSeqsHost;

  // Single symmetric window for all signal and ack memory.
  // signalSlots = lsaSize * numRmaSig
  // Slot within each region is sigIdx * lsaSize + lsaRank.
  // Layout (all uint64_t slots):
  //   [0 .. signalSlots-1]                 non-graph per-(sigIdx, rank) signals
  //   [signalSlots .. 2*signalSlots-1]     graph per-(sigIdx, rank) signals
  //   [2*signalSlots .. 3*signalSlots-1]   graph per-(sigIdx, rank) ack flags
  //   [3*signalSlots .. 4*signalSlots-1]   kernel non-graph sequence signals
  //   [4*signalSlots .. 5*signalSlots-1]   kernel graph signal flags
  //   [5*signalSlots .. 6*signalSlots-1]   kernel graph ack flags
  // Total: 6 * signalSlots * sizeof(uint64_t)
  struct ncclDevrWindow* signalsWin;
  uint64_t* signalsDev;             // non-graph per-(sigIdx, rank) signals
  uint64_t* graphSignalsDev;        // graph per-(sigIdx, rank) signals
  uint64_t* graphAckDev;            // graph per-(sigIdx, rank) ack flags
  uint64_t* kernelSignalsDev;       // kernel non-graph sequence signals
  uint64_t* kernelGraphSignalsDev;  // kernel graph signal flags
  uint64_t* kernelGraphAckDev;      // kernel graph ack flags
  size_t signalOffset;              // byte offset of non-graph signals
  size_t graphSignalOffset;         // byte offset of graph signals
  size_t graphAckOffset;            // byte offset of graph ack flags
  size_t kernelSignalsOffset;       // byte offset of kernel non-graph signals
  size_t kernelGraphSignalsOffset;  // byte offset of kernel graph signals
  size_t kernelGraphAckOffset;      // byte offset of kernel graph ack flags

  // Device-resident constants for graph-safe D2D signal/ack writes
  uint64_t* signalConstDev;
  uint64_t* signalConstOneDev;
  uint64_t* signalConstZeroDev;
};

struct ncclRmaCeState {
  bool initialized;
  int rmaCeCtxCount;
  void** rmaCeCtxs;
  cudaStream_t ceStream;
  cudaEvent_t ceEvent;
};

// CE-specific function declarations
ncclResult_t ncclRmaCeInit(struct ncclComm* comm);
ncclResult_t ncclRmaCeFinalize(struct ncclComm* comm);
ncclResult_t ncclRmaCePutLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream);
ncclResult_t ncclRmaCeWaitLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream);
#endif
