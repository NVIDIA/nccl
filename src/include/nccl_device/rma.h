/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_RMA_H_
#define _NCCL_DEVICE_RMA_H_
#include "impl/core__types.h"

// Device-visible state backing kernel-side waits on host RMA signals. The
// communicator owns it; ncclCommGetRmaDevHandle() hands out non-owning handles
// to it.
struct ncclRmaDevState;
typedef struct ncclRmaDevState* ncclRmaDevHandle_t;

#ifdef __CUDACC__
struct ncclRma {
  NCCL_DEVICE_INLINE ncclRma(ncclRmaDevHandle_t rma, int ctx);

  // False when the handle is null, RMA has not finished initializing, ctx is
  // out of range, or the library speaks a protocol this kernel was not built
  // for. Waits on an invalid object fail with ncclInvalidArgument.
  NCCL_DEVICE_INLINE bool valid() const {
    return isValid;
  }

  // Wait for opCnt unconsumed signals from peer on sigIdx.
  template <typename Coop>
  NCCL_DEVICE_INLINE ncclResult_t waitSignal(Coop coop, int peer, int sigIdx, uint64_t opCnt = 1) const;

private:
  // Implementation of waitSignal.
  NCCL_DEVICE_INLINE ncclResult_t waitSignalImpl(int peer, int sigIdx, uint64_t opCnt) const;

  // Context-local state.
  int rank, nRanks, lsaRank, lsaSize, sigCount;
  // NIC-delivered signals and their shadow counters.
  uint64_t* netSignals;
  uint64_t* netSignalShadows;
  // CE-delivered non-captured sequence counters and their shadow counters.
  uint64_t* nvlSignals;
  uint64_t* nvlSignalShadows;
  // CE-delivered graph-captured flags and their ack table.
  uint64_t* nvlGraphSignals;
  ncclWindow_t nvlAckWindow;
  size_t nvlAckOffset;
  uint32_t* abortFlag;
  bool isValid;
};
#endif

#endif // _NCCL_DEVICE_RMA_H_
