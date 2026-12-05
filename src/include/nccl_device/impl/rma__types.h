/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_RMA__TYPES_H_
#define _NCCL_DEVICE_RMA__TYPES_H_
#include "../rma.h"
#include "core__types.h"

// Protocol version of the state below. Bump when a kernel built against an
// older header would misread what the library publishes; appending a field
// does not, since size covers that.
#define NCCL_RMA_DEV_STATE_VERSION 100

// Both structs below are append-only: never reorder, resize, or repurpose a
// field, only add at the end. An older kernel then finds what it knows where
// it expects, and a newer one checks size (or ctxStateSize) first.

// Per-RMA-context device-visible state. Indexed with the ctxStateSize stride
// published below rather than sizeof(), which the kernel's header may disagree
// with.
struct ncclRmaDevCtxState {
  // Network signals and their shadow counters.
  uint64_t* netSignals;
  uint64_t* netSignalShadows;
  // NVL non-graph-captured sequence counters and their shadow counters.
  uint64_t* nvlSignals;
  uint64_t* nvlSignalShadows;
  // NVL graph-captured flags and their ack table.
  uint64_t* nvlGraphSignals;
  ncclWindow_t nvlAckWindow;
  size_t nvlAckOffset;
};

struct ncclRmaDevState {
  // Internal NCCL structure versioning metadata. Must stay at the front and
  // must not be reordered. Zero until the communicator finishes initializing
  // RMA, so magic also marks the state as published.
  unsigned int magic;
  unsigned int version;      // NCCL_RMA_DEV_STATE_VERSION
  unsigned int size;         // sizeof(ncclRmaDevState)
  unsigned int ctxStateSize; // sizeof(ncclRmaDevCtxState)

  int rank, nRanks;
  int lsaRank, lsaSize;
  int rmaCtxCount, rmaSignalCount;

  // rmaCtxCount entries, indexed by the ctx passed to ncclPutSignal, spaced
  // ctxStateSize bytes apart.
  struct ncclRmaDevCtxState const* contexts;

  uint32_t* abortFlag;
};

// Slot of one (sigIdx, rank) pair within a signal table
static NCCL_HOST_DEVICE_INLINE size_t ncclRmaSignalSlot(int nRanks, int sigIdx, int rank) {
  return (size_t)sigIdx * nRanks + rank;
}

static NCCL_HOST_DEVICE_INLINE size_t ncclRmaSignalOffset(int nRanks, int sigIdx, int rank) {
  return ncclRmaSignalSlot(nRanks, sigIdx, rank) * sizeof(uint64_t);
}

#endif // _NCCL_DEVICE_RMA__TYPES_H_
