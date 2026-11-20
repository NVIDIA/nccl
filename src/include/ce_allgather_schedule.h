/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_CE_ALLGATHER_SCHEDULE_H_
#define NCCL_CE_ALLGATHER_SCHEDULE_H_

#include "comm.h"

// Equal-sized UC copies use one batch, with additional rounds above the byte budget.
struct ncclCeBatchCopyPlan {
  static constexpr size_t syncFreq = 8;
  static constexpr size_t syncBytes = size_t(512) << 20;
  bool intraBatchSync;
  size_t chunkBytes;
  size_t rounds;

  ncclCeBatchCopyPlan(size_t copies, size_t bytes) {
    intraBatchSync = copies > syncFreq && bytes >= 1 + (syncBytes - 1) / copies;
    chunkBytes = intraBatchSync ? syncBytes / copies : bytes;
    rounds = intraBatchSync ? 1 + (bytes - 1) / chunkBytes : 1;
  }
};

struct ncclCeMcCopyPlan {
  size_t payloadBytes;
  size_t startOffset;
  size_t numCopies;

  size_t offset(size_t step) const {
    return step == 0 ? startOffset : 0;
  }
  size_t size(size_t step) const {
    return step == 0 ? payloadBytes - startOffset : startOffset;
  }

  static size_t rotationOffset(unsigned rank, size_t bytes) {
    // Rotate complete 32 MiB regions so a partial region cannot create a tiny copy.
    size_t span = bytes - bytes % ncclSymkMcPerRankOffsetBytes;
    return ncclSymkMcStartOffset(rank, span);
  }

  // Rank 1 has phase 1. If its offset is zero, every rank's offset is zero;
  // otherwise two copies are the collective's maximum, including when self is rank 0.
  static size_t maxCopies(int ranks, size_t bytes) {
    return 1 + (ranks > 1 && rotationOffset(1, bytes) != 0);
  }
};

inline struct ncclCeMcCopyPlan ncclCeAllGatherMcCopyPlan(const struct ncclComm* comm, size_t perRankBytes) {
  // Keep STMC/TmaSTMC's rank ordering over complete rotation regions. Include the
  // partial tail in the first contiguous copy, preserving at most two dispatches.
  size_t start = ncclCeMcCopyPlan::rotationOffset(comm->devrState.lsaTeamSelf, perRankBytes);
  return {perRankBytes, start, 1 + size_t(start != 0)};
}

void ncclLogHierCeAllGatherLaunch(const ncclComm* comm, const ncclCeCollArgs* args, bool captured);

struct ncclCeSchedStreamPlan;
// Stream-plan overloads in ce_sched.cc attach captured descriptors to the graph's reclaim token.
ncclResult_t ncclRailSync(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                          struct ncclCeSchedStreamPlan* streamPlan, int ctx, cudaStream_t stream);
ncclResult_t ncclRmaProxyPutGroupBuildDesc(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                                           struct ncclCeSchedStreamPlan* streamPlan, int nOps,
                                           struct ncclRmaPutSignalOp** ops, int ctx, struct ncclRmaProxyDesc* desc);
ncclResult_t ncclProxyBuildWaitPeersRing(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                                         struct ncclCeSchedStreamPlan* streamPlan, int npeers, const int* peersIn,
                                         const int* nsignalsIn, struct ncclRmaProxyDesc** waitDescOut);

ncclResult_t ncclHierCeAllGatherPipe(ncclComm* comm, ncclCeCollArgs* args, cudaStream_t stream,
                                     ncclCeSchedStreamPlan* plan, bool captured);

#endif // NCCL_CE_ALLGATHER_SCHEDULE_H_
