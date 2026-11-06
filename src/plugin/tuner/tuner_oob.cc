/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <mutex>

#include "bootstrap.h"
#include "checks.h"
#include "comm.h"
#include "debug.h"
#include "tuner.h"
#include "utils.h"

// Out-of-band collectives offered to the tuner plugin.
//
// All operations forward to the bootstrap functions, on a bootstrap state that is private to the tuner. NCCL keeps
// using comm->bootstrap after init, and bootstrap states are not thread-safe, so the tuner cannot share it.

// Salt deriving the magic of the tuner bootstrap state from the communicator magic.
#define NCCL_TUNER_OOB_MAGIC_SALT 0x74756e65722d6f6fULL
// Tags given by the tuner must be below this limit. They are moved to a range that cannot collide with the
// tags used internally by the bootstrap broadcast (the receiver rank) and allgather on a subset of ranks.
#define NCCL_TUNER_OOB_MAX_TAG (1 << 24)
#define NCCL_TUNER_OOB_TAG_BASE (1 << 26)

struct ncclTunerOobContext {
  ncclOob_t view; // What the tuner gets; stable for the lifetime of the context
  void* bootstrap; // NULL for single-rank communicators
  int rank;
  int nRanks;
  volatile uint32_t* abortFlag;
  std::mutex mutex; // Serializes all operations but send, which is safe to call concurrently
};

static ncclResult_t tunerOobCheckAbort(struct ncclTunerOobContext* ctx) {
  if (COMPILER_ATOMIC_LOAD(ctx->abortFlag, std::memory_order_relaxed)) return ncclInternalError;
  return ncclSuccess;
}

static ncclResult_t tunerOobMapTag(int tag, int* bootstrapTag) {
  if (tag < 0 || tag >= NCCL_TUNER_OOB_MAX_TAG) {
    WARN("TUNER/OOB: tag %d out of range [0, %d)", tag, NCCL_TUNER_OOB_MAX_TAG);
    return ncclInvalidArgument;
  }
  *bootstrapTag = NCCL_TUNER_OOB_TAG_BASE | tag;
  return ncclSuccess;
}

// Validates a group of ranks. ranks == NULL means all ranks of the communicator, in which case rank and nranks must
// be the communicator's ones. Sets *full when the group is the whole communicator in rank order.
static ncclResult_t tunerOobCheckRanks(struct ncclTunerOobContext* ctx, const int* ranks, int rank, int nranks,
                                       bool* full) {
  if (nranks < 1 || nranks > ctx->nRanks || rank < 0 || rank >= nranks) {
    WARN("TUNER/OOB: invalid rank %d / nranks %d (communicator has %d ranks)", rank, nranks, ctx->nRanks);
    return ncclInvalidArgument;
  }
  if (ranks == NULL) {
    if (nranks != ctx->nRanks || rank != ctx->rank) {
      WARN("TUNER/OOB: ranks is NULL but rank %d / nranks %d are not the communicator's %d / %d", rank, nranks,
           ctx->rank, ctx->nRanks);
      return ncclInvalidArgument;
    }
    *full = true;
    return ncclSuccess;
  }
  if (ranks[rank] != ctx->rank) {
    WARN("TUNER/OOB: ranks[%d] is %d, expected own rank %d", rank, ranks[rank], ctx->rank);
    return ncclInvalidArgument;
  }
  *full = (nranks == ctx->nRanks);
  for (int i = 0; i < nranks; i++) {
    if (ranks[i] < 0 || ranks[i] >= ctx->nRanks) {
      WARN("TUNER/OOB: ranks[%d] = %d is not a valid rank", i, ranks[i]);
      return ncclInvalidArgument;
    }
    if (ranks[i] != i) {
      *full = false;
    }
  }
  return ncclSuccess;
}

static ncclResult_t tunerOobCheckPeer(struct ncclTunerOobContext* ctx, int peer, int size) {
  if (peer < 0 || peer >= ctx->nRanks || size <= 0) {
    WARN("TUNER/OOB: invalid peer %d or size %d", peer, size);
    return ncclInvalidArgument;
  }
  return ncclSuccess;
}

ncclResult_t ncclTunerOobAllGather(void* context, const int* ranks, int rank, int nranks, void* allData, int size) {
  struct ncclTunerOobContext* ctx = (struct ncclTunerOobContext*)context;
  bool full;
  if (allData == NULL || size <= 0) return ncclInvalidArgument;
  NCCLCHECK(tunerOobCheckRanks(ctx, ranks, rank, nranks, &full));
  NCCLCHECK(tunerOobCheckAbort(ctx));
  if (nranks == 1) return ncclSuccess;
  std::lock_guard<std::mutex> lock(ctx->mutex);
  if (full) {
    NCCLCHECK(bootstrapAllGather(ctx->bootstrap, allData, size));
  } else {
    NCCLCHECK(bootstrapIntraNodeAllGather(ctx->bootstrap, const_cast<int*>(ranks), rank, nranks, allData, size));
  }
  return ncclSuccess;
}

ncclResult_t ncclTunerOobBarrier(void* context, const int* ranks, int rank, int nranks, int tag) {
  struct ncclTunerOobContext* ctx = (struct ncclTunerOobContext*)context;
  bool full;
  int bootstrapTag;
  NCCLCHECK(tunerOobCheckRanks(ctx, ranks, rank, nranks, &full));
  NCCLCHECK(tunerOobMapTag(tag, &bootstrapTag));
  NCCLCHECK(tunerOobCheckAbort(ctx));
  if (nranks == 1) return ncclSuccess;
  if (ctx->bootstrap == NULL) {
    WARN("TUNER/OOB: barrier on a single-rank communicator");
    return ncclInvalidUsage;
  }
  std::lock_guard<std::mutex> lock(ctx->mutex);
  NCCLCHECK(bootstrapIntraNodeBarrier(ctx->bootstrap, const_cast<int*>(ranks), rank, nranks, bootstrapTag));
  return ncclSuccess;
}

ncclResult_t ncclTunerOobBroadcast(void* context, const int* ranks, int rank, int nranks, int root, void* data,
                                   int size) {
  struct ncclTunerOobContext* ctx = (struct ncclTunerOobContext*)context;
  bool full;
  if (data == NULL || size <= 0) return ncclInvalidArgument;
  NCCLCHECK(tunerOobCheckRanks(ctx, ranks, rank, nranks, &full));
  if (root < 0 || root >= nranks) {
    WARN("TUNER/OOB: invalid broadcast root %d (nranks %d)", root, nranks);
    return ncclInvalidArgument;
  }
  NCCLCHECK(tunerOobCheckAbort(ctx));
  if (nranks == 1) return ncclSuccess;
  if (ctx->bootstrap == NULL) {
    WARN("TUNER/OOB: broadcast on a single-rank communicator");
    return ncclInvalidUsage;
  }
  std::lock_guard<std::mutex> lock(ctx->mutex);
  NCCLCHECK(bootstrapIntraNodeBroadcast(ctx->bootstrap, const_cast<int*>(ranks), rank, nranks, root, data, size));
  return ncclSuccess;
}

ncclResult_t ncclTunerOobSend(void* context, int peer, int tag, const void* data, int size) {
  struct ncclTunerOobContext* ctx = (struct ncclTunerOobContext*)context;
  int bootstrapTag;
  if (data == NULL) return ncclInvalidArgument;
  NCCLCHECK(tunerOobCheckPeer(ctx, peer, size));
  NCCLCHECK(tunerOobMapTag(tag, &bootstrapTag));
  NCCLCHECK(tunerOobCheckAbort(ctx));
  if (ctx->bootstrap == NULL) {
    WARN("TUNER/OOB: send on a single-rank communicator");
    return ncclInvalidUsage;
  }
  // bootstrapSend opens a new connection per message (or queues it to a sender thread), so it can run concurrently
  // with the other operations.
  NCCLCHECK(bootstrapSend(ctx->bootstrap, peer, bootstrapTag, const_cast<void*>(data), size));
  return ncclSuccess;
}

ncclResult_t ncclTunerOobRecv(void* context, int peer, int tag, void* data, int size) {
  struct ncclTunerOobContext* ctx = (struct ncclTunerOobContext*)context;
  int bootstrapTag;
  if (data == NULL) return ncclInvalidArgument;
  NCCLCHECK(tunerOobCheckPeer(ctx, peer, size));
  NCCLCHECK(tunerOobMapTag(tag, &bootstrapTag));
  NCCLCHECK(tunerOobCheckAbort(ctx));
  if (ctx->bootstrap == NULL) {
    WARN("TUNER/OOB: recv on a single-rank communicator");
    return ncclInvalidUsage;
  }
  std::lock_guard<std::mutex> lock(ctx->mutex);
  NCCLCHECK(bootstrapRecv(ctx->bootstrap, peer, bootstrapTag, data, size));
  return ncclSuccess;
}

static const ncclOobOps_t tunerOobOps = {
  /*size=*/sizeof(ncclOobOps_t),
  /*version=*/NCCL_OOB_OPS_VERSION,
  /*allgather=*/ncclTunerOobAllGather,
  /*send=*/ncclTunerOobSend,
  /*recv=*/ncclTunerOobRecv,
  /*barrier=*/ncclTunerOobBarrier,
  /*broadcast=*/ncclTunerOobBroadcast,
};

ncclResult_t ncclTunerOobCreate(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclTunerOobContext* ctx = NULL;
  if (comm->tunerOob != NULL) return ncclSuccess;
  NEW_NOTHROW(ctx, ncclTunerOobContext);
  ctx->view.ops = &tunerOobOps;
  ctx->view.context = ctx;
  ctx->rank = comm->rank;
  ctx->nRanks = comm->nRanks;
  ctx->abortFlag = &comm->tunerOobAbortFlag;
  comm->tunerOob = ctx;
  if (comm->nRanks > 1) {
    ret = bootstrapDup(comm, hashCombine(comm->magic, NCCL_TUNER_OOB_MAGIC_SALT), &ctx->bootstrap);
    if (ret != ncclSuccess) {
      WARN("TUNER/OOB: failed to create the tuner bootstrap state for comm %p rank %d", comm, comm->rank);
      ncclTunerOobAbort(comm);
      (void)ncclTunerOobDestroy(comm);
      return ret;
    }
  }
  INFO(NCCL_INIT | NCCL_TUNING, "TUNER/OOB: comm %p rank %d nRanks %d - tuner OOB collectives ready", comm, comm->rank,
       comm->nRanks);
  return ncclSuccess;
}

const ncclOob_t* ncclTunerOobGet(struct ncclComm* comm) {
  return comm->tunerOob ? &comm->tunerOob->view : NULL;
}

void ncclTunerOobAbort(struct ncclComm* comm) {
  COMPILER_ATOMIC_STORE(&comm->tunerOobAbortFlag, 1u, std::memory_order_release);
}

ncclResult_t ncclTunerOobDestroy(struct ncclComm* comm) {
  struct ncclTunerOobContext* ctx = comm->tunerOob;
  if (ctx == NULL) return ncclSuccess;
  // Pending operations return once the flag is set; closing with the flag set also tolerates leftover connections.
  ncclTunerOobAbort(comm);
  {
    std::lock_guard<std::mutex> lock(ctx->mutex);
    if (ctx->bootstrap) {
      ncclResult_t res = bootstrapClose(ctx->bootstrap);
      if (res != ncclSuccess) INFO(NCCL_TUNING, "TUNER/OOB: ignoring error %d closing the tuner bootstrap state", res);
      ctx->bootstrap = NULL;
    }
  }
  delete ctx;
  comm->tunerOob = NULL;
  return ncclSuccess;
}
