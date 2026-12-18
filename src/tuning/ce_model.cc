/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "ce_coll.h"
#include "ce_allgather_schedule.h"
#include "tuning.h"
#include "cost_model.h"
#include <cstring>
#include <cmath>
#include <algorithm>

// Fallback: latency floor plus transfer time for architectures/APIs without a detailed fit.
struct ncclCeAgFloorParams {
  float base;
  float perRank;
};

enum ncclCeArch {
  CE_ARCH_HOPPER,
  CE_ARCH_BLACKWELL,
  CE_ARCH_RUBIN,
  CE_ARCH_COUNT
};
enum {
  CE_NOGRAPH = 0,
  CE_GRAPH = 1
};

static const struct ncclCeAgFloorParams CE_AG_FLOOR[CE_ARCH_COUNT][2][2] = {
  // [uc/mc][no-graph, graph]. Captured batch UC defaults to the no-graph calibration.
  {{{17.50f, 1.957f}, {9.98f, 6.160f}},    // Hopper UC
   {{14.90f, 0.726f}, {14.45f, 2.004f}}},   // Hopper MC
  {{{32.04f, 0.130f}, {22.28f, 6.664f}},    // Blackwell UC
   {{29.14f, 0.137f}, {24.51f, 2.755f}}},   // Blackwell MC
  // Preserve the Blackwell calibration when Rubin falls back from its detailed model.
  {{{32.04f, 0.130f}, {22.28f, 6.664f}},    // Rubin UC
   {{29.14f, 0.137f}, {24.51f, 2.755f}}},   // Rubin MC
};

static const struct ncclCeAgFloorParams CE_AG_ARM_BLACKWELL_UC_SYNC[2] = {
  {16.00f, 5.250f},  // non-graph
  {22.28f, 6.664f},  // graph, including batched copies
};

// Out-of-place batched UC includes a self copy in addition to the peer copies.
static const struct ncclCeAgFloorParams CE_AG_BLACKWELL_UC_MC_SYNC_OOP = {36.50f, 0.270f};

static constexpr float CE_NVLINK_BW[CE_ARCH_COUNT] = {392.0f, 779.0f, 779.0f};  // Hopper, Blackwell, Rubin

static inline ncclCeArch ncclCeArchForComm(const struct ncclComm* comm) {
  if (comm->minCompCap < 100) return CE_ARCH_HOPPER;
  return RUBIN_AND_LATER(comm->minCompCap) ? CE_ARCH_RUBIN : CE_ARCH_BLACKWELL;
}

static constexpr float CE_D2H_BW_PER_ENGINE[CE_ARCH_COUNT] = {53.0f, 53.0f, 53.0f};  // Hopper, Blackwell, Rubin
static constexpr int CE_D2H_NUM_ENGINES_X86[CE_ARCH_COUNT] = {2, 2, 2};   // Hopper, Blackwell, Rubin
static constexpr int CE_BLACKWELL_FIX_DRIVER = 13040;

static float ncclCeD2hBw(struct ncclComm* comm) {
  ncclCeArch arch = ncclCeArchForComm(comm);
  return CE_D2H_BW_PER_ENGINE[arch] * (float)CE_D2H_NUM_ENGINES_X86[arch];
}

static float ncclCeAllGatherFallbackTimeUs(struct ncclComm* comm, bool multicast, int nRanks, size_t perRankBytes,
                                           bool captured, bool inPlace, int driverVersion) {
  ncclCeArch arch = ncclCeArchForComm(comm);
  bool useMemcpyBatch = ncclCeMemcpyBatchSupported(driverVersion, captured, false);
  bool coherent = (comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM);
  int capturedIdx = captured && (multicast || !useMemcpyBatch) ? CE_GRAPH : CE_NOGRAPH;
  const struct ncclCeAgFloorParams* f = &CE_AG_FLOOR[arch][multicast ? 1 : 0][capturedIdx];
  if (arch == CE_ARCH_BLACKWELL) {
    if (coherent && !comm->symkState.hasLsaMultimem) {
      // Both copy APIs use the same graph barriers, including per-rank flag resets.
      f = &CE_AG_ARM_BLACKWELL_UC_SYNC[captured ? CE_GRAPH : CE_NOGRAPH];
    } else if (!multicast && !captured && !inPlace && useMemcpyBatch && comm->symkState.hasLsaMultimem) {
      f = &CE_AG_BLACKWELL_UC_MC_SYNC_OOP;
    }
  }
  float floorUs = f->base + f->perRank * (float)nRanks;

  // D2H effects only apply on non-coherent CPUs.
  // Pre-fix driver caps multicast D2H bw at min(d2hBw, nvlinkBw/N)*N.
  float nvlinkBw = CE_NVLINK_BW[arch];
  float bw = nvlinkBw;
  if (multicast && !coherent) {
    if (driverVersion < CE_BLACKWELL_FIX_DRIVER) {
      float d2hBw = ncclCeD2hBw(comm);
      float perLink = nvlinkBw / (float)nRanks;
      float lo = (d2hBw < perLink) ? d2hBw : perLink;
      bw = lo * (float)nRanks;
    }
  }

  double dataBytes = (double)perRankBytes * (multicast ? nRanks : (nRanks - 1));
  float bwUs = (bw > 0.0f) ? (float)(dataBytes / bw / 1e3) : 0.0f;
  float total = floorUs + bwUs;

  // Preserve the non-graph D2H bound and apply it to captured batch UC as well.
  if (!multicast && !inPlace && (!captured || useMemcpyBatch) && !coherent) {
    float d2hBw = ncclCeD2hBw(comm);
    if (d2hBw > 0.0f) {
      float altUs = floorUs + (float)((double)perRankBytes / d2hBw / 1e3);
      if (altUs > total) total = altUs;
    }
  }

  if (!multicast && !useMemcpyBatch) {
    int copies = nRanks - int(inPlace);
    ncclCeBatchCopyPlan copyPlan(copies, perRankBytes);
    if (copyPlan.intraBatchSync) {
      int blocks = (copies + copyPlan.syncFreq - 1) / copyPlan.syncFreq;
      // Individual copies synchronize every eight copies, including the even-count workaround.
      total += ((blocks - 1) + (blocks % 2 == 0)) * floorUs;
    }
  }

  return total;
}

// Latency terms are microseconds; bandwidths are decimal GB/s.
struct ncclCeAlgoConstants {
  double setupUs;
  double copyUs;
  double jumpUs;
  double dispatchUs;
  double bandwidthGBps;
  double selfBandwidthGBps;
  double chunkUs;
  size_t jumpBytesThreshold;
};

struct ncclCeAllGatherSyncConstants {
  double unicastSyncUs;
  double multicastSyncUs;
  double sequenceWriteUs;
  double flagResetUs;
};

struct ncclCeAllGatherConstants {
  ncclCeAlgoConstants unicast;
  ncclCeAlgoConstants multicast;
  ncclCeAllGatherSyncConstants sync;
};

enum ncclCeAllGatherArch {
  ncclCeAllGatherArch_VR200,
  ncclCeAllGatherArch_Count
};

// Rows follow ncclCeAllGatherArch; payload costs are shared by graph and non-graph execution.
static constexpr ncclCeAllGatherConstants ceAllGatherConstants[ncclCeAllGatherArch_Count] = {
  {// UC: setup, copy, jump, dispatch (us), remote/self bandwidth (GB/s), extra chunk (us), jump (bytes).
   {15.4324, 0.1385, 3.3173, 0.0, 643.9979, 5305.0398, 0.0649, 20 * 1024},
   // MC uses individual copies; self bandwidth and UC scheduling terms are unused.
   {21.5914, 0.0, 0.0, 7.9352, 1262.6263, 0.0, 0.0, 0},
   // UC peer, MC peer, sequence write, flag reset (us).
   {2.7454, 0.2825, 3.5250, 0.5729}
  }
};

static const ncclCeAllGatherConstants* ncclCeAllGatherConstantsForComm(const struct ncclComm* comm) {
  // The fit assumes one NVLD, homogeneous GPUs, and full GPUs without localized memory.
  if (comm->minCompCap != comm->maxCompCap || comm->devrState.lsaTeamSize != comm->nRanks || comm->hasMloPart ||
      comm->hasMultiRankNvml)
    return nullptr;
  if (ncclCeArchForComm(comm) == CE_ARCH_RUBIN && comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM)
    return &ceAllGatherConstants[ncclCeAllGatherArch_VR200];
  return nullptr;
}

bool ncclCeAllGatherModelAvailable(const struct ncclComm* comm) {
  if (ncclCeAllGatherConstantsForComm(comm) != nullptr) return true;
  // Blackwell compares its fallback model with SM kernels until its detailed fit is enabled.
  return ncclCeArchForComm(comm) == CE_ARCH_BLACKWELL && comm->devrState.lsaTeamSize == comm->nRanks;
}

// Predict collective completion time in microseconds, including both barriers.
static double ncclCeAllGatherTimeUs(struct ncclComm* comm, size_t perRankBytes, bool captured, bool inPlace, int method,
                                    const ncclCeAllGatherConstants& constants) {
  const ncclCeAllGatherSyncConstants& sync = constants.sync;
  const double peerSyncUs = comm->symkState.hasLsaMultimem ? sync.multicastSyncUs : sync.unicastSyncUs;
  // Graphs reset every rank's flag; non-graph execution writes one sequence value per barrier.
  const double barrierUs =
    (comm->nRanks - 1) * peerSyncUs + (captured ? comm->nRanks * sync.flagResetUs : sync.sequenceWriteUs);
  if (method == ncclCeMethodId_AllGather_MC) {
    const ncclCeAlgoConstants& algo = constants.multicast;
    size_t copies = ncclCeMcCopyPlan::maxCopies(comm->nRanks, perRankBytes);
    // Multicast delivers to self even in-place. GB/s is 1,000 bytes per microsecond.
    return algo.setupUs + 2 * barrierUs + (copies - 1) * algo.dispatchUs +
           double(comm->nRanks) * perRankBytes / (1000 * algo.bandwidthGBps);
  }

  const ncclCeAlgoConstants& algo = constants.unicast;
  const size_t copies = comm->nRanks - int(inPlace);
  const ncclCeBatchCopyPlan copyPlan(copies, perRankBytes);
  const size_t copyOps = copies * copyPlan.rounds;
  // Extra batch chunks have an empirical scheduling cost, without additional global barriers.
  const double chunkUs =
    double(copyOps - copies) * (copies > copyPlan.syncFreq ? copies - copyPlan.syncFreq : 0) * algo.chunkUs;
  const double jumpUs = perRankBytes > algo.jumpBytesThreshold ? copies * algo.jumpUs : 0;
  return algo.setupUs + 2 * barrierUs + chunkUs + copyOps * algo.copyUs + jumpUs +
         double(comm->nRanks - 1) * perRankBytes / (1000 * algo.bandwidthGBps) +
         (inPlace ? 0 : perRankBytes / (1000 * algo.selfBandwidthGBps));
}

int64_t ncclParamCeBatchCaptureEnable();

static ncclHierCeEstimate ncclHierCeAllGatherEstimate(struct ncclComm* comm, ncclCeMethodId method, size_t bytes,
                                                      bool inPlace, bool captured) {
  bool batch = ncclCeMemcpyBatchSupported(comm->minDriverVersion, captured, /*legacyStream=*/false) &&
               (!captured || ncclParamCeBatchCaptureEnable());
  int ctx = ncclHierCeAllGatherNumCtx(comm, bytes, captured, method);
  ncclHierCeModelInput input = {ncclTuningHierCeCalibrationForComm(comm),
                                comm->nNodes,
                                comm->maxLocalRanks,
                                bytes,
                                ctx,
                                ncclHierCeAllGatherChunkConfig(bytes, ctx, method),
                                ncclTuningGetGinBw(comm) / 1.e9,
                                ncclTuningGetLsaBw(comm) / 1.e9,
                                captured,
                                inPlace,
                                batch,
                                comm->symkState.hasLsaMultimem};
  ncclHierCeEstimate estimate = ncclTuningHierCeModelTime(input, method);
  if (comm->rank == 0) {
    TRACE(NCCL_TUNING,
          "Hierarchical CE model: rail %d %.2f us, ctx %d batch %d self %s remote %s, "
          "net %.2f local %.2f GB/s, nodes %d ranks/node %d",
          method - ncclCeMethodId_AllGather_HierDirect, estimate.timeUs, ctx, batch, estimate.copy.selfMc ? "MC" : "UC",
          estimate.copy.remoteMc ? "MC" : "UC", input.netBw, input.nvlinkBw, input.nNodes, input.localRanks);
  }
  return estimate;
}

ncclResult_t ncclTuningCeModelSim(struct ncclTuningInput_t* const input, struct ncclTuningResult_t* const result,
                                  struct ncclTuningModelState* /*internal*/) {
  struct ncclComm* comm = input->comm;
  int method = result->id - NCCL_TUNING_CE_METHOD_ID_OFFSET;
  result->valid = 0;
  result->timeUs = NCCL_TUNING_IGNORE;
  if (input->func != ncclFuncAllGather) return ncclSuccess;

  // A local fanout is a complete collective only when LSA spans the communicator.
  bool local = ncclDevrIsOneLsaTeam(comm);
  switch (method) {
  case ncclCeMethodId_AllGather_UC:
  case ncclCeMethodId_AllGather_MC:
    {
      bool multicast = method == ncclCeMethodId_AllGather_MC;
      if (!local || (multicast && !comm->symkState.hasLsaMultimem)) return ncclSuccess;
      const int driverVersion = comm->minDriverVersion;
      size_t bytes = input->count * ncclTypeSize(input->datatype);
      const ncclCeAllGatherConstants* constants = ncclCeAllGatherConstantsForComm(comm);
      // The detailed UC fit assumes batched copies.
      if (constants && (multicast || ncclCeMemcpyBatchSupported(driverVersion, input->captured, false))) {
        result->timeUs = ncclCeAllGatherTimeUs(comm, bytes, input->captured, input->inPlace, method, *constants);
      } else {
        result->timeUs = ncclCeAllGatherFallbackTimeUs(comm, multicast, comm->devrState.lsaTeamSize, bytes,
                                                       input->captured, input->inPlace, driverVersion);
      }
      break;
    }
  case ncclCeMethodId_AllGather_HierDirect:
  case ncclCeMethodId_AllGather_HierPipe:
  case ncclCeMethodId_AllGather_HierRing:
    {
      if (local || comm->nNodes < 2 || comm->rmaState.rmaProxyState.numIntCtx < 1) return ncclSuccess;
      if (ncclCeArchForComm(comm) != CE_ARCH_BLACKWELL && input->algSelection == 0 &&
          method != ncclCeMethodId_AllGather_HierDirect)
        return ncclSuccess;
      auto estimate =
        ncclHierCeAllGatherEstimate(comm, (ncclCeMethodId)method, input->nBytes, input->inPlace, input->captured);
      result->timeUs = estimate.timeUs;
      result->hierCeCopy = estimate.copy;
      break;
    }
  }
  result->selectionTimeUs = result->timeUs;
  result->valid = std::isfinite(result->timeUs) && result->timeUs > 0;
  return ncclSuccess;
}

struct ncclHierCeFanout {
  double bytes;
  size_t chunks;
  size_t batches;
};

struct ncclHierCeWork {
  double netBytes = 0;
  double startupNetBytes = 0;
  bool selfInStartup = false;
  ncclHierCeFanout remoteBody = {};
  ncclHierCeFanout remoteTail = {};
  double extraBatches = 0;
  double netBwRatio = 1;
  size_t extraTailCopies = 0;
};

static double ncclHierCeLocalTime(const ncclHierCeModelInput& in, ncclHierCeFanout work, bool mc, bool inPlace) {
  if (!work.chunks) return 0;
  double payloadUs = in.calibration.payloadScale * work.bytes / (1000 * in.nvlinkBw);
  if (mc) return in.localRanks * payloadUs;
  int peers = in.localRanks - 1;
  if (peers == 0 && inPlace) return 0;
  double submissions = in.batch ? work.batches : work.chunks * (peers - int(inPlace));
  double chunkUs = std::min(in.calibration.chunkScale * payloadUs / work.chunks, in.calibration.maxChunkUs);
  double chunks = in.batch ? work.chunks : submissions;
  return peers * payloadUs + in.calibration.submitUs * submissions + chunkUs * chunks;
}

// ==================== Common time model ====================
static ncclHierCeEstimate ncclHierCeEstimateTime(const ncclHierCeModelInput& in, const ncclHierCeWork& work,
                                                 const ncclHierCeTimeParams& p) {
  double netBw = 1000 * in.netBw * work.netBwRatio / (1 + in.calibration.ctxPenalty / in.numCtx);
  double overhead =
    p.base + p.perBatch * work.extraBatches + p.perTailCopy * work.extraTailCopies + p.perNode * (in.nNodes - 2);
  ncclHierCeEstimate best = {INFINITY, {}};
  for (int selfMc = in.multicast; selfMc >= 0; --selfMc) {
    double self = ncclHierCeLocalTime(in, {double(in.perRankBytes), 1, 1}, selfMc, in.inPlace);
    for (int remoteMc = in.multicast; remoteMc >= 0; --remoteMc) {
      double pipelineStartupUs = work.startupNetBytes / netBw + (work.selfInStartup ? self : 0);
      double localBody = ncclHierCeLocalTime(in, work.remoteBody, remoteMc, true) + (work.selfInStartup ? 0 : self);
      double tail = ncclHierCeLocalTime(in, work.remoteTail, remoteMc, true);
      double timeUs = overhead + pipelineStartupUs + std::max(work.netBytes / netBw, localBody) + tail;
      if (timeUs < best.timeUs) best = {timeUs, {bool(selfMc), bool(remoteMc)}};
    }
  }
  return best;
}

ncclHierCeEstimate ncclTuningHierCeModelTime(const ncclHierCeModelInput& in, ncclCeMethodId method) {
  const ncclHierCeTimeParams& p = in.calibration.overhead[in.captured][method - ncclCeMethodId_AllGather_HierDirect];
  size_t peers = in.nNodes - 1, m = in.chunks.count, ctx = in.numCtx;
  double b = in.perRankBytes;
  ncclHierCeWork work;
  work.netBytes = peers * b;

  if (method == ncclCeMethodId_AllGather_HierDirect) {
    // ==================== Direct ====================
    size_t wave = 1 + (m - 1) % ctx;
    size_t tail = (peers - 1) * m + wave, body = m - wave;
    work.remoteTail = {(peers - 1) * b + wave * (b / m), tail, tail};
    work.remoteBody = {body * (b / m), body, body};
    work.extraBatches = DIVUP(peers * (m - 1), ctx);
  } else if (method == ncclCeMethodId_AllGather_HierPipe) {
    // ==================== Pipe ====================
    size_t wave = 1 + (m - 1) % ctx;
    double chunk = b / m;
    int splits = in.chunks.tailSplits;
    chunk = std::ldexp(chunk, -splits);
    work.extraTailCopies = ctx * splits;
    work.remoteTail = {wave * chunk, wave, 1};
    work.remoteBody = {peers * b - work.remoteTail.bytes, peers * m + work.extraTailCopies - wave,
                       peers * DIVUP(m, ctx) + splits - 1};
    work.extraBatches = peers * ((in.captured ? m : DIVUP(m, ctx)) - 1);
    double neighbors = peers - 1;
    constexpr double desynchronizedBwRatio = 0.5;
    double pressure = in.calibration.pipeIncast * neighbors * neighbors * neighbors / ctx;
    work.netBwRatio = desynchronizedBwRatio + (1 - desynchronizedBwRatio) / (1 + pressure);
  } else {
    // ==================== Ring ====================
    work.selfInStartup = true;
    work.startupNetBytes = b;
    work.netBytes = (peers - 1) * b;
    size_t chunks = in.chunks.roundChunks;
    work.remoteBody = {work.netBytes, (peers - 1) * chunks, peers - 1};
    work.remoteTail = {b, chunks, 1};
    work.extraBatches = peers * (DIVUP(m, ctx) - 1);
  }
  return ncclHierCeEstimateTime(in, work, p);
}
