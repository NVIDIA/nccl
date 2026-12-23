 /*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "cost_model.h"
#include "nccl_tuner.h"
#include "comm.h"
#include "cudawrap.h"
#include "channel.h"
#include "platforms/platforms.h"
#include "coll_sizes.h"

NCCL_PARAM(Nthreads, "NTHREADS", -2);
NCCL_PARAM(Ll128Nthreads, "LL128_NTHREADS", -2);

int ncclTuningGetNsteps(int coll, int nRanks) {
  if (coll == ncclFuncAllReduce) {
    return 2 * (nRanks - 1);
  } else if (coll == ncclFuncReduceScatter || coll == ncclFuncAllGather) {
    return nRanks - 1;
  } else {
    return nRanks;
  }
}

int ncclTuningGetCompCapIndex(struct ncclComm* comm) {
  int minCompCap = comm->minCompCap;
  if (RUBIN_AND_LATER(minCompCap)) {
    return NCCL_RUBIN_COMPCAP_IDX;
  } else if (minCompCap >= 100) {
    return NCCL_BLACKWELL_COMPCAP_IDX;
  } else if (minCompCap >= 90) {
    return NCCL_HOPPER_COMPCAP_IDX;
  } else if (minCompCap >= 80) {
    return NCCL_AMPERE_COMPCAP_IDX;
  } else {
    return NCCL_VOLTA_COMPCAP_IDX;
  }
}

void ncclTuningGetConstantsIndexes(struct ncclComm* comm, int* index1, int* index2) {
  if (index2 != nullptr) *index2 = comm->nNodes <= 2 ? comm->nNodes - 1 : 2;
  // LL: for single node, we look at GPU type; for multi-node, we look at CPU type
  if (index1 != nullptr)
    *index1 = comm->nNodes == 1 ? ncclTuningGetCompCapIndex(comm) :
              (comm->cpuVendor == NCCL_TOPO_CPU_VENDOR_AMD || comm->cpuVendor == NCCL_TOPO_CPU_VENDOR_MIXED) ? 1 :
                                                                                                               0;
}

void ncclTuningGetHwIndexes(struct ncclComm* comm, int a, int* intraHw, int* interHw) {
  int intra = comm->graphs[a].typeIntra == PATH_NVL ? NCCL_HW_NVLINK : NCCL_HW_PCI;
  if (intraHw != nullptr) *intraHw = intra;
  if (interHw != nullptr) *interHw = comm->nNodes == 1 ? intra : NCCL_HW_NET;
}

float ncclTuningGetTime(struct ncclTuningInput_t* const inputs, int a, float lat /* usec */, float bw /* GB/s */) {
  int latCount = a == NCCL_ALGO_RING ? inputs->numPipeOps : DIVUP(inputs->numPipeOps, NCCL_MAX_DEV_WORK_BATCH_COLLS);

  // Relegate fp8 reduction trees of sufficient depth that they incur precision loss
  // to be least preferred.
  float precision_ratio = 1.0;
  if (inputs->datatype == ncclFloat8e4m3 || inputs->datatype == ncclFloat8e5m2) {
    if (a == NCCL_ALGO_RING && inputs->comm->nRanks > 8) {
      precision_ratio = 1024.0; // Any factor large enough to act as a partition between lossy and non-lossy algos.
    }
  }

  size_t nBytes = ncclTuningGeneralBytes(inputs);
  float time = lat * latCount * precision_ratio;
  if (bw > 0) time += nBytes / (1000 * bw) * precision_ratio;
  return time;
}

static int ncclTuningGetNthreads(const char* name, int env, int min, int max, int def) {
  int nt = env;
  if (nt > 0) {
    if (nt % WARP_SIZE != 0) {
      INFO(NCCL_GRAPH | NCCL_ENV, "Invalid %s %d (must be a multiple of %d)", name, nt, WARP_SIZE);
      nt = max;
    } else if (nt > max) {
      INFO(NCCL_GRAPH | NCCL_ENV, "Invalid %s %d (maximum %d).", name, nt, max);
      nt = max;
    } else if (nt < min) {
      INFO(NCCL_GRAPH | NCCL_ENV, "Invalid %s %d (minimum %d).", name, nt, min);
      nt = min;
    }
  } else {
    nt = def;
  }
  return nt;
}

ncclResult_t ncclTuningSetThreadThresholds(struct ncclComm* comm) {
  int simpleDefaultThreads = NCCL_SIMPLE_MAX_NTHREADS;
  comm->tuningContext.maxThreads[NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = ncclTuningGetNthreads(
    "NCCL_NTHREADS", ncclParamNthreads(), 2 * WARP_SIZE, NCCL_SIMPLE_MAX_NTHREADS, simpleDefaultThreads);
  comm->tuningContext.maxThreads[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] = ncclTuningGetNthreads(
    "NCCL_NTHREADS", ncclParamNthreads(), 2 * WARP_SIZE, NCCL_SIMPLE_MAX_NTHREADS, NCCL_SIMPLE_MAX_NTHREADS);
  comm->tuningContext.maxThreads[NCCL_ALGO_COLLNET_DIRECT][NCCL_PROTO_SIMPLE] =
    comm->tuningContext.maxThreads[NCCL_ALGO_COLLNET_CHAIN][NCCL_PROTO_SIMPLE] =
      comm->tuningContext.maxThreads[NCCL_ALGO_NVLS][NCCL_PROTO_SIMPLE] =
        comm->tuningContext.maxThreads[NCCL_ALGO_NVLS_TREE][NCCL_PROTO_SIMPLE] = NCCL_MAX_NTHREADS;
  comm->tuningContext.maxThreads[NCCL_ALGO_PAT][NCCL_PROTO_SIMPLE] = NCCL_MAX_NTHREADS;
  comm->tuningContext.maxThreads[NCCL_ALGO_RING][NCCL_PROTO_LL] =
    comm->tuningContext.maxThreads[NCCL_ALGO_TREE][NCCL_PROTO_LL] =
      ncclTuningGetNthreads("NCCL_NTHREADS", ncclParamNthreads(), 2 * WARP_SIZE, NCCL_LL_MAX_NTHREADS,
                            NCCL_LL_MAX_NTHREADS);
  comm->tuningContext.maxThreads[NCCL_ALGO_RING][NCCL_PROTO_LL128] =
    comm->tuningContext.maxThreads[NCCL_ALGO_TREE][NCCL_PROTO_LL128] =
      ncclTuningGetNthreads("NCCL_LL128_NTHREADS", ncclParamLl128Nthreads(), NCCL_LL128_MAX_NTHREADS / 4,
                            NCCL_LL128_MAX_NTHREADS, NCCL_LL128_MAX_NTHREADS);

  // Set per-thread amount of work before we increase nThreads and nChannels
  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    comm->tuningContext.threadThresholds[a][NCCL_PROTO_LL] = NCCL_LL_THREAD_THRESHOLD;
    comm->tuningContext.threadThresholds[a][NCCL_PROTO_LL128] = NCCL_LL128_THREAD_THRESHOLD;
    comm->tuningContext.threadThresholds[a][NCCL_PROTO_SIMPLE] = NCCL_SIMPLE_THREAD_THRESHOLD;
  }
  comm->tuningContext.threadThresholds[NCCL_ALGO_RING][NCCL_PROTO_LL] *= comm->nRanks;
  comm->tuningContext.threadThresholds[NCCL_ALGO_COLLNET_DIRECT][NCCL_PROTO_SIMPLE] = 512;
  comm->tuningContext.threadThresholds[NCCL_ALGO_COLLNET_CHAIN][NCCL_PROTO_SIMPLE] = 512;

  // Override defaults with user env
  const char* str = ncclGetEnv("NCCL_THREAD_THRESHOLDS");
  if (str) {
    INFO(NCCL_ENV, "NCCL_THREAD_THRESHOLDS set by environment to %s", str);
    ssize_t t[2][NCCL_NUM_PROTOCOLS] = {{-2, -2, -2}, {-2, -2, -2}};
    sscanf(str, "%ld %ld %ld %ld %ld %ld", t[0], t[0] + 1, t[0] + 2, t[1], t[1] + 1, t[1] + 2);
    for (int a = 0; a < 2; a++) {
      for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
        if (t[a][p] >= 0) comm->tuningContext.threadThresholds[a][p] = t[a][p];
      }
    }
  }

  INFO(NCCL_INIT, "threadThresholds %ld/%ld/%ld | %ld/%ld/%ld | %ld | %ld",
       comm->tuningContext.threadThresholds[NCCL_ALGO_TREE][NCCL_PROTO_LL],
       comm->tuningContext.threadThresholds[NCCL_ALGO_TREE][NCCL_PROTO_LL128],
       comm->tuningContext.threadThresholds[NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE],
       comm->tuningContext.threadThresholds[NCCL_ALGO_RING][NCCL_PROTO_LL],
       comm->tuningContext.threadThresholds[NCCL_ALGO_RING][NCCL_PROTO_LL128],
       comm->tuningContext.threadThresholds[NCCL_ALGO_RING][NCCL_PROTO_SIMPLE],
       comm->tuningContext.threadThresholds[NCCL_ALGO_COLLNET_DIRECT][NCCL_PROTO_SIMPLE],
       comm->tuningContext.threadThresholds[NCCL_ALGO_COLLNET_CHAIN][NCCL_PROTO_SIMPLE]);
  return ncclSuccess;
}

ncclResult_t ncclTuningGetChannels(struct ncclTuningInput_t* const input, struct ncclTuningResult_t* const result,
                                   bool forceMaxTreeThreads) {
  int nc = input->comm->nChannels;
  ncclTuningPlatformChannelTuning(input, result, &nc);
  int nt = input->comm->tuningContext.maxThreads[result->algo][result->proto];
  int threadThreshold = input->comm->tuningContext.threadThresholds[result->algo][result->proto];
  size_t nBytes = ncclTuningGeneralBytes(input);
  if (result->algo == NCCL_ALGO_COLLNET_DIRECT) {
    // CollNet channel tuning
    int ncSwitch = 16;
    bool flag = true;
    while (ncSwitch >= 1 && flag) {
      while ((flag = nBytes < nc * nt * input->comm->channels[0].collnetDirect.nHeads * threadThreshold) &&
             nc > ncSwitch) {
        if (nc == ncSwitch + ncSwitch / 2) threadThreshold /= 2;
        nc--;
      }
      ncSwitch /= 2;
    }
  } else if (result->algo == NCCL_ALGO_NVLS || result->algo == NCCL_ALGO_NVLS_TREE) {
    // NVLS should not need more than 16 channels to get peak BW.
    if (input->comm->nNodes > 1 && result->algo == NCCL_ALGO_NVLS) {
      nc = std::min(input->comm->nvlsChannels, input->comm->nChannels);
    } else {
      nc = input->comm->nvlsChannels;
    }
  } else if (result->algo == NCCL_ALGO_PAT && !input->comm->isOneRPN) {
    // Multi-RPN PAT uses NVLS for intra-node transfers.
    nc = input->comm->nvlsChannels;
  } else {
    // Ring/Tree/one-RPN PAT channel tuning
    while (nBytes < nc * nt * threadThreshold) {
      if (nc >= 2) nc--;
      else break;
    }
  }

  // Each LL thread handles 8 payload bytes per iteration. Halving the thread count
  // can leave a partial second iteration for a rank chunk that fits in one pass.
  // Only size a single work item this way, since aggregated bytes span multiple chunks.
  if (input->func == ncclFuncAllReduce && result->algo == NCCL_ALGO_RING && result->proto == NCCL_PROTO_LL &&
      input->nWorks == 1 && input->comm->nNodes == 1 && nc == 1 && input->minCTAs <= 1 &&
      threadThreshold == NCCL_LL_THREAD_THRESHOLD * input->comm->nRanks &&
      nBytes < (size_t)nt * threadThreshold && ncclParamNthreads() <= 0) {
    nt = DIVUP(nBytes, (size_t)WARP_SIZE * threadThreshold) * WARP_SIZE;
  } else if (result->algo != NCCL_ALGO_NVLS && result->algo != NCCL_ALGO_NVLS_TREE &&
             result->algo != NCCL_ALGO_COLLNET_DIRECT) {
    while (nBytes < nc * nt * threadThreshold) {
      if (nt % 128 == 0) nt /= 2;
      else break;
    }
  }
  if (result->proto == NCCL_PROTO_SIMPLE) {
    if (result->algo == NCCL_ALGO_RING) nt += WARP_SIZE; // Extra warp for sync
    // More threads or sync warps needed due to split thread model
    if (result->algo == NCCL_ALGO_TREE) nt += 4 * WARP_SIZE;
  }
  nt = nt / WARP_SIZE < 3 ? 3 * WARP_SIZE : nt;
  if (result->algo == NCCL_ALGO_TREE && forceMaxTreeThreads) nt = NCCL_MAX_NTHREADS;
  if (result->algo == NCCL_ALGO_PAT) nt = NCCL_MAX_NTHREADS;
  if (result->maxChannels > 0 && result->maxChannels < nc) {
    nc = result->maxChannels;
  } else {
    result->maxChannels = nc;
  }
  result->nChannels = nc;
  result->nWarps = nt / WARP_SIZE;
  TRACE(NCCL_TUNING, "nChannels: %d, nWarps: %d", result->nChannels, result->nWarps);
  return ncclSuccess;
}

/*
  Translate a tuning id into the kernel identifiers.
*/
ncclResult_t ncclTuningExpandId(int tuningId, int* algo, int* proto, int* symKernelId, int* ceMethodId) {
  if (tuningId < 0 || tuningId >= NCCL_TUNING_COUNT) {
    return ncclInvalidUsage;
  }
  if (algo != nullptr) *algo = NCCL_ALGO_UNDEF;
  if (proto != nullptr) *proto = NCCL_PROTO_UNDEF;
  if (symKernelId != nullptr) *symKernelId = ncclSymkKernelId_Count;
  if (ceMethodId != nullptr) *ceMethodId = ncclCeMethodId_Count;
  if (tuningId < NCCL_NUM_ALGORITHMS * NCCL_NUM_PROTOCOLS) {
    if (algo == nullptr || proto == nullptr) return ncclInvalidUsage;
    *algo = tuningId / NCCL_NUM_PROTOCOLS;
    *proto = tuningId % NCCL_NUM_PROTOCOLS;
  } else if (tuningId < NCCL_TUNING_CE_METHOD_ID_OFFSET) {
    if (symKernelId == nullptr) return ncclInvalidUsage;
    *symKernelId = tuningId - NCCL_NUM_ALGORITHMS * NCCL_NUM_PROTOCOLS;
  } else {
    if (ceMethodId == nullptr) return ncclInvalidUsage;
    *ceMethodId = tuningId - NCCL_TUNING_CE_METHOD_ID_OFFSET;
  }
  return ncclSuccess;
}

// Model one collective on an otherwise empty plan. Aggregation can move a
// task's starting channel and changes the traffic budget shared by the plan.
int ncclTuningGetActiveChannels(struct ncclTuningInput_t* const input, const struct ncclTuningResult_t* result) {
  int maxChannels = result->maxChannels > 0 ? result->maxChannels : result->nChannels;
  maxChannels = ncclClampChannels(maxChannels, input->minCTAs, input->maxCTAs);

  int isCollnet = result->algo == NCCL_ALGO_COLLNET_CHAIN || result->algo == NCCL_ALGO_COLLNET_DIRECT ||
                  (result->algo == NCCL_ALGO_NVLS && input->comm->nNodes > 1);
  int isNvls = result->algo == NCCL_ALGO_NVLS || result->algo == NCCL_ALGO_NVLS_TREE ||
               (result->algo == NCCL_ALGO_PAT && !input->comm->isOneRPN);
  maxChannels = std::min(maxChannels, ncclCommNMaxChannels(input->comm, isCollnet, isNvls));

  if (maxChannels <= 0 || input->count == 0) return 0;

  int trafficPerByte = ncclFuncTrafficPerByte(input->func, input->comm->nRanks);
  if (result->proto == NCCL_PROTO_LL) trafficPerByte *= 4;

  size_t elementSize = ncclTypeSize(input->datatype);
  size_t trafficBytes = std::max(ncclMinTrafficPerChannel, input->count * elementSize * trafficPerByte);
  size_t trafficPerChannel = ncclCollTrafficPerChannel(trafficBytes, maxChannels);
  return ncclComputeCollChannelLayout(input->count, elementSize, trafficPerByte, trafficPerChannel,
                                      /*currentTraffic=*/0, /*channelId=*/0, maxChannels)
    .nChannels;
}

static ncclResult_t ncclChunkingNVLSTreeTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                               int algo, int proto, int chunkSteps, int regBufType,
                                               /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  // Use uint64_t so that concurrentOps*chunkSize*X does not overflow.
  // However, nChannels * comm->channels[0].nvls.nHeads should easily fit in 32 bits.
  // coverity[overflow_before_widen]
  uint64_t concurrentOps = nChannels * comm->channels[0].nvls.nHeads;
  if ((nBytes < (32 * (concurrentOps * *chunkSize))) && (*chunkSize > 262144)) *chunkSize = 262144;
  if ((nBytes < (16 * (concurrentOps * *chunkSize))) && (*chunkSize > 131072)) *chunkSize = 131072;
  if ((nBytes < (4 * (concurrentOps * *chunkSize))) && (*chunkSize > 65536)) *chunkSize = 65536;
  if ((nBytes < (1 * (concurrentOps * *chunkSize))) && (*chunkSize > 32768)) *chunkSize = 32768;
  int ratio = 1;
  // Account for using multiple NICs on VR.
  if (comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM && RUBIN_AND_LATER(comm->minCompCap)) ratio = 2;
  *chunkSize = std::min({comm->nvlsChunkSize, comm->nvlsTreeMaxChunkSize, ratio * *chunkSize});

  return ncclSuccess;
}

static ncclResult_t ncclChunkingNVLSTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                           int algo, int proto, int chunkSteps, int regBufType, bool nvlsTmaScatter,
                                           /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  if ((regBufType & NCCL_NVLS_REG_BUFFER) && (func == ncclFuncAllGather || func == ncclFuncReduceScatter)) {
    *chunkSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  } else {
    int maxChunkSize = comm->nvlsChunkSize;
    if (comm->nNodes > 1 &&
        comm->tuningContext.generalBandwidths[ncclFuncAllReduce][NCCL_ALGO_NVLS][NCCL_PROTO_SIMPLE] < 150) {
      maxChunkSize = 32768;
    }
    if (*chunkSize > maxChunkSize) *chunkSize = maxChunkSize;
    // Use uint64_t so that concurrentOps*chunkSize*X does not overflow.
    // However, nChannels * comm->channels[0].nvls.nHeads should easily fit in 32 bits.
    // coverity[overflow_before_widen]
    int nHeads = comm->channels[0].nvls.nHeads;
    uint64_t concurrentOps = nChannels * nHeads;
    if (!nvlsTmaScatter) {
      if ((nBytes < (64 * (concurrentOps * *chunkSize))) && (*chunkSize > 65536)) *chunkSize = 65536;
      if ((nBytes < (8 * (concurrentOps * *chunkSize))) && (*chunkSize > 32768)) *chunkSize = 32768;
      if ((nBytes < (2 * (concurrentOps * *chunkSize))) && (*chunkSize > 16384)) *chunkSize = 16384;
    }
  }

  return ncclSuccess;
}

static ncclResult_t ncclChunkingCollnetChainTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                                   int algo, int proto, int chunkSteps, int regBufType,
                                                   /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  *stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  *chunkSize = std::min(256 * 1024, *stepSize * chunkSteps);
  while (nBytes / (nChannels * *chunkSize) < comm->channels[0].collnetChain.depth * 64 && *chunkSize > 131072) {
    *chunkSize /= 2;
  }
  while (nBytes / (nChannels * *chunkSize) < comm->channels[0].collnetChain.depth * 8 && *chunkSize > 65536) {
    *chunkSize /= 2;
  }
  while (nBytes / (nChannels * *chunkSize) < comm->channels[0].collnetChain.depth && *chunkSize > 32768)
    *chunkSize /= 2;

  return ncclSuccess;
}

static ncclResult_t ncclChunkingCollnetDirectTuning(struct ncclComm* comm, int nChannels, size_t nBytes,
                                                    ncclFunc_t func, int algo, int proto, int chunkSteps,
                                                    int regBufType, /* in/out */ int* chunkSize, int* maxChunkSize,
                                                    int* stepSize) {
  // Optimize chunkSize / nSteps
  while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * *chunkSize) <
           comm->channels[0].collnetDirect.depth * 64 &&
         *chunkSize > 131072) {
    *chunkSize /= 2;
  }
  while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * *chunkSize) <
           comm->channels[0].collnetDirect.depth * 8 &&
         *chunkSize > 65536) {
    *chunkSize /= 2;
  }
  while (nBytes / (nChannels * comm->channels[0].collnetDirect.nHeads * *chunkSize) <
           comm->channels[0].collnetDirect.depth * 8 &&
         *chunkSize > 32768) {
    *chunkSize /= 2;
  }
  return ncclSuccess;
}

static ncclResult_t ncclChunkingTreeTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                           int algo, int proto, int chunkSteps, int regBufType,
                                           /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  if (proto == NCCL_PROTO_LL128) {
    int nNodes = comm->nNodes;
    float ppn = comm->nRanks / (float)nNodes;
    float nstepsLL128 = 1 + log2i(nNodes) + 0.1 * ppn;
    // Yes, we are OK with the division on the left side of the < operand being integer.
    // coverity[integer_division]
    while (nBytes / (nChannels * *chunkSize) < nstepsLL128 * 64 / ppn && *chunkSize > 131072) *chunkSize /= 2;
    // coverity[integer_division]
    while (nBytes / (nChannels * *chunkSize) < nstepsLL128 * 16 / ppn && *chunkSize > 32768) *chunkSize /= 2;
  }
  return ncclSuccess;
}

static ncclResult_t ncclChunkingPATTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                          int algo, int proto, int chunkSteps, int regBufType,
                                          /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  switch (func) {
  case ncclFuncAllGather:
    while (*chunkSize * nChannels * 32 > nBytes && *chunkSize > 65536) *chunkSize /= 2;
    break;
  case ncclFuncReduceScatter:
    while (*chunkSize * nChannels * 16 > nBytes && *chunkSize > 65536) *chunkSize /= 2;
    break;
  default:
    break;
  }
  return ncclSuccess;
}

static ncclResult_t ncclChunkingAlgoTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                           int algo, int proto, int chunkSteps, int regBufType, bool nvlsTmaScatter,
                                           /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  switch (algo) {
  case NCCL_ALGO_COLLNET_CHAIN:
    return ncclChunkingCollnetChainTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, chunkSize,
                                          maxChunkSize, stepSize);
  case NCCL_ALGO_COLLNET_DIRECT:
    return ncclChunkingCollnetDirectTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType,
                                           chunkSize, maxChunkSize, stepSize);
  case NCCL_ALGO_TREE:
    return ncclChunkingTreeTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, chunkSize,
                                  maxChunkSize, stepSize);
  case NCCL_ALGO_PAT:
    return ncclChunkingPATTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, chunkSize,
                                 maxChunkSize, stepSize);
  case NCCL_ALGO_NVLS:
    return ncclChunkingNVLSTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, nvlsTmaScatter,
                                  chunkSize, maxChunkSize, stepSize);
  case NCCL_ALGO_NVLS_TREE:
    return ncclChunkingNVLSTreeTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, chunkSize,
                                      maxChunkSize, stepSize);
  default:
    break;
  }
  return ncclSuccess;
}

static ncclResult_t ncclChunkingPluginTuning(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func,
                                             int algo, int proto, int chunkSteps, int regBufType,
                                             /* in/out */ int* chunkSize, int* maxChunkSize, int* stepSize) {
  if (comm->tuner != nullptr && comm->tuner->getChunkSize != nullptr) {
    size_t tunerChunkSize = *chunkSize;
    NCCLCHECK(comm->tuner->getChunkSize(comm->tunerContext, func, nBytes, algo, proto, nChannels, &tunerChunkSize));
    if (tunerChunkSize > (size_t)*maxChunkSize) {
      INFO(NCCL_TUNING, "%s: tuner chunk size %zu exceeds buffer max %d, clamping", ncclFuncToString(func),
           tunerChunkSize, *maxChunkSize);
      tunerChunkSize = *maxChunkSize;
    }
    *chunkSize = (int)tunerChunkSize;
  }
  return ncclSuccess;
}

static ncclResult_t ncclChunkingCorrectnessEnforcement(struct ncclComm* comm, int nChannels, size_t nBytes,
                                                       ncclFunc_t func, int algo, int proto, int chunkSteps,
                                                       int regBufType, /* in/out */ int* chunkSize, int* maxChunkSize,
                                                       int* stepSize) {
  // Multi-RPN PAT stages through the NVLS FIFO, so the per-step chunk
  // must fit a single NVLS slot (nvlsChunkSize).
  if ((func == ncclFuncAllGather || func == ncclFuncReduceScatter) && algo == NCCL_ALGO_PAT && !comm->isOneRPN &&
      comm->nvlsChunkSize > 0) {
    *chunkSize = std::min(comm->nvlsChunkSize, *chunkSize);
  }
  return ncclSuccess;
}

ncclResult_t ncclTuningComputeChunkSize(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func, int algo,
                                        int proto, int chunkSteps, int regBufType, bool nvlsTmaScatter,
                                        /*outputs*/ int* outChunkSize, int* outChunkSteps, int* outStepSize) {
  if ((unsigned)proto >= NCCL_NUM_PROTOCOLS) {
    WARN("Invalid Protocol %d", proto);
    return ncclInternalError;
  }
  size_t grainSize = ncclProtoGrainSize(proto);
  int stepSize = comm->buffSizes[proto] / NCCL_STEPS;
  chunkSteps = ncclGetChunkSteps(proto, algo, chunkSteps);
  int chunkSize = ncclGetChunkSize(proto, stepSize, chunkSteps);
  // Buffer-based ceiling; plugins may increase chunk size up to this limit.
  int bufferMaxChunkSize = chunkSize;

  NCCLCHECK(ncclChunkingAlgoTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, nvlsTmaScatter,
                                   &chunkSize, &bufferMaxChunkSize, &stepSize));
  NCCLCHECK(ncclChunkingPluginTuning(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType, &chunkSize,
                                     &bufferMaxChunkSize, &stepSize));
  NCCLCHECK(ncclChunkingCorrectnessEnforcement(comm, nChannels, nBytes, func, algo, proto, chunkSteps, regBufType,
                                               &chunkSize, &bufferMaxChunkSize, &stepSize));

  *outChunkSize = chunkSize / grainSize * grainSize; // align chunkSize to multiple grainSize
  *outChunkSteps = chunkSteps;

  *outStepSize = stepSize;
  return ncclSuccess;
}
