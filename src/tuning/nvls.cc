/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "cost_model.h"
#include "comm.h"
#include "model.h"

ncclResult_t ncclTuningNvlsModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                     struct ncclTuningModelState* /*internal*/) {
  ncclResult_t ret = ncclSuccess;
  if (!ncclNvlsTransportEnabled(comm)) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }
  int algo, proto;
  NCCLCHECK(ncclTuningExpandId(id, &algo, &proto, nullptr, nullptr));

  if ((algo == NCCL_ALGO_NVLS || algo == NCCL_ALGO_NVLS_TREE) && (proto != NCCL_PROTO_SIMPLE)) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  if (comm->nNodes == 1 && algo == NCCL_ALGO_NVLS_TREE) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  if (comm->config.collnetEnable == 0 && algo == NCCL_ALGO_NVLS && comm->nNodes > 1) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  int compCapIndex = ncclTuningGetCompCapIndex(comm);
  float bw = comm->nNodes <= 2 ? comm->graphs[algo].bwIntra : comm->graphs[algo].bwInter;
  if (comm->graphs[algo].nChannels < 2) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }
  int index1, index2;
  ncclTuningGetConstantsIndexes(comm, &index1, &index2);
  double perChMaxNVLSTreeBw = comm->tuningContext.tuningConstants.perChMaxNVLSTreeBws[compCapIndex][index2];
  for (int c = 0; c < NCCL_NUM_FUNCTIONS; c++) {
    comm->tuningContext.generalLatencies[c][algo][proto] = -1.0;
    comm->tuningContext.generalBandwidths[c][algo][proto] = -1.0;
    // NVLS is supported for AR, AG, and RS.
    // NVLSTree is only supported for AR.
    if (!(c == ncclFuncAllReduce ||
          ((c == ncclFuncAllGather || c == ncclFuncReduceScatter) && algo == NCCL_ALGO_NVLS))) {
      enabled[c] = 0; // Hard disable
      continue;
    }
    int nSteps = ncclTuningGetNsteps(c, comm->nRanks);
    // A single NVL domain has one NVLS head per GPU, but the kernel only launches comm->nvlsChannels CTAs (24 by
    // default on Blackwell). With more heads than CTAs, AllGather/ReduceScatter bandwidth follows the CTAs.
    bool singleNvlDomainAgRs = (algo == NCCL_ALGO_NVLS && c != ncclFuncAllReduce && comm->nNodes == 1);
    bool ctaLimited =
      singleNvlDomainAgRs && (comm->minCompCap >= 100) && (comm->nvlsChannels < comm->graphs[algo].nChannels);
    int effChannels = ctaLimited ? comm->nvlsChannels : comm->graphs[algo].nChannels;
    float intraBw = comm->graphs[algo].bwIntra * nvlsEfficiency[compCapIndex] * (comm->graphs[algo].nChannels - 1) /
                    comm->graphs[algo].nChannels;
    if (c == ncclFuncAllReduce) {
      intraBw *= 2.0f;
    } else {
      float ppn = comm->minLocalRanks;
      intraBw *= (ppn - 1) / ppn;
    }
    float interBw = comm->graphs[algo].bwInter * ((comm->nNodes <= 2 && algo == NCCL_ALGO_NVLS_TREE) ? 2 : 1);
    bw = std::min({intraBw, interBw,
                   algo == NCCL_ALGO_NVLS_TREE ? (float)perChMaxNVLSTreeBw : std::numeric_limits<float>::max()});
    bw = bw * effChannels;

    if (comm->nNodes > 1 && algo == NCCL_ALGO_NVLS && (c == ncclFuncAllGather || c == ncclFuncReduceScatter)) {
      int nHeads = comm->collNetHeadsNum;
      if (c == ncclFuncAllGather && (!comm->ncclCollNet || !comm->ncclCollNet->iallgather)) {
        bw = -1.0;
        enabled[c] = 0; // Hard disable
      }
      if (c == ncclFuncReduceScatter && (!comm->ncclCollNet || !comm->ncclCollNet->ireducescatter)) {
        bw = -1.0;
        enabled[c] = 0; // Hard disable
      }
      if (bw > 0.0f) {
        for (int r = 0; r < comm->nRanks; r++) {
          int node = comm->rankToNode[r];
          if (comm->nodeRanks[node].localRanks > nHeads) {
            bw = -1.0;
            enabled[c] = 0; // Hard disable
            break;
          }
        }
      }
    }

    comm->tuningContext.generalBandwidths[c][algo][proto] = c == ncclFuncAllReduce ? bw * comm->nRanks / nSteps : bw;
    comm->tuningContext.generalLatencies[c][algo][proto] =
      comm->tuningContext.tuningConstants.baseLatencies[algo][proto];

    int intraHw, interHw;
    ncclTuningGetHwIndexes(comm, algo, &intraHw, &interHw);
    float intraLat = comm->tuningContext.tuningConstants.hwLatencies[intraHw][algo][proto];
    // With ppn=1 latencies are fully exposed, use the Tree network latency
    float interLat =
      comm->nNodes == 1 ? intraLat : comm->tuningContext.tuningConstants.hwLatencies[interHw][algo][proto];
    interLat += comm->graphs[algo].latencyInter;
    // Also add the flush extra latency
    if (proto == NCCL_PROTO_SIMPLE) interLat += comm->graphs[algo].latencyInter;
    if (algo == NCCL_ALGO_NVLS) {
      comm->tuningContext.generalLatencies[c][algo][proto] = intraLat;
      if (comm->nNodes > 1) comm->tuningContext.generalLatencies[c][algo][proto] += interLat;
      // CTA-limited ReduceScatter also runs slower than the flat NVLS latency (measured on GB200/GB300, 32 GPUs).
      if (ctaLimited && c == ncclFuncReduceScatter) comm->tuningContext.generalLatencies[c][algo][proto] += 5.0f;
    } else if (algo == NCCL_ALGO_NVLS_TREE) {
      comm->tuningContext.generalLatencies[c][algo][proto] += intraLat + 2 * log2i(comm->nNodes) * interLat;
    }
  }
  return ret;
}

ncclResult_t ncclTuningNvlsModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* /*internal*/) {
  ncclResult_t ret = ncclSuccess;
  float lat = inputs->comm->tuningContext.generalLatencies[inputs->func][tuning->algo][tuning->proto];
  float bw = inputs->comm->tuningContext.generalBandwidths[inputs->func][tuning->algo][tuning->proto];
  if (bw == -1.0f) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ret;
  }
  int nvlsSupport = inputs->nvlsSupport;
  if (!nvlsSupport) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ret;
  }
  if (inputs->func != ncclFuncAllReduce && inputs->comm->graphs[tuning->algo].nChannels > NCCL_MAX_NVLS_ARITY) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ret;
  }
  if (inputs->func != ncclFuncAllReduce && inputs->comm->localRanks > NCCL_MAX_NVLS_ARITY) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ret;
  }
  if (tuning->algo == NCCL_ALGO_NVLS && !inputs->collNetSupport && inputs->comm->nNodes > 1) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ret;
  }

  int logSize = log2i(inputs->nBytes >> 6);
  bool nvlsTreeCorrection = tuning->algo == NCCL_ALGO_NVLS_TREE && inputs->func == ncclFuncAllReduce && logSize >= 0 &&
                            logSize < 24 && inputs->comm->minCompCap >= 100;
  // On two-node ARM systems, apply the correction below 64 MiB, or below 512 MiB for PIX.
  if (nvlsTreeCorrection &&
      (inputs->comm->cpuArch == NCCL_TOPO_CPU_ARCH_X86 ||
       (inputs->comm->cpuArch == NCCL_TOPO_CPU_ARCH_ARM && inputs->comm->minNetBw >= 96.0f &&
        inputs->comm->minLocalRanks == 4 && inputs->comm->maxLocalRanks == 4 &&
        (inputs->nBytes < 64 * 1024 * 1024 || inputs->comm->nNodes > 2 ||
         (inputs->comm->graphs[tuning->algo].typeInter == PATH_PIX && inputs->nBytes < 512 * 1024 * 1024)))))
    bw *= treeCorrectionFactor[tuning->proto][logSize];
  // On one node of 8 Hopper GPUs, NVLS AllReduce of half, bf16 and float runs slower than modelled, and Ring is
  // faster up to about 20 MB (8x H200). Integer types and double run faster on NVLS and keep the flat latency.
  // Half and bf16 switch only from 4 MB: at 2-3 MB the GenK Ring/LL kernel is slower than NVLS for them.
  bool isFloat16 = inputs->datatype == ncclFloat16 || inputs->datatype == ncclBfloat16;
  if (tuning->algo == NCCL_ALGO_NVLS && inputs->func == ncclFuncAllReduce && inputs->comm->nNodes == 1 &&
      inputs->comm->localRanks == 8 && !inputs->comm->MNNVL &&
      ncclTuningGetCompCapIndex(inputs->comm) == NCCL_HOPPER_COMPCAP_IDX &&
      (inputs->datatype == ncclFloat32 || (isFloat16 && inputs->nBytes >= 4 * 1024 * 1024)))
    lat += 50.0f;
  tuning->timeUs = ncclTuningGetTime(inputs, tuning->algo, lat, bw);
  return ret;
}
