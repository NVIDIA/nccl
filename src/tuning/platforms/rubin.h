/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 and BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_TUNING_PLATFORM_RUBIN_H_
#define NCCL_TUNING_PLATFORM_RUBIN_H_

#include "tuner.h"
#include "tuning.h"
#include "../cost_model.h"

static struct ncclTuningModelEntry_t ncclTuningRubinModelMap[] = {
  /*
Initialize default, static models here
{mod_init, mod_sim, mod_final, enabled}
Enable order: Broadcast, Reduce, AllGather, ReduceScatter, AllReduce
*/
  {ncclTuningPipelineTreeModelInit, ncclTuningPipelineModelSim, nullptr, {0, 0, 0, 0, 1}, {}},       // Tree/LL
  {ncclTuningPipelineTreeModelInit, ncclTuningPipelineModelSim, nullptr, {0, 0, 0, 0, 1}, {}},       // Tree/LL128
  {ncclTuningPipelineTreeModelInit, ncclTuningPipelineModelSim, nullptr, {0, 0, 0, 0, 1}, {}},       // Tree/Simple
  {ncclTuningPipelineRingModelInit, ncclTuningPipelineModelSim, nullptr, {1, 1, 1, 1, 1}, {}},       // Ring/LL
  {ncclTuningPipelineRingModelInit, ncclTuningPipelineModelSim, nullptr, {1, 1, 1, 1, 1}, {}},       // Ring/LL128
  {ncclTuningPipelineRingModelInit, ncclTuningPipelineModelSim, nullptr, {1, 1, 1, 1, 1}, {}},       // Ring/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetDirect/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetDirect/LL128, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0, 0, 1, 1, 1}, {}}, // CollNetDirect/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetChain/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetChain/LL128, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // CollNetChain/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLS/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLS/LL128, disabled as there is no implementation
  {ncclTuningPipelineNvlsModelInit, ncclTuningPipelineModelSim, nullptr, {0, 0, 1, 1, 1}, {}}, // NVLS/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLSTree/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLSTree/LL128, disabled as there is no implementation
  {ncclTuningPipelineNvlsTreeModelInit, ncclTuningPipelineModelSim, nullptr, {0, 0, 1, 1, 1}, {}}, // NVLSTree/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // PAT/LL
  {nullptr, nullptr, nullptr, {0}, {}}, // PAT/LL128
  {nullptr, nullptr, nullptr, {0, 0, 1, 1, 0}, {}}, // PAT/Simple
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_AGxLL_R
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_AGxLLMC_R
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_RSxTmaLD_AGxTmaST
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_RSxLD_AGxST
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_RSxLDMC_AGxSTMC
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_LL
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_LLMC
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_TmaST
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_ST
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_TmaSTMC
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_STMC
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_RailRing_LsaSTMC
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_LL
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_TmaLD
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_LD
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_LDMC
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_RailA2A_LsaLD
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_RailA2A_LsaLDMC
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Ring_Simple
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Tree_Simple
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_Ring_Simple
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_Ring_Simple
  {nullptr, nullptr, nullptr, {1, 0, 0, 0, 0}, {}}, // Broadcast_Ring_Simple
  {nullptr, nullptr, nullptr, {0, 1, 0, 0, 0}, {}}, // Reduce_Ring_Simple
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Ring_LL
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Tree_LL
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_Ring_LL
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_Ring_LL
  {nullptr, nullptr, nullptr, {1, 0, 0, 0, 0}, {}}, // Broadcast_Ring_LL
  {nullptr, nullptr, nullptr, {0, 1, 0, 0, 0}, {}}, // Reduce_Ring_LL
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Ring_LL128
  {nullptr, nullptr, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Tree_LL128
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_Ring_LL128
  {nullptr, nullptr, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_Ring_LL128
  {nullptr, nullptr, nullptr, {1, 0, 0, 0, 0}, {}}, // Broadcast_Ring_LL128
  {nullptr, nullptr, nullptr, {0, 1, 0, 0, 0}, {}}, // Reduce_Ring_LL128
  {nullptr, nullptr, nullptr, {0}, {}}, // AlltoAll_LL
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_RailA2A_Cft
  {nullptr, nullptr, nullptr, {0}, {}}, // AlltoAll_RailDirect_Cft_Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // AlltoAll_Flat_Cft_Simple
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Unicast
  {nullptr, nullptr, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Multicast
  {nullptr, nullptr, nullptr, {0}, {}}, // CE Coll P2P Unicast
  {nullptr, nullptr, nullptr, {0}, {}}, // CE AllGather Hierarchical Direct
  {nullptr, nullptr, nullptr, {0}, {}}, // CE AllGather Hierarchical Pipe
  {nullptr, nullptr, nullptr, {0}, {}}, // CE AllGather Hierarchical Ring
};
static_assert(sizeof(ncclTuningRubinModelMap) / sizeof(ncclTuningRubinModelMap[0]) == NCCL_TUNING_COUNT,
              "Rubin model overrides must cover every tuning entry");

static void ncclTuningRubinTuningConstants(ncclTunerConstants_t* constants) {
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_TREE][NCCL_PROTO_LL] = 3.49;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_TREE][NCCL_PROTO_LL128] = 5.06;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] = 11.41;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][NCCL_PROTO_LL] = 2.5;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][NCCL_PROTO_LL128] = 3.32;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 9.5;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_NVLS][NCCL_PROTO_SIMPLE] = 25;
  constants->hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_NVLS_TREE][NCCL_PROTO_SIMPLE] = 40.48;

  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_TREE][NCCL_PROTO_LL] = 19.56;
  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_TREE][NCCL_PROTO_LL128] = 27.64;
  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_TREE][NCCL_PROTO_SIMPLE] = 36.32;
  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_RING][NCCL_PROTO_LL] = 26;
  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_RING][NCCL_PROTO_LL128] = 45;
  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 40;
  constants->hwLatencies[NCCL_HW_NET][NCCL_ALGO_NVLS_TREE][NCCL_PROTO_SIMPLE] = 34.37;
}

static void ncclTuningRubinPreInit(struct ncclComm* comm) {
  ncclTuningRubinTuningConstants(&comm->tuningContext.tuningConstants);
  if (comm->nNodes > 1)
    comm->tuningContext.tuningConstants.hwLatencies[NCCL_HW_NVLINK][NCCL_ALGO_RING][NCCL_PROTO_SIMPLE] = 17.3;
}

static ncclResult_t ncclTuningRubinGetModelEntry(int compCap, int id, struct ncclTuningModelEntry_t** entry) {
  if (ncclTuningRubinModelMap[id].model != nullptr) {
    *entry = &ncclTuningRubinModelMap[id];
  }
  return ncclSuccess;
}

static ncclResult_t ncclTuningRubinChannelTuning(struct ncclTuningInput_t* const input,
                                                 const struct ncclTuningResult_t* result, int* maxChannels) {
  struct ncclComm* comm = input->comm;
  size_t cutoff = 2ul * 1024 * 1024 * 1024;
  if (comm->nNodes > 1 && ncclTuningGeneralBytes(input) <= cutoff && result->algo == NCCL_ALGO_RING) {
    if (comm->minLocalRanks >= 56) *maxChannels = std::min(*maxChannels, 24);
    if (*maxChannels < input->minCTAs) *maxChannels = input->minCTAs;
  }
  return ncclSuccess;
}

static ncclResult_t ncclTuningRubinMinFifoTime(const struct ncclComm* comm, int algo, int proto,
                                               struct ncclTuningMinFifoTimeData* minFifoTime) {
  if (algo == NCCL_ALGO_TREE) {
    if (proto == NCCL_PROTO_LL128) {
      if (comm->nNodes > 1) *minFifoTime = ncclTuningMinFifoTimeData({18, 35.5, 47});
      else *minFifoTime = ncclTuningMinFifoTimeData({10.5, 10.5, 128 /* disable saturation */});
    } else if (proto == NCCL_PROTO_LL) {
      if (comm->nNodes > 1) *minFifoTime = ncclTuningMinFifoTimeData({31, 31, 128 /* disable saturation */});
      else *minFifoTime = ncclTuningMinFifoTimeData({7.2, 7.2, 128 /* disable saturation */});
    }
  } else if (algo == NCCL_ALGO_RING) {
    if (proto == NCCL_PROTO_LL128) {
      if (comm->nNodes > 1) *minFifoTime = ncclTuningMinFifoTimeData({3.4, 3.6, 8});
      else *minFifoTime = ncclTuningMinFifoTimeData({2.6, 2.6, 128 /*disable saturation*/});
    } else if (proto == NCCL_PROTO_LL) {
      if (comm->nNodes > 1) *minFifoTime = ncclTuningMinFifoTimeData({2.8, 7.0, 8});
      else *minFifoTime = ncclTuningMinFifoTimeData({1.9, 2.2, 64 /*disable saturation*/});
    } else if (proto == NCCL_PROTO_SIMPLE) {
      if (comm->nNodes > 1)
        if (comm->minLocalRanks <= 4) *minFifoTime = ncclTuningMinFifoTimeData({9.3, 14.43, 8});
        else *minFifoTime = ncclTuningMinFifoTimeData({9.3, 9.6, 8});
      else *minFifoTime = ncclTuningMinFifoTimeData({5.9, 10.6, 64});
    }
  }
  return ncclSuccess;
}

static ncclResult_t ncclTuningRubinGetIntraLatFactor(const struct ncclComm* comm, int algo, int proto,
                                                     struct ncclTuningLatFactor* lf) {
  if (algo == NCCL_ALGO_RING && proto == NCCL_PROTO_SIMPLE) {
    if (comm->minLocalRanks >= 1) {
      lf->saturation_scaling = 2; // at 32CTA, double the latency
      lf->channel_saturation_point = 32;
    }
  }
  if (algo == NCCL_ALGO_NVLS && proto == NCCL_PROTO_SIMPLE) {
    if (comm->minLocalRanks <= 4) {
      lf->saturation_scaling = 300.0;
      lf->channel_saturation_point = 32;
    }
  }
  return ncclSuccess;
}

static ncclResult_t ncclTuningRubinGetInterLatFactor(const struct ncclComm* comm, int algo, int proto,
                                                     struct ncclTuningLatFactor* lf) {
  if (algo == NCCL_ALGO_NVLS_TREE && proto == NCCL_PROTO_SIMPLE) {
    if (comm->minLocalRanks >= 1) {
      lf->saturation_scaling = 6;
      lf->channel_saturation_point = 64;
    }
  }

  if (algo == NCCL_ALGO_RING && proto == NCCL_PROTO_SIMPLE) {
    if (comm->minLocalRanks >= 1) {
      lf->saturation_scaling = 2;
      lf->channel_saturation_point = 8;
    }
  }

  return ncclSuccess;
}

static ncclResult_t ncclTuningRubinNVLSCostConstants(const struct ncclComm* /*comm*/,
                                                     struct ncclTuningNVLSCostConstants* nvlsConstants) {
  nvlsConstants->perHeadActivationCost = 1.5;
  nvlsConstants->perChannelActivationCost = 0.37;
  nvlsConstants->perTotalHeadActivationCost = 0.9;
  return ncclSuccess;
}

static ncclResult_t ncclTuningRubinEnqueueTuningConstants(struct ncclTuningInput_t* const input,
                                                          struct ncclTuningResult_t* const result) {
  int algo = result->algo;
  int proto = result->proto;
  if (result->symKernelId != ncclSymkKernelId_Count && ((ncclGenkKernelMask() >> result->symKernelId & 1) != 0)) {
    NCCLCHECK(ncclGenkGetAlgorithmProtocol((enum ncclSymkKernelId)result->symKernelId, &algo, &proto));
  }
  if (algo == NCCL_ALGO_RING && proto == NCCL_PROTO_SIMPLE &&
      (input->func == ncclFuncReduce || input->func == ncclFuncBroadcast)) {
    input->tuningConstants.hwLatencies[NCCL_HW_NVLINK][algo][proto] += 170;
  }
  return ncclSuccess;
}
#endif // NCCL_TUNING_PLATFORM_RUBIN_H_
