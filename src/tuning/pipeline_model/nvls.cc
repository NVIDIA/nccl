 /*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "tuning.h"
#include "../cost_model.h"
#include "../model.h"
#include "../tuning_int.h"
#include "pipeline_model.h"
#include "../platforms/platforms.h"

static float computeNVLSMaxBusBw(struct ncclComm* comm, ncclTunerConstants_t* tuningConstants, ncclFunc_t func,
                                 int algo, int proto) {
  const struct ncclTopoGraph* graph = &comm->graphs[algo];
  int compCapIndex = ncclTuningGetCompCapIndex(comm);

  float intraBw = graph->bwIntra * nvlsEfficiency[compCapIndex] * (graph->nChannels - 1);
  if (func == ncclFuncAllReduce) {
    intraBw *= 2.0f;
  } else {
    float ppn = comm->minLocalRanks;
    intraBw *= (ppn - 1) / ppn;
  }
  if (func == ncclFuncAllReduce && comm->nNodes > 1) {
    // The intra BW is given to you for one node; but you need to convert a one node bus BW to whole system BW
    float onenode_ratio = 2 * (comm->minLocalRanks - 1) / (float)comm->minLocalRanks;
    float intra_algobw = intraBw / onenode_ratio;
    float wholesystem_ratio = 2 * (comm->nRanks - 1) / (float)comm->nRanks;
    float wholesystem_busbw = intra_algobw * wholesystem_ratio;
    intraBw = wholesystem_busbw;
  }

  float interBw = graph->bwInter * ((comm->nNodes <= 2 && algo == NCCL_ALGO_NVLS_TREE) ? 2 : 1) * graph->nChannels;

  TRACE(NCCL_TUNING, "NVLS graph search gives intraBw=%f interBw=%f with graph->nChannels=%d", graph->bwIntra,
        graph->bwInter, graph->nChannels);
  TRACE(NCCL_TUNING, "NVLS intraBw=%f interBw=%f", intraBw, interBw);

  float totalBusBw = std::min({intraBw, interBw});
  float busBwPerCTA = totalBusBw / comm->nvlsChannels;
  busBwPerCTA = ncclTuningProtoBW(comm, tuningConstants, algo, proto, busBwPerCTA);
  return busBwPerCTA * comm->nvlsChannels;
}

static float nvlsMaxBusBw(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* tuning) {
  return computeNVLSMaxBusBw(inputs->comm, &inputs->tuningConstants, inputs->func, tuning->algo, tuning->proto);
}

static int getNVLSSteps(int coll) {
  return coll == ncclFuncAllReduce ? 2 : 1;
}

static float getIntraLatScaling(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* tuning) {
  ncclTuningLatFactor lf;

  ncclTuningPlatformGetIntraLatFactor(inputs->comm, tuning->algo, tuning->proto, &lf);

  int ctas = tuning->nChannels;
  if (ctas <= lf.channel_saturation_point)
    return 1 + (lf.saturation_scaling - 1) / (float)lf.channel_saturation_point * ctas;
  else return ctas / (float)lf.channel_saturation_point * lf.saturation_scaling;
}

static float getInterLatScaling(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* tuning) {
  ncclTuningLatFactor lf;

  ncclTuningPlatformGetInterLatFactor(inputs->comm, tuning->algo, tuning->proto, &lf);

  int ctas = tuning->nChannels;
  if (ctas <= lf.channel_saturation_point)
    return 1 + (lf.saturation_scaling - 1) / (float)lf.channel_saturation_point * ctas;
  else return ctas / (float)lf.channel_saturation_point * lf.saturation_scaling;
}

static int ncclTuningGetNVLSActiveHeads(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* tuning,
                                        struct ncclTuningPipeline* pipeline) {
  int activeHeads = DIVUP(pipeline->channelSize, pipeline->sliceSize);
  activeHeads = std::min(activeHeads, inputs->comm->channels[0].nvls.nHeads);
  return activeHeads;
}

static ncclResult_t ncclTuningPipelineNvlsGetAlgoStep(struct ncclTuningInput_t* const inputs,
                                                      struct ncclTuningResult_t* tuning,
                                                      struct ncclTuningPipeline* pipeline /*output*/) {
  struct ncclComm* comm = inputs->comm;
  int proto = tuning->proto;
  int algo = tuning->algo;
  ncclFunc_t func = inputs->func;
  struct ncclTuningPipelineStep* intra = &(pipeline->intraStep);
  struct ncclTuningPipelineStep* inter = &(pipeline->interStep);

  int nSteps = getNVLSSteps(func);

  const struct ncclTopoGraph* graph = &comm->graphs[algo];
  int compCapIndex = ncclTuningGetCompCapIndex(comm);
  float intraBw = graph->bwIntra * nvlsEfficiency[compCapIndex];
  TRACE(NCCL_TUNING, "intraBw=%f ( graphBw=%f * eff=%f [compCapIndex %d]) with graphchannels=%d nHeads=%d", intraBw,
        graph->bwIntra, nvlsEfficiency[compCapIndex], compCapIndex, graph->nChannels, comm->channels[0].nvls.nHeads);
  int intraHw, interHw;
  ncclTuningGetHwIndexes(comm, algo, &intraHw, &interHw);
  float intraRtt = inputs->tuningConstants.hwLatencies[intraHw][algo][proto] * getIntraLatScaling(inputs, tuning);

  int activeHeads = ncclTuningGetNVLSActiveHeads(inputs, tuning, pipeline);

  struct ncclTuningNVLSCostConstants nvlsConstants;
  ncclTuningGetNVLSCostConstants(inputs->comm, &nvlsConstants);

  float channel_head_cost =
    std::min(inputs->comm->nRanks, NCCL_MAX_NVLS_ARITY) * nvlsConstants.perTotalHeadActivationCost +
    activeHeads * nvlsConstants.perHeadActivationCost + tuning->nChannels * nvlsConstants.perChannelActivationCost;

  // Setting up bw multiplier to account for how many heads and CTAs are active
  float bw_head_mult = (float)inputs->comm->channels[0].nvls.nHeads / activeHeads / tuning->nChannels;

  *intra = {nSteps, channel_head_cost + intraRtt, bw_head_mult * intraBw * 1000};
  *inter = {0, 0., 1.}; // no inter traffic

  return ncclSuccess;
}

static ncclResult_t ncclTuningPipelineNvlsTreeGetAlgoStep(struct ncclTuningInput_t* const inputs,
                                                          struct ncclTuningResult_t* tuning,
                                                          struct ncclTuningPipeline* pipeline /*output*/) {
  struct ncclComm* comm = inputs->comm;
  int proto = tuning->proto;
  int algo = tuning->algo;
  ncclFunc_t func = inputs->func;
  struct ncclTuningPipelineStep* intra = &(pipeline->intraStep);
  struct ncclTuningPipelineStep* inter = &(pipeline->interStep);

  int nStepsNVLS = getNVLSSteps(func);

  const struct ncclTopoGraph* graph = &comm->graphs[algo];
  int compCapIndex = ncclTuningGetCompCapIndex(comm);
  float intraBw = graph->bwIntra * nvlsEfficiency[compCapIndex] / tuning->nChannels;
  float interBw = ncclTuningProtoBWFactor(proto) * graph->bwInter / tuning->nChannels;
  int intraHw, interHw;
  ncclTuningGetHwIndexes(comm, algo, &intraHw, &interHw);
  float intraRtt = inputs->tuningConstants.hwLatencies[intraHw][algo][proto];
  float interRtt = inputs->tuningConstants.hwLatencies[interHw][algo][proto];

  *intra = {nStepsNVLS, intraRtt * getIntraLatScaling(inputs, tuning), intraBw * 1000};
  *inter = {(int)(2 * log2i(comm->nNodes)), interRtt * getInterLatScaling(inputs, tuning),
            interBw * 1000}; // only allreduce

  return ncclSuccess;
}

static int ncclTuningPipelineNVLSIsValid(struct ncclTuningInput_t* const inputs,
                                         struct ncclTuningResult_t* const tuning) {
  if (tuning->algo != NCCL_ALGO_NVLS) return 0;

  if (!inputs->nvlsSupport) return 0;
  if (inputs->func != ncclFuncAllReduce && inputs->comm->graphs[tuning->algo].nChannels > NCCL_MAX_NVLS_ARITY) return 0;
  if (inputs->func != ncclFuncAllReduce && inputs->comm->localRanks > NCCL_MAX_NVLS_ARITY) return 0;
  if (!inputs->collNetSupport && inputs->comm->nNodes > 1) return 0;

  return 1;
}

static int ncclTuningPipelineNVLSTreeIsValid(struct ncclTuningInput_t* const inputs,
                                             struct ncclTuningResult_t* const tuning) {
  if (tuning->algo != NCCL_ALGO_NVLS_TREE) return 0;

  if (!inputs->nvlsSupport) return 0;
  if (inputs->func != ncclFuncAllReduce) return 0;

  return 1;
}

static inline ncclResult_t ncclTuningPipelineNVLSComputePipeline(struct ncclTuningInput_t* const inputs,
                                                                 struct ncclTuningResult_t* tuning,
                                                                 struct ncclTuningPipeline* pipeline /*output*/) {
  NCCLCHECK(ncclTuningPipelineComputeChunkSize(inputs, tuning, pipeline));

  size_t chunkWorkSize = pipeline->channelSize;

  size_t elementSize = ncclTypeSize(inputs->datatype);
  size_t minShardingDataSize = elementSize;
  if (inputs->func == ncclFuncAllReduce) minShardingDataSize = ncclNVLSAllReduceMinShardingSize;

  size_t maxShardingHeads = inputs->comm->channels[0].nvls.nHeads;

  size_t elements = DIVUP(pipeline->channelSize, elementSize);
  size_t alignedRankElements = ncclElementAlignedDivUp(elements, maxShardingHeads, elementSize, minShardingDataSize);
  chunkWorkSize = std::min(pipeline->channelSize, alignedRankElements * elementSize);

  pipeline->chunkSize = std::min(pipeline->nominalChunkSize, chunkWorkSize);

  NCCLCHECK(ncclTuningPipelineComputeSliceSize(inputs, tuning, pipeline));

  int activeHeads = ncclTuningGetNVLSActiveHeads(inputs, tuning, pipeline);

  TRACE(NCCL_TUNING,
        "NVLS a/p/c/s/n %s/%s/%s/%ld/%d nominalchunksize=%ld slicesize=%ld activeHeads=%d graphchannel=%d "
        "nvls.nHeads=%d comm.nvlsChannels=%d",
        ncclAlgoToString(tuning->algo), ncclProtoToString(tuning->proto), ncclFuncToString(inputs->func),
        inputs->nBytes, inputs->comm->nRanks, pipeline->nominalChunkSize, pipeline->sliceSize, activeHeads,
        inputs->comm->graphs[tuning->algo].nChannels, inputs->comm->channels[0].nvls.nHeads,
        inputs->comm->nvlsChannels);

  // We are modeling what a single head CTA does, not the entire channel
  size_t perHeadCTASize = DIVUP(pipeline->channelSize, activeHeads);
  size_t sliceCount = (pipeline->sliceSize == 0) ? 0 : DIVUP(perHeadCTASize, pipeline->sliceSize);
  pipeline->nSlices = sliceCount;

  return ncclSuccess;
}

ncclResult_t ncclTuningPipelineNvlsModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                             struct ncclTuningModelState* internal) {
  if (internal == nullptr) return ncclInvalidArgument;

  if (!comm->nvlsSupport) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  int algo, proto;
  NCCLCHECK(ncclTuningExpandId(id, &algo, &proto, nullptr, nullptr));

  if (proto != NCCL_PROTO_SIMPLE) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  if (comm->config.collnetEnable == 0 && comm->nNodes > 1) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  for (int c = 0; c < NCCL_NUM_FUNCTIONS; c++) {
    // NVLS is supported for AR, AG, and RS.
    if (c != ncclFuncAllReduce && c != ncclFuncAllGather && c != ncclFuncReduceScatter) {
      enabled[c] = 0; // Hard disable
      continue;
    }

    if (comm->nNodes > 1 && (c == ncclFuncAllGather || c == ncclFuncReduceScatter)) {
      int nHeads = 0;
      if (c == ncclFuncAllGather && (!comm->ncclCollNet || !comm->ncclCollNet->iallgather)) {
        enabled[c] = 0; // Hard disable
      }
      if (c == ncclFuncReduceScatter && (!comm->ncclCollNet || !comm->ncclCollNet->ireducescatter)) {
        enabled[c] = 0; // Hard disable
      }
      if (comm->config.collnetEnable) {
        nHeads = comm->collNetHeadsNum;
      } else {
        enabled[c] = 0; // Hard disable
      }
      for (int r = 0; r < comm->nRanks; r++) {
        int node = comm->rankToNode[r];
        if (comm->nodeRanks[node].localRanks > nHeads) {
          enabled[c] = 0; // Hard disable
          break;
        }
      }
    }
    comm->tuningContext.generalBandwidths[c][algo][proto] =
      computeNVLSMaxBusBw(comm, &comm->tuningContext.tuningConstants, (ncclFunc_t)c, algo, proto);
  }

  internal->pipeline.getAlgoStep = ncclTuningPipelineNvlsGetAlgoStep;
  internal->pipeline.isValid = ncclTuningPipelineNVLSIsValid;
  internal->pipeline.computePipeline = ncclTuningPipelineNVLSComputePipeline;
  internal->pipeline.maxBusBw = nvlsMaxBusBw;
  return ncclSuccess;
}

static inline ncclResult_t ncclTuningPipelineNVLSTreeComputePipeline(struct ncclTuningInput_t* const inputs,
                                                                     struct ncclTuningResult_t* tuning,
                                                                     struct ncclTuningPipeline* pipeline /*output*/) {
  NCCLCHECK(ncclTuningPreComputePipeline(inputs, tuning, pipeline));

  // Counts the number of slices transferred through a link.
  size_t sliceCount = (pipeline->sliceSize == 0) ? 0 : DIVUP(pipeline->channelSize, pipeline->sliceSize);
  sliceCount = DIVUP(sliceCount, inputs->comm->graphs[tuning->algo].nChannels);
  pipeline->nSlices = sliceCount;

  return ncclSuccess;
}

ncclResult_t ncclTuningPipelineNvlsTreeModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                                 struct ncclTuningModelState* internal) {
  if (internal == nullptr) return ncclInvalidArgument;

  if (!comm->nvlsSupport) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  int algo, proto;
  NCCLCHECK(ncclTuningExpandId(id, &algo, &proto, nullptr, nullptr));

  if (proto != NCCL_PROTO_SIMPLE) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  if (comm->nNodes == 1) {
    memset(enabled, 0, NCCL_NUM_FUNCTIONS * sizeof(int));
    return ncclSuccess;
  }

  for (int c = 0; c < NCCL_NUM_FUNCTIONS; c++) {
    // NVLSTree is supported for AR only
    if (c != ncclFuncAllReduce) {
      enabled[c] = 0; // Hard disable
      continue;
    }
    comm->tuningContext.generalBandwidths[c][algo][proto] =
      computeNVLSMaxBusBw(comm, &comm->tuningContext.tuningConstants, (ncclFunc_t)c, algo, proto);
  }

  internal->pipeline.isValid = ncclTuningPipelineNVLSTreeIsValid;
  internal->pipeline.getAlgoStep = ncclTuningPipelineNvlsTreeGetAlgoStep;
  internal->pipeline.computePipeline =
    ncclTuningPipelineNVLSComputePipeline; // the NVLS pipeline setup is correct for NVLSTree
  internal->pipeline.maxBusBw = nvlsMaxBusBw;
  return ncclSuccess;
}
