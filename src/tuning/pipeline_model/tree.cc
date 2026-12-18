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

static ncclResult_t getTreeNsteps(struct ncclComm* comm, ncclFunc_t func, int* nStepsIntra, int* nStepsInter) {
  if (func != ncclFuncAllReduce) return ncclInternalError;
  *nStepsIntra = 2 * (comm->maxLocalRanks - 1);
  *nStepsInter = 2 * log2i(comm->nNodes);
  return ncclSuccess;
}

static float treeMaxBusBw(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* tuning) {
  struct ncclComm* comm = inputs->comm;
  const struct ncclTopoGraph* graph = &comm->graphs[tuning->algo];
  float algofactor = ((float)(comm->nRanks - 1)) / comm->nRanks;
  float bwFactor = algofactor / graph->nCtasPerChannel;
  float intraBw = bwFactor * graph->bwIntra, interBw = bwFactor * graph->bwInter;
  intraBw = ncclTuningProtoBW(comm, &inputs->tuningConstants, tuning->algo, tuning->proto, intraBw);
  interBw = ncclTuningProtoBW(comm, &inputs->tuningConstants, tuning->algo, tuning->proto, interBw);
  return (comm->nNodes > 1 ? interBw : intraBw) * graph->nChannels * graph->nCtasPerChannel;
}

static ncclResult_t ncclTuningPipelineTreeGetAlgoStep(struct ncclTuningInput_t* const inputs,
                                                      struct ncclTuningResult_t* tuning,
                                                      struct ncclTuningPipeline* pipeline /*output*/) {
  struct ncclComm* comm = inputs->comm;
  int proto = tuning->proto;
  int algo = tuning->algo;
  ncclFunc_t func = inputs->func;
  struct ncclTuningPipelineStep* intra = &(pipeline->intraStep);
  struct ncclTuningPipelineStep* inter = &(pipeline->interStep);
  int nStepsInter, nStepsIntra;
  NCCLCHECK(getTreeNsteps(comm, func, &nStepsIntra, &nStepsInter));
  const struct ncclTopoGraph* graph = &comm->graphs[algo];
  float bwFactor = ncclTuningProtoBWFactor(proto) / graph->nCtasPerChannel;
  float intraBw = bwFactor * graph->bwIntra, interBw = bwFactor * graph->bwInter;
  int intraHw, interHw;
  ncclTuningGetHwIndexes(comm, algo, &intraHw, &interHw);
  float intraRtt = inputs->tuningConstants.hwLatencies[intraHw][algo][proto];
  float interRtt = inputs->tuningConstants.hwLatencies[interHw][algo][proto];
  if (comm->nNodes == 2) interBw *= 2; // tree opt on 2 nodes
  *intra = {nStepsIntra, intraRtt, intraBw * 1000};
  *inter = {nStepsInter, interRtt, interBw * 1000};

  ncclTuningMinFifoTimeData mftd;
  ncclTuningPlatformMinFifoTime(inputs->comm, tuning->algo, tuning->proto, &mftd);
  if (tuning->nChannels < mftd.CTAsaturationPoint)
    pipeline->minFifoStepTime = mftd.minFifoTime + (mftd.saturatedFifoTime - mftd.minFifoTime) *
                                                     ((float)tuning->nChannels / mftd.CTAsaturationPoint);
  else pipeline->minFifoStepTime = mftd.saturatedFifoTime * ((float)tuning->nChannels / mftd.CTAsaturationPoint);

  return ncclSuccess;
}

static int ncclTuningPipelineTreeIsValid(struct ncclTuningInput_t* const inputs,
                                         struct ncclTuningResult_t* const tuning) {
  if (tuning->algo != NCCL_ALGO_TREE) return 0;
  if (inputs->func != ncclFuncAllReduce) return 0;
  return 1;
}

static inline ncclResult_t ncclTuningPipelineTreeComputePipeline(struct ncclTuningInput_t* const inputs,
                                                                 struct ncclTuningResult_t* tuning,
                                                                 struct ncclTuningPipeline* pipeline /*output*/) {
  NCCLCHECK(ncclTuningPreComputePipeline(inputs, tuning, pipeline));

  pipeline->fifoStepsNeeded = DIVUP(pipeline->channelSize, pipeline->chunkSize);
  if (pipeline->fifoStepsNeeded < NCCL_STEPS) pipeline->fifoStepsNeeded = 0;

  // LL and LL128 behave like a full pipeline in 1 domains
  if (inputs->comm->nNodes == 1 && (tuning->proto == NCCL_PROTO_LL || tuning->proto == NCCL_PROTO_LL128)) {
    pipeline->sliceSize = std::min(pipeline->sliceSize, (size_t)ncclProtoGrainSize(tuning->proto));
  }

  // Counts the number of slices transferred through a link.
  size_t sliceCount = (pipeline->sliceSize == 0) ? 0 : DIVUP(pipeline->channelSize, pipeline->sliceSize);
  if (inputs->func == ncclFuncAllReduce) {
    // Each tree link transfers every slice in the channel twice for an all-reduce.
    pipeline->nSlices = 2 * sliceCount;
    if (pipeline->nSlices > 0) pipeline->nSlices -= 1; // ghost slice accounting
  } else {
    // unsupported
    pipeline->nSlices = 0;
  }

  return ncclSuccess;
}

ncclResult_t ncclTuningPipelineTreeModelInit(struct ncclComm* comm, int id, int* /*enabled[NCCL_NUM_FUNCTIONS]*/,
                                             struct ncclTuningModelState* internal) {
  if (internal == nullptr) return ncclInvalidArgument;
  internal->pipeline.getAlgoStep = ncclTuningPipelineTreeGetAlgoStep;
  internal->pipeline.isValid = ncclTuningPipelineTreeIsValid;
  internal->pipeline.computePipeline = ncclTuningPipelineTreeComputePipeline;
  internal->pipeline.maxBusBw = treeMaxBusBw;
  return ncclSuccess;
}
