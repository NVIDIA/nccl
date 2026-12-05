/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 and BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_INT_COST_MODEL_H_
#define NCCL_INT_COST_MODEL_H_

#include "tuning_int.h"
#include "pipeline_model/pipeline_model.h"

// Tuning internal model state
struct ncclTuningModelState {
  ncclTuningPipelineState pipeline;
};

// Init and finalize to support context memory allocation and deallocaiton on comm creation/finalize
typedef ncclResult_t (*ncclTuningModelInitFn_t)(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                                struct ncclTuningModelState* internal);
typedef ncclResult_t (*ncclTuningModelSimFn_t)(struct ncclTuningInput_t* const inputs,
                                               struct ncclTuningResult_t* const tuning,
                                               struct ncclTuningModelState* internal);
typedef ncclResult_t (*ncclTuningModelFinalizeFn_t)(struct ncclComm* comm, int id);

struct ncclTuningModelEntry_t {
  ncclTuningModelInitFn_t init; // Initilize Model
  ncclTuningModelSimFn_t model; // Simulate Model
  ncclTuningModelFinalizeFn_t finalize; // Finalize Model, useful for memory de-allocations
  int enabled[NCCL_NUM_TUNING_FUNCTIONS]; // Hard disable of the model/capability.
  struct ncclTuningModelState internal;
};

// Trees are not perfectly sticking to the model for medium sizes. Applying a static correction
// factor is not ideal but works quite well. Powers of two, 64 B to 256MB.
extern float treeCorrectionFactor[NCCL_NUM_PROTOCOLS][24];

ncclResult_t ncclTuningCostModelPreInit(struct ncclComm* comm);
ncclResult_t ncclTuningCostModelInit(struct ncclComm* comm);
ncclResult_t ncclTuningCostModelFinalize(struct ncclComm* comm);
ncclResult_t ncclTuningCostModelSimModel(int id, struct ncclTuningInput_t* const input,
                                         struct ncclTuningResult_t* const result);
// Evaluate the initialized platform model for an algorithm/protocol, independently of
// whether that Legacy entry is enabled for selection (GenK can reuse its estimate).
ncclResult_t ncclTuningCostModelSimGeneral(struct ncclTuningInput_t* const input,
                                           struct ncclTuningResult_t* const result);

//////////
// General Models
// Ring model
ncclResult_t ncclTuningRingModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                     struct ncclTuningModelState* internal);
ncclResult_t ncclTuningRingModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* internal);

// Tree model
ncclResult_t ncclTuningTreeModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                     struct ncclTuningModelState* internal);
ncclResult_t ncclTuningTreeModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* internal);

// Collnet model
ncclResult_t ncclTuningCollnetModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                        struct ncclTuningModelState* internal);
ncclResult_t ncclTuningCollnetModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                       struct ncclTuningModelState* internal);

// NVLS model
ncclResult_t ncclTuningNvlsModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                     struct ncclTuningModelState* internal);
ncclResult_t ncclTuningNvlsModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* internal);

// PAT model
ncclResult_t ncclTuningPatModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                    struct ncclTuningModelState* internal);
ncclResult_t ncclTuningPatModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                   struct ncclTuningModelState* internal);

// Symm Kernel Model Wrapper
ncclResult_t ncclTuningSymkModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* internal);

// General device-kernel model
ncclResult_t ncclTuningGenkModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning);
// Returns the GenK kernels the tuner may pick for collective func, as set at communicator init.
ncclSymkKernelMask ncclTuningGenkEnabledMask(struct ncclComm* comm, ncclFunc_t func);
// Gives the algorithm and protocol that GenK kernel kernelId implements.
ncclResult_t ncclGenkGetAlgorithmProtocol(enum ncclSymkKernelId kernelId, int* algorithm, int* protocol);
// Called at communicator init. Stops the tuner from picking GenK kernels that are not enabled by default.
// TODO: Remove when GenK kernels are enabled by hardware support alone.
void ncclTuningGenkDisableByDefault(struct ncclComm* comm);
// Returns the tuning mask bits of the GenK kernels enabled for collective func whose legacy Ring/Tree kernel, the one
// with the same algorithm and protocol, is in selection.
ncclTuningMask ncclTuningGenkSelection(struct ncclComm* comm, ncclFunc_t func, ncclTuningMask selection);

// CE (Copy Engine) collective model
bool ncclCeAllGatherModelAvailable(const struct ncclComm* comm);
ncclResult_t ncclTuningCeModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                  struct ncclTuningModelState* internal);

// Pipeline Model
ncclResult_t ncclTuningPipelineRingModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                             struct ncclTuningModelState* internal);
ncclResult_t ncclTuningPipelineTreeModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                             struct ncclTuningModelState* internal);
ncclResult_t ncclTuningPipelineNvlsModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                             struct ncclTuningModelState* internal);
ncclResult_t ncclTuningPipelineNvlsTreeModelInit(struct ncclComm* comm, int id, int enabled[NCCL_NUM_FUNCTIONS],
                                                 struct ncclTuningModelState* internal);
ncclResult_t ncclTuningPipelineModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                        struct ncclTuningModelState* internal);

// Hierarchical CE model
struct ncclHierCeTimeParams {
  double base;
  double perNode;
  double perBatch;
  double perTailCopy;
};

struct ncclHierCeCalibration {
  ncclHierCeTimeParams overhead[2][3]; // [capture][Direct, Pipe, Ring], in microseconds
  double payloadScale;
  double chunkScale;
  double maxChunkUs;
  double submitUs;
  double ctxPenalty;
  double pipeIncast;
};

const ncclHierCeCalibration& ncclTuningHierCeCalibrationForComm(const struct ncclComm* comm);

struct ncclHierCeModelInput {
  const ncclHierCeCalibration& calibration;
  int nNodes;
  int localRanks;
  size_t perRankBytes;
  int numCtx;
  ncclHierCeChunkConfig chunks;
  double netBw;     // GB/s per rail, shared by contexts and ring directions
  double nvlinkBw;  // GB/s per GPU, before the local-rank fanout factor
  bool captured;
  bool inPlace = false;
  bool batch = true;
  bool multicast = true;
};

struct ncclHierCeEstimate {
  double timeUs;
  ncclHierCeCopyModes copy;
};

ncclHierCeEstimate ncclTuningHierCeModelTime(const ncclHierCeModelInput& input, ncclCeMethodId method);

// Tuning general
int ncclTuningGetNsteps(int coll, int nRanks);
int ncclTuningGetCompCapIndex(struct ncclComm* comm);
void ncclTuningGetConstantsIndexes(struct ncclComm* comm, int* index1, int* index2);
void ncclTuningGetHwIndexes(struct ncclComm* comm, int a, int* intraHw, int* interHw);
float ncclTuningGetTime(struct ncclTuningInput_t* const inputs, int a, float lat, float bw);

// data type for Fifo
struct ncclTuningMinFifoTimeData {
  float minFifoTime; // per fifo time at 1 CTA
  float saturatedFifoTime; // per fifo time at CTAsaturationPoint CTAs
  int CTAsaturationPoint;
};

// model of latency scaling linearly between 1 CTA and
// saturation_scaling up to channel_saturation_point CTAs. And then
// linearly after channel_saturation_point CTA
struct ncclTuningLatFactor {
  float saturation_scaling = 1.;
  int channel_saturation_point = 128; // default configuration disables latency scaling
};

// NVLS tuning constants
struct ncclTuningNVLSCostConstants {
  float perHeadActivationCost;
  float perChannelActivationCost;
  float perTotalHeadActivationCost;
};

#endif
