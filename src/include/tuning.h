/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 and BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_INT_TUNING_H_
#define NCCL_INT_TUNING_H_

#include "nccl.h"
#include "nccl_tuner.h"
#include "sym_kernels.h"
#include "ce_coll.h"
#include "bitops.h"

using ncclTuningMask = ncclMask<128, 64>;

static_assert(sizeof(ncclTuningMask) == 2 * sizeof(uint64_t), "Tuning masks must hold 128 bits");

#define NCCL_TUNING_SYM_KERNEL_ID_OFFSET (NCCL_NUM_ALGORITHMS * NCCL_NUM_PROTOCOLS)
#define NCCL_TUNING_CE_METHOD_ID_OFFSET (NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_Count)
#define NCCL_TUNING_COUNT (NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_Count)

// The general collective tables cover the five functions in NCCL_NUM_FUNCTIONS.
// Symmetric tuning additionally supports AlltoAll without changing that global
// count, which is also used by unrelated operation counters and plugin tables.
#define NCCL_NUM_TUNING_FUNCTIONS (NCCL_NUM_FUNCTIONS + 1)

static inline int ncclTuningFuncIndex(ncclFunc_t func) {
  if ((unsigned)func < NCCL_NUM_FUNCTIONS) return (int)func;
  return func == ncclFuncAlltoAll ? NCCL_NUM_FUNCTIONS : -1;
}

#define NCCL_TUNING_MASK_GENERAL_KERNELS ncclTuningMask::lowBits(NCCL_TUNING_SYM_KERNEL_ID_OFFSET)
#define NCCL_TUNING_MASK_SYM_KERNELS \
  (ncclTuningMask::lowBits(NCCL_TUNING_CE_METHOD_ID_OFFSET) & ~NCCL_TUNING_MASK_GENERAL_KERNELS)
#define NCCL_TUNING_MASK_CE (NCCL_TUNING_MASK_ALL & ~ncclTuningMask::lowBits(NCCL_TUNING_CE_METHOD_ID_OFFSET))
#define NCCL_TUNING_MASK_ALL ncclTuningMask::lowBits(NCCL_TUNING_COUNT)
static_assert(NCCL_TUNING_COUNT <= ncclTuningMask::Len, "Tuning masks cannot represent every tuning entry");

#define NCCL_TUNING_MASK_GENERAL_ALGO(algo) \
  (ncclTuningMask::lowBits(NCCL_NUM_PROTOCOLS) << ((algo) * NCCL_NUM_PROTOCOLS))
#define NCCL_TUNING_MASK_NVLS_GENERAL \
  (NCCL_TUNING_MASK_GENERAL_ALGO(NCCL_ALGO_NVLS) | NCCL_TUNING_MASK_GENERAL_ALGO(NCCL_ALGO_NVLS_TREE))
#define NCCL_TUNING_SYM_KERNEL_BIT(k) ncclTuningMask::bit(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + (k))
#define NCCL_TUNING_MASK_NVLS_SYM_KERNELS \
  (NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_AllReduce_AGxLLMC_R) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_AllGather_LLMC) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_AllGather_TmaSTMC) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_AllGather_STMC) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_AllGather_RailRing_LsaSTMC) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_ReduceScatter_LDMC) | \
   NCCL_TUNING_SYM_KERNEL_BIT(ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC))

#define NCCL_TUNING_ENTRY_INIT_VALUE -1
#define NCCL_TUNING_RESULT_INIT \
  {/*.id =*/NCCL_TUNING_ENTRY_INIT_VALUE, \
   /*.valid =*/NCCL_TUNING_ENTRY_INIT_VALUE, \
   /*.timeUs =*/NCCL_TUNING_IGNORE, \
   /*.selectionTimeUs =*/NCCL_TUNING_IGNORE, \
   /*.algo =*/NCCL_ALGO_UNDEF, \
   /*.proto =*/NCCL_PROTO_UNDEF, \
   /*.symKernelId =*/ncclSymkKernelId_Count, \
   /*.ceMethodId =*/ncclCeMethodId_Count, \
   /*.nChannels =*/NCCL_TUNING_ENTRY_INIT_VALUE, \
   /*.maxChannels =*/NCCL_TUNING_ENTRY_INIT_VALUE, \
   /*.nWarps =*/NCCL_TUNING_ENTRY_INIT_VALUE, \
   /*.minChunkPayloadBytes =*/NCCL_TUNING_ENTRY_INIT_VALUE, \
   /*.chunkSizeBytes =*/0, \
   /*.forced =*/0, \
   /*.hierCeCopy =*/(ncclHierCeCopyModes{/*.selfMc =*/false, /*.remoteMc =*/false})}

struct ncclTuningResult_t {
  int id;
  int valid;
  float timeUs;
  float selectionTimeUs;
  int algo;
  int proto;
  int symKernelId;
  int ceMethodId;
  int nChannels;
  int maxChannels;
  int nWarps;
  int minChunkPayloadBytes;
  int chunkSizeBytes; // Per-operation symmetric GIN payload chunk; 0 when unused.
  int forced;
  ncclHierCeCopyModes hierCeCopy;
};

struct ncclTuningInput_t {
  // The tuning entry prepares devrState team geometry before evaluating symmetric models.
  struct ncclComm* comm;
  ncclTuningMask tuningMask;
  // Per-call algorithm selection, 0 when the call made none. The tuner narrows tuningMask to it
  // unless the environment forced this function, and resolves an unmet selection itself: it
  // retunes with the full tuningMask, then fails when forceAlgSelection is set and falls back
  // otherwise. Callers that resolve the selection themselves leave this at 0.
  ncclTuningMask algSelection;
  // 1 == tuningMask is a hard constraint: error out instead of returning a selection outside it.
  // Callers that implement their own fallback policy on an unmet mask must leave this at 0.
  int forceAlgSelection;
  ncclFunc_t func;
  ncclRedOp_t redOp;
  ncclDevRedOp_t devRedOp;
  ncclDataType_t datatype;
  // Per-rank bytes: count * typeSize.
  // ncclTuningGeneralBytes gives the total send/receive span legacy kernel models are tuned on.
  size_t nBytes;
  int numPipeOps;
  size_t count;
  size_t countMax;
  int nWorks;
  ncclSymRegType_t winRegType;
  int regBuff;
  int collNetSupport;
  int nvlsSupport;
  bool symAligned16B; // Check for TMA eligibility in sym scheduler
  bool symInputAligned16B; // CFT requires the input window offset to be 16-byte aligned.
  bool symHasSysmemSegment; // CFT requires windows backed entirely by device memory.
  struct ncclDevrWindow* symRecvWin; // Hierarchical CFT validates counted registration and counter space.
  size_t symRecvOffset;
  int captured;
  int inPlace;
  int minCTAs;  // resolved lower CTA bound (env > per-call > comm)
  int maxCTAs;  // resolved upper CTA bound (env > per-call > comm)
  int CTAPolicy;   // resolved effective CTAPolicy (per-call)
  int chunkSteps;
  int sliceSteps;
  // 1 when every rank of the communicator makes this tuning request, in the same order, so the tuner plugin may
  // use OOB collectives in getCollInfo. Only the first getCollInfo call of the request gets it: retries and
  // fallbacks may not happen on every rank. Callers set it only when they guarantee it.
  int tunerOobAllowed;
};

struct ncclTuningContext_t {
  // Persistant tuning parameters tied to a communicator.
  ncclTunerConstants_t tuningConstants;
  // State of the tuning models
  // Forced function is set via env var
  int forced[NCCL_NUM_TUNING_FUNCTIONS];
  // Disabled tuning models are not execute and excluded from implemetation selection.
  int enabled[NCCL_TUNING_COUNT][NCCL_NUM_TUNING_FUNCTIONS];
  // Store of model contexts per communicator.
  float generalLatencies[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  float generalBandwidths[NCCL_NUM_FUNCTIONS][NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];

  ssize_t threadThresholds[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
  int maxThreads[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];

  // CTA choices of the symmetric LSA model, reused by later calls with the same inputs. Created in
  // ncclTuningInit unless NCCL_SYM_TUNING_CACHE=0, deleted in ncclTuningFinalize.
  struct ncclSymkLsaCache* symkLsaCache;
};

ncclResult_t ncclTuningInit(struct ncclComm* comm);
ncclResult_t ncclTuningCompute(struct ncclTuningInput_t* const input, struct ncclTuningResult_t* const result);
ncclResult_t ncclTuningFinalize(struct ncclComm* comm);

// Symm Kernel Model Helper Functions
double ncclTuningGetLsaBw(struct ncclComm* comm);
double ncclTuningGetGinLat(struct ncclComm* comm);
double ncclTuningGetGinBw(struct ncclComm* comm);
void ncclTuningGetBusMulReduceScatterRailA2A(struct ncclComm* comm, bool ldmc, double* out_smMul, double* out_lsaMul,
                                             double* out_ginMul);
double ncclTuningGetSmLatReduceScatterRailA2A(struct ncclComm* comm, bool ldmc);
int ncclTuningCalcSatBlocksReduceScatterRailA2A(struct ncclComm* comm, bool ldmc);

int64_t ncclParamSymNoWinEnable();
int64_t ncclParamSymTuningCache();
ncclResult_t ncclTuningComputeChunkSize(struct ncclComm* comm, int nChannels, size_t nBytes, ncclFunc_t func, int algo,
                                        int proto, int chunkSteps, int regBufType, bool nvlsTmaScatter,
                                        /*outputs*/ int* outChunkSize, int* outChunkSteps, int* outStepSize);

#endif
