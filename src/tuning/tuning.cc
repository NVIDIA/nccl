/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "tuning.h"
#include "platforms/platforms.h"
#include "tuning_int.h"
#include "cost_model.h"
#include "tuner.h"
#include "transport.h"
#include "comm.h"
#include "device.h"
#include "cudawrap.h"
#include "alloc.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <inttypes.h>

NCCL_PARAM(SymNoWinEnable, "SYM_NOWIN_ENABLE", 0);
NCCL_PARAM(TuningCrossFamilyEnable, "TUNING_CROSS_FAMILY_ENABLE", 0);

void ncclTuningResultListFree(struct ncclTuningResultList_t* list) {
  struct ncclTuningResultListNode* node = list->head;
  while (node != nullptr) {
    struct ncclTuningResultListNode* next = node->next;
    free(node);
    node = next;
  }
  list->head = nullptr;
}

ncclResult_t ncclTuningResultListPushFront(struct ncclTuningResultList_t* list, struct ncclTuningResult_t result) {
  struct ncclTuningResultListNode* node = nullptr;
  NCCLCHECK(ncclCalloc(&node, 1));
  node->result = result;
  node->next = list->head;
  list->head = node;
  return ncclSuccess;
}

/*
  Initialize the tuning subsystem.
*/
ncclResult_t ncclTuningInit(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;

  NCCLCHECKGOTO(ncclTuningCostModelPreInit(comm), ret, fail);

  NCCLCHECKGOTO(ncclTunerPluginLoad(comm), ret, fail);
  if (comm->tuner) {
    // Only tuners implementing the OOB-aware API get OOB collectives.
    if (comm->tunerOobCapable) NCCLCHECKGOTO(ncclTunerOobCreate(comm), ret, fail);
    NCCLCHECKGOTO(comm->tuner->init(&comm->tunerContext, comm->commHash, comm->rank, comm->nRanks, comm->nNodes,
                                    ncclDebugLog, ncclTunerOobGet(comm), &comm->nvlDomainInfo,
                                    &comm->tuningContext.tuningConstants),
                  ret, fail);
  }

  NCCLCHECKGOTO(ncclTuningCostModelInit(comm), ret, fail);
  ncclTuningSetThreadThresholds(comm);

  if (comm->rank == 0) {
    constexpr int lineLen = 1024;
    char line[lineLen];
    int offset = 0;
    for (int block = 0; block < DIVUP(NCCL_NUM_ALGORITHMS, 3); block++) {
      offset = snprintf(line, lineLen, "  Algorithm   |");
      for (int ba = 0; ba < 3; ba++) {
        int a = block * 3 + ba;
        if (a >= NCCL_NUM_ALGORITHMS) continue;
        offset +=
          snprintf(line + offset, std::max(0, lineLen - offset), " %14s   %14s   %14s |", "", ncclAlgoStr[a], "");
      }
      INFO(NCCL_TUNING, "%s", line);
      offset = snprintf(line, lineLen, "  Protocol    |");
      for (int ba = 0; ba < 3; ba++) {
        for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
          offset += snprintf(line + offset, std::max(0, lineLen - offset), " %14s |", ncclProtoStr[p]);
        }
      }
      INFO(NCCL_TUNING, "%s", line);
      offset = snprintf(line, lineLen, " Max NThreads |");
      for (int ba = 0; ba < 3; ba++) {
        int a = block * 3 + ba;
        if (a >= NCCL_NUM_ALGORITHMS) continue;
        for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
          offset +=
            snprintf(line + offset, std::max(0, lineLen - offset), " %14d |", comm->tuningContext.maxThreads[a][p]);
        }
      }
      for (int c = 0; c < NCCL_NUM_FUNCTIONS; c++) {
        offset = snprintf(line, lineLen, "%13s |", ncclFuncStr[c]);
        for (int ba = 0; ba < 3; ba++) {
          int a = block * 3 + ba;
          if (a >= NCCL_NUM_ALGORITHMS) continue;
          for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
            float lat = comm->tuningContext.generalLatencies[c][a][p];
            float bw = comm->tuningContext.generalBandwidths[c][a][p];
            offset += snprintf(line + offset, std::max(0, lineLen - offset), "%8.1f/%6.1f |", lat, bw);
          }
        }
        INFO(NCCL_TUNING, "%s", line);
      }
    }
  }
exit:
  return ret;
fail:
  goto exit;
}

/*
  Finalize the tuning subsystem.
*/
ncclResult_t ncclTuningFinalize(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  NCCLCHECKGOTO(ncclTuningCostModelFinalize(comm), ret, fail);
  if (comm->tuner != NULL) {
    // Make pending and future OOB operations fail, so that the tuner can join the threads using them.
    ncclTunerOobAbort(comm);
    NCCLCHECKGOTO(comm->tuner->finalize(comm->tunerContext), ret, fail);
    NCCLCHECKGOTO(ncclTunerPluginUnload(comm), ret, fail);
  }
  // The tuner no longer uses the OOB collectives.
  NCCLCHECKGOTO(ncclTunerOobDestroy(comm), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}

size_t ncclTuningGeneralBytes(const struct ncclTuningInput_t* input) {
  if (input->func == ncclFuncAllGather || input->func == ncclFuncReduceScatter || input->func == ncclFuncAlltoAll) {
    return input->nBytes * input->comm->nRanks;
  }
  return input->nBytes;
}

/*
  Get all valid tunings for the given input.
*/
ncclResult_t ncclTuningComputeAllTunings(struct ncclTuningInput_t* const input,
                                         struct ncclTuningResultList_t* const tunings) {
  ncclResult_t ret = ncclSuccess;

  for (int i = 0; i < NCCL_TUNING_COUNT; i++) {
    struct ncclTuningResult_t tuning = NCCL_TUNING_RESULT_INIT;
    tuning.id = i;
    tuning.valid = 1;

    if (!(input->tuningMask & ncclTuningMask::bit(i))) {
      tuning.valid = 0;
      continue;
    }
    NCCLCHECK(ncclTuningExpandId(i, &tuning.algo, &tuning.proto, &tuning.symKernelId, &tuning.ceMethodId));
    NCCLCHECKGOTO(ncclTuningComputeTuning(i, input, &tuning), ret, fail);
    if (tuning.valid) NCCLCHECKGOTO(ncclTuningResultListPushFront(tunings, tuning), ret, fail);
  }
exit:
  return ret;
fail:
  goto exit;
}

/*
  Select the best tuning from the given list of tunings.
  Preserve each SM family's selection policy, then compare their predicted times with CE.
*/
static ncclResult_t ncclTuningSelectBestTuning(
  struct ncclTuningResultList_t* tunings, struct ncclTuningResult_t* const bestTuning, uint64_t kernelExcludeMask) {
  // Prefer GenK on exact ties because it currently borrows the legacy model.
  enum ncclTuningFamily {
    ncclTuningFamily_GenK,
    ncclTuningFamily_General,
    ncclTuningFamily_Sym,
    ncclTuningFamily_Ce,
    ncclTuningFamily_Count
  };
  const struct ncclTuningResult_t* bestFamily[ncclTuningFamily_Count] = {};
  float bestScoreUs[ncclTuningFamily_Count];
  std::fill_n(bestScoreUs, ncclTuningFamily_Count, FLT_MAX);
  const ncclSymkKernelMask genkMask = ncclGenkKernelMask();
  for (struct ncclTuningResultListNode* node = tunings->head; node != nullptr; node = node->next) {
    const struct ncclTuningResult_t& tuning = node->result;
    if (!tuning.valid || !std::isfinite(tuning.timeUs) || tuning.timeUs < 0.0f) continue;
    ncclTuningFamily family = ncclTuningFamily_General;
    float scoreUs = tuning.selectionTimeUs > 0.0f ? tuning.selectionTimeUs : tuning.timeUs;
    if (tuning.ceMethodId != ncclCeMethodId_Count) {
      family = ncclTuningFamily_Ce;
      scoreUs = tuning.timeUs;
    } else if (tuning.symKernelId != ncclSymkKernelId_Count) {
      const ncclSymkKernelMask kernelBit = 1ull << tuning.symKernelId;
      if (kernelBit & kernelExcludeMask) continue;
      family = (kernelBit & genkMask) ? ncclTuningFamily_GenK : ncclTuningFamily_Sym;
    }
    TRACE(NCCL_TUNING, "A/P/S %s/%s/%s, time: %f, selection time: %f", ncclAlgoToString(tuning.algo),
          ncclProtoToString(tuning.proto), ncclSymkKernelIdToString(tuning.symKernelId), tuning.timeUs, scoreUs);
    if (scoreUs < bestScoreUs[family]) {
      bestFamily[family] = &tuning;
      bestScoreUs[family] = scoreUs;
    }
  }
  if (bestFamily[ncclTuningFamily_Sym] != nullptr && !ncclParamTuningCrossFamilyEnable()) {
    bestFamily[ncclTuningFamily_GenK] = nullptr;
    bestFamily[ncclTuningFamily_General] = nullptr;
  }
  // Compare family winners by latency; each SM family's own scoring policy is preserved.
  const struct ncclTuningResult_t* best = nullptr;
  for (const struct ncclTuningResult_t* candidate : bestFamily) {
    if (candidate != nullptr && (best == nullptr || candidate->timeUs < best->timeUs)) best = candidate;
  }
  if (best != nullptr) *bestTuning = *best;
  else bestTuning->timeUs = FLT_MAX;
  return ncclSuccess;
}

/*
  Reverse of ncclTuningExpandId: the tuningMask bit a selected tuning occupies,
  or -1 when nothing was selected.
*/
static int ncclTuningCollapseId(const struct ncclTuningResult_t* tuning) {
  if (tuning->symKernelId != ncclSymkKernelId_Count) {
    return NCCL_TUNING_SYM_KERNEL_ID_OFFSET + tuning->symKernelId;
  }
  if (tuning->ceMethodId != ncclCeMethodId_Count) {
    return NCCL_TUNING_CE_METHOD_ID_OFFSET + tuning->ceMethodId;
  }
  if (tuning->algo != NCCL_ALGO_UNDEF && tuning->proto != NCCL_PROTO_UNDEF) {
    return tuning->algo * NCCL_NUM_PROTOCOLS + tuning->proto;
  }
  return -1;
}

// CTAPolicy ZERO routes every copy-engine-capable collective to the copy engine.
static bool tuningCeZeroRoute(const struct ncclTuningInput_t* input) {
  return (input->CTAPolicy & NCCL_CTA_POLICY_ZERO) && (input->tuningMask & NCCL_TUNING_MASK_CE);
}

/*
  Get the best tuning for the given input and tuning mask.
  Simulates the all tunings for the given input and engages the tuner plugin if defined.
  Then selects the best tuning from all the tuning results and returns that to the caller.
*/
static ncclResult_t tuningComputeForMask(struct ncclTuningInput_t* const input,
                                         struct ncclTuningResult_t* const result) {
  ncclResult_t ret = ncclSuccess;
  TRACE(NCCL_TUNING,
        "Input: { .comm = %p, .tuningMask = 0x%016" PRIx64 "%016" PRIx64
        ", .func = %s, .redOp = %d, .devRedop = %d, .dataType = %d, .nBytes = "
        "%lu, .numPipeOps = %d, .count = %lu, .countMax = %lu, .nWorks = %d, .winRegType = %d, .regBuff = %d }",
        input->comm, input->tuningMask.word(1), input->tuningMask.word(0), ncclFuncToString(input->func), input->redOp,
        input->devRedOp, input->datatype, input->nBytes, input->numPipeOps, input->count, input->countMax,
        input->nWorks, input->winRegType, input->regBuff);
  struct ncclTuningResultList_t tunings;
  tunings.head = nullptr;
  struct ncclTuningResult_t bestTuning = NCCL_TUNING_RESULT_INIT;
  ncclSymkKernelMask symkLLMask = (ncclSymkLLKernelMask() & ~ncclGenkKernelMask());

  if (input->func == ncclFuncSendRecv || input->func == ncclFuncSend || input->func == ncclFuncRecv ||
      input->func == ncclFuncPutSignal || input->func == ncclFuncSignal || input->func == ncclFuncWaitSignal) {
    return ncclSuccess;
  }

  // AllGather models compare CE with SM kernels; ZERO remains CE-only.
  if (input->tuningMask & ~NCCL_TUNING_MASK_CE) {
    if (tuningCeZeroRoute(input)) input->tuningMask &= NCCL_TUNING_MASK_CE;
    else if (input->func != ncclFuncAllGather || !ncclCeAllGatherModelAvailable(input->comm))
      input->tuningMask &= ~NCCL_TUNING_MASK_CE;
  }

  // Set tuning to Ring/Simple for single rank case
  if (input->comm->nRanks <= 1) {
    bestTuning.algo = NCCL_ALGO_RING;
    bestTuning.proto = NCCL_PROTO_SIMPLE;
    bestTuning.symKernelId = ncclSymkKernelId_Count;
    bestTuning.ceMethodId = ncclCeMethodId_Count;
    bestTuning.nChannels = 0;
    bestTuning.maxChannels = 0;
    bestTuning.nWarps = 0;
    bestTuning.forced = 0;
  } else {
    if (input->func == ncclFuncAlltoAll || input->func == ncclFuncScatter || input->func == ncclFuncGather) {
      if ((input->CTAPolicy & NCCL_CTA_POLICY_ZERO) && (input->tuningMask & NCCL_TUNING_MASK_CE)) {
        bestTuning.ceMethodId = ncclCeMethodId_Coll_P2P_UC;
        bestTuning.id = NCCL_TUNING_CE_METHOD_ID_OFFSET + bestTuning.ceMethodId;
        bestTuning.valid = 1;
        *result = bestTuning;
        goto exit;
      } else {
        // AlltoAll symmetric kernels are opt-in either through collconfig or NCCL_SYM_KERNEL
        bool alltoallValid =
          ncclSymkAlltoAllForced(input->comm) || (input->algSelection & NCCL_TUNING_MASK_SYM_KERNELS) != 0;

        if (input->func != ncclFuncAlltoAll || !alltoallValid) {
          *result = NCCL_TUNING_RESULT_INIT;
          result->valid = 0;
          goto exit;
        }
      }
    }

    NCCLCHECKGOTO(ncclTuningComputeAllTunings(input, &tunings), ret, exit);
    // The tuner plugin API covers the five standard collectives only.
    if (input->comm->tuner != NULL && (unsigned)input->func < NCCL_NUM_FUNCTIONS) {
      float generalTable[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      for (int i = 0; i < NCCL_NUM_ALGORITHMS; i++) {
        for (int j = 0; j < NCCL_NUM_PROTOCOLS; j++) {
          generalTable[i][j] = NCCL_TUNING_IGNORE;
        }
      }
      struct ncclTuningResultListNode* node = tunings.head;
      while (node != nullptr) {
        const struct ncclTuningResult_t& tuning = node->result;
        node = node->next;
        if (tuning.algo == NCCL_ALGO_UNDEF || tuning.proto == NCCL_PROTO_UNDEF) continue;
        generalTable[tuning.algo][tuning.proto] = tuning.timeUs;
      }
      node = tunings.head;
      int nMaxChannels = 0;
      size_t nBytes = ncclTuningGeneralBytes(input);
      // Consumed by this call, so retries and fallbacks reusing the input don't let the tuner use OOB collectives.
      int oobAllowed = input->tunerOobAllowed;
      input->tunerOobAllowed = 0;
      NCCLCHECKGOTO(input->comm->tuner->getCollInfo(input->comm->tunerContext, input->func, nBytes, input->numPipeOps,
                                                    (float**)generalTable, NCCL_NUM_ALGORITHMS, NCCL_NUM_PROTOCOLS,
                                                    input->regBuff, oobAllowed, &nMaxChannels),
                    ret, exit);
      while (node != nullptr) {
        struct ncclTuningResult_t& tuning = node->result;
        node = node->next;
        if (tuning.algo == NCCL_ALGO_UNDEF || tuning.proto == NCCL_PROTO_UNDEF) continue;
        tuning.maxChannels = nMaxChannels;
        tuning.timeUs = generalTable[tuning.algo][tuning.proto];
      }
    }
    NCCLCHECKGOTO(ncclTuningSelectBestTuning(&tunings, &bestTuning, 0), ret, exit);
  }

  if (bestTuning.algo != NCCL_ALGO_UNDEF && bestTuning.proto != NCCL_PROTO_UNDEF) {
    NCCLCHECKGOTO(ncclTuningGetChannels(input, &bestTuning, /*forceMaxTreeThreads=*/true), ret, exit);
  }
  // NCCL_CTA_POLICY_EFFICIENCY requires user (non-symmetric) buffer registration (currently unsupported with MNNVL).
  // Run after GetChannels so bestTuning.nChannels is valid. Skip when a tuner plugin owns selection
  // (same as pre-rearch). The NVLS-bit guard keeps this bias inside the candidate set: a per-call
  // algSelection may have narrowed tuningMask, so EFFICIENCY must not resurrect NVLS when excluded.
  // NVLS replaces a general algorithm or the GenK kernel that stands for one; other symmetric kernels are kept.
  if (input->comm->tuner == NULL && (input->CTAPolicy & NCCL_CTA_POLICY_EFFICIENCY) &&
      ncclGetEnv("NCCL_ALGO") == NULL && ncclGetEnv("NCCL_PROTO") == NULL && !input->comm->MNNVL &&
      (input->tuningMask & ncclTuningMask::bit(NCCL_ALGO_NVLS * NCCL_NUM_PROTOCOLS + NCCL_PROTO_SIMPLE)) &&
      (bestTuning.symKernelId == ncclSymkKernelId_Count || ((ncclGenkKernelMask() >> bestTuning.symKernelId) & 1))) {
    if (input->regBuff && (input->func == ncclFuncAllGather || input->func == ncclFuncReduceScatter)) {
      if ((input->comm->nNodes > 1 && input->collNetSupport && input->nvlsSupport) ||
          (input->comm->nNodes == 1 && input->nvlsSupport)) {
        int recChannels;
        NCCLCHECKGOTO(ncclNvlsRegResourcesQuery(input->comm, input->func, &recChannels), ret, exit);
        if (recChannels <= bestTuning.nChannels) {
          bestTuning.algo = NCCL_ALGO_NVLS;
          bestTuning.proto = NCCL_PROTO_SIMPLE;
          bestTuning.symKernelId = ncclSymkKernelId_Count;
          bestTuning.nChannels = recChannels;
          bestTuning.maxChannels = recChannels;
          bestTuning.nWarps = input->comm->tuningContext.maxThreads[bestTuning.algo][bestTuning.proto] / WARP_SIZE;
        }
      }
    }
  }
  if (bestTuning.symKernelId != ncclSymkKernelId_Count && ((1ull << bestTuning.symKernelId) & symkLLMask) != 0) {
    // If we got a symmetric LL kernel, check if we should fall back to a genkernel or legacy.
    //
    // - If both src and dst are registered, we don't fall back.
    // - If the user forced a symmetric kernel via NCCL_SYM_KERNEL or requested preference for using
    //   symmetric kernels even without symmetric buffers via NCCL_SYM_NOWIN_ENABLE, we respect that.
    // - Otherwise, we check against other kernels: if, with symmetric symk (not genk) kernels excluded, the cost
    //   model picks another LL kernel (genk or legacy), then we keep the symmetric LL one.
    //
    // This is meant to lessen the chance of a symmetric LL kernel being selected based on the window registration
    // status, not the performance. It's still crude and once the cost model is accurate enough, we should remove this
    // logic.
    if (input->winRegType != ncclSymSendRegRecvReg && !bestTuning.forced && !ncclParamSymNoWinEnable()) {
      // Start by searching through the tunings we already have for any non-symk results (this may include genk
      // or legacy).
      struct ncclTuningResult_t bestNonSymkTuning = NCCL_TUNING_RESULT_INIT;

      NCCLCHECKGOTO(ncclTuningSelectBestTuning(&tunings, &bestNonSymkTuning, ncclSymkNonGenkKernelMask()), ret, exit);

      // A GenK kernel counts as LL by its protocol, as the legacy kernel it replaces does.
      int nonSymkAlgo = bestNonSymkTuning.algo;
      int nonSymkProto = bestNonSymkTuning.proto;
      if (bestNonSymkTuning.symKernelId != ncclSymkKernelId_Count) {
        NCCLCHECKGOTO(ncclGenkGetAlgorithmProtocol((enum ncclSymkKernelId)bestNonSymkTuning.symKernelId, &nonSymkAlgo,
                                                   &nonSymkProto),
                      ret, exit);
      }
      if ((nonSymkAlgo != NCCL_ALGO_UNDEF && nonSymkProto != NCCL_PROTO_UNDEF && nonSymkProto != NCCL_PROTO_LL) ||
          bestNonSymkTuning.ceMethodId != ncclCeMethodId_Count) {
        // The best result excluding symk kernels is not LL.  Use it instead of the symk LL result.
        if (bestNonSymkTuning.algo != NCCL_ALGO_UNDEF && bestNonSymkTuning.proto != NCCL_PROTO_UNDEF) {
          NCCLCHECKGOTO(ncclTuningGetChannels(input, &bestNonSymkTuning, /*forceMaxTreeThreads=*/true), ret, exit);
        }
        bestTuning = bestNonSymkTuning;
      } else if ((ncclParamSymGenkEnable() == 0 || ncclTuningGenkEnabledMask(input->comm, input->func) == 0) &&
                 (input->tuningMask & NCCL_TUNING_MASK_GENERAL_KERNELS) == 0) {
        // The search results we have don't include either genk kernels (because none is enabled for this collective)
        // or legacy kernels (because they were not requested).  We need to check the legacy ones.
        // TODO: Test only ncclParamSymGenkEnable() == 0 when GenK kernels are enabled by hardware support alone.
        struct ncclTuningInput_t bestNonSymkInput = *input;
        bestNonSymkInput.tuningMask = NCCL_TUNING_MASK_GENERAL_KERNELS;
        bestNonSymkInput.algSelection = 0;
        bestNonSymkInput.forceAlgSelection = 0;
        bestNonSymkInput.tunerOobAllowed = 0;

        NOWARN(ncclTuningCompute(&bestNonSymkInput, &bestNonSymkTuning), NCCL_TUNING);

        if (bestNonSymkTuning.algo != NCCL_ALGO_UNDEF && bestNonSymkTuning.proto != NCCL_PROTO_UNDEF &&
            bestNonSymkTuning.proto != NCCL_PROTO_LL) {
          // The best legacy result is not LL. Drop the symk LL result. The legacy one will be selected later.
          NCCLCHECKGOTO(ncclTuningGetChannels(input, &bestNonSymkTuning, /*forceMaxTreeThreads=*/true), ret, exit);
          bestTuning = bestNonSymkTuning;
        }
      }
    }
  }

  TRACE(
    NCCL_TUNING,
    "Best tuning { .id = %d, .valid = %d, timeUs = %f,  .algo = %s, .proto = %s, .symKernelId = %s, .ceMethodId = %d, "
    "nChannels = %d, maxChannels = %d, nWarps = %d, chunkSizeBytes = %d, forced = %d }",
    bestTuning.id, bestTuning.valid, bestTuning.timeUs, ncclAlgoToString(bestTuning.algo),
    ncclProtoToString(bestTuning.proto), ncclSymkKernelIdToString(bestTuning.symKernelId), bestTuning.ceMethodId,
    bestTuning.nChannels, bestTuning.maxChannels, bestTuning.nWarps, bestTuning.chunkSizeBytes, bestTuning.forced);

  if ((bestTuning.algo == NCCL_ALGO_UNDEF || bestTuning.proto == NCCL_PROTO_UNDEF) &&
      bestTuning.symKernelId == ncclSymkKernelId_Count && bestTuning.ceMethodId == ncclCeMethodId_Count) {
    char ncclAlgoEnvStr[1024] = "";
    char ncclProtoEnvStr[1024] = "";
    char ncclSymKernelIdEnvStr[1024] = "";
    const char* symKernelIdEnv = ncclGetEnv("NCCL_SYM_KERNEL");
    if (symKernelIdEnv) {
      snprintf(ncclSymKernelIdEnvStr, 1023, " NCCL_SYM_KERNEL was set to %s.", symKernelIdEnv);
    }
    const char* algoEnv = ncclGetEnv("NCCL_ALGO");
    if (algoEnv) {
      snprintf(ncclAlgoEnvStr, 1023, " NCCL_ALGO was set to %s.", algoEnv);
    }
    const char* protoEnv = ncclGetEnv("NCCL_PROTO");
    if (protoEnv) {
      snprintf(ncclProtoEnvStr, 1023, " NCCL_PROTO was set to %s.", protoEnv);
    }
    WARN("No algorithm/protocol nor symKernelId available for function %s with datatype %s tuning mask 0x%016" PRIx64
         "%016" PRIx64 ".%s%s%s",
         ncclFuncToString(input->func), ncclDatatypeToString(input->datatype), input->tuningMask.word(1),
         input->tuningMask.word(0), ncclAlgoEnvStr, ncclProtoEnvStr, ncclSymKernelIdEnvStr);
    ret = (algoEnv || protoEnv || symKernelIdEnv) ? ncclInvalidUsage : ncclInternalError;
  }

  // With forceAlgSelection the mask is a hard constraint, so reject a selection that falls
  // outside it: the fallbacks above (symmetric -> general kernels, EFFICIENCY -> NVLS) can
  // land on an algorithm the caller excluded. The single-rank and AllToAll/Scatter/Gather
  // paths pick without consulting the mask beyond the copy-engine bits, so they are not constrained here.
  if (input->forceAlgSelection && input->comm->nRanks > 1 && input->func != ncclFuncAlltoAll &&
      input->func != ncclFuncScatter && input->func != ncclFuncGather) {
    int tuningId = ncclTuningCollapseId(&bestTuning);
    if (tuningId < 0 || (input->tuningMask & ncclTuningMask::bit(tuningId)) == 0) {
      WARN("algSelection: no algorithm in the selected set (0x%016" PRIx64 "%016" PRIx64 ") is available for %s",
           input->tuningMask.word(1), input->tuningMask.word(0), ncclFuncToString(input->func));
      ret = ncclInvalidArgument;
    }
  }

  *result = bestTuning;
exit:
  ncclTuningResultListFree(&tunings);
  return ret;
}

/*
  Get the best tuning for the given input, honoring a per-call algorithm selection.
  NCCL_ALGO, NCCL_PROTO and NCCL_SYM_KERNEL win over the selection for the functions they force.
  Otherwise tune within the selection first. A selection that leaves out the copy engine wins over
  the CTAPolicy ZERO route: the policy picks the copy engine only among the selected entries.
  A selection that nothing can satisfy is a possible outcome, not necessarily an error: retune the
  automatic menu so a hard failure still surfaces, then fail only when the caller forced the
  selection, and fall back otherwise.
*/
ncclResult_t ncclTuningCompute(struct ncclTuningInput_t* const input, struct ncclTuningResult_t* const result) {
  int tuningFunc = ncclTuningFuncIndex(input->func);
  if (tuningFunc >= 0 && input->comm->tuningContext.symKernelForced[tuningFunc]) {
    struct ncclTuningInput_t forced = *input;
    // Keep only eligible symmetric kernels, even under ZERO or a conflicting NCCL_ALGO.
    // GenK shares the symmetric mask but follows NCCL_ALGO and NCCL_PROTO.
    forced.tuningMask &=
      NCCL_TUNING_MASK_SYM_KERNELS & ~(ncclTuningMask(ncclGenkKernelMask()) << NCCL_TUNING_SYM_KERNEL_ID_OFFSET);
    forced.algSelection = 0;
    forced.forceAlgSelection = 0;
    ncclResult_t ret = tuningComputeForMask(&forced, result);
    input->tunerOobAllowed = forced.tunerOobAllowed;
    return ret;
  }
  bool envForced = tuningFunc >= 0 && input->comm->tuningContext.forced[tuningFunc];
  ncclTuningMask selection = envForced ? 0 : input->algSelection;
  if (selection == 0) return tuningComputeForMask(input, result);
  // Selecting a legacy Ring or Tree kernel also selects the GenK kernel that takes its place.
  selection |= ncclTuningGenkSelection(input->comm, input->func, selection);

  // A selection disjoint from the automatic menu goes straight to the automatic retune.
  if ((input->tuningMask & selection) != 0) {
    struct ncclTuningInput_t narrowed = *input;
    narrowed.tuningMask &= selection;
    ncclResult_t ret;
    NOWARN(ret = tuningComputeForMask(&narrowed, result), NCCL_TUNING);
    input->tunerOobAllowed = narrowed.tunerOobAllowed;
    if (ret == ncclSuccess) return ncclSuccess;
  }

  struct ncclTuningInput_t automatic = *input;
  automatic.forceAlgSelection = 0;
  // AlltoAll needs algSelection to be set to 0 in the second pass. Other collectives do not read this at all.
  automatic.algSelection = 0;
  ncclResult_t ret = tuningComputeForMask(&automatic, result);
  input->tunerOobAllowed = automatic.tunerOobAllowed;
  NCCLCHECK(ret);
  if (input->forceAlgSelection) {
    WARN("algSelection: no algorithm in the selected set is available for %s", ncclFuncToString(input->func));
    return ncclInvalidArgument;
  }
  INFO(NCCL_TUNING, "algSelection: selected set unavailable for %s; falling back to automatic selection",
       ncclFuncToString(input->func));
  return ncclSuccess;
}

/*
  Collect the tuning results.
*/
ncclResult_t ncclTuningComputeTuning(int id, struct ncclTuningInput_t* const input,
                                     struct ncclTuningResult_t* const result) {
  input->tuningConstants = input->comm->tuningContext.tuningConstants;
  NCCLCHECK(ncclTuningPlatformEnqueueTuningConstants(input, result));
  NCCLCHECK(ncclTuningCostModelSimModel(id, input, result));
  return ncclSuccess;
}
