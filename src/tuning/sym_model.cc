/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "cost_model.h"
#include "sym_kernels.h"
#include "sym_model/model.h"

#include "comm.h"
#include "core.h"
#include "group.h"

#include <cfloat>
#include <cmath>
#include <algorithm>

NCCL_PARAM(SymCTAs, "SYM_CTAS", 0)

static constexpr float disableTime = 1.e30f;

int ncclSymkModelCtasEnvOverride() {
  int64_t nUserCTAs = ncclParamSymCTAs();
  if (nUserCTAs < 1) return 0;
  if (nUserCTAs > ncclSymkMaxBlocks) return ncclSymkMaxBlocks;
  return static_cast<int>(nUserCTAs);
}

ncclResult_t ncclTuningSymkModelSim(struct ncclTuningInput_t* const inputs, struct ncclTuningResult_t* const tuning,
                                    struct ncclTuningModelState* /*internal*/) {
  ncclResult_t ret = ncclSuccess;
  tuning->selectionTimeUs = NCCL_TUNING_IGNORE;
  tuning->chunkSizeBytes = 0;

  if (tuning->symKernelId == ncclSymkKernelId_Count) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  // Symmetric kernels implement Avg as a sum followed by a division; the input carries the
  // general-kernel operator, which for a floating-point Avg is a pre-multiplied sum.
  ncclDevRedOp_t devRedOp = inputs->redOp == ncclAvg ? ncclDevSumPostDiv : inputs->devRedOp;
  ncclSymkKernelMask valid_kmask = 0;
  if (!ncclSymkAvailable(inputs->comm, inputs->func, devRedOp, inputs->datatype, inputs->countMax,
                         inputs->symAligned16B, inputs->symInputAligned16B, &valid_kmask)) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  ncclSymkKernelMask tuning_kmask = 1ull << tuning->symKernelId;
  ncclSymkKernelMask window_optional_kmask = ncclSymkLLKernelMask() | ncclGenkKernelMask();
  // Kernels that don't support grouping -- these are symmetric LL kernels.
  ncclSymkKernelMask ungrouped_kmask = ncclSymkLLKernelMask() & ~ncclGenkKernelMask();
  // Symmetric subset of window_optional_kmask.  These kernels may not be available with multiple GPUs per thread,
  // unless the symk devComm has already been initialized.
  ncclSymkKernelMask window_optional_symk_kmask = ungrouped_kmask;
  // Kernels that don't require symmetric user buffers but that have this capability disabled by default.
  ncclSymkKernelMask nowin_kmask = (ncclParamSymNoWinEnable() ? 0 : ungrouped_kmask);
  if ((tuning_kmask & valid_kmask) == 0) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  // The specialized LL and CFT kernels do not support grouping; Flow protocols do.
  // While the specialized LL kernels don't require symmetric windows, we currently disable them by default if neither
  // input nor output is symmetric, to avoid performance regressions in common cases (only until the new symmetric cost
  // model is complete).  They can be enabled via NCCL_SYM_NOWIN_ENABLE=1, with the exception of the case of multiple
  // GPUs per thread if the internal symk devComm is not yet initialized (restriction to be removed when the new enqueue
  // becomes the default).
  bool isOneThreadMultiGpus = (inputs->comm->intraRanks > 1 && !ncclParamSingleProcMemRegEnable());
  if ((inputs->nWorks > 1 && (tuning_kmask & (ungrouped_kmask | ncclSymkCftAGKernelMask())) != 0) ||
      (inputs->winRegType == ncclSymSendNonregRecvNonreg &&
       ((tuning_kmask & nowin_kmask) != 0 || ((tuning_kmask & window_optional_symk_kmask) != 0 &&
                                              isOneThreadMultiGpus && !inputs->comm->symkState.initialized)))) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  // NVLink: peers write into our receive window, so it must be in a window. Hierarchical: peers pull from our send window
  // and the rail peers put into our receive window, so both must be.
  if (tuning_kmask & ncclSymkCftA2AKernelMask()) {
    // Opt-in. Only selectable through collconfig or NCCL_SYM_KERNEL
    ncclTuningMask const a2aCftBits = ncclTuningMask(ncclSymkCftA2AKernelMask()) << NCCL_TUNING_SYM_KERNEL_ID_OFFSET;
    bool const requested =
      tuning->forced ? ncclGetEnv("NCCL_SYM_KERNEL") != nullptr : (inputs->tuningMask & ~a2aCftBits) == 0;
    bool hierarchical = false;
    // The communicator runs one of the two: RailDirect across several NVLink domains, Flat otherwise.
    bool valid = requested && ncclSymkA2AResolveMode(inputs->comm, &hierarchical) &&
                 hierarchical == (tuning->symKernelId == ncclSymkKernelId_AlltoAll_RailDirect_Cft_Simple);
    if (valid) {
      bool const recvReg =
        inputs->winRegType == ncclSymSendRegRecvReg || inputs->winRegType == ncclSymSendNonregRecvReg;
      bool const sendReg =
        inputs->winRegType == ncclSymSendRegRecvReg || inputs->winRegType == ncclSymSendRegRecvNonreg;
      valid = hierarchical ? (sendReg && recvReg) : recvReg;
    }
    if (!valid) {
      tuning->valid = 0;
      tuning->timeUs = -1.0;
      return ncclSuccess;
    }
  }

  if ((inputs->func == ncclFuncAllReduce && inputs->winRegType != ncclSymSendRegRecvReg &&
       (tuning_kmask & window_optional_kmask) == 0) ||
      ((inputs->func == ncclFuncBroadcast || inputs->func == ncclFuncAllGather) &&
       inputs->winRegType != ncclSymSendRegRecvReg && inputs->winRegType != ncclSymSendNonregRecvReg &&
       (tuning_kmask & window_optional_kmask) == 0) ||
      ((inputs->func == ncclFuncReduce || inputs->func == ncclFuncReduceScatter) &&
       inputs->winRegType != ncclSymSendRegRecvReg && inputs->winRegType != ncclSymSendRegRecvNonreg &&
       (tuning_kmask & window_optional_kmask) == 0) ||
      (inputs->func == ncclFuncAllGather && inputs->winRegType != ncclSymSendRegRecvReg && inputs->comm->nNodes > 1 &&
       (tuning_kmask & ncclSymkGinKernelMask()) != 0)) {
    tuning->valid = 0;
    tuning->timeUs = -1.0;
    return ncclSuccess;
  }

  if ((tuning_kmask & ncclGenkKernelMask()) != 0) return ncclTuningGenkModelSim(inputs, tuning);

  if (tuning_kmask & ncclSymkCftAGKernelMask()) {
    ncclTuningMask cftTuningMask = ncclTuningMask(ncclSymkCftAGKernelMask()) << NCCL_TUNING_SYM_KERNEL_ID_OFFSET;
    // CFT has no calibrated timing model yet. Accept explicit CFT-only selections
    // or environment overrides, and keep its selection cost above modeled kernels.
    if ((!tuning->forced && (inputs->tuningMask & ~cftTuningMask) != 0) ||
        (tuning->forced && ncclGetEnv("NCCL_SYM_KERNEL") == nullptr) || !inputs->symAligned16B ||
        !inputs->symInputAligned16B || inputs->symHasSysmemSegment ||
        (inputs->count * ncclTypeSize(inputs->datatype)) % 16 != 0) {
      tuning->valid = 0;
      tuning->timeUs = -1.0f;
      return ncclSuccess;
    }
    if (ncclTeamCftMultimem(inputs->comm).nRanks > 1 &&
        ncclTeamCft(inputs->comm, NCCL_CFT_TEAM_HIER_MULTIMEM).nRanks > 1) {
      struct ncclDevrWindow* recvWin = inputs->symRecvWin;
      size_t bytesPerRank = inputs->count * ncclTypeSize(inputs->datatype);
      // Independent local MC loads do not order in-place self-writes after the UC issuer's input reads.
      if (inputs->inPlace || recvWin == nullptr || !(recvWin->winFlags & NCCL_WIN_CFT_COUNTED) ||
          inputs->symRecvOffset > recvWin->size ||
          bytesPerRank > (recvWin->size - inputs->symRecvOffset) / inputs->comm->nRanks) {
        tuning->valid = 0;
        tuning->timeUs = -1.0f;
        return ncclSuccess;
      }
      size_t outputEnd = inputs->symRecvOffset + size_t(inputs->comm->nRanks) * bytesPerRank;
      size_t padding = (size_t(0) - outputEnd) % ncclSymkAllGatherCftCounterAlign;
      size_t remainingBytes = recvWin->size - outputEnd;
      size_t chunkCount = divUp(bytesPerRank, size_t(ncclSymkAllGatherCftChunkBytes));
      if (remainingBytes < padding || chunkCount > (remainingBytes - padding) / ncclSymkAllGatherCftCounterAlign) {
        tuning->valid = 0;
        tuning->timeUs = -1.0f;
        return ncclSuccess;
      }
    }
    int nUserCTAs = ncclSymkModelCtasEnvOverride();
    int maxBlocks = std::min(inputs->maxCTAs, ncclSymkMaxBlocks);
    tuning->nChannels = nUserCTAs > 0 ? nUserCTAs : std::max(inputs->minCTAs, std::min(16, maxBlocks));
    tuning->nWarps = ncclSymkMaxThreads / WARP_SIZE;
    tuning->timeUs = tuning->selectionTimeUs = disableTime / 2;
    return ncclSuccess;
  }

  if (tuning->symKernelId == ncclSymkKernelId_AlltoAll_Flat_Cft_Simple) {
    // No calibrated timing model, so size the launch and rank it after every modeled kernel.
    // The opt-in and window checks above are all it needs. One CTA per ncclSymkA2ANvlWorkPerCtaBytes that this rank sends
    // (inputs->nBytes is the payload per peer), within the CTA bounds.
    int nUserCTAs = ncclSymkModelCtasEnvOverride();
    int maxBlocks = std::min(inputs->maxCTAs, ncclSymkMaxBlocks);
    int minBlocks = std::min(inputs->minCTAs, maxBlocks);
    int workBlocks = (int)divUp(inputs->nBytes * inputs->comm->nRanks, ncclSymkA2ANvlWorkPerCtaBytes);
    tuning->nChannels = nUserCTAs > 0 ? nUserCTAs : std::max(minBlocks, std::min(maxBlocks, workBlocks));
    tuning->nWarps = ncclSymkMaxThreads / WARP_SIZE;
    tuning->timeUs = tuning->selectionTimeUs = disableTime / 2;
    return ncclSuccess;
  }

  tuning->timeUs = FLT_MAX;
  tuning->selectionTimeUs = FLT_MAX;
  tuning->nChannels = 0;
  tuning->maxChannels = 0;
  if (tuning_kmask & ncclSymkGinKernelMask()) {
    NCCLCHECK(ncclSymkGinModel(inputs, tuning));
    // RailDirect has no calibrated timing model either: the model above only sized the launch.
    if (tuning->symKernelId == ncclSymkKernelId_AlltoAll_RailDirect_Cft_Simple && tuning->nChannels > 0) {
      tuning->timeUs = tuning->selectionTimeUs = disableTime / 2;
    }
  } else {
    NCCLCHECK(ncclSymkLsaModel(inputs, (enum ncclSymkKernelId)tuning->symKernelId, inputs->nBytes, &tuning->timeUs,
                               &tuning->selectionTimeUs, &tuning->nChannels, &tuning->maxChannels));
  }
  // Mark unmodeled schedules unavailable before the tuner compares candidates.
  if (tuning->nChannels <= 0 || !std::isfinite(tuning->timeUs) || tuning->timeUs >= disableTime) {
    tuning->valid = 0;
    tuning->timeUs = -1.0f;
    tuning->selectionTimeUs = NCCL_TUNING_IGNORE;
    tuning->nChannels = 0;
    tuning->chunkSizeBytes = 0;
    return ncclSuccess;
  }

  tuning->nWarps = tuning->symKernelId == ncclSymkKernelId_AlltoAll_LL ?
                     ncclSymkKernelMaxWarps(ncclSymkKernelId_AlltoAll_LL, inputs->devRedOp, inputs->datatype) :
                     ncclSymkMaxThreads / WARP_SIZE;
  return ret;
}
