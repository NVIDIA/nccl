/*************************************************************************
 * Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
 * Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "os.h"
#include "debug.h"
#include "nccl_tuner.h"
#include "checks.h"

static ncclTuner_v7_t* ncclTuner_v7;
static ncclTuner_t ncclTuner;

static ncclResult_t ncclTuner_getCollInfo(void* context, ncclFunc_t collType, size_t nBytes, int numPipeOps,
                                          float** collCostTable, int numAlgo, int numProto, int regBuff,
                                          int oobAllowed __attribute__((unused)), int* nChannels) {
  NCCLCHECK(ncclTuner_v7->getCollInfo(context, collType, nBytes, numPipeOps, collCostTable, numAlgo, numProto, regBuff,
                                      nChannels));
  return ncclSuccess;
}

static ncclResult_t ncclTuner_init(void** context, uint64_t commId, size_t rank __attribute__((unused)), size_t nRanks,
                                   size_t nNodes, ncclDebugLogger_t logfn, const ncclOob_t* oob __attribute__((unused)),
                                   ncclNvlDomainInfo_t* nvlDomainInfo, ncclTunerConstants_t* constants) {
  NCCLCHECK(ncclTuner_v7->init(context, commId, nRanks, nNodes, logfn, nvlDomainInfo, constants));
  ncclTuner.getCollInfo = ncclTuner_getCollInfo;
  ncclTuner.getChunkSize = ncclTuner_v7->getChunkSize;
  ncclTuner.finalize = ncclTuner_v7->finalize;
  return ncclSuccess;
}

ncclTuner_t* getNcclTuner_v7(void* lib) {
  ncclTuner_v7 = (ncclTuner_v7_t*)ncclOsDlsym(lib, "ncclTunerPlugin_v7");
  if (ncclTuner_v7) {
    ncclTuner.name = ncclTuner_v7->name;
    ncclTuner.init = ncclTuner_init;
    INFO(NCCL_INIT | NCCL_TUNING, "TUNER/Plugin: Using %s (v7)", ncclTuner_v7->name);
    return &ncclTuner;
  }
  return NULL;
}
