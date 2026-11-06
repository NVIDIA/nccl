/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 and BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <errno.h>
#include <stdlib.h>
#include <mutex>

#include "checks.h"
#include "debug.h"
#include "tuner.h"
#include "plugin.h"

extern ncclTuner_t* getNcclTuner_v2(void* lib);
extern ncclTuner_t* getNcclTuner_v3(void* lib);
extern ncclTuner_t* getNcclTuner_v4(void* lib);
extern ncclTuner_t* getNcclTuner_v5(void* lib);
extern ncclTuner_t* getNcclTuner_v6(void* lib);
extern ncclTuner_t* getNcclTuner_v7(void* lib);
extern ncclTuner_t* getNcclTuner_v8(void* lib);

static std::mutex tunerPluginMutex;
static int tunerPluginRefCount;
static void* tunerPluginLib = nullptr;
static ncclTuner_t* tunerSymbol = nullptr;
// Whether tunerSymbol is a native v8+ plugin, which receives OOB collectives.
static int tunerSymbolOobCapable = 0;

enum {
  tunerPluginLoadFailed = -1,
  tunerPluginLoadReady = 0,
  tunerPluginLoadSuccess = 1,
};

#define MAX_PLUGIN_LOAD 4

static int status = tunerPluginLoadReady;

ncclResult_t ncclTunerPluginLoad(struct ncclComm* comm) {
  const char* tunerName = nullptr;
  bool tunerPluginRequested = false;
  // Initialize to nullptr by default if plugin tuner cannot be loaded.
  comm->tuner = nullptr;
  if (tunerPluginLoadFailed == status) {
    return ncclSuccess;
  }

  std::lock_guard<std::mutex> lock(tunerPluginMutex);
  if (tunerPluginLoadFailed == status) {
    goto exit;
  }

  if (tunerPluginLoadSuccess == status) {
    comm->tuner = tunerSymbol;
    comm->tunerOobCapable = tunerSymbolOobCapable;
    ++tunerPluginRefCount;
    comm->tunerPluginLoaded = 1;
    goto exit;
  }

  if ((tunerName = ncclGetEnv("NCCL_TUNER_PLUGIN")) != nullptr) {
    tunerPluginRequested = true;
    INFO(NCCL_ENV | NCCL_TUNING, "NCCL_TUNER_PLUGIN set by environment to %s", tunerName);
    if (strcasecmp(tunerName, "none") == 0) goto fail;
  }
  tunerPluginLib = ncclOpenTunerPluginLib(tunerName);
  if (nullptr == tunerPluginLib) {
    tunerPluginLib = ncclGetNetPluginLib(ncclPluginTypeTuner);
    if (nullptr == tunerPluginLib) {
      goto fail;
    }
    tunerName = nullptr;
  } else if (ncclPluginLibPaths[ncclPluginTypeTuner]) {
    tunerName = ncclPluginLibPaths[ncclPluginTypeTuner];
  }

  tunerSymbol = getNcclTuner_v8(tunerPluginLib);
  tunerSymbolOobCapable = (tunerSymbol != NULL);
  if (tunerSymbol == NULL) {
    tunerSymbol = getNcclTuner_v7(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getNcclTuner_v6(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getNcclTuner_v5(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getNcclTuner_v4(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getNcclTuner_v3(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    tunerSymbol = getNcclTuner_v2(tunerPluginLib);
  }
  if (tunerSymbol == NULL) {
    if (tunerName) {
      if (tunerPluginRequested) ATTN("External tuner plugin %s is unsupported", tunerName);
      else INFO(NCCL_INIT | NCCL_TUNING, "External tuner plugin %s is unsupported", tunerName);
    }
    goto fail;
  }
  if (tunerName) INFO(NCCL_INIT | NCCL_TUNING, "Successfully loaded external tuner plugin %s", tunerName);

  comm->tuner = tunerSymbol;
  comm->tunerOobCapable = tunerSymbolOobCapable;
  ++tunerPluginRefCount;
  status = tunerPluginLoadSuccess;
  comm->tunerPluginLoaded = 1;

exit:
  return ncclSuccess;
fail:
  if (tunerPluginLib) NCCLCHECK(ncclClosePluginLib(tunerPluginLib, ncclPluginTypeTuner));
  tunerPluginLib = nullptr;
  status = tunerPluginLoadFailed;
  goto exit;
}

ncclResult_t ncclTunerPluginUnload(struct ncclComm* comm) {
  std::lock_guard<std::mutex> lock(tunerPluginMutex);
  if (!comm->tunerPluginLoaded) return ncclSuccess;
  comm->tunerPluginLoaded = 0;
  comm->tuner = nullptr;
  comm->tunerOobCapable = 0;
  if (0 == (--tunerPluginRefCount)) {
    INFO(NCCL_DESTROY | NCCL_TUNING, "TUNER/Plugin: Closing tuner: '%s'", tunerSymbol->name);
    NCCLCHECK(ncclClosePluginLib(tunerPluginLib, ncclPluginTypeTuner));
    tunerPluginLib = nullptr;
    tunerSymbol = nullptr;
    tunerSymbolOobCapable = 0;
    status = tunerPluginLoadReady;
  }
  return ncclSuccess;
}
