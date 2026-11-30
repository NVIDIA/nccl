/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "gin.h"
#include "bootstrap.h"
#include "checks.h"
#include "plugin.h"
#include "nccl_gin.h"
#include "gin/gin_host_proxy.h"

#include <string.h>
#include <errno.h>
#include <mutex>

typedef ncclGin_t* getNcclGin_t(void* ginPluginLib);

extern getNcclGin_t getNcclGin_v13;
extern getNcclGin_t getNcclGin_v14;
extern getNcclGin_t getNcclGin_v15;
extern getNcclGin_t getNcclGin_v16;
NCCL_PARAM(GinPluginRefCount, "GIN_PLUGIN_REF_COUNT", 0);
#define NCCL_GIN_VERSION_COUNT 4
int ncclGinVersion[NCCL_GIN_VERSION_COUNT] = {16, 15, 14, 13};
getNcclGin_t* getNcclGin[NCCL_GIN_VERSION_COUNT] = {getNcclGin_v16, getNcclGin_v15, getNcclGin_v14, getNcclGin_v13};

#define NCCL_GIN_NUM_RESERVED_PLUGINS 3
#define NCCL_GIN_NUM_INTERNAL_PLUGINS 2

typedef enum ncclGinPluginState {
  ncclGinPluginStateDisabled = -2,       // Plugin library failed to initialize
  ncclGinPluginStateLoadFailed = -1,       // Plugin library failed to load
  ncclGinPluginStateLoadReady = 0,        // Plugin library is ready to be loaded
  ncclGinPluginStateInitReady = 1,        // Plugin library is loaded and ready to be initialized
  ncclGinPluginStateEnabled = 2,        // Plugin library is loaded and initialized
} ncclGinPluginState_t;

#define MAX_STR_LEN 255
typedef struct ginPluginLib {
  char name[MAX_STR_LEN];                       // Name of the plugin library
  void* dlHandle;                               // Handle to the plugin library
  ncclGin_t* ncclGin;                           // Pointer to the plugin structure
  int version;                                  // Version of the plugin
  ncclGinPluginState_t state;                   // State of the plugin
  int refCount;                                 // Reference count
  int physDevs;                                 // Number of physical devices
} ginPluginLib_t;

static int pluginCount = 0;
static ginPluginLib_t pluginLibs[NCCL_GIN_MAX_PLUGINS] = {0};
static std::mutex pluginMutex;
static std::once_flag initPluginLibsOnceFlag;

static ncclResult_t ncclGinPluginUnload(ginPluginLib_t* pluginLib) {
  if (pluginLib->dlHandle && pluginLib->refCount == 0) {
    INFO(NCCL_DESTROY | NCCL_NET, "GIN/Plugin: Unloading plugin %s", pluginLib->name);
    NCCLCHECK(ncclClosePluginLib(pluginLib->dlHandle, ncclPluginTypeGin));

    // Reset fields but preserve name, to be reused when reloading
    pluginLib->dlHandle = NULL;
    pluginLib->ncclGin = NULL;
    pluginLib->state = ncclGinPluginStateLoadReady;
    pluginLib->refCount = 0;
    pluginLib->physDevs = 0;
  }
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginLoad(ginPluginLib_t* pluginLib) {
  // Entries borrowed from RMA/NET may already have a handle;
  // after unload, reopen the same library by its saved name/path.
  if (pluginLib->dlHandle == NULL) {
    pluginLib->dlHandle = ncclOpenGinPluginLib(pluginLib->name);
    if (pluginLib->dlHandle == nullptr) goto fail;
  }

  // load gin
  for (int i = 0; i < NCCL_GIN_VERSION_COUNT; i++) {
    pluginLib->version = ncclGinVersion[i];
    pluginLib->ncclGin = getNcclGin[i](pluginLib->dlHandle);
    if (pluginLib->ncclGin) break;
  }

  if (pluginLib->ncclGin == nullptr) goto fail;

  pluginLib->state = ncclGinPluginStateInitReady;
  INFO(NCCL_INIT | NCCL_NET, "GIN/Plugin: Successfully loaded external plugin %s",
       (ncclPluginLibPaths[ncclPluginTypeGin] ? ncclPluginLibPaths[ncclPluginTypeGin] : pluginLib->name));
exit:
  return ncclSuccess;
fail:
  if (pluginLib->dlHandle) {
    NCCLCHECK(ncclClosePluginLib(pluginLib->dlHandle, ncclPluginTypeGin));
  }
  pluginLib->dlHandle = nullptr;
  pluginLib->ncclGin = nullptr;
  pluginLib->version = 0;
  pluginLib->state = ncclGinPluginStateLoadFailed;
  goto exit;
}

static ncclResult_t ncclGinPluginInit(struct ncclComm* comm, ginPluginLib_t* pluginLib, void** outContext) {
  int ndev;
  bool ginInitCompleted = false;
  // Init must be called for each new comm to set the right context
  *outContext = NULL;
  if (pluginLib->state >= ncclGinPluginStateInitReady && pluginLib->ncclGin) {
    if (!pluginLib->ncclGin->init ||
        pluginLib->ncclGin->init(outContext, comm->commHash, ncclDebugLog) != ncclSuccess) {
      pluginLib->state = ncclGinPluginStateDisabled;
    } else {
      ginInitCompleted = true;
    }
  }
  if (pluginLib->state == ncclGinPluginStateInitReady && pluginLib->ncclGin) {
    if (pluginLib->ncclGin->devices(&ndev) != ncclSuccess || ndev <= 0) {
      if (ginInitCompleted) {
        pluginLib->ncclGin->finalize(*outContext);
        *outContext = NULL;
      }
      pluginLib->state = ncclGinPluginStateDisabled;
    } else {
      pluginLib->physDevs = ndev;
      pluginLib->state = ncclGinPluginStateEnabled;
    }
  }
  return ncclSuccess;
}

static ncclResult_t ncclGinPluginAssignToComm(struct ncclComm* comm, int pluginIndex, void* ginContext,
                                              bool* isAssigned) {
  *isAssigned = false;
  pluginLibs[pluginIndex].refCount++;

  if (pluginLibs[pluginIndex].state >= ncclGinPluginStateEnabled) {
    ncclGin_t* gin = pluginLibs[pluginIndex].ncclGin;
    ncclNetProperties_t props;
    NCCLCHECK(gin->getProperties(0, &props));

    int64_t ginType = ncclParamGinType();
    bool isExternal = pluginIndex < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS);

    if (ginType != -1 && props.netDeviceType != ginType) {
      INFO(NCCL_INIT | NCCL_NET, "GIN/Plugin: Skipping plugin %s index %d type %d: NCCL_GIN_TYPE=%ld requested",
           gin->name, pluginIndex, props.netDeviceType, ginType);
      return ncclSuccess;
    }

    for (int idx = 0; idx < pluginIndex; idx++) {
      if (pluginLibs[idx].state >= ncclGinPluginStateInitReady) {
        ncclNetProperties_t prev_props;
        ncclGin_t* prev_gin = pluginLibs[idx].ncclGin;
        NCCLCHECK(prev_gin->getProperties(0, &prev_props));
        if (props.netDeviceType == prev_props.netDeviceType) {
          INFO(NCCL_INIT | NCCL_NET,
               "GIN/Plugin: Skipping plugin %s index %d type %d, GIN type previously assigned plugin %s index %d",
               gin->name, pluginIndex, props.netDeviceType, prev_gin->name, idx);
          return ncclSuccess;
        }
      }
    }

    if (isExternal && props.netDeviceType == NCCL_NET_DEVICE_GIN_PROXY) {
      INFO(NCCL_INIT | NCCL_NET,
           "GIN/Plugin: Skipping external proxy plugin %s index %d; using NCCL GIN proxy over RMA backend %s",
           gin->name, pluginIndex,
           (comm->rmaState.rmaProxyState.ncclRma ? comm->rmaState.rmaProxyState.ncclRma->name : "none"));
      return ncclSuccess;
    }

    // NOTE: The following cast is valid because ncclGinType_t variant values
    // should match NCCL_NET_DEVICE_GIN_* values from `enum ncclNetDeviceType`.
    ncclGinType_t backendType = static_cast<ncclGinType_t>(props.netDeviceType);
    struct ncclGinState* ginState = &comm->ginState;
    if (ginState->numActiveBackends >= NCCL_GIN_MAX_ACTIVE_BACKENDS) {
      WARN("GIN/Plugin: Max active backends reached, skipping plugin %s type %d", gin->name, props.netDeviceType);
      return ncclSuccess;
    }

    struct ncclGinBackendState* backend = &ginState->backends[ginState->numActiveBackends++];
    backend->ginType = backendType;
    backend->ncclGin = gin;
    backend->ginInstance = ginContext;
    backend->pluginIndex = pluginIndex;
    ginState->supported = true;

    ncclGinProperties_t ginProperties;
    memset(&ginProperties, 0, sizeof(ginProperties));
    NCCLCHECK(gin->getGinProperties(&ginProperties));
    backend->supportsStrongSignals = ginProperties.supportsStrongSignals;
    backend->supportsVASignals = ginProperties.supportsVASignals;
    backend->barrierOptions = ginProperties.barrierOptions;
  }
  *isAssigned = true;
  return ncclSuccess;
}

static void initPluginLibsOnceFunc() {
  char* ginPluginName = nullptr;
  const char* defaultGinPlugin = "libnccl-gin.so";
  const char* envGinPlugin = nullptr;
  char* envGinPluginList = nullptr;
  char* savePtr = nullptr;
  int pluginCounter = 0;

  memset(pluginLibs, 0, NCCL_GIN_MAX_PLUGINS * sizeof(ginPluginLib_t));
  envGinPlugin = ncclGetEnv("NCCL_GIN_PLUGIN");
  if (envGinPlugin) {
    INFO(NCCL_ENV | NCCL_NET, "NCCL_GIN_PLUGIN set by environment to %s", envGinPlugin);
    if (strcasecmp(envGinPlugin, "none") == 0) envGinPlugin = "";
    envGinPluginList = strdup(envGinPlugin);
    // Iterate over list until the list is empty
    ginPluginName = strtok_r(envGinPluginList, ",", &savePtr);
    while (ginPluginName) {
      // So, we can have at most( NCCL_GIN_MAX_PLUGINS - (NCCL_GIN_NUM_RESERVED_PLUGINS)) in the NCCL_GIN_PLUGIN list

      if (pluginCounter >= (NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_RESERVED_PLUGINS)) {
        INFO(NCCL_NET | NCCL_ENV, "NCCL_GIN_PLUGIN list contains more than %d plugins, ignoring the rest",
             (NCCL_GIN_MAX_PLUGINS - NCCL_GIN_NUM_RESERVED_PLUGINS));
        break;
      }
      // need to leave space for the name + "\n"
      if ((strlen(ginPluginName) + 1) <= MAX_STR_LEN) {
        pluginLibs[pluginCounter].state = ncclGinPluginStateLoadReady;
        pluginLibs[pluginCounter].refCount = ncclParamGinPluginRefCount();
        strcpy(pluginLibs[pluginCounter].name, ginPluginName);
        pluginCounter++;
      } else {
        INFO(NCCL_NET | NCCL_ENV,
             "NCCL_GIN_PLUGIN list contains a plugin name %s longer than %d characters, ignoring it.", ginPluginName,
             MAX_STR_LEN);
      }
      ginPluginName = strtok_r(nullptr, ",", &savePtr);
    }
    free(envGinPluginList);
  } else {
    // Add default gin plugin
    pluginLibs[pluginCounter].state = ncclGinPluginStateLoadReady;
    pluginLibs[pluginCounter].refCount = ncclParamGinPluginRefCount();
    strcpy(pluginLibs[pluginCounter++].name, defaultGinPlugin);
  }

  // Also check if the NET plugin has GIN support
  if ((pluginLibs[pluginCounter].dlHandle = ncclGetNetPluginLib(ncclPluginTypeGin)) != NULL) {
    pluginLibs[pluginCounter].state = ncclGinPluginStateLoadReady;
    strcpy(pluginLibs[pluginCounter++].name, ncclGetPluginLibName(ncclPluginTypeGin));
  }

  // Add internal ib plugin
  pluginLibs[pluginCounter].ncclGin = &ncclGinIbGdaki;
  pluginLibs[pluginCounter].state = ncclGinPluginStateInitReady;
  pluginLibs[pluginCounter].version = ncclGinVersion[0];
  pluginCounter++;
  // Add gin proxy as fallback
  pluginLibs[pluginCounter].ncclGin = &ncclGinProxy;
  pluginLibs[pluginCounter].state = ncclGinPluginStateInitReady;
  pluginLibs[pluginCounter].version = ncclGinProxyVersion;
  pluginCounter++;
  pluginCount = pluginCounter;
}

static ncclResult_t ncclGinPluginFinalize(struct ncclComm* comm, int pluginIndex, void* ginContext) {
  if (pluginLibs[pluginIndex].ncclGin && pluginLibs[pluginIndex].state == ncclGinPluginStateEnabled) {
    NCCLCHECK(pluginLibs[pluginIndex].ncclGin->finalize(ginContext));
  }
  pluginLibs[pluginIndex].refCount--;
  if (pluginIndex < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS)) {
    NCCLCHECK(ncclGinPluginUnload(&pluginLibs[pluginIndex]));
  }
  return ncclSuccess;
}

ncclResult_t ncclGinInit(struct ncclComm* comm) {
  if (comm->compCap < 70) {
    /* GIN only supported for Volta and later */
    INFO(NCCL_INIT, "Compute Capability (%d) is not sufficient to enable GIN.  Require Volta (70) or newer.",
         comm->compCap);
    return ncclSuccess;
  }

  bool initialized = false;
  std::call_once(initPluginLibsOnceFlag, initPluginLibsOnceFunc);
  std::lock_guard<std::mutex> lock(pluginMutex);
  for (int pluginIndex = 0; pluginIndex < pluginCount; pluginIndex++) {
    if (pluginIndex < (pluginCount - NCCL_GIN_NUM_INTERNAL_PLUGINS) &&
        pluginLibs[pluginIndex].state == ncclGinPluginStateLoadReady) {
      NCCLCHECK(ncclGinPluginLoad(&pluginLibs[pluginIndex]));
    }
    if (pluginLibs[pluginIndex].state >= ncclGinPluginStateInitReady) {
      // plugin init must be done by all comms to setup the context, therefore we use ">="
      void* ginContext = NULL;
      NCCLCHECK(ncclGinPluginInit(comm, &pluginLibs[pluginIndex], &ginContext));
      if (pluginLibs[pluginIndex].state == ncclGinPluginStateEnabled) {
        bool isAssigned = false;
        NCCLCHECK(ncclGinPluginAssignToComm(comm, pluginIndex, ginContext, &isAssigned));
        if (!isAssigned) {
          NCCLCHECK(ncclGinPluginFinalize(comm, pluginIndex, ginContext));
        } else {
          initialized = true;
        }
      }
    }
  }

  if (!initialized) INFO(NCCL_INIT | NCCL_NET, "GIN/Plugin: Failed to initialize any GIN plugin");
  return ncclSuccess;
}

ncclResult_t ncclGinInitFromParent(struct ncclComm* comm, struct ncclComm* parent) {
  struct ncclGinState* ginState = &comm->ginState;
  struct ncclGinState* parentState = &parent->ginState;
  ginState->supported = parentState->supported;
  ginState->numActiveBackends = parentState->numActiveBackends;
  for (int i = 0; i < parentState->numActiveBackends; i++) {
    ginState->backends[i] = parentState->backends[i];
    ginState->backends[i].ginCommCount = 0;
    memset(ginState->backends[i].ginComms, 0, sizeof(ginState->backends[i].ginComms));
  }
  return ncclSuccess;
}

ncclResult_t ncclGinFinalize(struct ncclComm* comm) {
  std::lock_guard<std::mutex> lock(pluginMutex);
  struct ncclGinState* ginState = &comm->ginState;
  for (int t = 0; t < ginState->numActiveBackends; t++) {
    NCCLCHECK(ncclGinPluginFinalize(comm, ginState->backends[t].pluginIndex, ginState->backends[t].ginInstance));
  }
  return ncclSuccess;
}

ncclResult_t ncclGinGetDevCount(int pluginIndex, int* nPhysDevs, int* nVirtDevs) {
  if (pluginLibs[pluginIndex].state != ncclGinPluginStateEnabled || pluginLibs[pluginIndex].physDevs == 0) goto fail;
  // lock not needed as it's called within a lock already in ncclTopoGetSystem
  *nPhysDevs = pluginLibs[pluginIndex].physDevs;
  return ncclSuccess;
fail:
  WARN("trying to access the number of devices of an uninitialized ginPlugin[%d]", pluginIndex);
  return ncclInternalError;
}

static int ncclGetBackendPriority(struct ncclGinBackendState* backend) {
  // Current priority is GDAKI > Proxy > GPI.
  // Lower number higher priority
  switch (backend->ginType) {
  case NCCL_GIN_TYPE_GDAKI:
    return 0;
  case NCCL_GIN_TYPE_PROXY:
    return 1;
  case NCCL_GIN_TYPE_EFA_GDA:
  case NCCL_GIN_TYPE_GPI:
    return 2;
  case NCCL_GIN_TYPE_MRC_GDA:
    return 3;
  default:
    return INT_MAX;
  }
}

static int ncclCompareBackendPriority(const void* a, const void* b) {
  struct ncclGinBackendState* backend_a = (struct ncclGinBackendState*)a;
  struct ncclGinBackendState* backend_b = (struct ncclGinBackendState*)b;

  int priority_a = ncclGetBackendPriority(backend_a);
  int priority_b = ncclGetBackendPriority(backend_b);

  if (priority_a < priority_b) {
    return -1;
  }
  if (priority_a > priority_b) {
    return 1;
  }
  return 0;
}

ncclResult_t ncclGinSetDefaultBackend(struct ncclComm* comm, uint64_t globalBitMask) {
  struct ncclGinState* ginState = &comm->ginState;
  int initialNumActiveBackends = ginState->numActiveBackends;
  int currentNumActiveBackends = 0;
  std::lock_guard<std::mutex> lock(pluginMutex);

  // Close ALL non-global backends and compact the array
  for (int i = 0; i < initialNumActiveBackends; i++) {
    struct ncclGinBackendState* backend = &ginState->backends[i];
    if (!(BIT(backend->ginType) & globalBitMask)) {
      WARN("GIN backend type %d not supported on all ranks, removing from active backends", backend->ginType);
      NCCLCHECK(ncclGinPluginFinalize(comm, backend->pluginIndex, backend->ginInstance));
    } else {
      ginState->backends[currentNumActiveBackends++] = *backend;
    }
  }
  ginState->numActiveBackends = currentNumActiveBackends;
  ginState->supported = currentNumActiveBackends > 0;

  qsort(ginState->backends, ginState->numActiveBackends, sizeof(struct ncclGinBackendState),
        ncclCompareBackendPriority);
  return ncclSuccess;
}
