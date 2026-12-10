/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <cstddef>
#include <cstring>
#include "comm.h"
#include "compiler.h"
#include "nccl_profiler.h"
#include "plugin/profiler/profiler_v7.h"
#include "checks.h"
#include "os.h"
#include "profiler_shim.h"

// Adapter: the internal interface is v8, which can stamp NCCL timestamps on
// every event. v7 plugins predate that, so this adapter forwards the v8 calls
// to a v7 plugin by dropping the timestamp fields on startEvent, the stop
// descriptor argument on stopEvent, and the config argument on init -- with no
// config to write, the plugin leaves cpuClock at its default of None and keeps
// computing its own timestamps internally, exactly as before.
// Everything else -- including the v7 userTag, kernelVariant/isSymColl and the
// kernel phase sub-event -- is carried through unchanged, since the descriptor
// and state-args unions are identical in v7 and v8 (checked statically below).

static constexpr size_t kV7DescrUnionOff = offsetof(ncclProfilerEventDescr_v7_t, groupApi);
static constexpr size_t kV8DescrUnionOff = offsetof(ncclProfilerEventDescr_v8_t, groupApi);
static_assert(sizeof(ncclProfilerEventDescr_v7_t) - kV7DescrUnionOff ==
              sizeof(ncclProfilerEventDescr_v8_t) - kV8DescrUnionOff,
              "v7/v8 event descriptor union size mismatch");

#define CHECK_V7_V8_DESCR(m) \
  static_assert(offsetof(ncclProfilerEventDescr_v7_t, m) == kV7DescrUnionOff && \
                offsetof(ncclProfilerEventDescr_v8_t, m) == kV8DescrUnionOff && \
                sizeof(((ncclProfilerEventDescr_v7_t*)0)->m) == sizeof(((ncclProfilerEventDescr_v8_t*)0)->m), \
                "v7/v8 event descriptor layout mismatch for " #m)
CHECK_V7_V8_DESCR(groupApi);
CHECK_V7_V8_DESCR(collApi);
CHECK_V7_V8_DESCR(p2pApi);
CHECK_V7_V8_DESCR(kernelLaunch);
CHECK_V7_V8_DESCR(coll);
CHECK_V7_V8_DESCR(p2p);
CHECK_V7_V8_DESCR(proxyOp);
CHECK_V7_V8_DESCR(proxyStep);
CHECK_V7_V8_DESCR(kernelCh);
CHECK_V7_V8_DESCR(netPlugin);
CHECK_V7_V8_DESCR(ceColl);
CHECK_V7_V8_DESCR(ceCollSync);
CHECK_V7_V8_DESCR(ceCollBatch);
CHECK_V7_V8_DESCR(kernelPhase);
#undef CHECK_V7_V8_DESCR

static constexpr size_t kV8StateUnionOff = offsetof(ncclProfilerEventStateArgs_v8_t, proxyStep);
static_assert(sizeof(ncclProfilerEventStateArgs_v8_t) - kV8StateUnionOff == sizeof(ncclProfilerEventStateArgs_v7_t) &&
              offsetof(ncclProfilerEventStateArgs_v8_t, proxyCtrl) == kV8StateUnionOff &&
              offsetof(ncclProfilerEventStateArgs_v8_t, netPlugin) == kV8StateUnionOff &&
              offsetof(ncclProfilerEventStateArgs_v8_t, kernelCh) == kV8StateUnionOff,
              "v7/v8 state args union layout mismatch");

NCCL_PROFILER_SHIM_BEGIN(7)

static ncclResult_t ncclProfiler_startEvent(void* ctx, void** eHandle, ncclProfilerEventDescr_t* eDescr) {
  ncclProfilerShim_t* p = getActiveProfiler();
  if (COMPILER_EXPECT(p == nullptr, 0)) return ncclInternalError;
  // Copy only header + active union member (v8 tsCpu/tsCpuUncertainty dropped).
  ncclProfilerEventDescr_v7_t eDescr_v7;
  eDescr_v7.type = eDescr->type;
  eDescr_v7.parentObj = eDescr->parentObj;
  eDescr_v7.rank = eDescr->rank;

  switch (eDescr->type) {
  case ncclProfileGroup:
  case ncclProfileProxyCtrl:    break;
  case ncclProfileGroupApi:     memcpy(&eDescr_v7.groupApi, &eDescr->groupApi, sizeof(eDescr_v7.groupApi)); break;
  case ncclProfileCollApi:      memcpy(&eDescr_v7.collApi, &eDescr->collApi, sizeof(eDescr_v7.collApi)); break;
  case ncclProfileP2pApi:       memcpy(&eDescr_v7.p2pApi, &eDescr->p2pApi, sizeof(eDescr_v7.p2pApi)); break;
  case ncclProfileKernelLaunch: eDescr_v7.kernelLaunch.stream = eDescr->kernelLaunch.stream; break;
  case ncclProfileColl:         memcpy(&eDescr_v7.coll, &eDescr->coll, sizeof(eDescr_v7.coll)); break;
  case ncclProfileP2p:          memcpy(&eDescr_v7.p2p, &eDescr->p2p, sizeof(eDescr_v7.p2p)); break;
  case ncclProfileProxyOp:      memcpy(&eDescr_v7.proxyOp, &eDescr->proxyOp, sizeof(eDescr_v7.proxyOp)); break;
  case ncclProfileProxyStep:    eDescr_v7.proxyStep.step = eDescr->proxyStep.step; break;
  case ncclProfileKernelCh:     memcpy(&eDescr_v7.kernelCh, &eDescr->kernelCh, sizeof(eDescr_v7.kernelCh)); break;
  case ncclProfileNetPlugin:    memcpy(&eDescr_v7.netPlugin, &eDescr->netPlugin, sizeof(eDescr_v7.netPlugin)); break;
  case ncclProfileCeColl:       memcpy(&eDescr_v7.ceColl, &eDescr->ceColl, sizeof(eDescr_v7.ceColl)); break;
  case ncclProfileCeSync:       memcpy(&eDescr_v7.ceCollSync, &eDescr->ceCollSync, sizeof(eDescr_v7.ceCollSync)); break;
  case ncclProfileCeBatch:      memcpy(&eDescr_v7.ceCollBatch, &eDescr->ceCollBatch, sizeof(eDescr_v7.ceCollBatch)); break;
  case ncclProfileKernelPhase:  memcpy(&eDescr_v7.kernelPhase, &eDescr->kernelPhase, sizeof(eDescr_v7.kernelPhase)); break;
  default:                      return ncclSuccess;
  }

  return p->startEvent(ctx, eHandle, &eDescr_v7);
}

static ncclResult_t ncclProfiler_stopEvent(void* eHandle, ncclProfilerEventDescr_t* eStopDescr) {
  // v7 plugins don't take stop timestamps; drop the stop descriptor.
  (void)eStopDescr;
  NCCL_PROFILER_SHIM_CALL(stopEvent, eHandle);
}

static ncclResult_t ncclProfiler_recordEventState(void* eHandle, ncclProfilerEventState_t eState,
                                                  ncclProfilerEventStateArgs_t* eStateArgs) {
  ncclProfilerShim_t* p = getActiveProfiler();
  if (COMPILER_EXPECT(p == nullptr, 0)) return ncclSuccess;
  ncclProfilerEventStateArgs_v7_t eStateArgs_v7;
  if (COMPILER_EXPECT(eStateArgs != nullptr, 1)) {
    memcpy(&eStateArgs_v7, (const char*)eStateArgs + kV8StateUnionOff, sizeof(eStateArgs_v7));
  } else {
    memset(&eStateArgs_v7, 0, sizeof(eStateArgs_v7));
  }
  return p->recordEventState(eHandle, (ncclProfilerEventState_v7_t)eState, &eStateArgs_v7);
}

static ncclResult_t ncclProfiler_init(void** ctx, uint64_t commId, int* eActivationMask, const char* commName,
                                      int nNodes, int nRanks, int rank, ncclDebugLogger_t logfn,
                                      ncclProfilerConfig_t* config __attribute__((unused))) {
  ncclProfilerShim_t* p = getActiveProfiler();
  if (p == nullptr) return ncclInternalError;
  return p->init(ctx, commId, eActivationMask, commName, nNodes, nRanks, rank, logfn);
}

static ncclResult_t ncclProfiler_finalize(void* context) {
  NCCL_PROFILER_SHIM_CALL(finalize, context);
}

NCCL_PROFILER_SHIM_END(7)
