/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_PROFILER_SHIM_H_
#define NCCL_PROFILER_SHIM_H_

#include "compiler.h"
#include "debug.h"
#include "os.h"

// v1-v7 shims share one adapter function table per ABI version, so stopEvent
// and recordEventState -- which receive only eHandle -- cannot tell which
// plugin an event belongs to. When multiple plugins share the same shim
// version, the shim holds a thread-local pointer set by profilerActivate() in
// profiler.cc before every callback. When only one loaded plugin uses a given
// shim version (the common case), profiler.cc binds a static pointer once at
// load time, avoiding per-call TLS traffic on the hot path. Native v8 needs no
// shim.
//
// Plugins must not call back into NCCL profiler APIs from startEvent,
// stopEvent, or recordEventState: that would switch the pointer mid-call.

#define NCCL_PROFILER_SHIM_BEGIN(VER) \
  static ncclProfiler_t ncclProfiler; \
  typedef ncclProfiler_v##VER##_t ncclProfilerShim_t; \
  static ncclProfilerShim_t* ncclProfiler_v##VER##Single; \
  static thread_local ncclProfilerShim_t* ncclProfiler_v##VER##Active; \
\
  static __attribute__((noinline)) ncclProfilerShim_t* getActiveProfilerTls() { \
    return ncclProfiler_v##VER##Active; \
  } \
\
  static inline ncclProfilerShim_t* getActiveProfiler() { \
    ncclProfilerShim_t* single = COMPILER_ATOMIC_LOAD(&ncclProfiler_v##VER##Single, std::memory_order_acquire); \
    return COMPILER_EXPECT(single != nullptr, 1) ? single : getActiveProfilerTls(); \
  }

#define NCCL_PROFILER_SHIM_CALL(method, ...) \
  do { \
    ncclProfilerShim_t* _p = getActiveProfiler(); \
    if (COMPILER_EXPECT(_p == nullptr, 0)) return ncclSuccess; \
    return _p->method(__VA_ARGS__); \
  } while (0)

#define NCCL_PROFILER_SHIM_END(VER) \
  void setNcclProfiler_v##VER(void* target, bool bindSingle) { \
    if (bindSingle) { \
      COMPILER_ATOMIC_STORE(&ncclProfiler_v##VER##Single, (ncclProfiler_v##VER##_t*)target, \
                            std::memory_order_release); \
    } else { \
      ncclProfiler_v##VER##Active = (ncclProfiler_v##VER##_t*)target; \
    } \
  } \
\
  ncclProfiler_t* getNcclProfiler_v##VER(void* lib, void** target) { \
    ncclProfiler_v##VER##_t* profiler = (ncclProfiler_v##VER##_t*)ncclOsDlsym(lib, "ncclProfiler_v" #VER); \
    *target = profiler; \
    if (profiler) { \
      ncclProfiler.name = profiler->name; \
      ncclProfiler.init = ncclProfiler_init; \
      ncclProfiler.startEvent = ncclProfiler_startEvent; \
      ncclProfiler.stopEvent = ncclProfiler_stopEvent; \
      ncclProfiler.recordEventState = ncclProfiler_recordEventState; \
      ncclProfiler.finalize = ncclProfiler_finalize; \
      INFO(NCCL_INIT, "PROFILER/Plugin: Loaded %s (v" #VER ")", profiler->name); \
      return &ncclProfiler; \
    } \
    return NULL; \
  }

#endif
