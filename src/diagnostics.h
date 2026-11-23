/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DIAGNOSTICS_H_
#define NCCL_DIAGNOSTICS_H_

#include "nccl.h"
#include <string.h>

ncclResult_t ncclRunDiagnostics(ncclComm* comm);

inline bool ncclDiagPluginNameMatches(const char* name, const char* plugin) {
  if (name == nullptr) return false;
  const size_t len = strlen(plugin);
  return strncmp(name, plugin, len) == 0 && (name[len] == '\0' || name[len] == '_' || name[len] == ' ');
}

inline bool ncclDiagNetIsIbPlugin(const char* name) {
  static const char* const plugins[] = {"IB", "IBext", "SPCX", "NCCL RDMA Plugin"};
  for (const char* plugin : plugins) {
    if (ncclDiagPluginNameMatches(name, plugin)) return true;
  }
  return false;
}

#if defined(NCCL_OS_LINUX)

// Returns the transport result separately from the readiness vote.
ncclResult_t ncclDiagAllRanksReady(ncclComm* comm, bool* votes, bool localReady, bool* allReady);

// Run one external tool to completion for a diagnostics check. `command` is a tool
// invocation (e.g. "ib_write_bw -d mlx5_0 ..."); it will run with a timeout and get killed afterwards.
// If provided, `outputTruncated` reports whether output exceeded the caller's buffer.
int ncclDiagChildRun(const char* command, int timeoutSec, char* output, int outputSize,
                     bool* outputTruncated = nullptr);

// Same as ncclDiagChildRun, but additionally invokes `onLine` for every output line while the child is
// still running, so callers can react to child milestones (e.g. a server announcing its listen
// socket) before the child exits.
typedef void (*ncclDiagChildLineFn)(const char* line, void* ctx);
int ncclDiagChildRunStream(const char* command, int timeoutSec, char* output, int outputSize,
                           ncclDiagChildLineFn onLine, void* onLineCtx, bool* outputTruncated = nullptr);

#endif // NCCL_OS_LINUX

#endif // NCCL_DIAGNOSTICS_H_
