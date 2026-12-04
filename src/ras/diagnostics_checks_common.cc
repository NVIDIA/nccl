/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <mutex>

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "compiler.h"
#include "diagnostics_checks_common.h"
#include "../diagnostics.h"
#include "graph/topo.h"
#include "ras_internal.h"
#include "transport.h"
#include "transport/net_ib/common.h"

void rasDiagnosticsCommSnapshotInit(struct rasDiagnosticsCommSnapshot* snapshot, const struct ncclComm* comm) {
  snapshot->rank.commId.commHash = comm->commHash;
  snapshot->rank.commId.hostHash = comm->peerInfo[0].hostHash;
  snapshot->rank.commId.pidHash = comm->peerInfo[0].pidHash;
  snapshot->rank.commRank = comm->rank;
  snapshot->rank.commNRanks = comm->nRanks;
  snapshot->cudaDev = comm->cudaDev;
  snapshot->nvmlDev = comm->nvmlDev;
  snapshot->busId = comm->busId;
  snapshot->localRank = comm->localRank;
  snapshot->localRanks = comm->localRanks;
  snapshot->hostHash = comm->peerInfo[comm->rank].hostHash;
  const char* netPlugin = comm->ncclNet != nullptr ? comm->ncclNet->name : nullptr;
  snprintf(snapshot->netPlugin, sizeof(snapshot->netPlugin), "%s", netPlugin != nullptr ? netPlugin : "");
  snapshot->netIbVerbs = ncclDiagNetIsIbPlugin(netPlugin);
  snapshot->netMergeByRail = false;
  snapshot->netProps = nullptr;
  snapshot->nNetProps = 0;
}

int rasDiagnosticsCommIdCompare(const struct rasCommId* id1, const struct rasCommId* id2) {
  if (id1->commHash != id2->commHash) return (id1->commHash < id2->commHash ? -1 : 1);
  if (id1->hostHash != id2->hostHash) return (id1->hostHash < id2->hostHash ? -1 : 1);
  return (id1->pidHash < id2->pidHash ? -1 : (id1->pidHash > id2->pidHash ? 1 : 0));
}

bool rasDiagnosticsCommMatchesContext(const struct rasDiagnosticsContext* ctx, const struct ncclComm* comm) {
  struct rasCommId commId;

  if (!ctx->hasCommFilter) return true;
  commId.commHash = comm->commHash;
  commId.hostHash = comm->peerInfo[0].hostHash;
  commId.pidHash = comm->peerInfo[0].pidHash;
  return rasDiagnosticsCommIdCompare(&commId, &ctx->commFilter) == 0;
}

size_t rasDiagnosticsLocalRecordStride(size_t checkDataSize) {
  const size_t align = alignof(struct rasDiagnosticsRankHeader);
  size_t recordSize = sizeof(struct rasDiagnosticsRankHeader) + checkDataSize;

  return ((recordSize + align - 1) / align) * align;
}

static ncclResult_t rasDiagnosticsFillLocalRecord(char* record, const struct rasDiagnosticsCommSnapshot* snapshot,
                                                  rasDiagnosticsFillLocalDataFn fillCheckData,
                                                  rasDiagnosticsScope scope) {
  struct rasDiagnosticsRankHeader header = snapshot->rank;

  // The host and the GPU or process in place of the communicator's, so that each of its communicators gives the same.
  if (scope != RAS_DIAG_SCOPE_COMM) {
    header.commId.hostHash = getHostHash();
    header.commId.pidHash = scope == RAS_DIAG_SCOPE_DEVICE ? (uint64_t)snapshot->busId : getPidHash();
  }
  memcpy(record, &header, sizeof(header));

  NCCLCHECK(fillCheckData(snapshot, record + sizeof(struct rasDiagnosticsRankHeader)));
  return ncclSuccess;
}

// The plugin reports the speed a port had when it was opened. The built-in IB plugin also tracks the
// current speed, so use that where it is available.
void rasDiagnosticsNetApplyLiveSpeed(struct ncclTopoNetPropertiesSnapshot* netProps, int nNetProps) {
  for (int d = 0; d < nNetProps; d++) {
    struct ncclTopoNetPropertiesSnapshot* props = netProps + d;
    const int ibDev = props->vProps.ndevs == 1 ? props->vProps.devs[0] : -1;
    if (!props->propertiesValid || ibDev < 0 || ibDev >= ncclNIbDevs) continue;
    const uint64_t speed = COMPILER_ATOMIC_LOAD(&ncclIbDevs[ibDev].currSpeed, std::memory_order_relaxed);
    if (speed > 0 && speed <= (uint64_t)INT_MAX) props->speed = (int)speed;
  }
}

// The merge policy NCCL applied when it built the topology of this communicator.
static bool rasDiagnosticsNetMergesByRail(struct ncclComm* comm) {
  int mergePolicy = NCCL_NET_MERGE_POLICY_ALL;
  if (comm->topo == nullptr || comm->topo->nodes[CPU].count == 0) return false;
  NOWARN(ncclTopoGetMergePolicy(&mergePolicy, comm->minCompCap, comm->topo->nodes[CPU].nodes[0].cpu.arch), NCCL_ENV);
  return mergePolicy == NCCL_NET_MERGE_POLICY_RAIL;
}

ncclResult_t rasDiagnosticsGetNetPropertiesSnapshot(struct ncclComm* comm, bool requireCommInitialized,
                                                    struct ncclTopoNetPropertiesSnapshot** snapshots, int* nSnapshots) {
  if (comm == nullptr || snapshots == nullptr || nSnapshots == nullptr) {
    WARN("invalid arguments for network properties snapshot");
    return ncclInvalidArgument;
  }
  *snapshots = nullptr;
  *nSnapshots = 0;

  if (requireCommInitialized) {
    ncclResult_t initState = COMPILER_ATOMIC_LOAD(&comm->initState, std::memory_order_acquire);
    if (initState != ncclSuccess) return initState;
  }
  ncclNet_t* net = comm->ncclNet;
  if (net == nullptr) return ncclSuccess;
  if (net->devices == nullptr || net->getProperties == nullptr) {
    WARN("network plugin has invalid properties callbacks");
    return ncclInvalidArgument;
  }
  return ncclTopoGetPluginPropertiesSnapshot(net->devices, net->getProperties, snapshots, nSnapshots);
}

ncclResult_t rasDiagnosticsCollectCommSnapshots(const struct rasDiagnosticsContext* ctx, bool collectNetDevices,
                                                struct rasDiagnosticsCommSnapshot** snapshots, int* nSnapshots) {
  ncclUniquePtr<struct rasDiagnosticsCommSnapshot> result;

  *snapshots = nullptr;
  *nSnapshots = 0;
  std::lock_guard<std::mutex> lock(ncclCommsMutex);
  for (int i = 0; i < nNcclComms; i++) {
    struct ncclComm* comm = ncclComms[i];
    if (comm != nullptr && rasDiagnosticsCommMatchesContext(ctx, comm)) (*nSnapshots)++;
  }
  if (*nSnapshots == 0) return ncclSuccess;
  NCCLCHECK(ncclCalloc(result, *nSnapshots));
  for (int i = 0, j = 0; i < nNcclComms && j < *nSnapshots; i++) {
    struct ncclComm* comm = ncclComms[i];
    if (comm != nullptr && rasDiagnosticsCommMatchesContext(ctx, comm)) {
      struct rasDiagnosticsCommSnapshot* snapshot = result.get() + j++;
      rasDiagnosticsCommSnapshotInit(snapshot, comm);
      // Comm-scoped checks run during initialization; external requests require it to finish.
      if (collectNetDevices && snapshot->netIbVerbs) {
        (void)rasDiagnosticsGetNetPropertiesSnapshot(comm, /*requireCommInitialized=*/!ctx->hasCommFilter,
                                                     &snapshot->netProps, &snapshot->nNetProps);
        if (comm->ncclNet == &ncclNetIb) rasDiagnosticsNetApplyLiveSpeed(snapshot->netProps, snapshot->nNetProps);
        if (snapshot->nNetProps > 0) snapshot->netMergeByRail = rasDiagnosticsNetMergesByRail(comm);
      }
    }
  }
  *snapshots = result.release();
  return ncclSuccess;
}

void rasDiagnosticsFreeCommSnapshots(struct rasDiagnosticsCommSnapshot* snapshots, int nSnapshots) {
  if (snapshots == nullptr) return;
  for (int i = 0; i < nSnapshots; i++) {
    free(snapshots[i].netProps);
  }
  free(snapshots);
}

// A GPU or process is named by its rank in the first of its communicators in this order: the largest (normally the one
// over the whole job, whose ranks users know), then by hash and rank, whatever order they were created in.
int rasDiagnosticsRankHintOrder(const struct rasDiagnosticsRankHeader* a, const struct rasDiagnosticsRankHeader* b) {
  if (a->commNRanks != b->commNRanks) return a->commNRanks > b->commNRanks ? -1 : 1;
  if (a->commId.commHash != b->commId.commHash) return a->commId.commHash < b->commId.commHash ? -1 : 1;
  if (a->commRank != b->commRank) return a->commRank < b->commRank ? -1 : 1;
  if (a->commId.hostHash != b->commId.hostHash) return a->commId.hostHash < b->commId.hostHash ? -1 : 1;
  return a->commId.pidHash < b->commId.pidHash ? -1 : (a->commId.pidHash > b->commId.pidHash ? 1 : 0);
}

// Snapshots taken without net devices own no memory, so they can be copied over each other.
static int rasDiagnosticsReduceSnapshots(struct rasDiagnosticsCommSnapshot* snapshots, int nSnapshots,
                                         rasDiagnosticsScope scope) {
  int nKept = 0;

  for (int i = 0; i < nSnapshots; i++) {
    int k = 0;
    while (k < nKept && scope == RAS_DIAG_SCOPE_DEVICE && snapshots[k].busId != snapshots[i].busId) k++;
    if (k == nKept) snapshots[nKept++] = snapshots[i];
    else if (rasDiagnosticsRankHintOrder(&snapshots[i].rank, &snapshots[k].rank) < 0) snapshots[k] = snapshots[i];
  }
  return nKept;
}

ncclResult_t rasDiagnosticsCollectLocalRecords(const struct rasDiagnosticsContext* ctx, size_t checkDataSize,
                                               rasDiagnosticsFillLocalDataFn fillCheckData,
                                               struct rasDiagnosticsLocalData* data, rasDiagnosticsScope scope) {
  ncclResult_t ret = ncclSuccess;
  struct rasDiagnosticsCommSnapshot* snapshotData = nullptr;
  ncclUniquePtr<char> records;
  size_t recordStride;
  int nSnapshots = 0, nRecords;
  size_t nBytes;

  if (data == nullptr) {
    WARN("RAS diagnostics check local data output is null");
    return ncclInternalError;
  }
  memset(data, 0, sizeof(*data));

  if (ctx == nullptr) {
    WARN("RAS diagnostics check local collection requested with null context");
    return ncclInternalError;
  }
  if (fillCheckData == nullptr || checkDataSize > (size_t)INT_MAX - sizeof(struct rasDiagnosticsRankHeader)) {
    WARN("RAS diagnostics check local data size %zu is invalid", checkDataSize);
    return ncclInternalError;
  }

  recordStride = rasDiagnosticsLocalRecordStride(checkDataSize);
  if (recordStride > (size_t)INT_MAX) {
    WARN("RAS diagnostics check local record stride %zu is invalid", recordStride);
    return ncclInternalError;
  }

  NCCLCHECK(rasDiagnosticsCollectCommSnapshots(ctx, /*collectNetDevices=*/false, &snapshotData, &nSnapshots));
  if (nSnapshots == 0) return ncclSuccess;
  nRecords = scope == RAS_DIAG_SCOPE_COMM ? nSnapshots : rasDiagnosticsReduceSnapshots(snapshotData, nSnapshots, scope);
  if ((size_t)nRecords > (size_t)INT_MAX / recordStride) {
    WARN("RAS diagnostics check local data too large");
    ret = ncclInternalError;
    goto exit;
  }

  nBytes = (size_t)nRecords * recordStride;
  NCCLCHECKGOTO(ncclCalloc(records, nBytes), ret, exit);

  // Check-specific probes consume snapshots after releasing ncclCommsMutex.
  for (int recordIdx = 0; recordIdx < nRecords; recordIdx++) {
    NCCLCHECKGOTO(rasDiagnosticsFillLocalRecord(records.get() + recordIdx * recordStride, snapshotData + recordIdx,
                                                fillCheckData, scope),
                  ret, exit);
  }

  data->records = records.release();
  data->recordsBytes = (int)nBytes;
  data->recordStride = (int)recordStride;
  data->nRecords = nRecords;
exit:
  rasDiagnosticsFreeCommSnapshots(snapshotData, nSnapshots);
  return ret;
}

const struct rasDiagnosticsRankHeader* rasDiagnosticsRankHeaderFromRecord(const char* record) {
  return (const struct rasDiagnosticsRankHeader*)record;
}

// Orders records by comm, then rank; depends only on the rank header, so all checks share it.
int rasDiagnosticsRankHeaderCompare(const void* p1, const void* p2) {
  const struct rasDiagnosticsRankHeader* r1 = (const struct rasDiagnosticsRankHeader*)p1;
  const struct rasDiagnosticsRankHeader* r2 = (const struct rasDiagnosticsRankHeader*)p2;
  int cmp = rasDiagnosticsCommIdCompare(&r1->commId, &r2->commId);

  if (cmp != 0) return cmp;
  return (r1->commRank < r2->commRank ? -1 : (r1->commRank > r2->commRank ? 1 : 0));
}

void rasDiagnosticsFormatRankSet(char* buf, size_t bufLen, const int* ranks, int nStored, int nTotal) {
  int show = nStored < RAS_DIAG_RANK_SET_MAX ? nStored : RAS_DIAG_RANK_SET_MAX;
  int pos = snprintf(buf, bufLen, "{");

  for (int i = 0; i < show && pos > 0 && (size_t)pos < bufLen; i++) {
    pos += snprintf(buf + pos, bufLen - pos, "%s%d", i == 0 ? "" : ",", ranks[i]);
  }
  if (pos > 0 && (size_t)pos < bufLen) {
    if (nTotal > show) snprintf(buf + pos, bufLen - pos, ",...} (N=%d)", nTotal);
    else snprintf(buf + pos, bufLen - pos, "}");
  }
}

ncclResult_t rasDiagnosticsReport(const struct rasDiagnosticsReporter* reporter, const char* tag, const char* fmt,
                                  ...) {
  char line[1024];
  int pos = snprintf(line, sizeof(line), "%s", tag);
  if (pos < 0 || (size_t)pos >= sizeof(line)) {
    WARN("RAS diagnostics report formatting failed");
    return ncclInternalError;
  }

  va_list args;
  va_start(args, fmt);
  vsnprintf(line + pos, sizeof(line) - (size_t)pos, fmt, args);
  va_end(args);
  return reporter->emit(reporter->target, line);
}

ncclResult_t rasDiagnosticsReportIncomplete(const struct rasDiagnosticsReporter* reporter, const char* checkName,
                                            const struct rasDiagnosticsRankHeader* rank, int gatheredRanks) {
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "%s: diagnostics incomplete, gathered %d/%d ranks in comm 0x%lx/0x%lx/0x%lx", checkName,
                              gatheredRanks, rank->commNRanks, rank->commId.commHash, rank->commId.hostHash,
                              rank->commId.pidHash);
}

ncclResult_t rasDiagnosticsReportTopologyNotReady(const struct rasDiagnosticsReporter* reporter, const char* checkName,
                                                  const struct rasDiagnosticsRankHeader* rank, int unavailableRanks) {
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "%s: incomplete for comm 0x%lx: topology-dependent data was unavailable for %d of %d "
                              "ranks",
                              checkName, rank->commId.commHash, unavailableRanks, rank->commNRanks);
}
