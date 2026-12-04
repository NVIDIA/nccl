/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_RAS_DIAGNOSTICS_CHECKS_COMMON_H_
#define NCCL_RAS_DIAGNOSTICS_CHECKS_COMMON_H_

#include <stddef.h>

#include "diagnostics.h"

typedef ncclResult_t (*rasDiagnosticsFillLocalDataFn)(const struct rasDiagnosticsCommSnapshot* comm, void* checkData);

// What a check's local data depends on: a collection emits one record per rank of each communicator of the process, one
// per GPU or one per process, whatever communicators the GPU or process is in.
enum rasDiagnosticsScope {
  RAS_DIAG_SCOPE_COMM = 0,
  RAS_DIAG_SCOPE_DEVICE,
  RAS_DIAG_SCOPE_PROCESS,
};

// Severity tags, space-padded so message text aligns across severities.
#define RAS_DIAG_TAG_OK "[OK]   "
#define RAS_DIAG_TAG_INFO "[INFO] "

// Number of individual ranks shown in a mismatch set before it is truncated with a total count.
#define RAS_DIAG_RANK_SET_MAX 8

void rasDiagnosticsCommSnapshotInit(struct rasDiagnosticsCommSnapshot* snapshot, const struct ncclComm* comm);
int rasDiagnosticsCommIdCompare(const struct rasCommId* id1, const struct rasCommId* id2);
bool rasDiagnosticsCommMatchesContext(const struct rasDiagnosticsContext* ctx, const struct ncclComm* comm);
size_t rasDiagnosticsLocalRecordStride(size_t checkDataSize);

// Caller holds ncclCommsMutex and owns *snapshots.
// Only the communicator's post-topology hook may bypass the initialization check.
ncclResult_t rasDiagnosticsGetNetPropertiesSnapshot(struct ncclComm* comm, bool requireCommInitialized,
                                                    struct ncclTopoNetPropertiesSnapshot** snapshots, int* nSnapshots);

ncclResult_t rasDiagnosticsCollectCommSnapshots(const struct rasDiagnosticsContext* ctx, bool collectNetDevices,
                                                struct rasDiagnosticsCommSnapshot** snapshots, int* nSnapshots);
void rasDiagnosticsFreeCommSnapshots(struct rasDiagnosticsCommSnapshot* snapshots, int nSnapshots);
// Replaces the plugin-reported speed with the live one for the built-in IB plugin (comm->ncclNet == &ncclNetIb).
void rasDiagnosticsNetApplyLiveSpeed(struct ncclTopoNetPropertiesSnapshot* netProps, int nNetProps);
ncclResult_t rasDiagnosticsCollectLocalRecords(const struct rasDiagnosticsContext* ctx, size_t checkDataSize,
                                               rasDiagnosticsFillLocalDataFn fillCheckData,
                                               struct rasDiagnosticsLocalData* data,
                                               rasDiagnosticsScope scope = RAS_DIAG_SCOPE_COMM);
const struct rasDiagnosticsRankHeader* rasDiagnosticsRankHeaderFromRecord(const char* record);
int rasDiagnosticsRankHeaderCompare(const void* p1, const void* p2);
int rasDiagnosticsRankHintOrder(const struct rasDiagnosticsRankHeader* a, const struct rasDiagnosticsRankHeader* b);
void rasDiagnosticsFormatRankSet(char* buf, size_t bufLen, const int* ranks, int nStored, int nTotal);
ncclResult_t __attribute__((format(printf, 3, 4))) rasDiagnosticsReport(const struct rasDiagnosticsReporter* reporter,
                                                                        const char* tag, const char* fmt, ...);
ncclResult_t rasDiagnosticsReportIncomplete(const struct rasDiagnosticsReporter* reporter, const char* checkName,
                                            const struct rasDiagnosticsRankHeader* rank, int gatheredRanks);
ncclResult_t rasDiagnosticsReportTopologyNotReady(const struct rasDiagnosticsReporter* reporter, const char* checkName,
                                                  const struct rasDiagnosticsRankHeader* rank, int unavailableRanks);

#endif // NCCL_RAS_DIAGNOSTICS_CHECKS_COMMON_H_
