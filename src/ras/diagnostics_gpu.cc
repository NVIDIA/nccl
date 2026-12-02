/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alloc.h"
#include "checks.h"
#include "cudawrap.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "nvmlwrap.h"
#include "param.h"

// A rank written "host:rank@comm", and a set of RAS_DIAG_RANK_SET_MAX of them with the truncation suffix.
#define RAS_DIAG_RANK_TEXT_LEN (RAS_DIAG_HOST_NAME_LEN + 24)
#define RAS_DIAG_SET_TEXT_LEN (RAS_DIAG_RANK_SET_MAX * (RAS_DIAG_RANK_TEXT_LEN + 1) + 24)

// The gathered records of a check, one per GPU or process, in rank-hint order.
struct rasDiagnosticsScopedRecords {
  const char** byRank; // Points into the gathered data; to be freed.
  int n;
  bool oneComm; // All take their rank from one communicator, so a bare rank cannot be misread.
  char scope[96]; // "8 GPUs on 2 hosts", and the communicator of a scoped request
};

// By host, then GPU or process, then rank hint: the records of one GPU are adjacent, the one to keep first.
static int rasDiagnosticsRecordSubjectCompare(const void* p1, const void* p2) {
  const struct rasDiagnosticsRankHeader* a = rasDiagnosticsRankHeaderFromRecord(*(const char* const*)p1);
  const struct rasDiagnosticsRankHeader* b = rasDiagnosticsRankHeaderFromRecord(*(const char* const*)p2);

  if (a->commId.hostHash != b->commId.hostHash) return a->commId.hostHash < b->commId.hostHash ? -1 : 1;
  if (a->commId.pidHash != b->commId.pidHash) return a->commId.pidHash < b->commId.pidHash ? -1 : 1;
  return rasDiagnosticsRankHintOrder(a, b);
}

static int rasDiagnosticsRecordRankHintCompare(const void* p1, const void* p2) {
  return rasDiagnosticsRankHintOrder(rasDiagnosticsRankHeaderFromRecord(*(const char* const*)p1),
                                     rasDiagnosticsRankHeaderFromRecord(*(const char* const*)p2));
}

// Validates the gathered records and keeps one per GPU or process: each process driving a GPU sends its record.
static ncclResult_t rasDiagnosticsScopedRecordsInit(struct rasDiagnosticsScopedRecords* recs,
                                                    const struct rasDiagnosticsContext* ctx, const char* checkLabel,
                                                    const struct rasDiagnosticsReporter* reporter, const char* data,
                                                    int nData, size_t dataSize, rasDiagnosticsScope scope) {
  const size_t recordStride = rasDiagnosticsLocalRecordStride(dataSize);
  int nRecords, nHosts = 0, pos;

  memset(recs, 0, sizeof(*recs));
  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics %s check received invalid reporter", checkLabel);
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr) {
    WARN("RAS diagnostics %s check received null data with size %d", checkLabel, nData);
    return ncclInternalError;
  }
  if (nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics %s check received malformed data size %d", checkLabel, nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&recs->byRank, nRecords));
  for (int i = 0; i < nRecords; i++) recs->byRank[i] = data + i * recordStride;
  qsort(recs->byRank, nRecords, sizeof(*recs->byRank), rasDiagnosticsRecordSubjectCompare);
  for (int i = 0; i < nRecords; i++) {
    const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(recs->byRank[i]);
    if (recs->n == 0 ||
        rasDiagnosticsRankHeaderFromRecord(recs->byRank[recs->n - 1])->commId.hostHash != rank->commId.hostHash) {
      nHosts++;
    } else if (rasDiagnosticsRankHeaderFromRecord(recs->byRank[recs->n - 1])->commId.pidHash == rank->commId.pidHash) {
      continue;
    }
    recs->byRank[recs->n++] = recs->byRank[i];
  }
  qsort(recs->byRank, recs->n, sizeof(*recs->byRank), rasDiagnosticsRecordRankHintCompare);

  recs->oneComm = true;
  for (int i = 1; i < recs->n; i++) {
    if (rasDiagnosticsRankHeaderFromRecord(recs->byRank[i])->commId.commHash !=
        rasDiagnosticsRankHeaderFromRecord(recs->byRank[0])->commId.commHash)
      recs->oneComm = false;
  }
  pos = snprintf(recs->scope, sizeof(recs->scope), "%d %s on %d host%s", recs->n,
                 scope == RAS_DIAG_SCOPE_DEVICE ? (recs->n == 1 ? "GPU" : "GPUs") :
                                                  (recs->n == 1 ? "process" : "processes"),
                 nHosts, nHosts == 1 ? "" : "s");
  if (ctx->hasCommFilter && pos > 0 && (size_t)pos < sizeof(recs->scope))
    snprintf(recs->scope + pos, sizeof(recs->scope) - pos, " in comm 0x%lx", ctx->commFilter.commHash);
  return ncclSuccess;
}

// The most common value of bytes [offset, offset + size) of the check data among records in rank-hint order: the
// first record that holds it, the value met first on a tie, and how many hold it. *ref is null for no records.
static ncclResult_t rasDiagnosticsMostCommon(const char* const* byRank, int n, size_t offset, size_t size,
                                             const char** ref, int* refCount) {
  const size_t at = sizeof(struct rasDiagnosticsRankHeader) + offset;
  int* first = nullptr; // Per distinct value, in order of appearance: its first record.
  int* count;
  int nValues = 0;

  *ref = nullptr;
  *refCount = 0;
  if (n == 0) return ncclSuccess;
  NCCLCHECK(ncclCalloc(&first, 2 * n));
  count = first + n;
  for (int i = 0; i < n; i++) {
    int v = 0;
    while (v < nValues && memcmp(byRank[i] + at, byRank[first[v]] + at, size) != 0) v++;
    if (v == nValues) first[nValues++] = i;
    count[v]++;
  }
  for (int v = 0; v < nValues; v++) {
    if (count[v] > *refCount) {
      *ref = byRank[first[v]];
      *refCount = count[v];
    }
  }
  free(first);
  return ncclSuccess;
}

static const char* rasDiagnosticsPeerHostName(const struct rasDiagnosticsContext* ctx, uint64_t hostHash) {
  for (int i = 0; i < ctx->nPeers; i++) {
    if (ctx->peers[i].hostHash == hostHash) return ctx->peers[i].hostName;
  }
  return "?";
}

// "1", or "node01:1@1a2b3c4d" when the records take their ranks from several communicators: the host, and the first
// digits of the communicator's hash as "comm 0x..." prints it, as two GPUs of a host can have the same rank in two.
static const char* rasDiagnosticsRankHintText(const struct rasDiagnosticsContext* ctx, bool oneComm,
                                              const struct rasDiagnosticsRankHeader* rank, char* buf, size_t bufLen) {
  if (oneComm) {
    snprintf(buf, bufLen, "%d", rank->commRank);
  } else {
    char hash[17];
    snprintf(hash, sizeof(hash), "%lx", rank->commId.commHash);
    snprintf(buf, bufLen, "%s:%d@%.8s", rasDiagnosticsPeerHostName(ctx, rank->commId.hostHash), rank->commRank, hash);
  }
  return buf;
}

// "{1,5}" as rasDiagnosticsFormatRankSet writes them, or "{node01:1@1a2b3c4d,node02:6@5e6f7a8b}".
static void rasDiagnosticsFormatRankHintSet(const struct rasDiagnosticsContext* ctx, bool oneComm, char* buf,
                                            size_t bufLen, const char* const* records, int nStored, int nTotal) {
  int pos = snprintf(buf, bufLen, "{");

  for (int i = 0; i < nStored && pos > 0 && (size_t)pos < bufLen; i++) {
    char text[RAS_DIAG_RANK_TEXT_LEN];
    pos += snprintf(buf + pos, bufLen - pos, "%s%s", i == 0 ? "" : ",",
                    rasDiagnosticsRankHintText(ctx, oneComm, rasDiagnosticsRankHeaderFromRecord(records[i]), text,
                                               sizeof(text)));
  }
  if (pos > 0 && (size_t)pos < bufLen) {
    if (nTotal > nStored) snprintf(buf + pos, bufLen - pos, ",...} (N=%d)", nTotal);
    else snprintf(buf + pos, bufLen - pos, "}");
  }
}

// "<what> mismatch across <scope>, rank(s) {1,5} differ from rank 0 (<refText>)" for the records whose bytes
// [offset, offset + size) of the check data differ from ref's; nothing if none does.
static ncclResult_t rasDiagnosticsReportMismatch(const struct rasDiagnosticsContext* ctx,
                                                 const struct rasDiagnosticsReporter* reporter,
                                                 const struct rasDiagnosticsScopedRecords* recs, const char* what,
                                                 const char* ref, size_t offset, size_t size, const char* refText) {
  const size_t at = sizeof(struct rasDiagnosticsRankHeader) + offset;
  const struct rasDiagnosticsRankHeader* refRank = rasDiagnosticsRankHeaderFromRecord(ref);
  const char* differ[RAS_DIAG_RANK_SET_MAX];
  char rankSet[RAS_DIAG_SET_TEXT_LEN], refRankText[RAS_DIAG_RANK_TEXT_LEN];
  int nStored = 0, nDiffer = 0;

  for (int i = 0; i < recs->n; i++) {
    if (memcmp(recs->byRank[i] + at, ref + at, size) == 0) continue;
    if (nStored < RAS_DIAG_RANK_SET_MAX) differ[nStored++] = recs->byRank[i];
    nDiffer++;
  }
  if (nDiffer == 0) return ncclSuccess;
  rasDiagnosticsFormatRankHintSet(ctx, recs->oneComm, rankSet, sizeof(rankSet), differ, nStored, nDiffer);
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "%s mismatch across %s, rank(s) %s differ from rank %s (%s)",
                              what, recs->scope, rankSet,
                              rasDiagnosticsRankHintText(ctx, recs->oneComm, refRank, refRankText, sizeof(refRankText)),
                              refText);
}

// *************************************************************************
// GPU model and count consistency check.
// *************************************************************************
#define RAS_DIAG_GPU_MODEL_NAME_LEN NVML_DEVICE_NAME_BUFFER_SIZE
#define RAS_DIAG_GPU_MODEL_UNKNOWN "unknown"

struct rasDiagnosticsGpuModelData {
  uint8_t nGpus;
  char model[RAS_DIAG_GPU_MODEL_NAME_LEN];
};

static ncclResult_t rasDiagnosticsGpuModelFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                        void* checkData) {
  struct rasDiagnosticsGpuModelData* gpuData = (struct rasDiagnosticsGpuModelData*)checkData;

  unsigned int nDev = 0;

  memset(gpuData, 0, sizeof(*gpuData));

  if (ncclNvmlDeviceGetCount(&nDev) == ncclSuccess) gpuData->nGpus = (uint8_t)nDev;
  if (comm->nvmlDev >= 0 && comm->nvmlDev < ncclNvmlDeviceCount) {
    nvmlDevice_t device;
    if (ncclNvmlDeviceGetHandleByIndex((unsigned int)comm->nvmlDev, &device) == ncclSuccess) {
      if (ncclNvmlDeviceGetName(device, gpuData->model, sizeof(gpuData->model)) != ncclSuccess) {
        memset(gpuData->model, 0, sizeof(gpuData->model));
      }
    }
  }

  if (gpuData->model[0] == '\0') snprintf(gpuData->model, sizeof(gpuData->model), "%s", RAS_DIAG_GPU_MODEL_UNKNOWN);
  gpuData->model[sizeof(gpuData->model) - 1] = '\0';
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsGpuModelCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsGpuModelData),
                                              rasDiagnosticsGpuModelFillLocalData, data, RAS_DIAG_SCOPE_DEVICE));
  return ncclSuccess;
}

static const struct rasDiagnosticsGpuModelData* rasDiagnosticsGpuModelDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsGpuModelData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

ncclResult_t rasDiagnosticsGpuModelSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  struct rasDiagnosticsScopedRecords recs;
  const char *countRef, *modelRef;
  const struct rasDiagnosticsGpuModelData *countData, *modelData;
  int nCountRef, nModelRef;

  NCCLCHECK(rasDiagnosticsScopedRecordsInit(&recs, ctx, "GPU model", reporter, data, nData,
                                            sizeof(struct rasDiagnosticsGpuModelData), RAS_DIAG_SCOPE_DEVICE));
  if (recs.n == 0) return ncclSuccess;
  NCCLCHECKGOTO(rasDiagnosticsMostCommon(recs.byRank, recs.n, offsetof(struct rasDiagnosticsGpuModelData, nGpus),
                                         sizeof(countData->nGpus), &countRef, &nCountRef),
                ret, exit);
  NCCLCHECKGOTO(rasDiagnosticsMostCommon(recs.byRank, recs.n, offsetof(struct rasDiagnosticsGpuModelData, model),
                                         sizeof(modelData->model), &modelRef, &nModelRef),
                ret, exit);
  countData = rasDiagnosticsGpuModelDataFromRecord(countRef);
  modelData = rasDiagnosticsGpuModelDataFromRecord(modelRef);

  if (nCountRef == recs.n && nModelRef == recs.n) {
    bool countKnown = countData->nGpus > 0;
    bool modelKnown = strncmp(modelData->model, RAS_DIAG_GPU_MODEL_UNKNOWN, RAS_DIAG_GPU_MODEL_NAME_LEN) != 0;
    if (countKnown && modelKnown) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK,
                                         "GPU inventory: %dx %s per node consistent across %s", countData->nGpus,
                                         modelData->model, recs.scope),
                    ret, exit);
    } else if (countKnown) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "GPU inventory: %d GPUs per node consistent across %s, "
                                         "GPU model unavailable via NVML",
                                         countData->nGpus, recs.scope),
                    ret, exit);
    } else if (modelKnown) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "GPU inventory: %s per node consistent across %s, "
                                         "GPU count unavailable via NVML",
                                         modelData->model, recs.scope),
                    ret, exit);
    } else {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "GPU inventory: unavailable via NVML across %s",
                                         recs.scope),
                    ret, exit);
    }
  } else {
    char count[16];
    snprintf(count, sizeof(count), "%d", countData->nGpus);
    NCCLCHECKGOTO(rasDiagnosticsReportMismatch(ctx, reporter, &recs, "GPU inventory: count", countRef,
                                               offsetof(struct rasDiagnosticsGpuModelData, nGpus),
                                               sizeof(countData->nGpus), count),
                  ret, exit);
    NCCLCHECKGOTO(rasDiagnosticsReportMismatch(ctx, reporter, &recs, "GPU inventory: model", modelRef,
                                               offsetof(struct rasDiagnosticsGpuModelData, model),
                                               sizeof(modelData->model), modelData->model),
                  ret, exit);
  }

exit:
  free(recs.byRank);
  return ret;
}

// *************************************************************************
// Version consistency checks.
// *************************************************************************
static const void* rasDiagnosticsVersionDataFromRecord(const char* record) {
  return record + sizeof(struct rasDiagnosticsRankHeader);
}

// format converts a check-specific value to text and returns whether it was collected successfully.
static ncclResult_t rasDiagnosticsVersionSummarize(const struct rasDiagnosticsContext* ctx,
                                                   const struct rasDiagnosticsReporter* reporter, const char* data,
                                                   int nData, const char* checkLabel, size_t dataSize,
                                                   bool (*format)(const void* data, char* buf, size_t bufLen)) {
  ncclResult_t ret = ncclSuccess;
  struct rasDiagnosticsScopedRecords recs;
  const char* ref;
  char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
  int nRef;
  bool known;

  NCCLCHECK(rasDiagnosticsScopedRecordsInit(&recs, ctx, checkLabel, reporter, data, nData, dataSize,
                                            RAS_DIAG_SCOPE_PROCESS));
  if (recs.n == 0) return ncclSuccess;
  // Version PODs are fully initialized, so their byte representation can be compared directly.
  NCCLCHECKGOTO(rasDiagnosticsMostCommon(recs.byRank, recs.n, 0, dataSize, &ref, &nRef), ret, exit);
  known = format(rasDiagnosticsVersionDataFromRecord(ref), version, sizeof(version));

  if (nRef < recs.n) {
    char what[64];
    snprintf(what, sizeof(what), "%s:", checkLabel);
    NCCLCHECKGOTO(rasDiagnosticsReportMismatch(ctx, reporter, &recs, what, ref, 0, dataSize, version), ret, exit);
  } else if (known) {
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK, "%s: %s consistent across %s", checkLabel, version,
                                       recs.scope),
                  ret, exit);
  } else {
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "%s: %s across %s", checkLabel, version,
                                       recs.scope),
                  ret, exit);
  }

exit:
  free(recs.byRank);
  return ret;
}

// CUDA driver version.
#define RAS_DIAG_CUDA_DRIVER_VERSION_UNKNOWN UINT32_MAX

struct rasDiagnosticsCudaDriverVersionData {
  uint32_t version;
};

static bool rasDiagnosticsCudaDriverVersionFormat(const void* data, char* buf, size_t bufLen) {
  uint32_t version = ((const struct rasDiagnosticsCudaDriverVersionData*)data)->version;
  if (version == RAS_DIAG_CUDA_DRIVER_VERSION_UNKNOWN) snprintf(buf, bufLen, "unavailable");
  else if (version == 0) snprintf(buf, bufLen, "no driver installed");
  else snprintf(buf, bufLen, "%u", version);
  return version != RAS_DIAG_CUDA_DRIVER_VERSION_UNKNOWN && version != 0;
}

static ncclResult_t rasDiagnosticsCudaDriverVersionFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                                 void* checkData) {
  struct rasDiagnosticsCudaDriverVersionData* versionData = (struct rasDiagnosticsCudaDriverVersionData*)checkData;
  int version = 0;

  (void)comm;
  versionData->version = RAS_DIAG_CUDA_DRIVER_VERSION_UNKNOWN;
  if (ncclCudaDriverVersion(&version) == ncclSuccess) {
    versionData->version = (uint32_t)version;
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsCudaDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                         struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsCudaDriverVersionData),
                                              rasDiagnosticsCudaDriverVersionFillLocalData, data,
                                              RAS_DIAG_SCOPE_PROCESS));
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsCudaDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  return rasDiagnosticsVersionSummarize(ctx, reporter, data, nData, "CUDA driver version",
                                        sizeof(struct rasDiagnosticsCudaDriverVersionData),
                                        rasDiagnosticsCudaDriverVersionFormat);
}

// NVIDIA graphics driver version.
struct rasDiagnosticsNvidiaDriverVersionData {
  char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
};

static bool rasDiagnosticsNvidiaDriverVersionFormat(const void* data, char* buf, size_t bufLen) {
  const struct rasDiagnosticsNvidiaDriverVersionData* versionData =
    (const struct rasDiagnosticsNvidiaDriverVersionData*)data;
  if (versionData->version[0] == '\0') snprintf(buf, bufLen, "unavailable via NVML");
  else snprintf(buf, bufLen, "%.*s", NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE, versionData->version);
  return versionData->version[0] != '\0';
}

static ncclResult_t rasDiagnosticsNvidiaDriverVersionFillLocalData(const struct rasDiagnosticsCommSnapshot* comm,
                                                                   void* checkData) {
  struct rasDiagnosticsNvidiaDriverVersionData* versionData = (struct rasDiagnosticsNvidiaDriverVersionData*)checkData;

  (void)comm;
  memset(versionData, 0, sizeof(*versionData));
  if (ncclNvmlSystemGetDriverVersion(versionData->version, sizeof(versionData->version)) != ncclSuccess)
    memset(versionData, 0, sizeof(*versionData));
  versionData->version[sizeof(versionData->version) - 1] = '\0';
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsNvidiaDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                           struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsNvidiaDriverVersionData),
                                              rasDiagnosticsNvidiaDriverVersionFillLocalData, data,
                                              RAS_DIAG_SCOPE_PROCESS));
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsNvidiaDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  return rasDiagnosticsVersionSummarize(ctx, reporter, data, nData, "NVIDIA graphics driver version",
                                        sizeof(struct rasDiagnosticsNvidiaDriverVersionData),
                                        rasDiagnosticsNvidiaDriverVersionFormat);
}

// *************************************************************************
// Volatile uncorrected ECC counter check.
// *************************************************************************
// Uncorrected volatile ECC errors are always flagged; corrected errors are only flagged once they reach
// NCCL_DIAGNOSTICS_ECC_THRESHOLD (0 disables corrected reporting).
NCCL_PARAM(DiagnosticsEccThreshold, "DIAGNOSTICS_ECC_THRESHOLD", 0);

struct rasDiagnosticsEccData {
  uint64_t correctedSram;
  uint64_t uncorrectedSram;
  uint64_t correctedDram;
  uint64_t uncorrectedDram;
  uint8_t available; // 1 only if NVML reported every ECC counter for this rank; 0 otherwise.
};

// Reads one volatile ECC counter. Returns true only if NVML answered.
static bool rasDiagnosticsEccReadCounter(nvmlDevice_t device, nvmlMemoryErrorType_t errorType,
                                         nvmlMemoryLocation_t location, uint64_t* out) {
  unsigned long long value = 0;
  if (ncclNvmlDeviceGetMemoryErrorCounter(device, errorType, NVML_VOLATILE_ECC, location, &value) != ncclSuccess)
    return false;
  *out = value;
  return true;
}

static ncclResult_t rasDiagnosticsEccFillLocalData(const struct rasDiagnosticsCommSnapshot* comm, void* checkData) {
  struct rasDiagnosticsEccData* eccData = (struct rasDiagnosticsEccData*)checkData;

  eccData->correctedSram = 0;
  eccData->uncorrectedSram = 0;
  eccData->correctedDram = 0;
  eccData->uncorrectedDram = 0;
  eccData->available = 0;

  if (comm->nvmlDev >= 0 && comm->nvmlDev < ncclNvmlDeviceCount) {
    nvmlDevice_t device;
    if (ncclNvmlDeviceGetHandleByIndex((unsigned int)comm->nvmlDev, &device) == ncclSuccess) {
      // Available only if NVML answered every counter, so a failed read is never reported as a zero.
      bool ok = true;
      ok &= rasDiagnosticsEccReadCounter(device, NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_MEMORY_LOCATION_SRAM,
                                         &eccData->correctedSram);
      ok &= rasDiagnosticsEccReadCounter(device, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_MEMORY_LOCATION_SRAM,
                                         &eccData->uncorrectedSram);
      ok &= rasDiagnosticsEccReadCounter(device, NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_MEMORY_LOCATION_DRAM,
                                         &eccData->correctedDram);
      ok &= rasDiagnosticsEccReadCounter(device, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_MEMORY_LOCATION_DRAM,
                                         &eccData->uncorrectedDram);
      eccData->available = ok ? 1 : 0;
    }
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsEccCollectLocal(const struct rasDiagnosticsContext* ctx,
                                           struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsEccData), rasDiagnosticsEccFillLocalData,
                                              data, RAS_DIAG_SCOPE_DEVICE));
  return ncclSuccess;
}

static const struct rasDiagnosticsEccData* rasDiagnosticsEccDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsEccData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

ncclResult_t rasDiagnosticsEccSummarize(const struct rasDiagnosticsContext* ctx,
                                        const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  const unsigned long long threshold = (unsigned long long)ncclParamDiagnosticsEccThreshold();
  struct rasDiagnosticsScopedRecords recs;
  const char* uncorrectedGpus[RAS_DIAG_RANK_SET_MAX];
  const char* correctedGpus[RAS_DIAG_RANK_SET_MAX];
  int nUncorrectedStored = 0, nUncorrected = 0;
  int nCorrectedStored = 0, nCorrected = 0;
  int nAvailable = 0;
  unsigned long long worstUncorrected = 0, worstCorrected = 0;

  NCCLCHECK(rasDiagnosticsScopedRecordsInit(&recs, ctx, "ECC", reporter, data, nData,
                                            sizeof(struct rasDiagnosticsEccData), RAS_DIAG_SCOPE_DEVICE));
  if (recs.n == 0) return ncclSuccess;

  for (int i = 0; i < recs.n; i++) {
    const struct rasDiagnosticsEccData* eccData = rasDiagnosticsEccDataFromRecord(recs.byRank[i]);
    unsigned long long uncorrected = eccData->uncorrectedSram + eccData->uncorrectedDram;
    unsigned long long corrected = eccData->correctedSram + eccData->correctedDram;

    if (eccData->available) nAvailable++;
    if (uncorrected > 0) {
      if (nUncorrectedStored < RAS_DIAG_RANK_SET_MAX) uncorrectedGpus[nUncorrectedStored++] = recs.byRank[i];
      nUncorrected++;
      if (uncorrected > worstUncorrected) worstUncorrected = uncorrected;
    }
    if (threshold > 0 && corrected >= threshold) {
      if (nCorrectedStored < RAS_DIAG_RANK_SET_MAX) correctedGpus[nCorrectedStored++] = recs.byRank[i];
      nCorrected++;
      if (corrected > worstCorrected) worstCorrected = corrected;
    }
  }

  if (nAvailable == 0) {
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "ECC: unavailable via NVML across %s", recs.scope),
                  ret, exit);
  } else if (nUncorrected == 0 && nCorrected == 0) {
    if (nAvailable == recs.n) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK, "ECC: no uncorrected volatile errors across %s",
                                         recs.scope),
                    ret, exit);
    } else {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "ECC: no uncorrected volatile errors across %d of %s "
                                         "(ECC counters unavailable via NVML on %d GPU%s)",
                                         nAvailable, recs.scope, recs.n - nAvailable,
                                         recs.n - nAvailable == 1 ? "" : "s"),
                    ret, exit);
    }
  } else {
    char rankSet[RAS_DIAG_SET_TEXT_LEN];
    if (nUncorrected > 0) {
      rasDiagnosticsFormatRankHintSet(ctx, recs.oneComm, rankSet, sizeof(rankSet), uncorrectedGpus, nUncorrectedStored,
                                      nUncorrected);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "ECC: uncorrected volatile errors on rank(s) %s (worst=%llu) across %s",
                                         rankSet, worstUncorrected, recs.scope),
                    ret, exit);
    }
    if (nCorrected > 0) {
      rasDiagnosticsFormatRankHintSet(ctx, recs.oneComm, rankSet, sizeof(rankSet), correctedGpus, nCorrectedStored,
                                      nCorrected);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "ECC: corrected volatile errors at or above threshold %llu on rank(s) %s "
                                         "(worst=%llu) across %s",
                                         threshold, rankSet, worstCorrected, recs.scope),
                    ret, exit);
    }
  }

exit:
  free(recs.byRank);
  return ret;
}

// *************************************************************************
// Per-NVLink presence, operational state and speed check, plus NVLink fabric issues.
// *************************************************************************
static ncclResult_t rasDiagnosticsNvLinkFillLocalData(const struct rasDiagnosticsCommSnapshot* comm, void* checkData) {
  struct rasDiagnosticsNvLinkData* nvlData = (struct rasDiagnosticsNvLinkData*)checkData;
  nvmlFieldValue_t linkCount = {};
  nvmlGpuFabricInfoV_t fabricInfo = {};
  unsigned int nUnreadable = 0;
  nvmlDevice_t device;

  *nvlData = {};

  if (comm->nvmlDev >= 0 && comm->nvmlDev < ncclNvmlDeviceCount &&
      ncclNvmlDeviceGetHandleByIndex((unsigned int)comm->nvmlDev, &device) == ncclSuccess) {
    linkCount.fieldId = NVML_FI_DEV_NVLINK_LINK_COUNT;
    if (ncclNvmlDeviceGetFieldValues(device, 1, &linkCount) == ncclSuccess && linkCount.nvmlReturn == NVML_SUCCESS)
      nvlData->nLinks = (uint8_t)linkCount.value.uiVal;

    for (unsigned int link = 0; link < nvlData->nLinks; link++) {
      nvmlFieldValue_t values[2] = {};
      unsigned int speedMBps = 0;

      values[0].fieldId = NVML_FI_DEV_NVLINK_GET_STATE;
      values[0].scopeId = link;
      values[1].fieldId = NVML_FI_DEV_NVLINK_GET_SPEED;
      values[1].scopeId = link;
      // A link counts as up only where NVML confirms it enabled at a known speed, as topology detection requires.
      if (ncclNvmlDeviceGetFieldValues(device, 2, values) == ncclSuccess && values[0].nvmlReturn == NVML_SUCCESS) {
        if ((nvmlEnableState_t)values[0].value.uiVal == NVML_FEATURE_ENABLED && values[1].nvmlReturn == NVML_SUCCESS)
          speedMBps = values[1].value.uiVal;
      } else {
        nUnreadable++;
      }

      if (speedMBps == 0) {
        nvlData->nInactive++;
        continue;
      }
      if (nvlData->minSpeedMBps == 0 || speedMBps < nvlData->minSpeedMBps) nvlData->minSpeedMBps = speedMBps;
      if (speedMBps > nvlData->maxSpeedMBps) nvlData->maxSpeedMBps = speedMBps;
    }
    // Links whose state NVML cannot report leave nothing to check, so treat the device as having no NVLink.
    if (nUnreadable == nvlData->nLinks) *nvlData = {};
    // The fabric does not depend on the links. Without one, the state stays NVML_GPU_FABRIC_STATE_NOT_SUPPORTED (0).
    if (ncclNvmlDeviceGetGpuFabricInfoV(device, &fabricInfo) == ncclSuccess) {
      nvlData->fabricState = fabricInfo.state;
      nvlData->fabricStatus = (int32_t)fabricInfo.status;
      nvlData->fabricHealthMask = fabricInfo.healthMask;
    }
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsNvLinkCollectLocal(const struct rasDiagnosticsContext* ctx,
                                              struct rasDiagnosticsLocalData* data) {
  NCCLCHECK(rasDiagnosticsCollectLocalRecords(ctx, sizeof(struct rasDiagnosticsNvLinkData),
                                              rasDiagnosticsNvLinkFillLocalData, data, RAS_DIAG_SCOPE_DEVICE));
  return ncclSuccess;
}

static const struct rasDiagnosticsNvLinkData* rasDiagnosticsNvLinkDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsNvLinkData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

// Issues the NVLink fabric can report about a device, in the order they are reported.
enum rasDiagnosticsNvLinkFabricIssue {
  RAS_DIAG_NVLINK_FABRIC_NOT_COMPLETED = 0,
  RAS_DIAG_NVLINK_FABRIC_FAILED,
  RAS_DIAG_NVLINK_FABRIC_DEGRADED_BW,
  RAS_DIAG_NVLINK_FABRIC_ROUTE_UNHEALTHY,
  RAS_DIAG_NVLINK_FABRIC_ROUTE_RECOVERY,
  RAS_DIAG_NVLINK_FABRIC_ACCESS_TIMEOUT_RECOVERY,
  RAS_DIAG_NVLINK_FABRIC_INCORRECT_CONFIG,
  RAS_DIAG_NVLINK_FABRIC_NO_PARTITION,
  RAS_DIAG_NVLINK_FABRIC_MANAGER_DISCONNECTED,
  RAS_DIAG_NVLINK_FABRIC_ISSUE_COUNT
};

static const char* const kRasDiagNvLinkFabricIssues[RAS_DIAG_NVLINK_FABRIC_ISSUE_COUNT] = {
  "fabric registration not completed", "fabric registration failed",
  "degraded fabric bandwidth",         "unhealthy fabric route",
  "fabric route recovery in progress", "fabric access timeout recovery in progress",
  "incorrect fabric configuration",    "no fabric partition assigned",
  "fabric manager disconnected",
};

// Indexed by the incorrect-configuration field of the health mask.
static const char* const kRasDiagNvLinkFabricConfigs[] = {"not supported",
                                                          "none",
                                                          "incorrect SysGUID",
                                                          "incorrect chassis serial number",
                                                          "no partition",
                                                          "insufficient NVLinks",
                                                          "incompatible GPU firmware",
                                                          "invalid location",
                                                          "GPU state invalid"};

// Returns 0 without the issue, and otherwise 1, or for an incorrect configuration the value naming the problem.
static unsigned int rasDiagnosticsNvLinkFabricIssueValue(const struct rasDiagnosticsNvLinkData* nvlData, int issue) {
  const unsigned int mask = nvlData->fabricHealthMask;
  unsigned int config;

  if (nvlData->fabricState == NVML_GPU_FABRIC_STATE_NOT_SUPPORTED) return 0;

  switch (issue) {
  case RAS_DIAG_NVLINK_FABRIC_NOT_COMPLETED:
    return nvlData->fabricState != NVML_GPU_FABRIC_STATE_COMPLETED;
  case RAS_DIAG_NVLINK_FABRIC_FAILED:
    return nvlData->fabricState == NVML_GPU_FABRIC_STATE_COMPLETED && nvlData->fabricStatus != NVML_SUCCESS;
  case RAS_DIAG_NVLINK_FABRIC_DEGRADED_BW:
    return NVML_GPU_FABRIC_HEALTH_TEST(mask, _DEGRADED_BW, _TRUE);
  case RAS_DIAG_NVLINK_FABRIC_ROUTE_UNHEALTHY:
    return NVML_GPU_FABRIC_HEALTH_TEST(mask, _ROUTE_UNHEALTHY, _TRUE);
  case RAS_DIAG_NVLINK_FABRIC_ROUTE_RECOVERY:
    return NVML_GPU_FABRIC_HEALTH_TEST(mask, _ROUTE_RECOVERY, _TRUE);
  case RAS_DIAG_NVLINK_FABRIC_ACCESS_TIMEOUT_RECOVERY:
    return NVML_GPU_FABRIC_HEALTH_TEST(mask, _ACCESS_TIMEOUT_RECOVERY, _TRUE);
  case RAS_DIAG_NVLINK_FABRIC_INCORRECT_CONFIG:
    config = NVML_GPU_FABRIC_HEALTH_GET(mask, _INCORRECT_CONFIGURATION);
    return config > NVML_GPU_FABRIC_HEALTH_MASK_INCORRECT_CONFIGURATION_NONE ? config : 0;
  case RAS_DIAG_NVLINK_FABRIC_NO_PARTITION:
    return NVML_GPU_FABRIC_HEALTH_TEST(mask, _PARTITION_ASSIGNED, _FALSE);
  case RAS_DIAG_NVLINK_FABRIC_MANAGER_DISCONNECTED:
    return NVML_GPU_FABRIC_HEALTH_TEST(mask, _GFM_STATE, _DISCONNECTED);
  default:
    return 0;
  }
}

static bool rasDiagnosticsNvLinkFabricHasIssue(const struct rasDiagnosticsNvLinkData* nvlData) {
  for (int issue = 0; issue < RAS_DIAG_NVLINK_FABRIC_ISSUE_COUNT; issue++) {
    if (rasDiagnosticsNvLinkFabricIssueValue(nvlData, issue) != 0) return true;
  }
  return false;
}

static ncclResult_t rasDiagnosticsNvLinkFabricReport(const struct rasDiagnosticsContext* ctx,
                                                     const struct rasDiagnosticsReporter* reporter,
                                                     const struct rasDiagnosticsScopedRecords* recs) {
  const unsigned int nConfigs = sizeof(kRasDiagNvLinkFabricConfigs) / sizeof(kRasDiagNvLinkFabricConfigs[0]);

  for (int issue = 0; issue < RAS_DIAG_NVLINK_FABRIC_ISSUE_COUNT; issue++) {
    const bool byConfig = issue == RAS_DIAG_NVLINK_FABRIC_INCORRECT_CONFIG;
    const unsigned int maxValue = byConfig ? NVML_GPU_FABRIC_HEALTH_MASK_WIDTH_INCORRECT_CONFIGURATION : 1;

    for (unsigned int value = 1; value <= maxValue; value++) {
      const char* gpus[RAS_DIAG_RANK_SET_MAX];
      int nStored = 0, nGpus = 0;
      char reason[64] = "";
      char rankSet[RAS_DIAG_SET_TEXT_LEN];

      for (int i = 0; i < recs->n; i++) {
        if (rasDiagnosticsNvLinkFabricIssueValue(rasDiagnosticsNvLinkDataFromRecord(recs->byRank[i]), issue) != value)
          continue;
        if (nStored < RAS_DIAG_RANK_SET_MAX) gpus[nStored++] = recs->byRank[i];
        nGpus++;
      }
      if (nGpus == 0) continue;

      if (byConfig && value < nConfigs) snprintf(reason, sizeof(reason), " (%s)", kRasDiagNvLinkFabricConfigs[value]);
      else if (byConfig) snprintf(reason, sizeof(reason), " (reason %u)", value);
      rasDiagnosticsFormatRankHintSet(ctx, recs->oneComm, rankSet, sizeof(rankSet), gpus, nStored, nGpus);
      NCCLCHECK(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO, "NVLink: %s%s on rank(s) %s across %s",
                                     kRasDiagNvLinkFabricIssues[issue], reason, rankSet, recs->scope));
    }
  }
  return ncclSuccess;
}

ncclResult_t rasDiagnosticsNvLinkSummarize(const struct rasDiagnosticsContext* ctx,
                                           const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  struct rasDiagnosticsScopedRecords recs;
  const char** gpus = nullptr; // With NVLink, then with a link up.
  const char *countRef, *speedRef;
  const char* inactiveGpus[RAS_DIAG_RANK_SET_MAX];
  const char* speedMismatchGpus[RAS_DIAG_RANK_SET_MAX];
  const char* noFabricGpus[RAS_DIAG_RANK_SET_MAX];
  int nInactiveStored = 0, nInactive = 0;
  int nSpeedMismatchStored = 0, nSpeedMismatch = 0;
  int nNoFabricStored = 0, nNoFabric = 0;
  int nWithLinks = 0, nWithSpeed = 0, nCountRef, nSpeedRef, nCountMismatch = 0;
  int nWithFabric = 0, nFabricIssue = 0;
  uint8_t refLinks;
  uint32_t refSpeed;

  NCCLCHECK(rasDiagnosticsScopedRecordsInit(&recs, ctx, "NVLink", reporter, data, nData,
                                            sizeof(struct rasDiagnosticsNvLinkData), RAS_DIAG_SCOPE_DEVICE));
  if (recs.n == 0) return ncclSuccess;
  NCCLCHECKGOTO(ncclCalloc(&gpus, recs.n), ret, exit);
  for (int i = 0; i < recs.n; i++) {
    const struct rasDiagnosticsNvLinkData* nvlData = rasDiagnosticsNvLinkDataFromRecord(recs.byRank[i]);
    if (nvlData->nLinks > 0) gpus[nWithLinks++] = recs.byRank[i];
    if (nvlData->fabricState != NVML_GPU_FABRIC_STATE_NOT_SUPPORTED) {
      nWithFabric++;
    } else if (nvlData->nLinks > 0) {
      if (nNoFabricStored < RAS_DIAG_RANK_SET_MAX) noFabricGpus[nNoFabricStored++] = recs.byRank[i];
      nNoFabric++;
    }
    if (rasDiagnosticsNvLinkFabricHasIssue(nvlData)) nFabricIssue++;
  }
  // GPUs with links but no fabric are an issue only when other GPUs report one.
  if (nWithFabric == 0) nNoFabric = 0;
  // No links to check (PCIe-only device, or NVML cannot report them) and no fabric issue to report.
  if (nWithLinks == 0 && nFabricIssue == 0) goto exit;

  // The references are what most GPUs with NVLink report, not what any one GPU reports.
  NCCLCHECKGOTO(rasDiagnosticsMostCommon(gpus, nWithLinks, offsetof(struct rasDiagnosticsNvLinkData, nLinks),
                                         sizeof(refLinks), &countRef, &nCountRef),
                ret, exit);
  refLinks = countRef != nullptr ? rasDiagnosticsNvLinkDataFromRecord(countRef)->nLinks : 0;
  for (int i = 0; i < nWithLinks; i++) {
    if (rasDiagnosticsNvLinkDataFromRecord(gpus[i])->maxSpeedMBps > 0) gpus[nWithSpeed++] = gpus[i];
  }
  NCCLCHECKGOTO(rasDiagnosticsMostCommon(gpus, nWithSpeed, offsetof(struct rasDiagnosticsNvLinkData, maxSpeedMBps),
                                         sizeof(refSpeed), &speedRef, &nSpeedRef),
                ret, exit);
  refSpeed = speedRef != nullptr ? rasDiagnosticsNvLinkDataFromRecord(speedRef)->maxSpeedMBps : 0;

  for (int i = 0; i < recs.n; i++) {
    const struct rasDiagnosticsNvLinkData* nvlData = rasDiagnosticsNvLinkDataFromRecord(recs.byRank[i]);
    if (nvlData->nLinks != refLinks) nCountMismatch++;
    if (nvlData->nInactive > 0) {
      if (nInactiveStored < RAS_DIAG_RANK_SET_MAX) inactiveGpus[nInactiveStored++] = recs.byRank[i];
      nInactive++;
    }
    // A GPU with no link up reports no speed; the inactive-link report covers it instead.
    if (nvlData->minSpeedMBps != nvlData->maxSpeedMBps ||
        (nvlData->maxSpeedMBps > 0 && refSpeed > 0 && nvlData->maxSpeedMBps != refSpeed)) {
      if (nSpeedMismatchStored < RAS_DIAG_RANK_SET_MAX) speedMismatchGpus[nSpeedMismatchStored++] = recs.byRank[i];
      nSpeedMismatch++;
    }
  }

  if (nCountMismatch == 0 && nInactive == 0 && nSpeedMismatch == 0 && nFabricIssue == 0 && nNoFabric == 0) {
    // Either every GPU has a fabric or none has; without one, only the links were checked.
    NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK,
                                       "NVLink: %d links per GPU, all active at consistent speed%s across %s", refLinks,
                                       nWithFabric == recs.n ? ", no fabric issues" : ", fabric health not reported",
                                       recs.scope),
                  ret, exit);
  } else {
    char rankSet[RAS_DIAG_SET_TEXT_LEN];
    if (nCountMismatch > 0) {
      char links[16];
      snprintf(links, sizeof(links), "%d", refLinks);
      NCCLCHECKGOTO(rasDiagnosticsReportMismatch(ctx, reporter, &recs, "NVLink: link-count", countRef,
                                                 offsetof(struct rasDiagnosticsNvLinkData, nLinks), sizeof(refLinks),
                                                 links),
                    ret, exit);
    }
    if (nInactive > 0) {
      rasDiagnosticsFormatRankHintSet(ctx, recs.oneComm, rankSet, sizeof(rankSet), inactiveGpus, nInactiveStored,
                                      nInactive);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "NVLink: inactive link(s) on rank(s) %s across %s", rankSet, recs.scope),
                    ret, exit);
    }
    if (nSpeedMismatch > 0) {
      rasDiagnosticsFormatRankHintSet(ctx, recs.oneComm, rankSet, sizeof(rankSet), speedMismatchGpus,
                                      nSpeedMismatchStored, nSpeedMismatch);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "NVLink: inconsistent link speeds on rank(s) %s across %s", rankSet,
                                         recs.scope),
                    ret, exit);
    }
    if (nNoFabric > 0) {
      rasDiagnosticsFormatRankHintSet(ctx, recs.oneComm, rankSet, sizeof(rankSet), noFabricGpus, nNoFabricStored,
                                      nNoFabric);
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                         "NVLink: fabric health not reported on rank(s) %s across %s", rankSet,
                                         recs.scope),
                    ret, exit);
    }
    NCCLCHECKGOTO(rasDiagnosticsNvLinkFabricReport(ctx, reporter, &recs), ret, exit);
  }

exit:
  free(gpus);
  free(recs.byRank);
  return ret;
}
