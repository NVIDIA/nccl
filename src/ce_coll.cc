/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "register_inline.h"
#include <cuda.h>
#include "cudawrap.h"
#include "ce_coll.h"
#include "ce_allgather_schedule.h"
#include "alloc.h"
#include "enqueue.h"
#include "tuning.h"
#include "progress_monitor.h"

#include <algorithm>

NCCL_PARAM(CeCollEnable, "CE_COLL_ENABLE", 1);

// Graph batching remains opt-in for copy lists without an explicit preference.
NCCL_PARAM(CeBatchCaptureEnable, "CE_BATCH_CAPTURE_ENABLE", 0);

// Chunk size used when a cudaMemcpyBatchAsync CE data batch requests
// round-robin chunking. Chunking is opt-in per batch.
NCCL_PARAM(CeChunkSize, "CE_CHUNK_SIZE", 8 * 1024 * 1024);

// On CUDA 13.1+, cudaMemcpyFlagPreferOverlapWithCompute is honored on non-Tegra platforms for cudaMemcpyBatchAsync.
// NCCL requests CE offload for intra-device copies whenever NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1 (default), regardless of CTA policy.
// Set to 0 to omit the CE offload preference.
NCCL_PARAM(CeMemcpyOverlapEnable, "CE_INTRA_GPU_MEMCPY_ENABLE", 1);

// Static constant for graph synchronization
static const uint32_t GRAPH_SYNC_VALUE = 1;

// Maximum size of a single sub-chunk for hierarchical collective
static constexpr size_t HIER_COLL_MAX_CHUNK_SIZE = 64 * 1024 * 1024;
// Alignment of hierarchical-collective sub-chunks. Shared by the chunk-plan
// builder and the chunk-width computation, which must agree on it.
static constexpr size_t HIER_COLL_CHUNK_ALIGN = 8 * 1024;

// --------------------------------------------------------------------
// Hierarchical CE AllGather: Ring selection and chunking
// --------------------------------------------------------------------

// The retained ring implementation only changes chunking once messages are
// clearly bandwidth-dominated.
static constexpr size_t HIER_COLL_AG_RING_HALF_AWARE_THRESHOLD = 128 * 1024 * 1024;
static constexpr size_t HIER_COLL_AG_RING_MIN_HALF_AWARE_CHUNK = 8 * 1024 * 1024;

// Below this per-rank size the ring stays on a single context: reaching a
// second one costs a narrower chunk, which small messages do not earn back.
static constexpr int64_t HIER_COLL_AG_RING_MULTI_CTX_THRESHOLD_DEFAULT = 4 * 1024 * 1024;

// Per-peer transfer size (bytes) below which hierarchical CE collectives keep
// their inter-node rail on a single internal RMA context. Off by default (-1;
// 0 is equivalent): the collectives assign whole peers to contexts at full
// chunk width, so there is no narrowing for a size gate to protect against.
// Kept as an opt-in for fabrics where distribution does not pay. Gates only how
// many of the provisioned contexts a collective uses -- they are created at
// connect (ncclRmaProxyConnectOnce) regardless. Set identically on all ranks.
NCCL_PARAM(RmaMultiCtxThreshold, "RMA_MULTI_CTX_THRESHOLD", -1);

// Number of internal RMA contexts used by hierarchical CE collectives.
// Values above NCCL_NUM_RMA_INT_CTX are clamped.
NCCL_PARAM(HierCeCollNumCtx, "HIER_CE_COLL_NUM_CTX", -1);

static constexpr size_t HIER_COLL_GEOMETRIC_TAIL_MIN_CHUNK = 1 * 1024 * 1024;
static constexpr int HIER_COLL_AG_NUM_CTX_DEFAULT = 4;
static constexpr int64_t HIER_COLL_AG_MULTI_CTX_THRESHOLD_DEFAULT = 4 * 1024 * 1024;
NCCL_PARAM(HierCeCollAgMultiCtxThreshold, "HIER_CE_COLL_AG_MULTI_CTX_THRESHOLD", -1);
NCCL_PARAM(HierCeCollAgRailPipeDepth, "HIER_CE_COLL_AG_RAIL_PIPE_DEPTH", -1);
NCCL_PARAM(HierCeCollAgGeometricTail, "HIER_CE_COLL_AG_GEOMETRIC_TAIL", 1);

// Decide multicast vs unicast for CE AllGather: a CE-only tuning mask lets
// ncclTuningCompute pick the fastest CE method (UC vs MC).
ncclResult_t ncclCeAllGatherUseMulticast(struct ncclComm* comm, size_t perRankBytes, int captured, int inPlace,
                                         bool* multicast) {
  *multicast = false;
  if (!comm->symkState.hasLsaMultimem) return ncclSuccess;

  struct ncclTuningInput_t input = {};
  input.comm = comm;
  input.tuningMask = ncclTuningMask::bit(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_UC) |
                     ncclTuningMask::bit(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_MC);
  input.func = ncclFuncAllGather;
  input.datatype = ncclInt8;
  input.nBytes = perRankBytes;
  input.count = perRankBytes;
  input.captured = captured;
  input.inPlace = inPlace;

  struct ncclTuningResult_t result = NCCL_TUNING_RESULT_INIT;
  NCCLCHECK(ncclTuningCompute(&input, &result));
  *multicast = result.ceMethodId == ncclCeMethodId_AllGather_MC;
  return ncclSuccess;
}

ncclResult_t ncclCeInit(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;

  uint8_t* ceDevBase = nullptr;
  // Sync window has lsaSize slots (one per LSA-local rank): one ready array + one complete array
  size_t ceDevBaseSize = alignUp(comm->devrState.lsaTeamSize * sizeof(uint32_t), 16) * 2;
  ncclWindow_vidmem* ceWinDev = nullptr;
  ncclWindow_vidmem* ceWinDevHost = nullptr;

  // Ensure symmetric memory runtime is initialized
  NCCLCHECKGOTO(ncclDevrInitOnce(comm), ret, fail);
  // Allocate and register memory for the symmetric memory
  NCCLCHECKGOTO(ncclCudaCalloc((void**)&ceDevBase, ceDevBaseSize, comm->memManager), ret, fail);
  NCCLCHECKGOTO(ncclDevrWindowRegisterInGroup(comm, ceDevBase, ceDevBaseSize, NCCL_WIN_COLL_SYMMETRIC, &ceWinDev), ret,
                fail);
  NCCLCHECKGOTO(ncclShadowPoolToHost(&comm->devrState.shadows, ceWinDev, &ceWinDevHost), ret, fail);
  NCCLCHECKGOTO(ncclCudaCalloc(&comm->ceColl.ceSeqNumDev, 2, comm->memManager), ret, fail);
  // Get the ncclDevrWindow from the winHost field
  comm->ceColl.ceSyncWin = (struct ncclDevrWindow*)ceWinDevHost->winHost;

  comm->ceColl.baseUCSymReadyOffset = 0;
  comm->ceColl.baseUCSymComplOffset = alignUp(comm->devrState.lsaTeamSize * sizeof(uint32_t), 16);
  comm->ceColl.baseUCSymReadyPtr = (uint8_t*)comm->ceColl.ceSyncWin->userPtr + comm->ceColl.baseUCSymReadyOffset;
  comm->ceColl.baseUCSymComplPtr = (uint8_t*)comm->ceColl.ceSyncWin->userPtr + comm->ceColl.baseUCSymComplOffset;
  comm->ceColl.ceSeqNum = 0;
  comm->ceColl.useCompletePtr = false;
  comm->ceColl.initialized = true;
  NCCLCHECKGOTO(ncclCudaMemcpy(comm->ceColl.ceSeqNumDev + 1, (uint32_t*)&GRAPH_SYNC_VALUE, 1), ret, fail);
  INFO(NCCL_INIT, "Init CE, rank %d baseUCSymReadyPtr %p, baseUCSymComplPtr %p, seq num %d", comm->rank,
       comm->ceColl.baseUCSymReadyPtr, comm->ceColl.baseUCSymComplPtr, comm->ceColl.ceSeqNum);

exit:
  return ret;
fail:
  comm->ceColl.initialized = false;
  ncclCudaFree(comm->ceColl.ceSeqNumDev, comm->memManager);
  // Clean up partial initialization - both functions handle null safely
  ncclCommWindowDeregister(comm, ceWinDev);
  ncclCudaFree(ceDevBase, comm->memManager);
  goto exit;
}

ncclResult_t ncclCeFinalize(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;

  // Clean up ceInitTaskQueue
  while (!ncclIntruQueueEmpty(&comm->ceInitTaskQueue)) {
    struct ncclCeInitTask* task = ncclIntruQueueDequeue(&comm->ceInitTaskQueue);
    free(task);
  }

  // Clean up CE resources - continue cleanup even on errors to avoid leaks
  // Note: both functions handle null safely
  NCCLCHECKIGNORE(ncclCommWindowDeregister(comm, comm->ceColl.ceSyncWin ? comm->ceColl.ceSyncWin->vidmem : nullptr),
                  ret);
  NCCLCHECKIGNORE(ncclCudaFree(comm->ceColl.baseUCSymReadyPtr, comm->memManager), ret);
  NCCLCHECKIGNORE(ncclCudaFree(comm->ceColl.ceSeqNumDev, comm->memManager), ret);

  comm->ceColl.ceSeqNumDev = nullptr;
  comm->ceColl.baseUCSymReadyPtr = nullptr;
  comm->ceColl.baseUCSymComplPtr = nullptr;
  comm->ceColl.ceSyncWin = nullptr;
  comm->ceColl.initialized = false;

  return ret;
}

bool ncclCeImplemented(ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty) {
  int driverVersion;
  if (ncclCudaDriverVersion(&driverVersion) != ncclSuccess) return false;

  // CE is supported in CUDA 12.5 and later
  if (driverVersion >= 12050) {
    switch (coll) {
    case ncclFuncAllGather:
    case ncclFuncAlltoAll:
    case ncclFuncScatter:
    case ncclFuncGather:
      return true;
    default:
      return false;
    }
  }
  return false;
}

bool ncclCeAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                     ncclSymRegType_t winRegType, struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin) {
  if (!ncclParamCeCollEnable()) {
    TRACE(NCCL_TUNING, "Skipping CE collective: disabled by NCCL_CE_COLL_ENABLE");
    return false;
  }
  if (!ncclCeImplemented(coll, red, ty)) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not implemented");
    return false;
  }
  if (!comm->symmetricSupport) {
    TRACE(NCCL_TUNING, "Skipping CE collective: symmetric support is not enabled");
    return false;
  }
  if (ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin)) {
    TRACE(NCCL_TUNING, "Skipping CE collective: host-backed cuMem segments are not supported");
    return false;
  }
  if (ncclTeamLsa(comm).nRanks < comm->nRanks) {
    TRACE(NCCL_TUNING, "Skipping CE collective: not all ranks have NVLink connectivity");
    return false;
  }
  if (winRegType != ncclSymSendRegRecvReg && winRegType != ncclSymSendNonregRecvReg) {
    TRACE(NCCL_TUNING, "Skipping CE collective: window registration type %d is not supported", winRegType);
    return false;
  }
  return true;
}

ncclResult_t ncclPrepMCSync(struct ncclComm* comm, bool isComplete, CUstreamBatchMemOpParams* batchParams,
                            size_t* opIdx, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  uint32_t* readyPtrs = (uint32_t*)comm->ceColl.baseUCSymReadyPtr;
  uint32_t* completePtrs = (uint32_t*)comm->ceColl.baseUCSymComplPtr;

  bool capturing = ncclCudaGraphValid(comm->planner.capturingGraph);
  uint32_t currentSeq = ++comm->ceColl.ceSeqNum;

  // Wait value is either the constant graph sync value or the sequence number
  uint32_t waitValue = capturing ? GRAPH_SYNC_VALUE : currentSeq;

  // Use multi-cast address as destination pointer
  void* mcDstPtr;
  void* dstPtr = isComplete ? (void*)&completePtrs[myLsaRank] : (void*)&readyPtrs[myLsaRank];
  size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;
  NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, comm->ceColl.ceSyncWin, offset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);

  // Store the updated sequence number in the device buffer.
  if (!capturing) {
    CUCHECKGOTO(cuStreamWriteValue32(stream, (CUdeviceptr)comm->ceColl.ceSeqNumDev, currentSeq,
                                     CU_STREAM_WRITE_VALUE_DEFAULT),
                ret, fail);
  }

  // Write our own ready/complete flag to the multi-cast address
  CUDACHECKGOTO(cudaMemcpyAsync(mcDstPtr, comm->ceColl.ceSeqNumDev + capturing, sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, stream),
                ret, fail);

  // Add local wait operations for every other rank
  for (int r = 0; r < lsaSize; ++r) {
    if (r == myLsaRank) continue;
    batchParams[*opIdx] = {};
    batchParams[*opIdx].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    batchParams[*opIdx].waitValue.address = (CUdeviceptr)(isComplete ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
    batchParams[*opIdx].waitValue.value = waitValue;
    batchParams[*opIdx].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    (*opIdx)++;
  }

exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclPrepUCSync(struct ncclComm* comm, bool isComplete, CUstreamBatchMemOpParams* batchParams,
                            size_t* opIdx, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  uint32_t* readyPtrs = (uint32_t*)comm->ceColl.baseUCSymReadyPtr;
  uint32_t* completePtrs = (uint32_t*)comm->ceColl.baseUCSymComplPtr;

  bool capturing = ncclCudaGraphValid(comm->planner.capturingGraph);
  uint32_t currentSeq = ++comm->ceColl.ceSeqNum;

  // Store the updated sequence number in the device buffer.
  if (!capturing) {
    CUCHECKGOTO(cuStreamWriteValue32(stream, (CUdeviceptr)comm->ceColl.ceSeqNumDev, currentSeq,
                                     CU_STREAM_WRITE_VALUE_DEFAULT),
                ret, fail);
  }
  // Write our own ready/complete flag to remote ranks using cudaMemcpyAsync
  for (int r = 0; r < lsaSize; ++r) {
    if (r == myLsaRank) continue;
    void* peerDstPtr;
    void* dstPtr = isComplete ? (void*)&completePtrs[myLsaRank] : (void*)&readyPtrs[myLsaRank];
    size_t offset = (uint8_t*)dstPtr - (uint8_t*)comm->ceColl.ceSyncWin->userPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, comm->ceColl.ceSyncWin, offset, r, &peerDstPtr), ret, fail);
    CUDACHECKGOTO(cudaMemcpyAsync(peerDstPtr, comm->ceColl.ceSeqNumDev + capturing, sizeof(uint32_t),
                                  cudaMemcpyDeviceToDevice, stream),
                  ret, fail);
  }

  // Add local wait operations for every other rank
  for (int r = 0; r < lsaSize; ++r) {
    if (r == myLsaRank) continue;
    batchParams[*opIdx] = {};
    batchParams[*opIdx].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    batchParams[*opIdx].waitValue.address = (CUdeviceptr)(isComplete ? (void*)&completePtrs[r] : (void*)&readyPtrs[r]);
    batchParams[*opIdx].waitValue.value = capturing ? GRAPH_SYNC_VALUE : currentSeq;
    batchParams[*opIdx].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    (*opIdx)++;
  }

exit:
  return ret;
fail:
  goto exit;
}

// Intra-LSA-rank synchronization through memory operations.
ncclResult_t ncclMemOpSync(struct ncclComm* comm, cudaStream_t stream, struct ncclCeCollArgs* profilerArgs) {
  ncclResult_t ret = ncclSuccess;
  struct ncclProfilerEventRef ceSyncHandle = {};
  int lsaSize = comm->devrState.lsaTeamSize;

  // Get pointers to the ready and complete synchronization arrays
  uint32_t* readyPtrs = (uint32_t*)comm->ceColl.baseUCSymReadyPtr;
  uint32_t* completePtrs = (uint32_t*)comm->ceColl.baseUCSymComplPtr;

  // Allocate enough slots for all possible ops
  // We follow the built-in symmetric kernels on whether to use NVLS or not.
  bool useMCSync = comm->symkState.hasLsaMultimem;
  size_t batchSize = (useMCSync ? NCCL_CE_SYNC_OPS_PER_RANK_MC : NCCL_CE_SYNC_OPS_PER_RANK_UC) * lsaSize;
  size_t opIdx = 0;
  CUstreamBatchMemOpParams* batchParams = nullptr;

  // Start CE sync profiling (no-op if profilerArgs is nullptr)
  NCCLCHECKGOTO(ncclProfilerStartCeSyncEvent(comm, profilerArgs, stream, &ceSyncHandle), ret, fail);

  // Prepare batch memory operations for synchronization
  NCCLCHECKGOTO(ncclCalloc(&batchParams, batchSize), ret, fail);

  if (useMCSync) {
    NCCLCHECKGOTO(ncclPrepMCSync(comm, comm->ceColl.useCompletePtr, batchParams, &opIdx, stream), ret, fail);
  } else {
    NCCLCHECKGOTO(ncclPrepUCSync(comm, comm->ceColl.useCompletePtr, batchParams, &opIdx, stream), ret, fail);
  }

  // For CUDA graph capture, add reset operation
  if (ncclCudaGraphValid(comm->planner.capturingGraph)) {
    for (int i = 0; i < lsaSize; i++) {
      batchParams[opIdx] = {};
      batchParams[opIdx].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
      batchParams[opIdx].writeValue.address =
        (CUdeviceptr)(comm->ceColl.useCompletePtr ? (void*)&completePtrs[i] : (void*)&readyPtrs[i]);
      batchParams[opIdx].writeValue.value = 0;
      batchParams[opIdx].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
      opIdx++;
    }
  }

  // Execute all memory operations in a single batch
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, opIdx, batchParams), ret, fail);

  // Toggle the flag for next call
  comm->ceColl.useCompletePtr = !comm->ceColl.useCompletePtr;

exit:
  // Stop CE sync profiling - always attempt if started, even on error
  ncclProfilerStopCeSyncEvent(comm, &ceSyncHandle, stream);
  free(batchParams);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCeInitBatchOpsParams(struct ncclCeBatchOpsParams* params, int capacity) {
  ncclResult_t ret = ncclSuccess;

  void** srcs = nullptr;
  void** dsts = nullptr;
  size_t* sizes = nullptr;
#if CUDART_VERSION >= 12080
  cudaMemcpyAttributes* attrs = nullptr;
  size_t* attrIdxs = nullptr;
#endif

  NCCLCHECKGOTO(ncclCalloc(&srcs, capacity), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&dsts, capacity), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&sizes, capacity), ret, fail);
#if CUDART_VERSION >= 12080
  NCCLCHECKGOTO(ncclCalloc(&attrs, capacity), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&attrIdxs, capacity), ret, fail);
#endif

exit:
  params->srcs = srcs;
  params->dsts = dsts;
  params->sizes = sizes;
  params->numOps = 0;
  params->chunking = false;
  params->intraBatchSync = false;
  params->preferBatch = false;
#if CUDART_VERSION >= 12080
  params->attrs = attrs;
  params->attrIdxs = attrIdxs;
  params->numAttrs = 0;
#endif
  return ret;
fail:
  free(srcs);
  srcs = nullptr;
  free(dsts);
  dsts = nullptr;
  free(sizes);
  sizes = nullptr;
#if CUDART_VERSION >= 12080
  free(attrs);
  attrs = nullptr;
  free(attrIdxs);
  attrIdxs = nullptr;
#endif
  goto exit;
}

void ncclCeFreeBatchOpsParams(struct ncclCeBatchOpsParams* params) {
  if (params->srcs) free(params->srcs);
  params->srcs = nullptr;
  if (params->dsts) free(params->dsts);
  params->dsts = nullptr;
  if (params->sizes) free(params->sizes);
  params->sizes = nullptr;
  params->numOps = 0;
  params->chunking = false;
  params->intraBatchSync = false;
  params->preferBatch = false;
#if CUDART_VERSION >= 12080
  if (params->attrs) free(params->attrs);
  params->attrs = nullptr;
  if (params->attrIdxs) free(params->attrIdxs);
  params->attrIdxs = nullptr;
  params->numAttrs = 0;
#endif
}

#if CUDART_VERSION >= 12080
static ncclResult_t ncclCeLaunchChunkedMemcpyBatchAsync(struct ncclCeBatchOpsParams* params, size_t chunkSize,
                                                        cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  size_t maxSize = 0;
  for (int i = 0; i < params->numOps; i++) {
    maxSize = std::max(maxSize, params->sizes[i]);
  }
  size_t numRounds = maxSize == 0 ? 0 : 1 + (maxSize - 1) / chunkSize;

  ncclUniqueArrayPtr<void*> tmpDsts{nullptr};
  ncclUniqueArrayPtr<void*> tmpSrcs{nullptr};
  ncclUniqueArrayPtr<size_t> tmpSizes{nullptr};
  NCCLCHECKGOTO(ncclCalloc(tmpDsts, params->numOps), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(tmpSrcs, params->numOps), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(tmpSizes, params->numOps), ret, fail);

  // Submit one batch per round. CUDA guarantees stream ordering between
  // batches, but does not guarantee the execution order of copies within
  // a batch, so flattening every chunk into one batch would not pace the
  // destinations in round-robin waves.
  for (size_t round = 0; round < numRounds; round++) {
    size_t offset = round * chunkSize;
    int nWaveOps = 0;
    for (int i = 0; i < params->numOps; i++) {
      if (offset >= params->sizes[i]) continue;
      size_t bytes = std::min(params->sizes[i] - offset, chunkSize);
      tmpDsts[nWaveOps] = (uint8_t*)params->dsts[i] + offset;
      tmpSrcs[nWaveOps] = (uint8_t*)params->srcs[i] + offset;
      tmpSizes[nWaveOps] = bytes;
      nWaveOps++;
    }

    if (nWaveOps == 0) continue;
#if CUDART_VERSION >= 13000
    CUDACHECKGOTO(cudaMemcpyBatchAsync(tmpDsts.get(), tmpSrcs.get(), tmpSizes.get(), nWaveOps, params->attrs,
                                       params->attrIdxs, params->numAttrs, stream),
                  ret, fail);
#else
    CUDACHECKGOTO(cudaMemcpyBatchAsync(tmpDsts.get(), tmpSrcs.get(), tmpSizes.get(), nWaveOps, params->attrs,
                                       params->attrIdxs, params->numAttrs, nullptr, stream),
                  ret, fail);
#endif
  }

exit:
  return ret;
fail:
  goto exit;
}
#endif

ncclResult_t ncclCeLaunchBatchOps(struct ncclComm* comm, struct ncclCeBatchOpsParams* params, cudaStream_t stream,
                                  struct ncclCeCollArgs* profilerArgs) {
  ncclResult_t ret = ncclSuccess;
  int driverVersion;
  int64_t chunkSizeParam = ncclParamCeChunkSize();
  size_t ceChunkSize = chunkSizeParam > 0 ? (size_t)chunkSizeParam : 0;
  struct ncclProfilerEventRef ceBatchHandle = {};
  bool capturing = ncclCudaGraphValid(comm->planner.capturingGraph);
  bool isLegacyStream = false;
  bool useMemcpyBatch = false;

  // Start CE batch profiling (no-op if profilerArgs is nullptr)
  NCCLCHECKGOTO(ncclProfilerStartCeBatchEvent(comm, profilerArgs, params, stream, &ceBatchHandle), ret, fail);

  // Check if there are any operations to perform
  if (params->numOps == 0) goto exit;

  NCCLCHECKGOTO(ncclCudaDriverVersion(&driverVersion), ret, fail);
  if (capturing) {
    // cudaStreamGetId is not capture-safe.
    isLegacyStream = stream == NULL || stream == cudaStreamLegacy;
  } else {
    NCCLCHECKGOTO(ncclCudaStreamIsLegacyNull(stream, &isLegacyStream), ret, fail);
  }

  useMemcpyBatch = ncclCeMemcpyBatchSupported(driverVersion, capturing, isLegacyStream) &&
                   (!capturing || params->preferBatch || ncclParamCeBatchCaptureEnable());
  if (comm->rank == 0 && capturing && useMemcpyBatch) {
    static int reported = 0;
    if (COMPILER_ATOMIC_EXCHANGE(&reported, 1, std::memory_order_relaxed) == 0)
      INFO(NCCL_INIT, "cudaMemcpyBatchAsync enabled under graph capture");
  }

  if (!useMemcpyBatch) {
    for (int i = 0; i < params->numOps; i++) {
      CUDACHECKGOTO(cudaMemcpyAsync((void*)params->dsts[i], (void*)params->srcs[i], params->sizes[i],
                                    cudaMemcpyDeviceToDevice, stream),
                    ret, fail);

      if (params->intraBatchSync && ((i + 1) % ncclCeBatchCopyPlan::syncFreq == 0) && ((i + 1) < params->numOps)) {
        NCCLCHECKGOTO(ncclMemOpSync(comm, stream, profilerArgs), ret, fail);
      }
    }
    // WORKAROUND: This is a workaround to ensure that there is always an even number of intra-batch
    // synchronization operations.
    if (params->intraBatchSync &&
        ((params->numOps + ncclCeBatchCopyPlan::syncFreq - 1) / ncclCeBatchCopyPlan::syncFreq) % 2 == 0) {
      NCCLCHECKGOTO(ncclMemOpSync(comm, stream, profilerArgs), ret, fail);
    }
  } else {
#if CUDART_VERSION >= 12080
    // Use batch copy when supported for this stream and capture state.
    params->attrs[0] = {};
    params->attrs[0].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    if (ncclParamCeMemcpyOverlapEnable()) {
      params->attrs[0].flags = cudaMemcpyFlagPreferOverlapWithCompute;
    }
    params->attrIdxs[0] = 0;
    params->numAttrs = 1;

    if (params->chunking && ceChunkSize > 0) {
      NCCLCHECKGOTO(ncclCeLaunchChunkedMemcpyBatchAsync(params, ceChunkSize, stream), ret, fail);
    } else if (params->intraBatchSync) {
      // Find the maximum transfer size to determine number of rounds
      size_t maxSize = 0;
      for (int i = 0; i < params->numOps; i++) {
        if (params->sizes[i] > maxSize) {
          maxSize = params->sizes[i];
        }
      }

      ncclCeBatchCopyPlan copyPlan(params->numOps, maxSize);

      size_t numTmpOps = params->numOps * copyPlan.rounds;

      // Allocate temporary arrays for all chunked operations
      // Use ncclUniqueArrayPtr for automatic cleanup on any exit path
      ncclUniqueArrayPtr<void*> tmpDsts{nullptr};
      ncclUniqueArrayPtr<void*> tmpSrcs{nullptr};
      ncclUniqueArrayPtr<size_t> tmpSizes{nullptr};

      NCCLCHECKGOTO(ncclCalloc(tmpDsts, numTmpOps), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(tmpSrcs, numTmpOps), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(tmpSizes, numTmpOps), ret, fail);

      int opIdx = 0;
      for (size_t round = 0; round < copyPlan.rounds; round++) {
        size_t offset = round * copyPlan.chunkBytes;
        // Prepare chunk transfers for this round
        for (int i = 0; i < params->numOps; i++) {
          int index = (i + round) % params->numOps;
          if (offset < params->sizes[index]) {
            size_t remainingSize = params->sizes[index] - offset;
            size_t currentChunkSize = std::min(remainingSize, copyPlan.chunkBytes);

            tmpDsts[opIdx] = (void*)((uint8_t*)params->dsts[index] + offset);
            tmpSrcs[opIdx] = (void*)((uint8_t*)params->srcs[index] + offset);
            tmpSizes[opIdx] = currentChunkSize;
            opIdx++;
          }
        }
      }

      // Launch a single batch for all chunks
      if (opIdx > 0) {
#if CUDART_VERSION >= 13000
        CUDACHECKGOTO(cudaMemcpyBatchAsync(tmpDsts.get(), tmpSrcs.get(), tmpSizes.get(), opIdx, params->attrs,
                                           params->attrIdxs, params->numAttrs, stream),
                      ret, fail);
#else
        CUDACHECKGOTO(cudaMemcpyBatchAsync(tmpDsts.get(), tmpSrcs.get(), tmpSizes.get(), opIdx, params->attrs,
                                           params->attrIdxs, params->numAttrs, nullptr, stream),
                      ret, fail);
#endif
      }
    } else {
      // Use single batch for all operations
#if CUDART_VERSION >= 13000
      CUDACHECKGOTO(cudaMemcpyBatchAsync(params->dsts, params->srcs, params->sizes, params->numOps, params->attrs,
                                         params->attrIdxs, params->numAttrs, stream),
                    ret, fail);
#else
      CUDACHECKGOTO(cudaMemcpyBatchAsync(params->dsts, params->srcs, params->sizes, params->numOps, params->attrs,
                                         params->attrIdxs, params->numAttrs, nullptr, stream),
                    ret, fail);
#endif
    }
#endif
  }

exit:
  // Stop CE batch profiling - always attempt if started, even on error
  ncclProfilerStopCeBatchEvent(comm, &ceBatchHandle, stream);
  return ret;
fail:
  goto exit;
}

static ncclResult_t ncclCeLsaBcast(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream,
                                   struct ncclDevrWindow* dstWin, size_t winOffset, const void* srcPtr, size_t bytes,
                                   bool useMulticast) {
  ncclResult_t ret = ncclSuccess;
  int lsaSize = comm->devrState.lsaTeamSize;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  struct ncclCeBatchOpsParams ops = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ops, lsaSize), ret, fail);
  if (useMulticast) {
    void* mcDstPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, dstWin, winOffset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
    ops.srcs[ops.numOps] = (void*)srcPtr;
    ops.dsts[ops.numOps] = mcDstPtr;
    ops.sizes[ops.numOps++] = bytes;
  } else {
    uint8_t* selfDst = (uint8_t*)dstWin->userPtr + winOffset;
    if ((const uint8_t*)srcPtr != selfDst) {
      ops.srcs[ops.numOps] = (void*)srcPtr;
      ops.dsts[ops.numOps] = selfDst;
      ops.sizes[ops.numOps++] = bytes;
    }
    for (int r = 1; r < lsaSize; r++) {
      int targetLsaRank = (myLsaRank + r) % lsaSize;
      void* peerBuf;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, dstWin, winOffset, targetLsaRank, &peerBuf), ret, fail);
      ops.srcs[ops.numOps] = (void*)srcPtr;
      ops.dsts[ops.numOps] = peerBuf;
      ops.sizes[ops.numOps++] = bytes;
    }
  }
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ops, stream, args), ret, fail);
exit:
  ncclCeFreeBatchOpsParams(&ops);
  return ret;
fail:
  goto exit;
}

// AllGather across the LSA team (intra-node only).
// Single-copy algorithms retain payload profiling without consulting the batch API policy.
static ncclResult_t ncclCeCopyAsync(struct ncclComm* comm, void* dst, void* src, size_t bytes, cudaStream_t stream,
                                    struct ncclCeCollArgs* args) {
  ncclResult_t ret = ncclSuccess;
  struct ncclProfilerEventRef handle = {};
  struct ncclCeBatchOpsParams copy = {};
  copy.srcs = &src;
  copy.dsts = &dst;
  copy.sizes = &bytes;
  copy.numOps = 1;
  NCCLCHECKGOTO(ncclProfilerStartCeBatchEvent(comm, args, &copy, stream, &handle), ret, fail);
  CUDACHECKGOTO(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), ret, fail);
exit:
  NCCLCHECKIGNORE(ncclProfilerStopCeBatchEvent(comm, &handle, stream), ret);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclCeAllGather(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  if (args->method != ncclCeMethodId_Auto && args->method != ncclCeMethodId_AllGather_UC &&
      args->method != ncclCeMethodId_AllGather_MC)
    return ncclInvalidArgument;

  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff + myLsaRank * chunkBytes;
  void* peerRecvBuff;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};

  bool agUseMulticast = args->method == ncclCeMethodId_AllGather_MC;
  if (args->method == ncclCeMethodId_Auto) {
    NCCLCHECKGOTO(ncclCeAllGatherUseMulticast(
                    comm, chunkBytes, ncclCudaGraphValid(comm->planner.capturingGraph),
                    ncclAllGatherIsInPlace(args->sendBuff, args->recvBuff, myLsaRank, chunkBytes), &agUseMulticast),
                  ret, fail);
  }

  if (!agUseMulticast) NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, lsaSize), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  if (agUseMulticast) {
    // Multicast path: a single write to the multicast pointer covers
    // every rank in the LSA team (including self), so no self-copy and
    // no incast — incast never happens for multicast.
    void* mcDstPtr;
    offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, args->recvWin, offset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
    ncclCeMcCopyPlan copyPlan = ncclCeAllGatherMcCopyPlan(comm, chunkBytes);
    for (size_t step = 0; step < copyPlan.numCopies; ++step) {
      size_t off = copyPlan.offset(step);
      NCCLCHECKGOTO(ncclCeCopyAsync(comm, (uint8_t*)mcDstPtr + off, mySendBuff + off, copyPlan.size(step), stream,
                                    args),
                    ret, fail);
    }
  } else {
    batchOpsParams.preferBatch = true;
    // Copy own data to receive buffer if operation is out-of-place.
    if (myRecvBuff != mySendBuff) {
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)myRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
    // Copy data to other ranks.
    for (int r = 1; r < lsaSize; r++) {
      int targetRank = (myLsaRank + r) % lsaSize;
      offset = myRecvBuff - (uint8_t*)args->recvWin->userPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, targetRank, &peerRecvBuff), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
    batchOpsParams.intraBatchSync = ncclCeBatchCopyPlan(batchOpsParams.numOps, chunkBytes).intraBatchSync;
    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);
  }

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// AlltoAll across the LSA team (intra-node only).
ncclResult_t ncclCeAlltoAll(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  void* peerRecvBuff;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, lsaSize), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // Copy data to other ranks: send data chunk for each destination rank
  for (int r = 0; r < lsaSize; r++) {
    int dstRank = (myLsaRank + r) % lsaSize;
    uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
    uint8_t* dstPtr = myRecvBuff + myLsaRank * chunkBytes;

    if (dstRank == myLsaRank) {
      // Local copy for own data
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    } else {
      // Remote copy to other ranks: send to rank dstRank's receive buffer at position comm->rank
      offset = dstPtr - (uint8_t*)args->recvWin->userPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerRecvBuff), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }

  // Check if we need to perform intra-batch synchronization
  batchOpsParams.intraBatchSync = ncclCeBatchCopyPlan(batchOpsParams.numOps, chunkBytes).intraBatchSync;

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// Scatter across the LSA team (intra-node only).
ncclResult_t ncclCeScatter(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootLsaRank;
  void* peerDstPtr;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, lsaSize), ret, fail);
  NCCLCHECKGOTO(ncclDevrWorldToLsaRank(comm, args->rootRank, &rootLsaRank), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  if (myLsaRank == rootLsaRank) {
    // Check if this is an in-place scatter operation
    bool isInPlace = (myRecvBuff == mySendBuff + myLsaRank * chunkBytes);

    // Copy root's own data first if not in-place
    if (!isInPlace) {
      uint8_t* srcPtr = mySendBuff + myLsaRank * chunkBytes;
      uint8_t* dstPtr = myRecvBuff;
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }

    // Root rank distributes data to other ranks
    for (int r = 1; r < lsaSize; r++) {
      int dstRank = (myLsaRank + r) % lsaSize;
      uint8_t* srcPtr = mySendBuff + dstRank * chunkBytes;
      uint8_t* dstPtr = isInPlace ? mySendBuff + dstRank * chunkBytes : myRecvBuff;

      offset = dstPtr - (uint8_t*)args->recvWin->userPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, dstRank, &peerDstPtr), ret, fail);
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)srcPtr;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerDstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  }
  // Non-root ranks don't need to perform any copy operations

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

// Gather across the LSA team (intra-node only).
ncclResult_t ncclCeGather(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  // Calculate the size of data each rank sends to every other rank
  const size_t chunkBytes = args->nElts * args->eltSize;
  uint8_t* mySendBuff = (uint8_t*)args->sendBuff;
  uint8_t* myRecvBuff = (uint8_t*)args->recvBuff;
  int rootLsaRank;
  void* peerRecvBuff;
  size_t offset;
  struct ncclCeBatchOpsParams batchOpsParams = {};
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOpsParams, 1), ret, fail);
  NCCLCHECKGOTO(ncclDevrWorldToLsaRank(comm, args->rootRank, &rootLsaRank), ret, fail);

  // Ensure all ranks are ready before starting transfers
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  if (myLsaRank == rootLsaRank) {
    // Root rank copies its own data to the correct position in receive buffer
    uint8_t* dstPtr = myRecvBuff + myLsaRank * chunkBytes;
    if (mySendBuff != dstPtr) {
      batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
      batchOpsParams.dsts[batchOpsParams.numOps] = (void*)dstPtr;
      batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
      batchOpsParams.numOps++;
    }
  } else {
    // Non-root ranks send their data to root's receive buffer
    uint8_t* rootRecvPtr = (uint8_t*)args->recvBuff + myLsaRank * chunkBytes;
    offset = rootRecvPtr - (uint8_t*)args->recvWin->userPtr;
    NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, args->recvWin, offset, rootLsaRank, &peerRecvBuff), ret, fail);
    batchOpsParams.srcs[batchOpsParams.numOps] = (void*)mySendBuff;
    batchOpsParams.dsts[batchOpsParams.numOps] = (void*)peerRecvBuff;
    batchOpsParams.sizes[batchOpsParams.numOps] = chunkBytes;
    batchOpsParams.numOps++;
  }

  // Launch the batch operations
  NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOpsParams, stream, args), ret, fail);

  // Ensure all transfers are complete across all ranks
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOpsParams);
  return ret;
fail:
  goto exit;
}

bool ncclHierCeAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                         ncclSymRegType_t winRegType, struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin) {
  if (!ncclParamCeCollEnable()) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: disabled by NCCL_CE_COLL_ENABLE");
    return false;
  }
  if (!ncclCeImplemented(coll, red, ty)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: not implemented");
    return false;
  }
  if (ncclDevrWindowHasSysmemSegment(sendWin) || ncclDevrWindowHasSysmemSegment(recvWin)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: host-backed cuMem segments are not supported");
    return false;
  }
  if (coll != ncclFuncAllGather && coll != ncclFuncAlltoAll) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: only AllGather and AlltoAll are supported");
    return false;
  }
  if (!comm->symmetricSupport) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: symmetric support is not enabled");
    return false;
  }

  // Must be multi-node (single-node uses the regular CE path)
  if (comm->nNodes <= 1) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: not multi-node");
    return false;
  }
  // If LSA already spans the whole comm, use CE path instead
  if (ncclDevrIsOneLsaTeam(comm)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: LSA spans the comm; use CE path instead");
    return false;
  }
  // Intra-node CE scatter writes via LSA pointers
  if (ncclTeamLsa(comm).nRanks < comm->localRanks) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: LSA team does not cover all local ranks");
    return false;
  }
  // Need RMA proxy for inter-node puts, and the internal RMA contexts that back
  // the rail step (provisioned under exactly this path's guard conditions). This
  // is independent of the user's config.numRmaCtx -- the rail uses the internal
  // context range, so numRmaCtx == 0 is fine.
  if (!comm->hostRmaSupport || !ncclRmaWantInternalCtx(comm)) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: RMA proxy not available");
    return false;
  }
  // Hierarchical CE AlltoAll talks to every rank, so it needs world connectivity.
  if (coll == ncclFuncAlltoAll && comm->rmaBaseStride != 1) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE AlltoAll: requires world connectivity (RMA base stride %d)",
          comm->rmaBaseStride);
    return false;
  }
  // Need registered windows for both send and recv buffers
  if (winRegType != ncclSymSendRegRecvReg) {
    TRACE(NCCL_TUNING, "Skipping hierarchical CE collective: window registration type %d not supported", winRegType);
    return false;
  }
  return true;
}

// Per-(peer, chunk) chunking plan in flat form. Peer p's chunks
// span [chunkStart[p], chunkStart[p+1]); total chunks = chunkStart[nPeers].
struct ncclHierChunkPlan {
  int nPeers;
  int* chunkStart; // [nPeers + 1]  -- prefix sums
  size_t* chunkBytes; // [chunkStart[nPeers]]  -- per-chunk byte size
  size_t* chunkOff; // [chunkStart[nPeers]]  -- per-chunk offset within
  //                          peer's perRankBytes slice
};

static size_t ncclHierCollUniformChunkBytes(size_t bytes, size_t count) {
  if (count == 1) return bytes;
  return std::max(HIER_COLL_CHUNK_ALIGN, bytes / count / HIER_COLL_CHUNK_ALIGN * HIER_COLL_CHUNK_ALIGN);
}

static size_t ncclHierCollSplitBytes(size_t bytes) {
  return bytes / 2 / HIER_COLL_CHUNK_ALIGN * HIER_COLL_CHUNK_ALIGN;
}

// Build a uniform chunking plan
// Every peer gets the same chunk list, last chunk per peer absorbs the remainder.
static ncclResult_t ncclHierCollBuildChunk(size_t perRankBytes, int nPeers, size_t maxChunk,
                                           struct ncclHierChunkPlan* outPlan) {
  ncclResult_t ret = ncclSuccess;

  outPlan->nPeers = nPeers;
  outPlan->chunkStart = nullptr;
  outPlan->chunkBytes = nullptr;
  outPlan->chunkOff = nullptr;

  int numChunks;
  size_t uniformSize, lastChunk;
  if (perRankBytes == 0 || maxChunk == 0 || perRankBytes <= maxChunk) {
    numChunks = 1;
    uniformSize = perRankBytes;
    lastChunk = perRankBytes;
  } else {
    numChunks = (int)((perRankBytes + maxChunk - 1) / maxChunk);
    uniformSize = ncclHierCollUniformChunkBytes(perRankBytes, numChunks);
    lastChunk = perRankBytes - uniformSize * (numChunks - 1);
  }

  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkStart, nPeers + 1), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkBytes, nPeers * numChunks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkOff, nPeers * numChunks), ret, fail);

  for (int p = 0; p <= nPeers; p++) {
    outPlan->chunkStart[p] = p * numChunks;
  }
  for (int p = 0; p < nPeers; p++) {
    size_t off = 0;
    for (int c = 0; c < numChunks; c++) {
      int idx = p * numChunks + c;
      size_t sz = (c == numChunks - 1) ? lastChunk : uniformSize;
      outPlan->chunkBytes[idx] = sz;
      outPlan->chunkOff[idx] = off;
      off += sz;
    }
  }
exit:
  return ret;
fail:
  free(outPlan->chunkStart);
  outPlan->chunkStart = nullptr;
  free(outPlan->chunkBytes);
  outPlan->chunkBytes = nullptr;
  free(outPlan->chunkOff);
  outPlan->chunkOff = nullptr;
  goto exit;
}

static int ncclHierCollTailSplits(size_t count, int numCtx, size_t uniform, size_t last, size_t minChunk) {
  if (numCtx <= 0 || count < (size_t)numCtx || count % numCtx != 0 || minChunk == 0) return 0;
  size_t remaining = numCtx == 1 ? last : std::min(uniform, last);
  int splits = 0;
  for (size_t part = ncclHierCollSplitBytes(remaining); part >= minChunk; part = ncclHierCollSplitBytes(remaining)) {
    remaining -= part;
    splits++;
  }
  return splits;
}

static ncclResult_t ncclHierCollBuildGeometricTail(const struct ncclHierChunkPlan* basePlan, int numCtx,
                                                   size_t minChunk, struct ncclHierChunkPlan* outPlan) {
  ncclResult_t ret = ncclSuccess;
  size_t* remaining = nullptr;
  size_t* consumed = nullptr;
  int nChunks = basePlan->nPeers == 1 ? basePlan->chunkStart[1] : 0;

  outPlan->nPeers = 0;
  outPlan->chunkStart = nullptr;
  outPlan->chunkBytes = nullptr;
  outPlan->chunkOff = nullptr;

  if (nChunks == 0) return ncclSuccess;
  int nLevels =
    1 + ncclHierCollTailSplits(nChunks, numCtx, basePlan->chunkBytes[0], basePlan->chunkBytes[nChunks - 1], minChunk);
  if (nLevels == 1) return ncclSuccess;

  int leadingChunks = nChunks - numCtx;
  int totalChunks = leadingChunks + numCtx * nLevels;
  outPlan->nPeers = 1;
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkStart, 2), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkBytes, totalChunks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&outPlan->chunkOff, totalChunks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&remaining, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&consumed, numCtx), ret, fail);

  outPlan->chunkStart[0] = 0;
  outPlan->chunkStart[1] = totalChunks;
  for (int c = 0; c < leadingChunks; c++) {
    outPlan->chunkBytes[c] = basePlan->chunkBytes[c];
    outPlan->chunkOff[c] = basePlan->chunkOff[c];
  }
  for (int k = 0; k < numCtx; k++) remaining[k] = basePlan->chunkBytes[leadingChunks + k];

  for (int level = 0; level < nLevels; level++) {
    for (int k = 0; k < numCtx; k++) {
      size_t part = remaining[k];
      if (level + 1 < nLevels) {
        part = ncclHierCollSplitBytes(remaining[k]);
      }
      int dst = leadingChunks + level * numCtx + k;
      outPlan->chunkBytes[dst] = part;
      outPlan->chunkOff[dst] = basePlan->chunkOff[leadingChunks + k] + consumed[k];
      consumed[k] += part;
      remaining[k] -= part;
    }
  }
exit:
  free(remaining);
  free(consumed);
  return ret;
fail:
  free(outPlan->chunkStart);
  outPlan->chunkStart = nullptr;
  free(outPlan->chunkBytes);
  outPlan->chunkBytes = nullptr;
  free(outPlan->chunkOff);
  outPlan->chunkOff = nullptr;
  goto exit;
}

static void ncclHierCollFreeChunkPlan(struct ncclHierChunkPlan* plan) {
  if (plan == nullptr) return;
  free(plan->chunkStart);
  free(plan->chunkBytes);
  free(plan->chunkOff);
  plan->chunkStart = nullptr;
  plan->chunkBytes = nullptr;
  plan->chunkOff = nullptr;
  plan->nPeers = 0;
}

// AllToAll's chunk -> context. Keyed on the rank pair rather than the chunk-plan
// slot, which is what makes it symmetric where ncclHierCollChunkCtx's global
// form is not: A computes (rankA + rankB + j), B computes (rankB + rankA + j),
// and addition commutes. j is the offset within the peer's own chunk range,
// derived identically at both ends from perPeerBytes. Assigns whole peers to
// contexts round-robin at full chunk width, because AllToAll's peers cover every
// local rank and so hit every residue.
static inline int ncclHierCollA2aChunkCtx(int myRank, int peer, int c, int peerBase, int numCtx) {
  if (numCtx <= 1) return 0;
  return (int)(((unsigned)(myRank + peer) + (unsigned)(c - peerBase)) % (unsigned)numCtx);
}

// AllGather's chunk -> context: the global chunk index, so whole peers land on
// contexts at full chunk width. Both ends must pick the same context for a given
// chunk, or a signal is raised on one context and awaited on another.
//
// The global index is symmetric only because AllGather pairs the same local rank
// at both ends, so sender n = (node + s) % nNodes and receiver
// n = (node - s + nNodes) % nNodes both label the pair p = s-1. AllToAll's slot
// index is not symmetric this way; it uses ncclHierCollA2aChunkCtx instead.
//
// The reverse substitution does not work: pair keying agrees here too, but it
// does not spread. AllGather's peers are all the same local rank, so their ranks
// are congruent mod localRanks, and (myRank + peer) collapses whenever that
// shares a factor with numCtx -- to a single context at localRanks == numCtx.
static inline int ncclHierCollChunkCtx(int c, int numCtx) {
  if (numCtx <= 1) return 0;
  return c % numCtx;
}

// Effective number of internal contexts for a hierarchical collective's rail.
// nPeers is how many DISTINCT peers this collective's rail talks to: one per
// remote node for AllGather, every remote rank for AllToAll. It is not the same
// number for both, and using the node count for AllToAll would quietly collapse
// it to a single context at small node counts.
static int ncclHierCollNumCtx(struct ncclRmaProxyState* rmaProxyState, size_t perPeerBytes, int nPeers) {
  int numCtx = rmaProxyState->numIntCtx;
  int64_t numCtxOverride = ncclParamHierCeCollNumCtx();
  if (numCtxOverride > 0) {
    if (numCtxOverride > numCtx) {
      WARN("NCCL_HIER_CE_COLL_NUM_CTX=%lld exceeds provisioned contexts; using %d. "
           "Increase NCCL_NUM_RMA_INT_CTX before init.",
           (long long)numCtxOverride, numCtx);
    }
    return numCtxOverride < numCtx ? (int)numCtxOverride : numCtx;
  }
  // Contexts beyond the rail peer count would stay idle, so cap at the peers
  // available. nPeers is identical on all ranks, so sender and receiver derive
  // the same chunk->context mapping.
  if (nPeers < numCtx) numCtx = nPeers > 1 ? nPeers : 1;
  // Size gate, opt-in only; see NCCL_RMA_MULTI_CTX_THRESHOLD.
  int64_t threshold = ncclParamRmaMultiCtxThreshold();
  if (threshold >= 0 && perPeerBytes < (size_t)threshold) numCtx = 1;
  return numCtx;
}

// Effective context count for the rail-ring path, and for that path only.
//
// The ring is not peer-major: its chunk plan has one peer per direction, so a
// second context can only be reached by narrowing the transfer, not by handing
// a whole peer to another context. It therefore keeps the two guards the direct
// and AllToAll paths no longer need -- single context under graph capture,
// where the narrowing is not paid back, and below the size threshold.
static int ncclHierCollRingNumCtx(struct ncclRmaProxyState* rmaProxyState, size_t perRankBytes, bool persistent) {
  // One peer per direction, so pass the provisioned count to leave the peer cap
  // a no-op; the override and the opt-in threshold still apply.
  int64_t numCtxOverride = ncclParamHierCeCollNumCtx();
  int numCtx = ncclHierCollNumCtx(rmaProxyState, perRankBytes, rmaProxyState->numIntCtx);
  if (numCtxOverride > 0) return numCtx;
  numCtx = std::min(numCtx, HIER_COLL_AG_NUM_CTX_DEFAULT);
  if (persistent) return 1;
  int64_t threshold = ncclParamRmaMultiCtxThreshold();
  if (threshold < 0) threshold = HIER_COLL_AG_RING_MULTI_CTX_THRESHOLD_DEFAULT;
  if (perRankBytes < (size_t)threshold) return 1;
  return numCtx;
}

// Max chunk width for the inter-node put-signal-group. With numCtx > 1, size
// the chunks so each peer's transfer spreads evenly across all contexts: the
// chunk count is a whole multiple of numCtx (one chunk per context, or more
// when a per-context share would exceed HIER_COLL_MAX_CHUNK_SIZE — capping the
// width alone would leave the round-robin stacking every peer's extra chunks
// on the first contexts). Fewer chunks only when the HIER_COLL_CHUNK_ALIGN
// floor binds. With numCtx == 1 this is the plain chunk width. Deterministic
// in (perPeerBytes, numCtx), so sender and receiver derive the same chunking.
static size_t ncclHierCollChunkWidth(size_t perPeerBytes, int numCtx) {
  size_t maxChunk = HIER_COLL_MAX_CHUNK_SIZE;
  // Peer-major callers pass numCtx == 1, skipping the narrowing so only the
  // HIER_COLL_MAX_CHUNK_SIZE cap applies. The cap may still yield several chunks
  // per peer, which the global mapping spreads across contexts.
  if (numCtx > 1) {
    size_t perCtx = DIVUP(perPeerBytes, (size_t)numCtx);
    size_t chunksPerCtx = DIVUP(perCtx, HIER_COLL_MAX_CHUNK_SIZE); // 1 unless the cap binds
    size_t target = alignUp(DIVUP(perPeerBytes, numCtx * chunksPerCtx), HIER_COLL_CHUNK_ALIGN);
    if (target < maxChunk) maxChunk = target;
  }
  return maxChunk;
}

// Chunk width for the rail-ring path. The half-aware branch balances the two
// directions once the ring runs on four or more contexts; below that it returns
// the plain cap.
static size_t ncclHierCollRingChunkWidth(size_t perRankBytes, size_t cwBytes, size_t ccwBytes, int numCtx) {
  size_t maxChunk = ncclHierCollChunkWidth(perRankBytes, numCtx);
  if (numCtx < 4 || perRankBytes < HIER_COLL_AG_RING_HALF_AWARE_THRESHOLD) {
    return maxChunk;
  }

  size_t halfBytes = std::max(cwBytes, ccwBytes);
  if (halfBytes == 0) return maxChunk;

  size_t halfAware = alignUp(DIVUP(halfBytes, (size_t)numCtx), HIER_COLL_CHUNK_ALIGN);
  halfAware = std::min(halfAware, HIER_COLL_MAX_CHUNK_SIZE);
  halfAware = std::max(halfAware, HIER_COLL_AG_RING_MIN_HALF_AWARE_CHUNK);
  return std::min(maxChunk, halfAware);
}

ncclHierCeChunkConfig ncclHierCeAllGatherChunkConfig(size_t perRankBytes, int numCtx, ncclCeMethodId method) {
  size_t bytes = perRankBytes;
  size_t width, roundChunks = 0;
  bool pipe = method == ncclCeMethodId_AllGather_HierPipe;
  if (pipe && bytes == 0) return {1, 0, 0};
  if (method == ncclCeMethodId_AllGather_HierRing) {
    size_t cw = perRankBytes <= 1 ? perRankBytes : perRankBytes / 2;
    size_t ccw = perRankBytes - cw;
    width = ncclHierCollRingChunkWidth(perRankBytes, cw, ccw, numCtx);
    bytes = std::max(cw, ccw);
    roundChunks = DIVUP(cw, width) + DIVUP(ccw, width);
  } else {
    width = ncclHierCollChunkWidth(perRankBytes, pipe ? numCtx : 1);
  }
  size_t count = DIVUP(bytes, width);
  int tailSplits = 0;
  if (pipe && ncclParamHierCeCollAgGeometricTail()) {
    size_t uniform = ncclHierCollUniformChunkBytes(bytes, count);
    size_t last = bytes - (count - 1) * uniform;
    tailSplits = ncclHierCollTailSplits(count, numCtx, uniform, last, HIER_COLL_GEOMETRIC_TAIL_MIN_CHUNK);
  }
  return {count, tailSplits, roundChunks};
}

// Cross-node rail-sync entry barrier for the hierarchical CE collectives.
static ncclResult_t ncclRailSync(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                                 struct ncclKernelPlan* plan, int ctx, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;
  int localRank = comm->localRank;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  bool persistent = plan->persistent;

  // No remote nodes -> nothing to barrier across; fast-path no-op.
  if (nRemoteNodes <= 0) return ncclSuccess;

  int* railPeers = nullptr;
  int* railSigOnes = nullptr;
  int* railSignalIdxs = nullptr;
  // One signal-only put op per rail peer, packed into a single group desc.
  struct ncclRmaPutSignalOp* groupOps = nullptr;
  struct ncclRmaProxyDesc* groupDesc = nullptr;
  struct ncclRmaProxyDesc* waitDesc = nullptr;
  CUstreamBatchMemOpParams* putBatch = nullptr;
  CUstreamBatchMemOpParams* waitBatch = nullptr;

  NCCLCHECKGOTO(ncclCalloc(&railPeers, nRemoteNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&railSigOnes, nRemoteNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&railSignalIdxs, nRemoteNodes), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, nRemoteNodes), ret, fail);

  // Build one signal-only put op per rail peer
  {
    int idx = 0;
    for (int n = 0; n < nNodes; n++) {
      if (n == comm->node) continue;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];
      railPeers[idx] = railPeer;
      railSigOnes[idx] = 1;

      NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, rmaProxyCtx, ctx, persistent,
                                           /*srcWin=*/nullptr, /*srcOff=*/0,
                                           /*peerWin=*/nullptr, /*peerOff=*/0,
                                           /*size=*/0, railPeer, /*signalIdx=*/0, NCCL_SIGNAL_HOST, &groupOps[idx]),
                    ret, fail);
      idx++;
    }
  }

  // Build the group put desc
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, 1), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, rmaProxyCtx, plan, nRemoteNodes, &groupOps, ctx, groupDesc), ret,
                fail);

  // Build one wait descriptor that covers all nRemoteNodes inbound signals.
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, 1), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, rmaProxyCtx, plan, nRemoteNodes, &railPeers, &railSigOnes,
                                          &railSignalIdxs, waitDesc),
                ret, fail);

  // ------------------------------------------------------------------
  // Stage 1: issue the group put (start + done) as one batch.
  // ------------------------------------------------------------------
  {
    int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
    int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
    int putBatchOps = startOps + doneOps;

    NCCLCHECKGOTO(ncclCalloc(&putBatch, putBatchOps), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc, &putBatch[0]), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc, &putBatch[startOps]), ret, fail);

    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(rmaProxyCtx, &groupDesc), ret, fail);
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, putBatchOps, putBatch), ret, fail);
  }

  // ------------------------------------------------------------------
  // Stage 2: issue the inbound-signal wait as a separate batch.
  // ------------------------------------------------------------------
  {
    int waitOps = ncclRmaProxyWaitNumStreamOps(waitDesc);
    NCCLCHECKGOTO(ncclCalloc(&waitBatch, waitOps), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyWaitParams(rmaProxyCtx, waitDesc, waitBatch), ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(rmaProxyCtx, &waitDesc), ret, fail);
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitOps, waitBatch), ret, fail);
  }

exit:
  free(putBatch);
  free(waitBatch);
  if (groupDesc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc);
  if (waitDesc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc);
  free(groupOps);
  free(railPeers);
  free(railSigOnes);
  free(railSignalIdxs);
  return ret;
fail:
  goto exit;
}

// Variant specialized for the 1-peer / 2-peer wait cases used by the retained
// hierarchical ring allgather implementation. It merges the clockwise and
// counterclockwise entries when they resolve to the same peer.
static ncclResult_t ncclProxyBuildWaitPeersRing(struct ncclComm* comm, struct ncclRmaProxyCtx* rmaProxyCtx,
                                                struct ncclKernelPlan* plan, int npeers, const int* peersIn,
                                                const int* nsignalsIn, struct ncclRmaProxyDesc** waitDescOut) {
  ncclResult_t ret = ncclSuccess;

  int realPeers = 0;
  int mergedPeers[2] = {0, 0};
  int mergedSignals[2] = {0, 0};
  int* waitPeers = nullptr;
  int* waitSigCounts = nullptr;
  int* waitSignalIdxs = nullptr;
  struct ncclRmaProxyDesc* waitDesc = nullptr;

  *waitDescOut = nullptr;
  if (npeers <= 0) return ncclSuccess;
  if (npeers > 2) return ncclInternalError;

  if (npeers == 1) {
    if (nsignalsIn[0] > 0) {
      mergedPeers[0] = peersIn[0];
      mergedSignals[0] = nsignalsIn[0];
      realPeers = 1;
    }
  } else if (npeers == 2) {
    int sig0 = nsignalsIn[0];
    int sig1 = nsignalsIn[1];
    if (sig0 > 0) {
      mergedPeers[0] = peersIn[0];
      mergedSignals[0] = sig0;
      realPeers = 1;
    }
    if (sig1 > 0) {
      if (realPeers > 0 && mergedPeers[0] == peersIn[1]) {
        mergedSignals[0] += sig1;
      } else {
        mergedPeers[realPeers] = peersIn[1];
        mergedSignals[realPeers] = sig1;
        realPeers++;
      }
    }
  }
  if (realPeers == 0) goto exit;

  NCCLCHECKGOTO(ncclCalloc(&waitPeers, realPeers), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, realPeers), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, realPeers), ret, fail);
  for (int i = 0; i < realPeers; i++) {
    waitPeers[i] = mergedPeers[i];
    waitSigCounts[i] = mergedSignals[i];
  }

  NCCLCHECKGOTO(ncclCalloc(&waitDesc, 1), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, rmaProxyCtx, plan, realPeers, &waitPeers, &waitSigCounts,
                                          &waitSignalIdxs, waitDesc),
                ret, fail);
  *waitDescOut = waitDesc;
  waitDesc = nullptr;

exit:
  if (waitDesc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  return ret;
fail:
  goto exit;
}

// Hierarchical AllGather: railed all-to-all inter-node + intra-node CE scatter.
// Each per-rank slice is split into chunks. A single PutGroup descriptor
// bundles all nRemoteNodes * nChunks puts.
//
// DAG on the user stream:
//   RailSync                    // cross-node entry barrier (net + wait)
//   PutGroupSubmit              // one memop fires all network puts in parallel
//   IntraNodeBarrier            // gates LSA peers' recvbuf writes; runs while proxy is in flight
//   SelfBcast                   // CE scatter of own slice to LSA peers
//   for (peer, chunk) in shift order:
//     wait for chunk's signal; CE-scatter it to local peers via LSA
//   PutGroupDone                // one memop blocks until all network puts complete
//   IntraNodeBarrier            // gates user code reading recvbuf

static ncclResult_t ncclHierCeAllGatherDirect(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Distribute the cross-node rail puts/waits across the NCCL-internal RMA proxy
  // contexts [numRmaCtx, numRmaCtx + numIntCtx); the user-addressable contexts
  // [0, numRmaCtx) are never touched by the collective. baseCtx is the first
  // internal context, and the global chunk index c maps to baseCtx + c%numCtx,
  // so whole peers land on contexts at full chunk width (ncclHierCollChunkCtx).
  // Both ranks build the same chunk plan, so sender and receiver agree on each
  // chunk's context (a signal raised on context c is awaited on context c).
  // RailSync stays on the first internal context. Direct defaults to one
  // context; an explicit context override can distribute chunks across more.
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int localRank = comm->localRank;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  bool persistent = plan->persistent;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perRankBytes = args->nElts * args->eltSize;
  int numCtx = ncclHierCeAllGatherNumCtx(comm, perRankBytes, persistent, ncclCeMethodId_AllGather_HierDirect);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];

  // Per-(peer, chunk) plan.
  struct ncclHierChunkPlan chunkPlan = {};
  // Inter-node put-signal-group: one descriptor per RMA proxy context. The per-ctx
  // arrays are calloc'd (null-initialized) so the exit path frees them uniformly.
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr; // [numCtx] ops assigned per ctx
  int* ctxFill = nullptr; // [numCtx] running fill index
  struct ncclRmaProxyDesc** groupDesc = nullptr; // [numCtx]
  struct ncclRmaPutSignalOp** groupOps = nullptr; // [numCtx]
  // Start/done memop params for all active contexts, one contiguous slice per
  // context, so each phase fires a single stream batch instead of one per ctx.
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams = nullptr; // [nActiveCtx * startOps]
  CUstreamBatchMemOpParams* groupDoneParams = nullptr; // [nActiveCtx * doneOps]
  // Start/done wait memops
  int nWaitTotal = 0;
  struct ncclRmaProxyDesc** waitDesc = nullptr; // [nWaitTotal]
  struct ncclRmaProxyCtx** waitCtx = nullptr; // [nWaitTotal]
  int* waitPeers = nullptr;
  int* waitSigCounts = nullptr;
  int* waitSignalIdxs = nullptr;
  int waitStartOps = 0;
  int waitDoneOps = 0;
  CUstreamBatchMemOpParams* waitStartParams = nullptr; // [nWaitTotal * waitStartOps]
  CUstreamBatchMemOpParams* waitDoneParams = nullptr; // [nWaitTotal * waitDoneOps]
  // Batch-ops scratch for intra-node broadcast.
  struct ncclCeBatchOpsParams ceBcastOps = {};
  // Batch-ops scratch for per-chunk intra-node CE scatter.
  struct ncclCeBatchOpsParams ceScatterOps = {};

  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // ====================================================================
  // Phase 2: Start all inter-node puts (one group descriptor per context, chunked)
  // ====================================================================
  {
    // Whole peers to contexts at full chunk width, at every size: pass 1 so the
    // per-context narrowing in ncclHierCollChunkWidth is skipped. That narrowing
    // is reached only by the rail-ring path now.
    size_t maxChunk = ncclHierCollChunkWidth(perRankBytes, 1);
    NCCLCHECKGOTO(ncclHierCollBuildChunk(perRankBytes, nRemoteNodes, maxChunk, &chunkPlan), ret, fail);

    // Window-relative offsets
    size_t srcWinOffset = (const uint8_t*)sendbuff - (const uint8_t*)sendWin->userPtr;
    size_t peerWinOffset = ((const uint8_t*)recvbuff + myRank * perRankBytes) - (const uint8_t*)recvWin->userPtr;

    // Pass 1: count ops per context. Each chunk goes to ctx (c % numCtx) by its
    // global chunk index, so every rank agrees on a chunk's context.
    for (int s = 1; s < nNodes; s++) {
      int p = s - 1;
      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        ctxOps[ncclHierCollChunkCtx(c, numCtx)]++;
      }
    }

    // Allocate ops array + descriptor for each active context, then one memop
    // param slice per active context.
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      NCCLCHECKGOTO(ncclCalloc(&groupOps[k], ctxOps[k]), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDesc[k], 1), ret, fail);
      nActiveCtx++;
    }
    NCCLCHECKGOTO(ncclCalloc(&groupStartParams, (size_t)nActiveCtx * startOps), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&groupDoneParams, (size_t)nActiveCtx * doneOps), ret, fail);

    // Pass 2: build each chunk's put op into its context's ops array.
    for (int s = 1; s < nNodes; s++) {
      int p = s - 1; // peer index in plan
      int n = (comm->node + s) % nNodes;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];

      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        int k = ncclHierCollChunkCtx(c, numCtx);
        size_t subBytes = chunkPlan.chunkBytes[c];
        size_t off = chunkPlan.chunkOff[c];

        NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k],
                                             baseCtx + k, persistent, sendWin, srcWinOffset + off, recvWin,
                                             peerWinOffset + off, subBytes, railPeer, /*signalIdx=*/0, NCCL_SIGNAL_HOST,
                                             &groupOps[k][ctxFill[k]++]),
                      ret, fail);
      }
    }

    // Build and enqueue each active context's group descriptor, then fire all
    // the start memops as one stream batch.
    int a = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, pc, plan, ctxOps[k], &groupOps[k], baseCtx + k, groupDesc[k]),
                    ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc[k], groupStartParams + a * startOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc[k], groupDoneParams + a * doneOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &groupDesc[k]), ret, fail);
      a++;
    }
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * startOps, groupStartParams), ret, fail);
  }

  // ====================================================================
  // Phase 3: Initial intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // ====================================================================
  // Phase 4: Self-broadcast (intra-node CE Broadcast of own chunk)
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceBcastOps, lsaSize), ret, fail);
  {
    uint8_t* myRecvSlot = (uint8_t*)recvbuff + myRank * perRankBytes;
    size_t offset = myRecvSlot - (uint8_t*)recvWin->userPtr;

    if (args->hierCeCopy.selfMc) {
      // Single multicast write covers self + all LSA peers; no self-copy needed.
      void* mcDstPtr;
      NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, offset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
      ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
      ceBcastOps.dsts[ceBcastOps.numOps] = (void*)mcDstPtr;
      ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
      ceBcastOps.numOps++;
    } else {
      // Out-of-place: copy own data to own recvbuf slot
      if (myRecvSlot != (const uint8_t*)sendbuff) {
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = (void*)myRecvSlot;
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }

      // Broadcast to all other LSA peers
      for (int r = 1; r < lsaSize; r++) {
        int targetLsaRank = (myLsaRank + r) % lsaSize;
        void* peerBuf;
        NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, offset, targetLsaRank, &peerBuf), ret, fail);
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = peerBuf;
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }
    }

    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceBcastOps, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 5: Wait for each (peer, chunk) + intra-node CE scatter (pipelined)
  // ====================================================================
  {
    // Pass A: build and enqueue every (peer, chunk) wait descriptor
    // Split start and done phases into separate arrays to allow for overlap.
    nWaitTotal = chunkPlan.chunkStart[nRemoteNodes];
    NCCLCHECKGOTO(ncclCalloc(&waitDesc, nWaitTotal), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&waitCtx, nWaitTotal), ret, fail);

    for (int s = 1; s < nNodes; s++) {
      int p = s - 1;
      int n = (comm->node - s + nNodes) % nNodes;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];
      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        int k = ncclHierCollChunkCtx(c, numCtx);
        waitCtx[c] = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        NCCLCHECKGOTO(ncclCalloc(&waitPeers, 1), ret, fail);
        NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, 1), ret, fail);
        NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, 1), ret, fail);
        waitPeers[0] = railPeer;
        waitSigCounts[0] = 1;
        NCCLCHECKGOTO(ncclCalloc(&waitDesc[c], 1), ret, fail);
        NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, waitCtx[c], plan, 1, &waitPeers, &waitSigCounts, &waitSignalIdxs,
                                                waitDesc[c]),
                      ret, fail);
      }
    }

    if (nWaitTotal > 0) {
      waitStartOps = ncclRmaProxyWaitStartNumOps(waitDesc[0]);
      waitDoneOps = ncclRmaProxyWaitDoneNumOps(waitDesc[0]);
      NCCLCHECKGOTO(ncclCalloc(&waitStartParams, (size_t)nWaitTotal * waitStartOps), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, (size_t)nWaitTotal * waitDoneOps), ret, fail);
    }
    // Done params consume each context's expected-signal counters in call order
    for (int c = 0; c < nWaitTotal; c++) {
      if (waitStartParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[c], waitStartParams + (size_t)c * waitStartOps), ret, fail);
      }
      if (waitDoneParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(waitCtx[c], waitDesc[c], waitDoneParams + (size_t)c * waitDoneOps),
                      ret, fail);
      }
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(waitCtx[c], &waitDesc[c]), ret, fail);
    }

    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nWaitTotal * waitStartOps, waitStartParams), ret, fail);

    // Pass B: block on each chunk in turn and scatter it as it lands. The
    // blocking ops still retire in order, so the per-chunk pipelining (scatter
    // chunk c while c+1 is still in flight) is unchanged.
    for (int s = 1; s < nNodes; s++) {
      int p = s - 1; // peer index in plan
      int n = (comm->node - s + nNodes) % nNodes;
      int railPeer = comm->nodeRanks[n].localRankToRank[localRank];
      size_t peerSliceOffset = railPeer * perRankBytes;

      for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
        size_t subBytes = chunkPlan.chunkBytes[c];
        size_t off = chunkPlan.chunkOff[c];

        uint8_t* chunkSlot = (uint8_t*)recvbuff + peerSliceOffset + off;
        size_t winOffset = chunkSlot - (uint8_t*)recvWin->userPtr;

        // ----- Wait for this sub-chunk's signal from railPeer on the chunk's context -----
        if (waitDoneOps > 0) {
          NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOps, waitDoneParams + (size_t)c * waitDoneOps), ret,
                        fail);
        }

        // ----- CE scatter this sub-chunk to all other LSA peers -----
        NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceScatterOps, lsaSize), ret, fail);
        if (args->hierCeCopy.remoteMc) {
          // One multicast write covers all LSA peers (including self, which
          // already has the data — harmless self-store).
          void* mcDstPtr;
          NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, winOffset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
          ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
          ceScatterOps.dsts[ceScatterOps.numOps] = (void*)mcDstPtr;
          ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
          ceScatterOps.numOps++;
        } else {
          for (int r = 1; r < lsaSize; r++) {
            int targetLsaRank = (myLsaRank + r) % lsaSize;
            void* peerBuf;
            NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, winOffset, targetLsaRank, &peerBuf), ret, fail);
            ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
            ceScatterOps.dsts[ceScatterOps.numOps] = peerBuf;
            ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
            ceScatterOps.numOps++;
          }
        }

        NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceScatterOps, stream, args), ret, fail);
        ncclCeFreeBatchOpsParams(&ceScatterOps);
      }
    }
  }

  // ====================================================================
  // Phase 6: Wait for all outgoing data puts to complete (all contexts, one batch)
  // ====================================================================
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams), ret, fail);

  // ====================================================================
  // Phase 7: Final intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceBcastOps);
  ncclCeFreeBatchOpsParams(&ceScatterOps);
  for (int k = 0; groupOps && k < numCtx; k++) free(groupOps[k]);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  free(groupOps);
  free(groupStartParams);
  free(groupDoneParams);
  free(groupDesc);
  free(ctxOps);
  free(ctxFill);
  if (waitDesc != nullptr) {
    for (int c = 0; c < nWaitTotal; c++) {
      if (waitDesc[c] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[c]);
    }
  }
  free(waitDesc);
  free(waitCtx);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  free(waitStartParams);
  free(waitDoneParams);
  ncclHierCollFreeChunkPlan(&chunkPlan);
  return ret;
fail:
  goto exit;
}

static int ncclHierAllGatherPipeNumCtx(struct ncclRmaProxyState* rmaProxyState, size_t perPeerBytes) {
  int64_t numCtxOverride = ncclParamHierCeCollNumCtx();
  int target = numCtxOverride > 0 ? (int)numCtxOverride : HIER_COLL_AG_NUM_CTX_DEFAULT;
  int numCtx = std::min(target, rmaProxyState->numIntCtx);
  int64_t threshold = ncclParamHierCeCollAgMultiCtxThreshold();
  if (threshold < 0) threshold = HIER_COLL_AG_MULTI_CTX_THRESHOLD_DEFAULT;
  if (perPeerBytes < (size_t)threshold) numCtx = 1;
  return numCtx;
}

int ncclHierCeAllGatherNumCtx(struct ncclComm* comm, size_t perRankBytes, bool captured, ncclCeMethodId method) {
  struct ncclRmaProxyState* proxy = &comm->rmaState.rmaProxyState;
  if (method == ncclCeMethodId_AllGather_HierDirect)
    return ncclParamHierCeCollNumCtx() > 0 ? ncclHierCollNumCtx(proxy, perRankBytes, comm->nNodes - 1) : 1;
  if (method == ncclCeMethodId_AllGather_HierPipe) return ncclHierAllGatherPipeNumCtx(proxy, perRankBytes);
  return ncclHierCollRingNumCtx(proxy, perRankBytes, captured);
}

template <typename Plan>
static ncclResult_t ncclProxyWaitOnePeer(struct ncclComm* comm, struct ncclRmaProxyCtx* proxyCtx, Plan* plan,
                                         cudaStream_t stream, int peer, int nsignals) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaProxyDesc* desc = nullptr;
  CUstreamBatchMemOpParams* params = nullptr;
  int nOps;
  NCCLCHECKGOTO(ncclProxyBuildWaitPeersRing(comm, proxyCtx, plan, 1, &peer, &nsignals, &desc), ret, fail);
  if (desc == nullptr) goto exit;
  nOps = ncclRmaProxyWaitNumStreamOps(desc);
  NCCLCHECKGOTO(ncclCalloc(&params, nOps), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyWaitParams(proxyCtx, desc, params), ret, fail);
  NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(proxyCtx, &desc), ret, fail);
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nOps, params), ret, fail);
exit:
  free(params);
  if (desc != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &desc);
  return ret;
fail:
  goto exit;
}

// Resources shared by the paced algorithm's repeated send-issue calls.
struct ncclHierCeAllGatherPipeSendCtx {
  int numCtx;
  int baseCtx;
  int* ctxOps; // [numCtx]
  int* ctxFill; // [numCtx]
  struct ncclRmaProxyDesc** groupDesc; // [numCtx]
  struct ncclRmaPutSignalOp** groupOps; // [numCtx]
  CUstreamBatchMemOpParams* groupStartParams; // [numCtx * startOps]
  CUstreamBatchMemOpParams* groupDoneParams; // [(nNodes-1) * numCtx * doneOps]
  int nDoneGroups;
};

// Build this rank's slice put group to sendPeer, spread its chunks across the
// internal contexts, and fire this peer's start memops.
template <typename Plan>
static ncclResult_t ncclHierCeAllGatherPipeIssueSend(struct ncclComm* comm, ncclCeCollArgs* args, Plan* plan,
                                                     bool persistent, cudaStream_t stream,
                                                     const struct ncclHierChunkPlan* chunkPlan,
                                                     struct ncclHierCeAllGatherPipeSendCtx* sendCtx, int sendPeer) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perRankBytes = args->nElts * args->eltSize;
  size_t srcWinOffset = (const uint8_t*)args->sendBuff - (const uint8_t*)sendWin->userPtr;
  size_t peerWinOffset =
    ((const uint8_t*)args->recvBuff + (size_t)comm->rank * perRankBytes) - (const uint8_t*)recvWin->userPtr;
  int numCtx = sendCtx->numCtx;
  int baseCtx = sendCtx->baseCtx;
  int nChunks = chunkPlan->chunkStart[1];
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int nActiveCtx = 0;

  memset(sendCtx->ctxOps, 0, (size_t)numCtx * sizeof(int));
  memset(sendCtx->ctxFill, 0, (size_t)numCtx * sizeof(int));
  for (int c = 0; c < nChunks; c++) sendCtx->ctxOps[c % numCtx]++;

  for (int k = 0; k < numCtx; k++) {
    if (sendCtx->ctxOps[k] == 0) continue;
    NCCLCHECKGOTO(ncclCalloc(&sendCtx->groupOps[k], sendCtx->ctxOps[k]), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&sendCtx->groupDesc[k], 1), ret, fail);
  }

  for (int c = 0; c < nChunks; c++) {
    int k = c % numCtx;
    size_t subBytes = chunkPlan->chunkBytes[c];
    size_t off = chunkPlan->chunkOff[c];
    NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k],
                                         baseCtx + k, persistent, sendWin, srcWinOffset + off, recvWin,
                                         peerWinOffset + off, subBytes, sendPeer, /*signalIdx=*/0, NCCL_SIGNAL_HOST,
                                         &sendCtx->groupOps[k][sendCtx->ctxFill[k]++]),
                  ret, fail);
  }

  for (int k = 0; k < numCtx; k++) {
    if (sendCtx->ctxOps[k] == 0) continue;
    struct ncclRmaProxyCtx* proxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
    NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, proxyCtx, plan, sendCtx->ctxOps[k], &sendCtx->groupOps[k],
                                                baseCtx + k, sendCtx->groupDesc[k]),
                  ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(sendCtx->groupDesc[k],
                                                  sendCtx->groupStartParams + nActiveCtx * startOps),
                  ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(sendCtx->groupDesc[k],
                                                 sendCtx->groupDoneParams + sendCtx->nDoneGroups * doneOps),
                  ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(proxyCtx, &sendCtx->groupDesc[k]), ret, fail);
    nActiveCtx++;
    sendCtx->nDoneGroups++;
  }
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * startOps, sendCtx->groupStartParams), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}

// Paced direct all-to-all variant of the hierarchical AllGather rail exchange.
// It keeps only a bounded number of peer sends in flight and clocks each later
// send from observed receive progress.
template <typename Plan>
static ncclResult_t runHierCeAllGatherPipe(struct ncclComm* comm, struct ncclCeCollArgs* args, cudaStream_t stream,
                                           Plan* plan, bool captured) {
  ncclResult_t ret = ncclSuccess;
  struct ncclHierCeAllGatherPipeSendCtx sendCtx = {};
  struct ncclHierChunkPlan chunkPlan = {};
  struct ncclHierChunkPlan tailChunkPlan = {};
  struct ncclCeBatchOpsParams batchOps = {};

  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perRankBytes = args->nElts * args->eltSize;
  int myRank = comm->rank;
  int localRank = comm->localRank;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  int numCtx = ncclHierAllGatherPipeNumCtx(rmaProxyState, perRankBytes);
  int baseCtx = comm->config.numRmaCtx;
  int startOps = ncclRmaProxyPutGroupStartNumOps(captured);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(captured);
  size_t maxChunk;
  int lsaSize = comm->devrState.lsaTeamSize;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int copiesPerChunk = args->hierCeCopy.remoteMc ? 1 : std::max(lsaSize - 1, 0);
  int64_t depthOverride = ncclParamHierCeCollAgRailPipeDepth();
  int depth = depthOverride > 0 ? (int)depthOverride : (nNodes >= 16 ? 4 : 1);
  if (depth > nRemoteNodes) depth = nRemoteNodes;

  sendCtx.numCtx = numCtx;
  sendCtx.baseCtx = baseCtx;
  NCCLCHECKGOTO(ncclCalloc(&sendCtx.ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&sendCtx.ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&sendCtx.groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&sendCtx.groupOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&sendCtx.groupStartParams, (size_t)numCtx * startOps), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&sendCtx.groupDoneParams, (size_t)nRemoteNodes * numCtx * doneOps), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx], plan, baseCtx,
                             stream),
                ret, fail);

  maxChunk = ncclHierCollChunkWidth(perRankBytes, numCtx);
  NCCLCHECKGOTO(ncclHierCollBuildChunk(perRankBytes, 1, maxChunk, &chunkPlan), ret, fail);
  if (ncclParamHierCeCollAgGeometricTail() != 0) {
    NCCLCHECKGOTO(ncclHierCollBuildGeometricTail(&chunkPlan, numCtx, HIER_COLL_GEOMETRIC_TAIL_MIN_CHUNK,
                                                 &tailChunkPlan),
                  ret, fail);
  }

  // ====================================================================
  // Phase 2: Start initial inter-node puts (one group descriptor per context and peer)
  // ====================================================================
  for (int s = 1; s <= depth; s++) {
    int sendNode = (comm->node + s) % nNodes;
    const struct ncclHierChunkPlan* sendPlan =
      tailChunkPlan.chunkStart != nullptr && s == nRemoteNodes ? &tailChunkPlan : &chunkPlan;
    NCCLCHECKGOTO(ncclHierCeAllGatherPipeIssueSend(comm, args, plan, captured, stream, sendPlan, &sendCtx,
                                                   comm->nodeRanks[sendNode].localRankToRank[localRank]),
                  ret, fail);
  }

  // ====================================================================
  // Phase 3: Initial intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // ====================================================================
  // Phase 4: Self-broadcast (intra-node CE broadcast of own chunk)
  // ====================================================================
  {
    uint8_t* selfSlot = (uint8_t*)recvbuff + (size_t)myRank * perRankBytes;
    size_t selfOffset = selfSlot - (uint8_t*)recvWin->userPtr;
    NCCLCHECKGOTO(ncclCeLsaBcast(comm, args, stream, recvWin, selfOffset, sendbuff, perRankBytes,
                                 args->hierCeCopy.selfMc),
                  ret, fail);
  }

  // ====================================================================
  // Phase 5: Consume inbound chunks, issue remaining puts, and scatter locally
  // ====================================================================
  for (int s = 1; s < nNodes; s++) {
    int nextSendStep = s + depth;
    int nextSendPeer = -1;
    if (nextSendStep <= nRemoteNodes) {
      int sendNode = (comm->node + nextSendStep) % nNodes;
      nextSendPeer = comm->nodeRanks[sendNode].localRankToRank[localRank];
    }

    const struct ncclHierChunkPlan* recvPlan =
      tailChunkPlan.chunkStart != nullptr && s == nRemoteNodes ? &tailChunkPlan : &chunkPlan;
    const struct ncclHierChunkPlan* sendPlan =
      tailChunkPlan.chunkStart != nullptr && nextSendStep == nRemoteNodes ? &tailChunkPlan : &chunkPlan;
    int recvNode = (comm->node - s + nNodes) % nNodes;
    int recvPeer = comm->nodeRanks[recvNode].localRankToRank[localRank];
    int nChunks = recvPlan->chunkStart[1];

    if (copiesPerChunk > 0 && nChunks > 0) {
      int waveChunks = std::min(nChunks, numCtx);
      NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&batchOps, waveChunks * copiesPerChunk), ret, fail);
    }

    for (int c = 0; c < nChunks; c++) {
      size_t subBytes = recvPlan->chunkBytes[c];
      size_t off = recvPlan->chunkOff[c];
      int k = c % numCtx;

      NCCLCHECKGOTO(ncclProxyWaitOnePeer(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k], plan,
                                         stream, recvPeer, /*nsignals=*/1),
                    ret, fail);

      if (c == 0 && nextSendPeer >= 0) {
        NCCLCHECKGOTO(ncclHierCeAllGatherPipeIssueSend(comm, args, plan, captured, stream, sendPlan, &sendCtx,
                                                       nextSendPeer),
                      ret, fail);
      }

      uint8_t* chunkSlot = (uint8_t*)recvbuff + (size_t)recvPeer * perRankBytes + off;
      size_t winOffset = chunkSlot - (uint8_t*)recvWin->userPtr;
      if (args->hierCeCopy.remoteMc) {
        void* mcDstPtr = nullptr;
        NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, winOffset, ncclTeamLsa(comm), &mcDstPtr), ret, fail);
        batchOps.srcs[batchOps.numOps] = chunkSlot;
        batchOps.dsts[batchOps.numOps] = mcDstPtr;
        batchOps.sizes[batchOps.numOps++] = subBytes;
      } else {
        for (int r = 1; r < lsaSize; r++) {
          int targetLsaRank = (myLsaRank + r) % lsaSize;
          void* peerBuf = nullptr;
          NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, winOffset, targetLsaRank, &peerBuf), ret, fail);
          batchOps.srcs[batchOps.numOps] = chunkSlot;
          batchOps.dsts[batchOps.numOps] = peerBuf;
          batchOps.sizes[batchOps.numOps++] = subBytes;
        }
      }

      bool waveDone = ((c + 1) % numCtx == 0) || c + 1 == nChunks;
      if (waveDone && batchOps.numOps > 0) {
        NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &batchOps, stream, args), ret, fail);
        batchOps.numOps = 0;
      }
    }
    ncclCeFreeBatchOpsParams(&batchOps);
  }

  // ====================================================================
  // Phase 6: Wait for all outgoing data puts to complete
  // ====================================================================
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, sendCtx.nDoneGroups * doneOps, sendCtx.groupDoneParams), ret, fail);

  // ====================================================================
  // Phase 7: Final intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&batchOps);
  for (int k = 0; sendCtx.groupOps && k < numCtx; k++) free(sendCtx.groupOps[k]);
  if (sendCtx.groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (sendCtx.groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &sendCtx.groupDesc[k]);
    }
  }
  free(sendCtx.groupOps);
  free(sendCtx.groupStartParams);
  free(sendCtx.groupDoneParams);
  free(sendCtx.groupDesc);
  free(sendCtx.ctxOps);
  free(sendCtx.ctxFill);
  ncclHierCollFreeChunkPlan(&chunkPlan);
  ncclHierCollFreeChunkPlan(&tailChunkPlan);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclHierCeAllGatherPipe(ncclComm* comm, ncclCeCollArgs* args, cudaStream_t stream,
                                     ncclCeSchedStreamPlan* plan, bool captured) {
  return runHierCeAllGatherPipe(comm, args, stream, plan, captured);
}

struct ncclHierCeAllGatherRingRound {
  int originRankSendCw;
  int originRankSendCcw;
  int originRankRecvCw;
  int originRankRecvCcw;
  struct ncclDevrWindow* srcWinHostCw;
  struct ncclDevrWindow* srcWinHostCcw;
  size_t srcBaseOffsetCw;
  size_t dstBaseOffsetCw;
  size_t srcBaseOffsetCcw;
  size_t dstBaseOffsetCcw;
};

// State consumed by the round-issue helper. The main ring routine owns the
// arrays and chunk plans; grouping the round-specific fields here keeps
// descriptor construction independent from setup, receive, and cleanup.
struct ncclHierCeAllGatherRingIssueState {
  int numCtx;
  int baseCtx;
  int nActiveCtx;
  int sendRailPeerCw;
  int sendRailPeerCcw;
  int* ctxOps;
  int* ctxFill;
  int* activeCtxs;
  struct ncclHierChunkPlan* cwChunkPlan;
  struct ncclHierChunkPlan* ccwChunkPlan;
  struct ncclRmaProxyDesc** groupDesc;
  struct ncclRmaPutSignalOp** groupOps;
  CUstreamBatchMemOpParams** groupStartParams;
  CUstreamBatchMemOpParams** groupDoneParams;
  struct ncclHierCeAllGatherRingRound* rounds;
};

// Build and submit one bidirectional forwarding round. Two parameter slots are
// alternated by the caller so the next round can be submitted before the
// current round's local CE fanout and completion retirement.
static ncclResult_t ncclHierCeAllGatherRingIssueRound(struct ncclComm* comm, struct ncclKernelPlan* plan,
                                                      cudaStream_t stream, struct ncclHierCeAllGatherRingIssueState* st,
                                                      int step, int slot) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  struct ncclDevrWindow* recvWin = plan->ceCollArgs->recvWin;
  struct ncclHierCeAllGatherRingRound* round = &st->rounds[step];
  int startOps = ncclRmaProxyPutGroupStartNumOps(plan->persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(plan->persistent);

  memset(st->ctxFill, 0, (size_t)st->numCtx * sizeof(int));
  for (int ai = 0; ai < st->nActiveCtx; ai++) {
    int k = st->activeCtxs[ai];
    NCCLCHECKGOTO(ncclCalloc(&st->groupOps[k], st->ctxOps[k]), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&st->groupDesc[k], 1), ret, fail);
  }

  if (st->cwChunkPlan->chunkStart != nullptr) {
    for (int c = st->cwChunkPlan->chunkStart[0]; c < st->cwChunkPlan->chunkStart[1]; c++) {
      int k = c % st->numCtx;
      size_t subBytes = st->cwChunkPlan->chunkBytes[c];
      size_t off = st->cwChunkPlan->chunkOff[c];
      NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[st->baseCtx + k],
                                           st->baseCtx + k, plan->persistent, round->srcWinHostCw,
                                           round->srcBaseOffsetCw + off, recvWin, round->dstBaseOffsetCw + off,
                                           subBytes, st->sendRailPeerCw,
                                           /*signalIdx=*/0, NCCL_SIGNAL_HOST, &st->groupOps[k][st->ctxFill[k]++]),
                    ret, fail);
    }
  }
  if (st->ccwChunkPlan->chunkStart != nullptr) {
    for (int c = st->ccwChunkPlan->chunkStart[0]; c < st->ccwChunkPlan->chunkStart[1]; c++) {
      int k = c % st->numCtx;
      size_t subBytes = st->ccwChunkPlan->chunkBytes[c];
      size_t off = st->ccwChunkPlan->chunkOff[c];
      NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[st->baseCtx + k],
                                           st->baseCtx + k, plan->persistent, round->srcWinHostCcw,
                                           round->srcBaseOffsetCcw + off, recvWin, round->dstBaseOffsetCcw + off,
                                           subBytes, st->sendRailPeerCcw,
                                           /*signalIdx=*/0, NCCL_SIGNAL_HOST, &st->groupOps[k][st->ctxFill[k]++]),
                    ret, fail);
    }
  }

  for (int ai = 0; ai < st->nActiveCtx; ai++) {
    int k = st->activeCtxs[ai];
    struct ncclRmaProxyCtx* proxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[st->baseCtx + k];
    NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, proxyCtx, plan, st->ctxOps[k], &st->groupOps[k], st->baseCtx + k,
                                                st->groupDesc[k]),
                  ret, fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(st->groupDesc[k], st->groupStartParams[slot] + ai * startOps), ret,
                  fail);
    NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(st->groupDesc[k], st->groupDoneParams[slot] + ai * doneOps), ret,
                  fail);
    NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(proxyCtx, &st->groupDesc[k]), ret, fail);
  }
  if (st->nActiveCtx > 0)
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, st->nActiveCtx * startOps, st->groupStartParams[slot]), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

// Bidirectional ring variant of hierarchical CE allgather.
//
// DAG on the user stream:
//   RailSync                    // cross-node entry barrier (net + wait)
//   IntraNodeBarrier            // gates LSA peers' recvbuf writes before local fanout starts
//   SelfBcast                   // CE scatter of own slice to LSA peers
//   Round1PutGroupSubmit        // prime the pipeline with both clockwise and counterclockwise halves
//   for each ring round:
//     wait per active context   // one wait covers that context's cw + ccw arrivals for the current round
//     NextRoundPutGroupSubmit   // submit the next round after current arrivals are known, before local fanout
//     CE-scatter arrived halves // local fanout of the current round's newly received sub-chunks via LSA
//     PutGroupDone              // retire the current round's outbound puts
//   IntraNodeBarrier            // gates user code reading recvbuf
static ncclResult_t ncclHierCeAllGatherRing(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int localRank = comm->localRank;
  int myNode = comm->node;
  int nNodes = comm->nNodes;
  int nRemoteNodes = nNodes - 1;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  bool persistent = plan->persistent;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perRankBytes = args->nElts * args->eltSize;
  size_t cwBytes = perRankBytes <= 1 ? perRankBytes : perRankBytes / 2;
  size_t ccwBytes = perRankBytes - cwBytes;
  int numCtx = ncclHierCollRingNumCtx(rmaProxyState, perRankBytes, persistent);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];
  struct ncclHierChunkPlan cwChunkPlan = {};
  struct ncclHierChunkPlan ccwChunkPlan = {};
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr;
  int* cwCtxOps = nullptr;
  int* ccwCtxOps = nullptr;
  int* ctxFill = nullptr;
  int* cwChunkFill = nullptr;
  int* ccwChunkFill = nullptr;
  int* activeCtxs = nullptr;
  int** cwChunksByCtx = nullptr;
  int** ccwChunksByCtx = nullptr;
  uint8_t** scatterPeerBases = nullptr;
  int* waitNPeersByActiveCtx = nullptr;
  int** waitPeersByActiveCtx = nullptr;
  int** waitSignalsByActiveCtx = nullptr;
  struct ncclRmaProxyDesc** waitDesc = nullptr;
  struct ncclRmaProxyDesc** groupDesc = nullptr;
  struct ncclRmaPutSignalOp** groupOps = nullptr;
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams[2] = {nullptr, nullptr};
  CUstreamBatchMemOpParams* groupDoneParams[2] = {nullptr, nullptr};
  CUstreamBatchMemOpParams* waitStartParams = nullptr;
  CUstreamBatchMemOpParams* waitDoneParams = nullptr;
  struct ncclCeBatchOpsParams ceBcastOps = {};
  struct ncclCeBatchOpsParams ceScatterOps = {};
  uint8_t* scatterMcBase = nullptr;
  struct ncclHierCeAllGatherRingRound* roundMeta = nullptr;
  struct ncclHierCeAllGatherRingIssueState issueState = {};

  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&cwCtxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ccwCtxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&cwChunkFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ccwChunkFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&activeCtxs, numCtx), ret, fail);
  if (lsaSize > 1) {
    NCCLCHECKGOTO(ncclCalloc(&scatterPeerBases, lsaSize - 1), ret, fail);
  }
  NCCLCHECKGOTO(ncclCalloc(&cwChunksByCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ccwChunksByCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitNPeersByActiveCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitPeersByActiveCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalsByActiveCtx, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // Build one-peer chunking that is reused by every ring round.
  if (nRemoteNodes > 0) {
    size_t maxChunk = ncclHierCollRingChunkWidth(perRankBytes, cwBytes, ccwBytes, numCtx);
    if (cwBytes > 0) {
      NCCLCHECKGOTO(ncclHierCollBuildChunk(cwBytes, 1, maxChunk, &cwChunkPlan), ret, fail);
      for (int c = cwChunkPlan.chunkStart[0]; c < cwChunkPlan.chunkStart[1]; c++) {
        int k = c % numCtx;
        ctxOps[k]++;
        cwCtxOps[k]++;
      }
    }
    if (ccwBytes > 0) {
      NCCLCHECKGOTO(ncclHierCollBuildChunk(ccwBytes, 1, maxChunk, &ccwChunkPlan), ret, fail);
      for (int c = ccwChunkPlan.chunkStart[0]; c < ccwChunkPlan.chunkStart[1]; c++) {
        int k = c % numCtx;
        ctxOps[k]++;
        ccwCtxOps[k]++;
      }
    }
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      activeCtxs[nActiveCtx] = k;
      nActiveCtx++;
    }

    for (int k = 0; k < numCtx; k++) {
      if (cwCtxOps[k] > 0) NCCLCHECKGOTO(ncclCalloc(&cwChunksByCtx[k], cwCtxOps[k]), ret, fail);
      if (ccwCtxOps[k] > 0) NCCLCHECKGOTO(ncclCalloc(&ccwChunksByCtx[k], ccwCtxOps[k]), ret, fail);
    }
    if (cwBytes > 0) {
      for (int c = cwChunkPlan.chunkStart[0]; c < cwChunkPlan.chunkStart[1]; c++) {
        int k = c % numCtx;
        cwChunksByCtx[k][cwChunkFill[k]++] = c;
      }
    }
    if (ccwBytes > 0) {
      for (int c = ccwChunkPlan.chunkStart[0]; c < ccwChunkPlan.chunkStart[1]; c++) {
        int k = c % numCtx;
        ccwChunksByCtx[k][ccwChunkFill[k]++] = c;
      }
    }

    for (int i = 0; i < 2; i++) {
      NCCLCHECKGOTO(ncclCalloc(&groupStartParams[i], (size_t)nActiveCtx * startOps), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDoneParams[i], (size_t)nActiveCtx * doneOps), ret, fail);
    }
  }

  // ====================================================================
  // Phase 2: Initial intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  if (args->hierCeCopy.selfMc || args->hierCeCopy.remoteMc) {
    void* mcBase = nullptr;
    NCCLCHECKGOTO(ncclDevrGetLsaTeamPtrMC(comm, recvWin, 0, ncclTeamLsa(comm), &mcBase), ret, fail);
    scatterMcBase = (uint8_t*)mcBase;
  }
  if ((!args->hierCeCopy.selfMc || !args->hierCeCopy.remoteMc) && lsaSize > 1) {
    for (int r = 1; r < lsaSize; r++) {
      int targetLsaRank = (myLsaRank + r) % lsaSize;
      void* peerBase = nullptr;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, 0, targetLsaRank, &peerBase), ret, fail);
      scatterPeerBases[r - 1] = (uint8_t*)peerBase;
    }
  }

  // ====================================================================
  // Phase 3: Self-broadcast (intra-node CE broadcast of own chunk)
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceBcastOps, lsaSize), ret, fail);
  {
    uint8_t* myRecvSlot = (uint8_t*)recvbuff + myRank * perRankBytes;
    size_t offset = myRecvSlot - (uint8_t*)recvWin->userPtr;

    if (args->hierCeCopy.selfMc) {
      ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
      ceBcastOps.dsts[ceBcastOps.numOps] = (void*)(scatterMcBase + offset);
      ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
      ceBcastOps.numOps++;
    } else {
      if (myRecvSlot != (const uint8_t*)sendbuff) {
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = (void*)myRecvSlot;
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }

      for (int r = 1; r < lsaSize; r++) {
        ceBcastOps.srcs[ceBcastOps.numOps] = (void*)sendbuff;
        ceBcastOps.dsts[ceBcastOps.numOps] = (void*)(scatterPeerBases[r - 1] + offset);
        ceBcastOps.sizes[ceBcastOps.numOps] = perRankBytes;
        ceBcastOps.numOps++;
      }
    }

    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceBcastOps, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 4: Ring rounds (next-node send, previous-node receive)
  // ====================================================================
  if (nRemoteNodes > 0 && nActiveCtx > 0) {
    int nRounds = nNodes - 1;
    int nextNode = (myNode + 1) % nNodes;
    int prevNode = (myNode - 1 + nNodes) % nNodes;
    int sendRailPeerCw = comm->nodeRanks[nextNode].localRankToRank[localRank];
    int recvRailPeerCw = comm->nodeRanks[prevNode].localRankToRank[localRank];
    int sendRailPeerCcw = comm->nodeRanks[prevNode].localRankToRank[localRank];
    int recvRailPeerCcw = comm->nodeRanks[nextNode].localRankToRank[localRank];
    int nRoundChunks = (cwChunkPlan.chunkStart ? (cwChunkPlan.chunkStart[1] - cwChunkPlan.chunkStart[0]) : 0) +
                       (ccwChunkPlan.chunkStart ? (ccwChunkPlan.chunkStart[1] - ccwChunkPlan.chunkStart[0]) : 0);
    int scatterCapacity = args->hierCeCopy.remoteMc ? nRoundChunks : nRoundChunks * (lsaSize - 1);

    for (int ai = 0; ai < nActiveCtx; ai++) {
      int k = activeCtxs[ai];
      int waitNPeers = 0;
      NCCLCHECKGOTO(ncclCalloc(&waitPeersByActiveCtx[k], 2), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitSignalsByActiveCtx[k], 2), ret, fail);
      if (cwCtxOps[k] > 0) {
        waitPeersByActiveCtx[k][waitNPeers] = recvRailPeerCw;
        waitSignalsByActiveCtx[k][waitNPeers] = cwCtxOps[k];
        waitNPeers++;
      }
      if (ccwCtxOps[k] > 0) {
        waitPeersByActiveCtx[k][waitNPeers] = recvRailPeerCcw;
        waitSignalsByActiveCtx[k][waitNPeers] = ccwCtxOps[k];
        waitNPeers++;
      }
      waitNPeersByActiveCtx[k] = waitNPeers;
    }

    NCCLCHECKGOTO(ncclCalloc(&roundMeta, nRounds + 1), ret, fail);
    for (int step = 1; step <= nRounds; step++) {
      int originNodeSendCw = (myNode - (step - 1) + nNodes) % nNodes;
      int originNodeSendCcw = (myNode + (step - 1)) % nNodes;
      int originNodeRecvCw = (myNode - step + nNodes) % nNodes;
      int originNodeRecvCcw = (myNode + step) % nNodes;
      roundMeta[step].originRankSendCw = comm->nodeRanks[originNodeSendCw].localRankToRank[localRank];
      roundMeta[step].originRankSendCcw = comm->nodeRanks[originNodeSendCcw].localRankToRank[localRank];
      roundMeta[step].originRankRecvCw = comm->nodeRanks[originNodeRecvCw].localRankToRank[localRank];
      roundMeta[step].originRankRecvCcw = comm->nodeRanks[originNodeRecvCcw].localRankToRank[localRank];
      roundMeta[step].srcWinHostCw = step == 1 ? sendWin : recvWin;
      roundMeta[step].srcWinHostCcw = step == 1 ? sendWin : recvWin;
      roundMeta[step].srcBaseOffsetCw = step == 1 ?
                                          (const uint8_t*)sendbuff - (const uint8_t*)sendWin->userPtr :
                                          ((const uint8_t*)recvbuff + roundMeta[step].originRankSendCw * perRankBytes) -
                                            (const uint8_t*)recvWin->userPtr;
      roundMeta[step].dstBaseOffsetCw =
        ((const uint8_t*)recvbuff + roundMeta[step].originRankSendCw * perRankBytes) - (const uint8_t*)recvWin->userPtr;
      roundMeta[step].srcBaseOffsetCcw =
        (step == 1 ? (const uint8_t*)sendbuff - (const uint8_t*)sendWin->userPtr :
                     ((const uint8_t*)recvbuff + roundMeta[step].originRankSendCcw * perRankBytes) -
                       (const uint8_t*)recvWin->userPtr) +
        cwBytes;
      roundMeta[step].dstBaseOffsetCcw = ((const uint8_t*)recvbuff + roundMeta[step].originRankSendCcw * perRankBytes) -
                                         (const uint8_t*)recvWin->userPtr + cwBytes;
    }

    issueState.numCtx = numCtx;
    issueState.baseCtx = baseCtx;
    issueState.nActiveCtx = nActiveCtx;
    issueState.sendRailPeerCw = sendRailPeerCw;
    issueState.sendRailPeerCcw = sendRailPeerCcw;
    issueState.ctxOps = ctxOps;
    issueState.ctxFill = ctxFill;
    issueState.activeCtxs = activeCtxs;
    issueState.cwChunkPlan = &cwChunkPlan;
    issueState.ccwChunkPlan = &ccwChunkPlan;
    issueState.groupDesc = groupDesc;
    issueState.groupOps = groupOps;
    issueState.groupStartParams = groupStartParams;
    issueState.groupDoneParams = groupDoneParams;
    issueState.rounds = roundMeta;

    if (scatterCapacity > 0) NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceScatterOps, scatterCapacity), ret, fail);

    NCCLCHECKGOTO(ncclHierCeAllGatherRingIssueRound(comm, plan, stream, &issueState, /*step=*/1, /*slot=*/0), ret,
                  fail);

    for (int step = 1; step <= nRounds; step++) {
      auto* meta = &roundMeta[step];
      int slot = (step - 1) & 1;

      // Wait for every active context before forwarding data read from recvBuff.
      // Split the waits so every context starts proxy polling before the first
      // blocking done wait.
      int waitStartOpsTotal = 0;
      int waitDoneOpsTotal = 0;
      for (int ai = 0; ai < nActiveCtx; ai++) {
        int k = activeCtxs[ai];
        struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        NCCLCHECKGOTO(ncclProxyBuildWaitPeersRing(comm, pc, plan, waitNPeersByActiveCtx[k], waitPeersByActiveCtx[k],
                                                  waitSignalsByActiveCtx[k], &waitDesc[k]),
                      ret, fail);
        if (waitDesc[k] != nullptr) {
          waitStartOpsTotal += ncclRmaProxyWaitStartNumOps(waitDesc[k]);
          waitDoneOpsTotal += ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
        }
      }

      // The active contexts and their wait peer sets are invariant across rounds.
      if (waitStartOpsTotal > 0 && waitStartParams == nullptr) {
        NCCLCHECKGOTO(ncclCalloc(&waitStartParams, waitStartOpsTotal), ret, fail);
      }
      if (waitDoneOpsTotal > 0 && waitDoneParams == nullptr) {
        NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, waitDoneOpsTotal), ret, fail);
      }
      int waitStartOff = 0;
      int waitDoneOff = 0;
      for (int ai = 0; ai < nActiveCtx; ai++) {
        int k = activeCtxs[ai];
        if (waitDesc[k] == nullptr) continue;
        struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
        int nStart = ncclRmaProxyWaitStartNumOps(waitDesc[k]);
        int nDone = ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
        if (waitStartParams != nullptr) {
          NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[k], waitStartParams + waitStartOff), ret, fail);
        }
        if (waitDoneParams != nullptr) {
          NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(pc, waitDesc[k], waitDoneParams + waitDoneOff), ret, fail);
        }
        NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &waitDesc[k]), ret, fail);
        waitStartOff += nStart;
        waitDoneOff += nDone;
      }
      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitStartOpsTotal, waitStartParams), ret, fail);
      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOpsTotal, waitDoneParams), ret, fail);

      // Enqueue the next round as soon as its inputs are known to be ready,
      // before spending host time constructing this round's CE scatter batch.
      if (step < nRounds)
        NCCLCHECKGOTO(ncclHierCeAllGatherRingIssueRound(comm, plan, stream, &issueState, step + 1, slot ^ 1), ret,
                      fail);

      ceScatterOps.numOps = 0;
      for (int ai = 0; ai < nActiveCtx; ai++) {
        int k = activeCtxs[ai];
        if (cwBytes > 0) {
          for (int ci = 0; ci < cwCtxOps[k]; ci++) {
            int c = cwChunksByCtx[k][ci];
            size_t subBytes = cwChunkPlan.chunkBytes[c];
            size_t off = cwChunkPlan.chunkOff[c];
            uint8_t* chunkSlot = (uint8_t*)recvbuff + meta->originRankRecvCw * perRankBytes + off;
            size_t winOffset = chunkSlot - (uint8_t*)recvWin->userPtr;

            if (args->hierCeCopy.remoteMc) {
              ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
              ceScatterOps.dsts[ceScatterOps.numOps] = (void*)(scatterMcBase + winOffset);
              ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
              ceScatterOps.numOps++;
            } else {
              for (int r = 1; r < lsaSize; r++) {
                ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
                ceScatterOps.dsts[ceScatterOps.numOps] = (void*)(scatterPeerBases[r - 1] + winOffset);
                ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
                ceScatterOps.numOps++;
              }
            }
          }
        }
        if (ccwBytes > 0) {
          for (int ci = 0; ci < ccwCtxOps[k]; ci++) {
            int c = ccwChunksByCtx[k][ci];
            size_t subBytes = ccwChunkPlan.chunkBytes[c];
            size_t off = ccwChunkPlan.chunkOff[c];
            uint8_t* chunkSlot = (uint8_t*)recvbuff + meta->originRankRecvCcw * perRankBytes + cwBytes + off;
            size_t winOffset = chunkSlot - (uint8_t*)recvWin->userPtr;

            if (args->hierCeCopy.remoteMc) {
              ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
              ceScatterOps.dsts[ceScatterOps.numOps] = (void*)(scatterMcBase + winOffset);
              ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
              ceScatterOps.numOps++;
            } else {
              for (int r = 1; r < lsaSize; r++) {
                ceScatterOps.srcs[ceScatterOps.numOps] = chunkSlot;
                ceScatterOps.dsts[ceScatterOps.numOps] = (void*)(scatterPeerBases[r - 1] + winOffset);
                ceScatterOps.sizes[ceScatterOps.numOps] = subBytes;
                ceScatterOps.numOps++;
              }
            }
          }
        }
      }

      if (ceScatterOps.numOps > 0) {
        NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceScatterOps, stream, args), ret, fail);
      }

      NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams[slot]), ret, fail);
    }
  }

  // ====================================================================
  // Phase 5: Final intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceBcastOps);
  ncclCeFreeBatchOpsParams(&ceScatterOps);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  if (groupOps) {
    for (int k = 0; k < numCtx; k++) free(groupOps[k]);
  }
  free(groupOps);
  for (int i = 0; i < 2; i++) {
    free(groupStartParams[i]);
    free(groupDoneParams[i]);
  }
  free(groupDesc);
  free(ctxOps);
  free(cwCtxOps);
  free(ccwCtxOps);
  free(ctxFill);
  free(cwChunkFill);
  free(ccwChunkFill);
  free(activeCtxs);
  free(scatterPeerBases);
  free(roundMeta);
  if (waitPeersByActiveCtx) {
    for (int k = 0; k < numCtx; k++) free(waitPeersByActiveCtx[k]);
  }
  if (waitSignalsByActiveCtx) {
    for (int k = 0; k < numCtx; k++) free(waitSignalsByActiveCtx[k]);
  }
  free(waitNPeersByActiveCtx);
  free(waitPeersByActiveCtx);
  free(waitSignalsByActiveCtx);
  if (waitDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (waitDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[k]);
    }
  }
  free(waitDesc);
  free(waitStartParams);
  free(waitDoneParams);
  if (cwChunksByCtx) {
    for (int k = 0; k < numCtx; k++) free(cwChunksByCtx[k]);
  }
  if (ccwChunksByCtx) {
    for (int k = 0; k < numCtx; k++) free(ccwChunksByCtx[k]);
  }
  free(cwChunksByCtx);
  free(ccwChunksByCtx);
  ncclHierCollFreeChunkPlan(&cwChunkPlan);
  ncclHierCollFreeChunkPlan(&ccwChunkPlan);
  return ret;
fail:
  goto exit;
}

void ncclLogHierCeAllGatherLaunch(const ncclComm* comm, const ncclCeCollArgs* args, bool captured) {
  if (comm->rank != 0) return;
  const size_t bytes = args->nElts * args->eltSize;
  const char* rail = args->method == ncclCeMethodId_AllGather_HierRing ? "Ring" :
                     args->method == ncclCeMethodId_AllGather_HierPipe ? "Pipe" :
                                                                         "Direct";
  INFO(NCCL_TUNING,
       "AllGather [Hierarchical CE]: %zu Bytes -> Rail %s RMA proxy + CE self=%s remote=%s graph=%d inPlace=%d", bytes,
       rail, args->hierCeCopy.selfMc ? "MC" : "UC", args->hierCeCopy.remoteMc ? "MC" : "UC", captured,
       ncclAllGatherIsInPlace(args->sendBuff, args->recvBuff, comm->rank, bytes));
}

static ncclResult_t ncclHierCeAllGather(ncclComm* comm, ncclKernelPlan* plan, cudaStream_t stream) {
  const auto method = (ncclCeMethodId)plan->ceCollArgs->method;
  if (method == ncclCeMethodId_AllGather_HierRing) return ncclHierCeAllGatherRing(comm, plan, stream);
  if (method == ncclCeMethodId_AllGather_HierPipe)
    return runHierCeAllGatherPipe(comm, plan->ceCollArgs, stream, plan, plan->persistent);
  return ncclHierCeAllGatherDirect(comm, plan, stream);
}

// Hierarchical AlltoAll: alltoall inter-node + intra-node CE alltoall.
// DAG on the user stream:
//   RailSync                    // rail-only entry barrier
//   IntraNodeBarrier #1         // all ranks in sync
//   PutGroupSubmit              // one memop fires all put operations
//   IntraNodeAlltoAll           // batched CE alltoall
//   AggregateWait               // single multi-peer wait descriptor covering all remote peers
//   PutGroupDone                // one memop blocks until outbound puts done
//   IntraNodeBarrier #2         // all ranks in sync

ncclResult_t ncclHierCeAlltoAll(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  ncclResult_t ret = ncclSuccess;

  // Distribute the cross-node rail puts/waits across the NCCL-internal RMA proxy
  // contexts [numRmaCtx, numRmaCtx + numIntCtx); the user-addressable contexts
  // [0, numRmaCtx) are never touched by the collective. baseCtx is the first
  // internal context, and baseCtx + k with k keyed on the rank pair
  // (ncclHierCollA2aChunkCtx) -- AllGather's global form is not symmetric here.
  // Both ranks build the same chunk plan, so sender and receiver agree on each
  // chunk's context. RailSync (the entry barrier) stays on the first internal
  // context. A collective with fewer rail peers than contexts uses one
  // (ncclHierCollNumCtx).
  struct ncclRmaProxyState* rmaProxyState = &comm->rmaState.rmaProxyState;
  int baseCtx = comm->config.numRmaCtx;
  int railCtx = baseCtx;
  int myRank = comm->rank;
  int myNode = comm->node;
  int nNodes = comm->nNodes;
  int localRanks = comm->localRanks;
  int myLsaRank = comm->devrState.lsaTeamSelf;
  int lsaSize = comm->devrState.lsaTeamSize;
  int numRemotePeers = (nNodes - 1) * localRanks;
  bool persistent = plan->persistent;

  struct ncclCeCollArgs* args = plan->ceCollArgs;
  const void* sendbuff = args->sendBuff;
  void* recvbuff = args->recvBuff;
  struct ncclDevrWindow* sendWin = args->sendWin;
  struct ncclDevrWindow* recvWin = args->recvWin;
  size_t perPeerBytes = args->nElts * args->eltSize;
  int numCtx = ncclHierCollNumCtx(rmaProxyState, perPeerBytes, numRemotePeers);
  // ncclHierCollChunkCtx's global form is not symmetric for AllToAll; see
  // ncclHierCollA2aChunkCtx, which keys on the rank pair instead.
  bool inPlace = (sendbuff == recvbuff);

  struct ncclRmaProxyCtx* railProxyCtx = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[railCtx];

  // Chunk plan for the inter-node put-signal-group.
  struct ncclHierChunkPlan chunkPlan = {};
  // Inter-node put-signal-group + inbound wait: one descriptor per RMA proxy context.
  // All per-ctx arrays are calloc'd (null-initialized) so the exit path frees them
  // uniformly; the ownership-transferring builders (PutGroupBuildDesc, WaitBuildDesc)
  // null the slots they consume.
  int startOps = ncclRmaProxyPutGroupStartNumOps(persistent);
  int doneOps = ncclRmaProxyPutGroupDoneNumOps(persistent);
  int* ctxOps = nullptr; // [numCtx] ops assigned per ctx
  int* ctxFill = nullptr; // [numCtx] running fill index
  struct ncclRmaProxyDesc** groupDesc = nullptr; // [numCtx]
  struct ncclRmaPutSignalOp** groupOps = nullptr; // [numCtx]
  // Start/done memop params for all active contexts, one contiguous slice per
  // context, so each phase fires a single stream batch instead of one per ctx.
  int nActiveCtx = 0;
  CUstreamBatchMemOpParams* groupStartParams = nullptr; // [nActiveCtx * startOps]
  CUstreamBatchMemOpParams* groupDoneParams = nullptr; // [nActiveCtx * doneOps]
  // Per-context inbound wait descriptors (each covers the peers/counts whose chunks
  // landed on that context); their stream memops are likewise fired as one batch.
  int** waitPeers = nullptr; // [numCtx][]
  int** waitSigCounts = nullptr; // [numCtx][]
  int** waitSignalIdxs = nullptr; // [numCtx][] all-zero (hier-CE uses signal 0)
  struct ncclRmaProxyDesc** waitDesc = nullptr; // [numCtx]
  int waitStartOpsTotal = 0;
  int waitDoneOpsTotal = 0;
  CUstreamBatchMemOpParams* waitStartParams = nullptr; // [waitStartOpsTotal]
  CUstreamBatchMemOpParams* waitDoneParams = nullptr; // [waitDoneOpsTotal]
  // Intra-node alltoall scratch.
  struct ncclCeBatchOpsParams ceLocalA2A = {};

  NCCLCHECKGOTO(ncclCalloc(&ctxOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ctxFill, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupDesc, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&groupOps, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitPeers, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSigCounts, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs, numCtx), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&waitDesc, numCtx), ret, fail);

  // ====================================================================
  // Phase 1: Rail sync (rail-only cross-node entry barrier)
  // ====================================================================
  NCCLCHECKGOTO(ncclRailSync(comm, railProxyCtx, plan, railCtx, stream), ret, fail);

  // ====================================================================
  // Phase 2: Intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

  // ====================================================================
  // Phase 3: Build & submit put-signal-group (start memop).
  // ====================================================================
  {
    // Full width: the mapping distributes peers, so chunks are not split.
    size_t maxChunk = ncclHierCollChunkWidth(perPeerBytes, 1);
    NCCLCHECKGOTO(ncclHierCollBuildChunk(perPeerBytes, numRemotePeers, maxChunk, &chunkPlan), ret, fail);

    // Pass 1: count ops per context. Walks (ring distance, local rank) the same
    // way the build pass does, because the context depends on the peer rank and
    // not only on the slot index.
    {
      int p = 0;
      for (int s = 1; s < nNodes; s++) {
        int n = (myNode + s) % nNodes;
        for (int lr = 0; lr < localRanks; lr++) {
          int peer = comm->nodeRanks[n].localRankToRank[lr];
          for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
            ctxOps[ncclHierCollA2aChunkCtx(myRank, peer, c, chunkPlan.chunkStart[p], numCtx)]++;
          }
          p++;
        }
      }
    }

    // Allocate ops array + descriptor for each active context, then one memop
    // param slice per active context.
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      NCCLCHECKGOTO(ncclCalloc(&groupOps[k], ctxOps[k]), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&groupDesc[k], 1), ret, fail);
      nActiveCtx++;
    }
    NCCLCHECKGOTO(ncclCalloc(&groupStartParams, (size_t)nActiveCtx * startOps), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&groupDoneParams, (size_t)nActiveCtx * doneOps), ret, fail);

    // Pass 2: build each chunk's put op into its context's ops array.
    int p = 0; // chunk plan slot index
    for (int s = 1; s < nNodes; s++) {
      int n = (myNode + s) % nNodes;
      for (int lr = 0; lr < localRanks; lr++) {
        int peer = comm->nodeRanks[n].localRankToRank[lr];
        size_t srcWinOffset =
          ((const uint8_t*)sendbuff + (size_t)peer * perPeerBytes) - (const uint8_t*)sendWin->userPtr;
        size_t peerWinOffset =
          ((const uint8_t*)recvbuff + (size_t)myRank * perPeerBytes) - (const uint8_t*)recvWin->userPtr;

        for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
          int k = ncclHierCollA2aChunkCtx(myRank, peer, c, chunkPlan.chunkStart[p], numCtx);
          size_t subBytes = chunkPlan.chunkBytes[c];
          size_t off = chunkPlan.chunkOff[c];

          NCCLCHECKGOTO(ncclRmaProxyPutBuildOp(comm, (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k],
                                               baseCtx + k, persistent, sendWin, srcWinOffset + off, recvWin,
                                               peerWinOffset + off, subBytes, peer, /*signalIdx=*/0, NCCL_SIGNAL_HOST,
                                               &groupOps[k][ctxFill[k]++]),
                        ret, fail);
        }
        p++;
      }
    }

    // Build and enqueue each active context's group descriptor, then fire all
    // the start memops as one stream batch.
    int a = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclRmaProxyPutGroupBuildDesc(comm, pc, plan, ctxOps[k], &groupOps[k], baseCtx + k, groupDesc[k]),
                    ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupStartParams(groupDesc[k], groupStartParams + a * startOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyPutGroupDoneParams(groupDesc[k], groupDoneParams + a * doneOps), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &groupDesc[k]), ret, fail);
      a++;
    }
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * startOps, groupStartParams), ret, fail);
  }

  // ====================================================================
  // Phase 4: Intra-node alltoall (batched CE memcpy over LSA).
  // ====================================================================
  NCCLCHECKGOTO(ncclCeInitBatchOpsParams(&ceLocalA2A, lsaSize), ret, fail);
  {
    size_t myRecvOffset = ((const uint8_t*)recvbuff + (size_t)myRank * perPeerBytes) - (const uint8_t*)recvWin->userPtr;

    for (int k = 0; k < lsaSize; k++) {
      int targetLsa = (myLsaRank + k) % lsaSize;
      int targetWorldRank = comm->nodeRanks[myNode].localRankToRank[targetLsa];

      if (inPlace && targetLsa == myLsaRank) continue;

      void* peerRecvSlot;
      NCCLCHECKGOTO(ncclDevrGetLsaRankPtr(comm, recvWin, myRecvOffset, targetLsa, &peerRecvSlot), ret, fail);

      ceLocalA2A.srcs[ceLocalA2A.numOps] = (void*)((const uint8_t*)sendbuff + (size_t)targetWorldRank * perPeerBytes);
      ceLocalA2A.dsts[ceLocalA2A.numOps] = peerRecvSlot;
      ceLocalA2A.sizes[ceLocalA2A.numOps] = perPeerBytes;
      ceLocalA2A.numOps++;
    }

    NCCLCHECKGOTO(ncclCeLaunchBatchOps(comm, &ceLocalA2A, stream, args), ret, fail);
  }

  // ====================================================================
  // Phase 5: Aggregate wait for all remote peers.
  // ====================================================================
  {
    // Per context, build an inbound wait covering the peers whose chunks landed on
    // that context, with per-peer signal count = number of that peer's chunks on the
    // context. The chunk->ctx assignment mirrors Phase 3 exactly, so the signal
    // accounting matches what the senders raised.
    // ctxOps[] counts OUTBOUND puts; skipping inbound waits on it is valid only
    // because ncclHierCollA2aChunkCtx commutes in the rank pair, so the contexts
    // carrying our puts to a peer are exactly those carrying its puts to us. A
    // non-commutative mapping would skip a needed wait and hang.
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;

      NCCLCHECKGOTO(ncclCalloc(&waitPeers[k], numRemotePeers), ret, fail);
      NCCLCHECKGOTO(ncclCalloc(&waitSigCounts[k], numRemotePeers), ret, fail);
      // Signal indices default to 0 for hier-CE; allocated so WaitBuildDesc can index it.
      NCCLCHECKGOTO(ncclCalloc(&waitSignalIdxs[k], numRemotePeers), ret, fail);

      int wp = 0;
      int p = 0;
      for (int s = 1; s < nNodes; s++) {
        int n = (myNode - s + nNodes) % nNodes;
        for (int lr = 0; lr < localRanks; lr++) {
          int sig = 0;
          int rpeer = comm->nodeRanks[n].localRankToRank[lr];
          for (int c = chunkPlan.chunkStart[p]; c < chunkPlan.chunkStart[p + 1]; c++) {
            if (ncclHierCollA2aChunkCtx(myRank, rpeer, c, chunkPlan.chunkStart[p], numCtx) == k) sig++;
          }
          if (sig > 0) {
            waitPeers[k][wp] = rpeer;
            waitSigCounts[k][wp] = sig;
            wp++;
          }
          p++;
        }
      }

      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      NCCLCHECKGOTO(ncclCalloc(&waitDesc[k], 1), ret, fail);
      NCCLCHECKGOTO(ncclRmaProxyWaitBuildDesc(comm, pc, plan, wp, &waitPeers[k], &waitSigCounts[k], &waitSignalIdxs[k],
                                              waitDesc[k]),
                    ret, fail);
      waitStartOpsTotal += ncclRmaProxyWaitStartNumOps(waitDesc[k]);
      waitDoneOpsTotal += ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
    }

    // Fill each context's start/done wait memops into separate contiguous
    // arrays, enqueue the descriptors, and fire the two phases as stream batches.
    NCCLCHECKGOTO(ncclCalloc(&waitStartParams, waitStartOpsTotal), ret, fail);
    NCCLCHECKGOTO(ncclCalloc(&waitDoneParams, waitDoneOpsTotal), ret, fail);

    int waitStartOff = 0;
    int waitDoneOff = 0;
    for (int k = 0; k < numCtx; k++) {
      if (ctxOps[k] == 0) continue;
      struct ncclRmaProxyCtx* pc = (struct ncclRmaProxyCtx*)rmaProxyState->rmaProxyCtxs[baseCtx + k];
      int nStart = ncclRmaProxyWaitStartNumOps(waitDesc[k]);
      int nDone = ncclRmaProxyWaitDoneNumOps(waitDesc[k]);
      if (waitStartParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitStartParams(waitDesc[k], waitStartParams + waitStartOff), ret, fail);
      }
      if (waitDoneParams != nullptr) {
        NCCLCHECKGOTO(ncclRmaProxyWaitDoneParams(pc, waitDesc[k], waitDoneParams + waitDoneOff), ret, fail);
      }
      NCCLCHECKGOTO(ncclRmaProxyEnqueueDesc(pc, &waitDesc[k]), ret, fail);
      waitStartOff += nStart;
      waitDoneOff += nDone;
    }

    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitStartOpsTotal, waitStartParams), ret, fail);
    NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, waitDoneOpsTotal, waitDoneParams), ret, fail);
  }

  // ====================================================================
  // Phase 6: PutGroupDone memop (outbound puts complete on the wire), all
  // contexts in one batch.
  // ====================================================================
  NCCLCHECKGOTO(ncclCuStreamBatchMemOp(stream, nActiveCtx * doneOps, groupDoneParams), ret, fail);

  // ====================================================================
  // Phase 7: Intra-node barrier
  // ====================================================================
  NCCLCHECKGOTO(ncclMemOpSync(comm, stream, args), ret, fail);

exit:
  ncclCeFreeBatchOpsParams(&ceLocalA2A);
  for (int k = 0; groupOps && k < numCtx; k++) free(groupOps[k]);
  if (groupDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (groupDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &groupDesc[k]);
    }
  }
  if (waitDesc) {
    for (int k = 0; k < numCtx; k++) {
      if (waitDesc[k] != nullptr) (void)ncclRmaProxyDestroyDesc(comm, &waitDesc[k]);
    }
  }
  for (int k = 0; waitPeers && k < numCtx; k++) free(waitPeers[k]);
  for (int k = 0; waitSigCounts && k < numCtx; k++) free(waitSigCounts[k]);
  for (int k = 0; waitSignalIdxs && k < numCtx; k++) free(waitSignalIdxs[k]);
  free(groupOps);
  free(groupStartParams);
  free(groupDoneParams);
  free(groupDesc);
  free(waitStartParams);
  free(waitDoneParams);
  free(waitDesc);
  free(waitPeers);
  free(waitSigCounts);
  free(waitSignalIdxs);
  free(ctxOps);
  free(ctxFill);
  ncclHierCollFreeChunkPlan(&chunkPlan);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclLaunchCeColl(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  ncclResult_t ret = ncclSuccess;
  cudaStream_t stream = comm->planner.streams->stream;
  struct ncclCeCollArgs* args = plan->ceCollArgs;

  // Start CE collective profiling
  NCCLCHECKGOTO(ncclProfilerStartCeCollEvent(comm, args, stream), ret, fail);

  // Hierarchical path: inter-node RMA + intra-node CE
  // Use ncclDevrIsOneLsaTeam instead of comm->nNodes as multi-clique single-NVLD should use CE path
  if (!ncclDevrIsOneLsaTeam(comm)) {
    switch (args->func) {
    case ncclFuncAllGather:
      NCCLCHECKGOTO(ncclHierCeAllGather(comm, plan, stream), ret, fail);
      ncclLogHierCeAllGatherLaunch(comm, args, plan->persistent);
      break;
    case ncclFuncAlltoAll:
      NCCLCHECKGOTO(ncclHierCeAlltoAll(comm, plan, stream), ret, fail);
      break;
    default:
      WARN("Hierarchical CE collective not supported for %s", ncclFuncToString(args->func));
      ret = ncclInvalidUsage;
    }
  }
  // LSA-local CE path
  else {
    switch (args->func) {
    case ncclFuncAllGather:
      NCCLCHECKGOTO(ncclCeAllGather(comm, args, stream), ret, fail);
      break;
    case ncclFuncAlltoAll:
      NCCLCHECKGOTO(ncclCeAlltoAll(comm, args, stream), ret, fail);
      break;
    case ncclFuncScatter:
      NCCLCHECKGOTO(ncclCeScatter(comm, args, stream), ret, fail);
      break;
    case ncclFuncGather:
      NCCLCHECKGOTO(ncclCeGather(comm, args, stream), ret, fail);
      break;
    default:
      ret = ncclInvalidUsage;
    }
  }

exit:
  // Stop CE collective profiling - always attempt if started, even on error
  ncclProfilerStopCeCollEvent(comm, args, stream);
  return ret;
fail:
  goto exit;
}

ncclResult_t scheduleCeCollTaskToPlan(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  struct ncclKernelPlanner* planner = &comm->planner;
  struct ncclTaskColl* task = ncclIntruQueueHead(&planner->collCeTaskQueue);
  ncclProgressCounterMarkUninstrumented(comm, task->func);

  plan->isCeColl = true;
  plan->ceCollArgs = ncclMemoryStackAlloc<struct ncclCeCollArgs>(&comm->memScoped);
  plan->ceCollArgs->rootRank = task->root;
  plan->ceCollArgs->method = task->ceMethodId;
  plan->ceCollArgs->hierCeCopy = task->hierCeCopy;
  plan->ceCollArgs->datatype = task->datatype;
  plan->ceCollArgs->nElts = task->count;
  plan->ceCollArgs->eltSize = ncclTypeSize(task->datatype);
  plan->ceCollArgs->sendBuff = (uint8_t*)task->sendbuff;
  plan->ceCollArgs->recvBuff = (uint8_t*)task->recvbuff;
  plan->ceCollArgs->func = task->func;
  plan->ceCollArgs->sendWin = task->sendWin;
  plan->ceCollArgs->recvWin = task->recvWin;
  plan->ceCollArgs->apiEventHandle = task->apiEventHandle;
  plan->ceCollArgs->userTag = task->profilerTag;

  if (comm->rank == 0) {
    if (!ncclDevrIsOneLsaTeam(comm)) {
      if (task->func != ncclFuncAllGather)
        INFO(NCCL_TUNING, "%s [Hierarchical CE]: %ld Bytes -> RMA proxy + CE", ncclFuncToString(task->func),
             task->count * ncclTypeSize(task->datatype));
    } else {
      const char* nvlsSync = comm->symkState.hasLsaMultimem ? "; CE synchronization with NVLS" : "";
      INFO(NCCL_TUNING, "%s [Copy Engine]: %ld Bytes -> cudaMemcpy%s", ncclFuncToString(task->func),
           task->count * ncclTypeSize(task->datatype), nvlsSync);
    }
  }

  ncclIntruQueueEnqueue(&planner->planQueue, plan);
  ncclIntruQueueDequeue(&planner->collCeTaskQueue);
  ncclMemoryPoolFree(&comm->memPool_ncclTaskColl, task);

  return ncclSuccess;
}
