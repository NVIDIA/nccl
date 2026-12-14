/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef NCCL_DEVICE_FLOW__SIMPLE_FUNCS_H_
#define NCCL_DEVICE_FLOW__SIMPLE_FUNCS_H_

#include "../flow.h"
#include "../utility.h"
#include <cassert>

#ifdef __CUDACC__
// Calls ops.reduceCopyExact when FlowOps sets SimpleExactCounts; no-op otherwise so the method stays optional.
template <typename FlowOps, typename = void>
struct ncclFlowSimpleExactCopy {
  static constexpr bool enabled = false;
  template <typename T, typename RedOp, int NSrcs, int NDsts, typename SrcFn, typename DstFn>
  NCCL_DEVICE_INLINE static void run(FlowOps&, int, int, SrcFn const&, DstFn const&, RedOp const&, int) {}
};
template <typename FlowOps>
struct ncclFlowSimpleExactCopy<FlowOps, typename std::enable_if<FlowOps::SimpleExactCounts>::type> {
  static constexpr bool enabled = true;
  template <typename T, typename RedOp, int NSrcs, int NDsts, typename SrcFn, typename DstFn>
  NCCL_DEVICE_INLINE static void run(FlowOps& ops, int thread, int nThreads, SrcFn const& srcFn, DstFn const& dstFn,
                                     RedOp const& redOp, int nElts) {
    ops.template reduceCopyExact<T, RedOp, NSrcs, NSrcs, NDsts, NDsts>(thread, nThreads, NSrcs, srcFn, NDsts, dstFn,
                                                                       redOp, nElts);
  }
};

template <typename Backend, int SlicesPerChunk, int MaxPeers>
template <int /*MaxSend*/, int /*MaxRecv*/, bool Send, bool DirectSend, bool Recv, bool DirectRecv, typename T,
          typename SrcLambda, typename DstLambda, typename RedOp>
NCCL_DEVICE_INLINE void ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::process(
  bool sendDirect, bool recvDirect, ncclSymPtr<T> input, ncclSymPtr<T> output, SrcLambda srcLambda, int nSrc,
  DstLambda dstLambda, int nDst, RedOp const& redOp, size_t nElts, ncclFlowProtocolTag<ncclFlowProtocolSimple>) {
  static_assert(sizeof(T) <= 16 && 16 % sizeof(T) == 0, "T must divide the 16-byte transfer alignment");
  Backend& backend = *static_cast<Backend*>(this);
  ncclFlowPartShmem& shmem = *partShmem;
  int const sliceSteps = ncclFlowFifoSlots / nSlices;
  assert((stepSize * sliceSteps) % sizeof(T) == 0);
  size_t const nominalSliceElts = stepSize * sliceSteps / sizeof(T);
  size_t sliceElts = nominalSliceElts;
  // Two half-slices let consecutive hops overlap. A caller may keep chunks below a minimum whole.
  if (SlicesPerChunk > 1 && simpleTwoSlice && nElts * sizeof(T) >= simpleTwoSliceMinBytes) {
    // Sized as the legacy kernels size a slice (ncclSimpleSliceSize): a multiple of 16 elements, and at least 1/32
    // of the nominal slice.
    size_t const alignedSliceElts = nccl::utility::divUp(nElts, 16 * SlicesPerChunk) * 16;
    sliceElts = alignedSliceElts > nominalSliceElts / 32 ? alignedSliceElts : nominalSliceElts / 32;
    if (sliceElts > nominalSliceElts) sliceElts = nominalSliceElts;
  }
  int const nChunkSlices = SlicesPerChunk == 1 ? 1 :
                           SlicesPerChunk == 2 ? (nElts > sliceElts ? 2 : 1) :
                                                 (int)nccl::utility::divUp(nElts, sliceElts);
  assert(nElts <= nChunkSlices * sliceElts);
  assert(nChunkSlices <= SlicesPerChunk);
  bool const isWorker = role == RoleWorker || role == RoleSendWait || role == RoleRecvWait;
  int const chunkSendPeers = Send ? nSendPeers : 0;
  int const chunkRecvPeers = Recv ? nRecvPeers : 0;
  bool const sourceIsInput = Send && !Recv && nSrc == 1 && input.window != nullptr;
  bool const sourceIsOutput = sendDirect && recvDirect;
  assert(!sendDirect || DirectSend);
  assert(!recvDirect || DirectRecv);
  assert(0 <= nSrc && nSrc <= 1 + (DirectRecv ? MaxPeers : 0));
  assert(0 <= nDst && nDst <= 1 + (DirectSend ? MaxPeers : 0));

  for (int chunkSlice = 0; chunkSlice < nChunkSlices; chunkSlice++) {
    size_t const sliceOffset = chunkSlice * sliceElts;
    size_t const sliceRemaining = sliceOffset < nElts ? nElts - sliceOffset : 0;
    size_t const sliceCount = sliceElts < sliceRemaining ? sliceElts : sliceRemaining;
    ncclSymPtr<T> const sliceInput = input + sliceOffset;
    ncclSymPtr<T> const sliceOutput = output + sliceOffset;

    if (isWorker) {
      if (Send && role == RoleSendWait) {
        shmem.sendBuf[rolePeer] = backend.waitSend();
        shmem.sendUsesFifo[rolePeer] = backend.usesGin() ? !(sourceIsInput || sourceIsOutput) : !sendDirect;
      }
      if (Recv && role == RoleRecvWait) {
        shmem.recvBuf[rolePeer] = backend.waitRecv();
        shmem.recvUsesFifo[rolePeer] = !recvDirect;
      }
      workers.sync();

      ncclFlowPartShmem* const shmemPtr = &shmem;
      int sendFifoPeers = 0;
      int recvFifoPeers = 0;
      for (int peer = 0; peer < chunkSendPeers; peer++) sendFifoPeers += shmem.sendUsesFifo[peer];
      for (int peer = 0; peer < chunkRecvPeers; peer++) recvFifoPeers += shmem.recvUsesFifo[peer];
      auto sliceSrc = [=] __device__(int i) -> T* {
        if (i < nSrc) return srcLambda(i) + sliceOffset;
        int fifo = i - nSrc;
        for (int peer = 0; peer < chunkRecvPeers; peer++) {
          if (shmemPtr->recvUsesFifo[peer] && fifo-- == 0) return (T*)shmemPtr->recvBuf[peer];
        }
        return nullptr;
      };
      auto sliceDst = [=] __device__(int i) -> T* {
        if (i < nDst) return dstLambda(i) + sliceOffset;
        int fifo = i - nDst;
        for (int peer = 0; peer < chunkSendPeers; peer++) {
          if (shmemPtr->sendUsesFifo[peer] && fifo-- == 0) return (T*)shmemPtr->sendBuf[peer];
        }
        return nullptr;
      };
      int const nSliceSrcs = nSrc + recvFifoPeers;
      int const nSliceDsts = nDst + sendFifoPeers;
      assert(nSliceDsts == 0 || nSliceSrcs != 0);
      if (nSliceDsts != 0) {
        using ExactCopy = ncclFlowSimpleExactCopy<decltype(backend.operations)>;
        // Copy with exact source and destination counts. Taken when the FlowOps policy sets SimpleExactCounts, the
        // kernel has no GIN path, the processor has one peer in each direction (a ring), the step is not direct,
        // and the caller passes at most one source and one destination of its own. The step then has one or two
        // sources and one or two destinations, known at each call site, so the compiler keeps one of the four
        // copies below per site. Every other step takes the general copy in the else branch.
        if (ExactCopy::enabled && Backend::IsLsaOnly && MaxPeers == 1 && !sendDirect && !recvDirect && nSrc <= 1 &&
            nDst <= 1) {
          int const exactSrcs = nSrc + (Recv && chunkRecvPeers > 0);
          int const exactDsts = nDst + (Send && chunkSendPeers > 0);
          T* const s0 = nSrc > 0 ? srcLambda(0) + sliceOffset : (T*)shmem.recvBuf[0];
          T* const s1 = (Recv && exactSrcs == 2) ? (T*)shmem.recvBuf[0] : nullptr;
          T* const d0 = nDst > 0 ? dstLambda(0) + sliceOffset : (T*)shmem.sendBuf[0];
          T* const d1 = (Send && exactDsts == 2) ? (T*)shmem.sendBuf[0] : nullptr;
          auto fastSrc = [=] __device__(int i) -> T* { return i == 0 ? s0 : s1; };
          auto fastDst = [=] __device__(int i) -> T* { return i == 0 ? d0 : d1; };
          auto& ops = backend.operations;
          int const thread = workers.thread_rank(), nThreads = workers.size();
          if (Recv && exactSrcs == 2) {
            if (Send && exactDsts == 2)
              ExactCopy::template run<T, RedOp, /*NSrcs=*/2, /*NDsts=*/2>(ops, thread, nThreads, fastSrc, fastDst,
                                                                          redOp, (int)sliceCount);
            else
              ExactCopy::template run<T, RedOp, /*NSrcs=*/2, /*NDsts=*/1>(ops, thread, nThreads, fastSrc, fastDst,
                                                                          redOp, (int)sliceCount);
          } else if (Send && exactDsts == 2) {
            ExactCopy::template run<T, RedOp, /*NSrcs=*/1, /*NDsts=*/2>(ops, thread, nThreads, fastSrc, fastDst, redOp,
                                                                        (int)sliceCount);
          } else {
            ExactCopy::template run<T, RedOp, /*NSrcs=*/1, /*NDsts=*/1>(ops, thread, nThreads, fastSrc, fastDst, redOp,
                                                                        (int)sliceCount);
          }
        } else {
          backend.operations.template reduceCopy<T, RedOp, 1 + (Recv ? MaxPeers : 0), 1 + (Send ? MaxPeers : 0)>(
            workers.thread_rank(), workers.size(), nSliceSrcs, sliceSrc, nSliceDsts, sliceDst, redOp, (int)sliceCount);
        }
      }
    }
    partThreads.sync();

    if ((Send && role == RoleSendPost) || (Recv && role == RoleRecvPost)) {
      backend.advanceStep();
      if (role == RoleSendPost) {
        ncclSymPtr<T> const source = sourceIsInput ? sliceInput : sourceIsOutput ? sliceOutput : ncclSymPtr<T>{};
        backend.postSend(sliceCount * sizeof(T), sendDirect, sliceOutput, source);
      } else backend.postRecv();
    }
  }
}
#endif

#endif // NCCL_DEVICE_FLOW__SIMPLE_FUNCS_H_
