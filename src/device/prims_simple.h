/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "network/unpack/unpack.h"
#include "coll_sizes.h"
#include "nvls_tma_scatter.cuh"
#include <cassert>

enum primsMode {
  primsModeDefault = 0,
  primsModePatRs = 1,
  primsModePatAg = 2
};

template <typename T, typename RedOp, typename Fan, int Direct, int SlicePerChunk, int StepPerSlice, int Unroll,
          int P2p, int MultimemSrcs, int MultimemDsts, bool isNetOffload>
class Primitives<T, RedOp, Fan, Direct, ProtoSimple<SlicePerChunk, StepPerSlice, Unroll, MultimemSrcs, MultimemDsts>,
                 P2p, isNetOffload> {
  static constexpr int MaxRecv = Fan::MaxRecv, MaxSend = Fan::MaxSend;
  static constexpr int Input = 0, Output = 1;
  static constexpr int RoleInput = 0x01, RoleOutput = 0x02, RoleWaitRecv = 0x04, RoleWaitSend = 0x08,
                       RolePostSend = 0x10, RolePostRecv = 0x20, Aborted = 0x40, NetRegMode = 0x80,
                       ConnFifoEnabled = 0x100, DirectWrite = 0x200, DirectRead = 0x400, PatMode = 0x800,
                       NvlsMinPolling = 0x1000, NetDeviceUnpack = 0x2000, AnyNetDeviceUnpack = 0x4000,
                       RoleWaitPatNvls = 0x8000, RolePostPatNvls = 0x10000;
  static constexpr bool NvlsTmaScatterCapable =
    Direct == 0 && MaxRecv == 0 && SlicePerChunk == 1 && StepPerSlice == 1 && Apply_PreOp<RedOp, 1>::IsIdentity;
  const int tid, tidInBlock;
  const int nthreads;
  int nworkers;
  const int stepSize;
  Fan fan;
  int index; // Peer index I'm responsible for
  int flags;
  int group;
  uint64_t step;
  struct ncclPatPeer* patNvlsPeer = NULL;
  struct ncclConnInfo* conn = NULL;
  struct ncclConnFifo* connFifo = NULL;
  T* connEltsFifo;
  T* directBuff = NULL;
  uint64_t* connStepPtr;
  uint64_t connStepCache; // Cache last seen value of (*connStepPtr)
  uint32_t connStepSize; // Connection step size in elements
  void* netDeviceHandle;
  uint64_t accSize;
#if NCCL_CUDA_ARCH_RUBIN_AND_LATER(__CUDA_ARCH__)
  uint8_t tmaState = 0; // 0: not set up, 1: set up, 2: set up and this thread issues TMA
#endif

  // Don't use barrier 0 as it's used by the final sync
  __device__ void barrier() {
    if (nthreads == WARP_SIZE) __syncwarp();
    else {
      int bar = 15 - group;
      barrier_sync(bar, nthreads);
    }
  }
  __device__ void subBarrier() {
    if (nworkers == WARP_SIZE) __syncwarp();
    else {
      int bar = 15 - group - (nworkers != nthreads ? 1 : 0);
      barrier_sync(bar, nworkers);
    }
  }

  template <bool isHierarchical>
  __device__ __forceinline__ void patBarrier() {
    barrier_sync(15, isHierarchical ? NCCL_PAT_MULTI_RPN_NWORKERS : NCCL_PAT_NWORKERS);
  }

  __device__ bool barrierAny(int vote) {
    if (nthreads == WARP_SIZE) {
      return __any_sync(~0u, vote);
    } else {
      int name = 15 - group;
      return barrier_red_or(vote, name, nthreads);
    }
  }
  __device__ bool subBarrierAny(int vote) {
    if (nworkers == WARP_SIZE) {
      return __any_sync(~0u, vote);
    } else {
      int name = 15 - group - (nworkers != nthreads ? 1 : 0);
      return barrier_red_or(vote, name, nworkers);
    }
  }

  inline __device__ uint64_t loadStepValue(uint64_t* ptr) {
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12010
    if (flags & NvlsMinPolling) {
      uint64_t ans;
      asm volatile("multimem.ld_reduce.acquire.sys.global.min.u64 %0, [%1];"
                   : "=l"(ans)
                   : "l"(cvta_to_global(ptr))
                   : "memory");
      return ans;
    }
#endif
    // volatile is faster than acquire but not as correct. Make sure reduceCopy
    // loads data using volatile so it doesn't see stale data in L1.
    return ld_volatile_global(ptr);
  }

  template <int DirectRecv, int DirectSend, int Recv, int Send, int Src, int Dst>
  __device__ __forceinline__ void waitPeer(intptr_t srcIx, intptr_t dstIx, int offset, int nelts) {
    const bool isSendNotRecv = (Send && Recv) ? (flags & RoleWaitSend) : Send;
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    if ((flags & (Recv * RoleWaitRecv)) || (flags & (Send * RoleWaitSend))) {
      int spins = 0;
      while (connStepCache + (isSendNotRecv ? NCCL_STEPS : 0) < step + StepPerSlice) {
        connStepCache = loadStepValue(connStepPtr);
        if (checkAbort(flags, Aborted, spins)) break;
        // if (spins == 0) {
        //   printf("r=%d b=%d t=%d SPUN OUT got=%d want=%d\n", ncclShmem.comm.rank, blockIdx.x, threadIdx.x,
        //          int(connStepCache + (isSendNotRecv ? NCCL_STEPS : 0)), int(step+StepPerSlice));
        // }
      }
    }

    if (flags & (Recv * RoleWaitRecv | Send * RoleWaitSend)) {
      if ((flags & ConnFifoEnabled) && (flags & (Send * RoleWaitSend)))
        connFifo[step % NCCL_STEPS].size = nelts * sizeof(T);

      void** ptrs = isSendNotRecv ? (ncclShmem.groups[group].dsts + Dst) : (ncclShmem.groups[group].srcs + Src);
      if ((flags & NetRegMode) && ((!isSendNotRecv && DirectRecv) || (isSendNotRecv && DirectSend))) {
        if (P2p) {
          ptrs[index] = NULL;
        } else {
          if (isSendNotRecv) {
            if (!Recv) ptrs[index] = NULL;
            else ptrs[index] = (T*)ncclShmem.groups[group].userOutput + dstIx + offset;
          } else {
            ptrs[index] = (T*)ncclShmem.groups[group].userOutput + srcIx + offset;
          }
        }
      } else if ((flags & ConnFifoEnabled) && connFifo[step % NCCL_STEPS].mode == NCCL_MODE_OFFSET) {
        ptrs[index] = connEltsFifo + loadSsize(&connFifo[step % NCCL_STEPS].offset) / sizeof(T);
      } else if (isSendNotRecv && DirectSend) {
        if (flags & DirectWrite) {
          ptrs[index] = directBuff + dstIx + offset;
        } else if (flags & DirectRead) {
          // empty send
          ptrs[index] = nullptr;
        } else {
          ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
        }
      } else if (!isSendNotRecv && DirectRecv) {
        if (flags & DirectRead) {
          ptrs[index] = directBuff + srcIx + offset;
        } else if (flags & DirectWrite) {
          ptrs[index] = directBuff + dstIx + offset;  // send to next from my output buffer
        } else {
          ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
        }
      } else {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
      }
      if (flags & NetDeviceUnpack) {
        ncclNetDeviceIncrementHead(group, index);
      }
      step += StepPerSlice;
    }
  }

  template <int Recv, int Send>
  inline __device__ void postPeer(bool dataStored) {
    if (flags & (Recv * RolePostRecv | Send * RolePostSend)) {
      step += StepPerSlice;
      if (Send && (flags & RolePostSend) && (dataStored || (flags & ConnFifoEnabled))) {
        fence_acq_rel_sys();
      }
      st_relaxed_sys_global(connStepPtr, step);
    }
  }

  template <int DirectRecv1, int DirectSend1, int Recv, int Send, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void genericOp(intptr_t srcIx, intptr_t dstIx, int nelem, bool postOp) {
    constexpr int DirectRecv = 1 && Direct && DirectRecv1;
    constexpr int DirectSend = 1 && Direct && DirectSend1;
    constexpr int Src = SrcBuf != -1;
    constexpr int Dst = DstBuf != -1;

    nelem = nelem < 0 ? 0 : nelem;
    int sliceSize = ncclSimpleSliceSize(nelem, SlicePerChunk, stepSize * StepPerSlice);
    int slice = 0;
    int offset = 0;

    if (tid < nworkers && offset < nelem && !isNetOffload) {
      // Worker-only loop for non-empty slices. Non-workers and empty slices are
      // processed in the loop following this if block. The benefit of splitting
      // the loop like this is we pull two branches out of the critical path.
      // Using "number of branch insns (taken or not) encountered dynamically"
      // as the performance metric, then:
      //   perf_orig = 2*numslices
      //   perf_new = 2+numslices
      // So the new code and old code behave the same for numslices=2, and for
      // numslices>2 the new code is superior. And note that in the case
      // numslices=1, the loop is trivially unrollable (single iteration) so we
      // don't incur that that tail branch and we still have perf_new=2.
      //
      // ORIGINAL CODE:
      //   unrolled for(slices) {
      //     if(worker) { // This branch removed
      //       wait();
      //       subBarrier();
      //       if(slice not empty) // This branch removed
      //         ReduceCopyMulti();
      //     }
      //     barrier();
      //     post();
      //   } // Since we no longer unroll, new branch added here
#if __CUDA_ARCH__ < 700
      // Above doesn't matter on older hardware.
      NVCC_PRAGMA_UNROLL(SlicePerChunk)
#else
      NVCC_PRAGMA_UNROLL_DISABLED
#endif
      do {
        sliceSize = sliceSize < nelem - offset ? sliceSize : nelem - offset;
        if (tid == 0) {
          T* userInput = (T*)ncclShmem.groups[group].userInput;
          T* userOutput = (T*)ncclShmem.groups[group].userOutput;
          if (Src) ncclShmem.groups[group].srcs[0] = (SrcBuf == Input ? userInput : userOutput) + srcIx + offset;
          if (Dst) ncclShmem.groups[group].dsts[0] = (DstBuf == Input ? userInput : userOutput) + dstIx + offset;
        }
        waitPeer<DirectRecv, DirectSend, Recv, Send, Src, Dst>(srcIx, dstIx, offset, sliceSize);
        subBarrier();
        /* if user abort the kernel, we don't need to actually perform copy/reduce; just set size
         * to 0 to avoid unnecessary workload. */
        int workSize = ncclShmem.aborted ? 0 : sliceSize;
        if (flags & AnyNetDeviceUnpack) {
          ncclNetDeviceUnpack<Recv>(tid, tidInBlock, nworkers, group,
                                    ncclShmem.groups[group].devicePlugin.unpack.unpackNetDeviceIndexMask, Src,
                                    workSize);
          // Sync here to make sure all workers are reading from the updated srcs)
          subBarrier();
        }

        if (DirectRecv &&
            ncclShmem.groups[group].srcs[0] == ncclShmem.groups[group].dsts[0]
            /* NVLS can have srcs[0] == dsts[0], but we cannot enter this "if branch",
             * so we need to check whether MultimemSrcs and MultimemDsts are 0. */
            && MultimemSrcs == 0 && MultimemDsts == 0 && !Src) {
          // We can only have one direct receive. Since srcs[0] == dstPtr+offset, skip one copy
          if (Send && Dst && ncclShmem.groups[group].srcs[0] != ncclShmem.groups[group].dsts[1]) {
            reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, MaxSend, /*PreOpSrcs*/ 0>(
              tid, nworkers, /*redArg*/ 0, /*postOp*/ false, 1, ncclShmem.groups[group].srcs, fan.nsend(),
              ncclShmem.groups[group].dsts + 1, workSize);
          }
        } else if (DirectSend && !DirectRecv && SrcBuf != Input && ncclShmem.groups[group].dsts[Dst] == nullptr) {
          // For broadcast in CollNet to do empty send
          reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs*/ 0>(tid, nworkers,
                                                                          ncclShmem.groups[group].redOpArgs, postOp,
                                                                          Recv, ncclShmem.groups[group].srcs, Dst,
                                                                          ncclShmem.groups[group].dsts, workSize);
        } else if (ncclShmem.groups[group].srcs[0] && ncclShmem.groups[group].dsts[0]) {
          constexpr int PreOpSrcs = SrcBuf != Input ? 0 : 1;
          if (Send && Dst && ncclShmem.groups[group].dsts[1] == nullptr) {
            // this case should only be directCopySend() with registered buffers and send to net peer
            reduceCopy<Unroll, RedOp, T, 0, Recv + Src, Recv * MaxRecv + Src, 0, 1, 1, PreOpSrcs>(
              tid, nworkers, ncclShmem.groups[group].redOpArgs, postOp, Recv * fan.nrecv() + Src,
              ncclShmem.groups[group].srcs, 1, ncclShmem.groups[group].dsts, workSize);
          } else {
            reduceCopy<Unroll, RedOp, T, MultimemSrcs, Recv + Src, Recv * MaxRecv + Src, MultimemDsts, Send + Dst,
                       Send * MaxSend + Dst, PreOpSrcs>(tid, nworkers, ncclShmem.groups[group].redOpArgs, postOp,
                                                        Recv * fan.nrecv() + Src, ncclShmem.groups[group].srcs,
                                                        Send * fan.nsend() + Dst, ncclShmem.groups[group].dsts,
                                                        workSize);
          }
        } else {
          // we will come here when calling prims.directSend with net peer,
          // in this case, ncclShmem.groups[group].dsts[0] == NULL, so we
          // skip data flush.
          workSize = 0;
        }
        barrier(); // This barrier has a counterpart in following loop
        postPeer<Recv, Send>(0 < workSize);
        offset += sliceSize;
        slice += 1;
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
      } while (slice < SlicePerChunk && offset < nelem);
    }

    // Non-workers come straight here. Workers too but only once the remaining
    // slices are all empty. Since empty slices are the uncommon case, and
    // worker perf is the limiter, perf-wise this loop is effectively unentered,
    // hence just a single branch insn.
    NVCC_PRAGMA_UNROLL_DISABLED
    while (slice < SlicePerChunk) {
      sliceSize = sliceSize < nelem - offset ? sliceSize : nelem - offset;
      { // Only workers could have Wait roles so we know the slice must be empty
        // since we've exited the loop above.
        waitPeer<DirectRecv, DirectSend, Recv, Send, Src, Dst>(0, 0, 0, sliceSize);
      }
      barrier(); // Has couterpart in preceding worker-only loop.
      int workSize = ncclShmem.aborted ? 0 : sliceSize;
      postPeer<Recv, Send>(0 < workSize);
      offset += sliceSize;
      slice += 1;
    }
  }

public:
  static inline __device__ void sendPeerNotify(int peer, int connIndex, int steps) {
    ncclDevChannelPeer* peerPtr = ncclShmem.channel.peers[peer];
    peerPtr->send[connIndex].step += steps;
    st_relaxed_sys_global(peerPtr->send[connIndex].tail, peerPtr->send[connIndex].step);
  }

  static inline __device__ void recvPeerNotify(int peer, int connIndex, int steps) {
    int spins = 0;
    ncclDevChannelPeer* peerPtr = ncclShmem.channel.peers[peer];
    peerPtr->recv[connIndex].step += steps;
    st_relaxed_sys_global(peerPtr->recv[connIndex].head, peerPtr->recv[connIndex].step);
    while (ld_volatile_global(peerPtr->recv[connIndex].tail) < peerPtr->recv[connIndex].step) {
      int abort = 0;
      if (checkAbort(abort, 1, spins)) break;
    }
  }

  template <int Recv, int Send, typename Fn>
  __device__ __forceinline__ void process(Fn&& fn, uint32_t sendDirectFlag = 0, uint32_t recvDirectFlag = 0) {
    NVCC_PRAGMA_UNROLL_DISABLED
    for (int slice = 0; slice < SlicePerChunk; slice++) {
      if (tid < nworkers) {
        int nsend, nrecv;
        if (flags & (Recv * RoleWaitRecv | Send * RoleWaitSend)) {
          const bool isSendNotRecv = (Send && Recv) ? (flags & RoleWaitSend) : Send;
          int spins = 0;
          while (connStepCache + (isSendNotRecv ? NCCL_STEPS : 0) < step + StepPerSlice) {
            connStepCache = loadStepValue(connStepPtr);
            if (checkAbort(flags, Aborted, spins)) break;
          }
          void** ptrs = isSendNotRecv ? ncclShmem.groups[group].dsts : ncclShmem.groups[group].srcs;
          if ((flags & ConnFifoEnabled) && connFifo[step % NCCL_STEPS].mode == NCCL_MODE_OFFSET) {
            ssize_t offset = loadSsize(&connFifo[step % NCCL_STEPS].offset);
            ptrs[index] = connEltsFifo + offset / sizeof(T);
          } else if (Direct && fn.work->regUsed) {
            if (isSendNotRecv) {
              if (flags & DirectWrite) {
                ptrs[index] = directBuff;
              } else if (flags & DirectRead) {
                // empty send
                ptrs[index] = nullptr;
              } else {
                ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
              }
            } else {
              if (flags & DirectRead) {
                ptrs[index] = directBuff;
              } else if (flags & DirectWrite) {
                if (Send) ptrs[index] = directBuff;  // send to next from my output buffer
                else ptrs[index] = nullptr;
              } else {
                ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
              }
            }
          } else {
            ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
          }
        }
        subBarrier();
        if (Recv == 0 || ncclShmem.groups[group].srcs[0] == nullptr) {
          nrecv = 0;
        } else {
          nrecv = fan.nrecv();
        }

        if (Send == 0 || ncclShmem.groups[group].dsts[0] == nullptr) {
          nsend = 0;
        } else {
          nsend = fan.nsend();
        }
        fn.template operator()<SlicePerChunk, 0, Recv * MaxRecv, 0, Send * MaxSend, MultimemSrcs, MultimemDsts>(
          tid, nworkers, slice, stepSize * StepPerSlice, nrecv, ncclShmem.groups[group].srcs, nsend,
          ncclShmem.groups[group].dsts, ncclShmem.groups[group].dstSizes, sendDirectFlag, recvDirectFlag);
      }
      barrier();
      int32_t dstSize = 0;
      if (flags & Send * RolePostSend) {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_begin]
        dstSize = ncclShmem.groups[group].dstSizes[index];
        ncclShmem.groups[group].dstSizes[index] = 0;
        if (flags & ConnFifoEnabled) connFifo[step % NCCL_STEPS].size = dstSize * sizeof(T);
      }
      barrier();
      if (flags & (Recv * (RoleWaitRecv | RolePostRecv) | Send * (RoleWaitSend | RolePostSend))) {
        step += StepPerSlice;
      }
      if (flags & (Recv * RolePostRecv | Send * RolePostSend)) {
        if (Send && (!Recv || (flags & RolePostSend)) && (dstSize != 0 || (flags & ConnFifoEnabled))) {
          fence_acq_rel_sys();
        }
        st_relaxed_sys_global(connStepPtr, step);
      }
    }
  }

private:
  // Scatter/Gather generic op
  // skip: my own rank order in the buffer chunks
  // shift: peer offset to avoid all ranks sending to or receiving from same peer
  template <int DirectRecv1, int DirectSend1, int Recv, int Send, bool Remap = false>
  __device__ __forceinline__ void ScatterGatherOp(intptr_t inpIx, intptr_t outIx, ssize_t totalElem, int peerElem,
                                                  ssize_t peerOffset, int skip, int shift, bool postOp,
                                                  const int* remap = nullptr) {
    constexpr int DirectRecv = 1 && Direct && DirectRecv1;
    constexpr int DirectSend = 1 && Direct && DirectSend1;
    int offset = 0; // slice offset
    int dataSize = ncclSimpleSliceSize(peerElem, SlicePerChunk, stepSize * StepPerSlice); // per-peer slice size

    NVCC_PRAGMA_UNROLL_AUTO
    for (int slice = 0; slice < SlicePerChunk; ++slice) {
      ssize_t realSize = max(0, min(dataSize, peerElem - offset));
      bool fenceNeeded = false;
      if (tid < nworkers) {
        if (Send) {
          // Scatter pre-scales data of input buffer only in non-Direct case
          constexpr int PreOpSrcs = DirectSend ? 0 : 1;
          if (tid == 0) ncclShmem.groups[group].srcs[0] = (T*)ncclShmem.groups[group].userInput + inpIx + offset;
          // realSize is not accurate here; but intra-node does not rely on sizes FIFO
          waitPeer<0, DirectSend, 0, 1, 1, 0>(0, DirectSend ? inpIx : 0, offset, realSize);
          subBarrier();
          NVCC_PRAGMA_UNROLL_AUTO
          // Loop over peers
          for (int j = 0; j < fan.nsend(); j++) {
            int i = (j + shift) % fan.nsend();
            // Optionally remap the per-peer offset (e.g. the NVLS dense-head index ->
            // user rank). remap wrappers pass skip<0, so the skip test below stays on i.
            int slot = Remap ? remap[i] : i;
            ssize_t pOffset = slot * peerOffset;
            // Skip the data I am responsible of reducing myself
            if (skip >= 0 && i >= skip) pOffset += peerOffset;
            void* src0 = (T*)ncclShmem.groups[group].srcs[0] + pOffset;
            ssize_t realPeerSize = min(realSize, totalElem - pOffset);
            if (realPeerSize > 0 && ncclShmem.groups[group].dsts[i] != nullptr) {
              reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, PreOpSrcs>(tid, nworkers,
                                                                        ncclShmem.groups[group].redOpArgs, false, 1,
                                                                        &src0, 1, ncclShmem.groups[group].dsts + i,
                                                                        realPeerSize);
              // Mark for threadfence at the end
              fenceNeeded |= true;
            }
          }
        } else if (Recv) {
          if (tid == 0) ncclShmem.groups[group].dsts[0] = (T*)ncclShmem.groups[group].userOutput + outIx + offset;
          intptr_t directIx = 0;
          if (DirectRecv && (flags & RoleWaitRecv)) {
            int slot = Remap ? remap[index] : index;
            ssize_t pOffset = slot * peerOffset;
            if (skip >= 0 && index >= skip) pOffset += peerOffset;
            directIx = outIx + pOffset;
          }
          waitPeer<DirectRecv, 0, 1, 0, 0, 1>(directIx, directIx, offset, realSize);
          subBarrier();
          NVCC_PRAGMA_UNROLL_AUTO
          for (int j = 0; j < fan.nrecv(); j++) {
            int i = (j + shift) % fan.nrecv();
            int slot = Remap ? remap[i] : i;
            ssize_t pOffset = slot * peerOffset;
            if (skip >= 0 && i >= skip) pOffset += peerOffset;
            void* dst0 = (T*)ncclShmem.groups[group].dsts[0] + pOffset;
            ssize_t realPeerSize = min(realSize, totalElem - pOffset);
            if (DirectRecv && ncclShmem.groups[group].srcs[i] == dst0) realPeerSize = 0;
            if (realPeerSize > 0)
              reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(tid, nworkers,
                                                                              ncclShmem.groups[group].redOpArgs, postOp,
                                                                              1, ncclShmem.groups[group].srcs + i, 1,
                                                                              &dst0, realPeerSize);
          }
        }
      }
      fenceNeeded = barrierAny(fenceNeeded);
      postPeer<Recv, Send>(fenceNeeded);
      offset += realSize;
    }
  }

  __device__ __forceinline__ void loadRecvConn(ncclDevChannelPeer* peer, int connIndex, uint32_t direct, int ipcRegFlag,
                                               int netRegFlag) {
    conn = &peer->recv[connIndex];
    if (conn->netDeviceHandle.netDeviceType == NCCL_NET_DEVICE_UNPACK) {
      // handle must be a device ptr
      netDeviceHandle = conn->netDeviceHandle.handle;
      // Cache the handle
      ncclNetDeviceUnpackSetup(netDeviceHandle, group, index);
      flags |= NetDeviceUnpack;
    }
    step = conn->step;
    step = roundUp(step, SlicePerChunk * StepPerSlice);
    if (flags & RolePostRecv) {
      connStepPtr = conn->head;
      *connStepPtr = step; // Return credits in case we rounded up.
    }
    if (flags & RoleWaitRecv) {
      // WaitRecv role saves since that's who needs it in setDataPtrs()
      if ((flags & PatMode) == 0) ncclShmem.groups[group].recvConns[index] = conn;
      flags |= (conn->flags & NCCL_NVLS_MIN_POLL) ? NvlsMinPolling : 0;
      connStepPtr = conn->tail;
      connStepCache = loadStepValue(connStepPtr);
      connStepSize = conn->stepSize / sizeof(T);
      connEltsFifo = (T*)conn->buffs[NCCL_PROTO_SIMPLE];
      if (conn->connFifo != nullptr) {
        flags |= ConnFifoEnabled;
        connFifo = conn->connFifo;
      }
      if (Direct) {
        if (ipcRegFlag) {
          // User buffers have been registered
          if (conn->flags & (NCCL_P2P_READ | NCCL_P2P_WRITE)) {
            if (P2p) {
              flags |= conn->flags & NCCL_P2P_WRITE ? DirectWrite : DirectRead;
            } else if (connIndex == 1 && direct) {
              flags |= DirectRead;
            } else {
              flags |= direct & NCCL_P2P_READ ? DirectRead : DirectWrite;
            }
          } else if ((conn->flags & NCCL_NVLS_MIN_POLL)) {
            /* NVLS direct */
            flags |= DirectRead;
          }
        }
        if (netRegFlag) {
          if (conn->flags & NCCL_DIRECT_NIC) {
            flags |= NetRegMode;
            connFifo[step % NCCL_STEPS].size = 0;
          }
        }
      }
    }
  }

  __device__ __forceinline__ void loadSendConn(ncclDevChannelPeer* peer, int connIndex, uint32_t direct, int ipcRegFlag,
                                               int netRegFlag) {
    conn = &peer->send[connIndex];
    step = conn->step;
    step = roundUp(step, SlicePerChunk * StepPerSlice);

    connFifo = conn->connFifo;
    if (connFifo != nullptr) flags |= ConnFifoEnabled;

    if (flags & RolePostSend) {
      connStepPtr = conn->tail;
      connEltsFifo = (T*)conn->buffs[NCCL_PROTO_SIMPLE];
    }
    if (flags & RoleWaitSend) {
      // WaitSend role saves since that's who needs it in setDataPtrs()
      if ((flags & PatMode) == 0) ncclShmem.groups[group].sendConns[index] = conn;
      flags |= (conn->flags & NCCL_NVLS_MIN_POLL) ? NvlsMinPolling : 0;
      connStepPtr = conn->head;
      connStepCache = loadStepValue(connStepPtr);
      connStepSize = conn->stepSize / sizeof(T);
      connEltsFifo = (T*)conn->buffs[NCCL_PROTO_SIMPLE];
      if (Direct) {
        if (ipcRegFlag) {
          // User buffers have been registered
          if (conn->flags & (NCCL_P2P_WRITE | NCCL_P2P_READ)) {
            if (P2p) {
              flags |= conn->flags & NCCL_P2P_WRITE ? DirectWrite : DirectRead;
            } else if (connIndex == 1 && direct) {
              flags |= DirectRead;  // scatter-reduce use direct pull
            } else {
              flags |= direct & NCCL_P2P_READ ? DirectRead : DirectWrite;
            }
          } else if ((conn->flags & NCCL_NVLS_MIN_POLL)) {
            /* NVLS direct */
            flags |= DirectWrite;
          }
        }
        if (netRegFlag) {
          if (conn->flags & NCCL_DIRECT_NIC) {
            flags |= NetRegMode;
          }
        }
      }
    }
  }

  template <int primsMode>
  __device__ __forceinline__ void initPatNvlsState(struct ncclPatPeer* dims) {
    constexpr bool IsAg = primsMode == primsModePatAg;
    constexpr int nvlsConnIdx = 0;

    const bool isWaitThread = IsAg && tid == 5;
    const bool isOwnerThread = tid == nthreads - 1;

    if (isWaitThread || isOwnerThread) {
      if (isWaitThread) {
        flags |= RoleWaitPatNvls;
      }
      if (!IsAg && isOwnerThread) {
        flags |= RoleWaitPatNvls;
      }
      if (isOwnerThread) {
        flags |= RolePostPatNvls;
      }

      const int intraPeer = ncclShmem.channel.nvls.down;
      ncclDevChannelPeer* channelPeer = ncclShmem.channel.peers[intraPeer];
      struct ncclConnInfo* c = IsAg ? &channelPeer->send[nvlsConnIdx] : &channelPeer->recv[nvlsConnIdx];
      flags |= (c->flags & NCCL_NVLS_MIN_POLL) ? NvlsMinPolling : 0;

      if (isOwnerThread) {
        struct ncclPatPeer* nvlsPeer = patNvlsPeer = dims + NCCL_PAT_NDIMS;
        nvlsPeer->conn = c;
        nvlsPeer->step = c->step;
        nvlsPeer->buff = c->buffs[NCCL_PROTO_SIMPLE];
        nvlsPeer->tailPtr = c->tail;
        nvlsPeer->headPtr = c->head;
        nvlsPeer->stepCache = 0;
        nvlsPeer->accSize = 0;
        nvlsPeer->connStepSize = c->stepSize / sizeof(T);
      }
    }
  }

#if NCCL_CUDA_ARCH_RUBIN_AND_LATER(__CUDA_ARCH__)
  __device__ __forceinline__ void tmaScatter(intptr_t inpIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                             int skip, int shift, uint32_t tileBytes) {
    assert((nthreads == WARP_SIZE || nthreads == 2 * WARP_SIZE || nthreads == 3 * WARP_SIZE) &&
           2 * fan.nsend() <= nthreads);

    bool dataStored = false;
    if (tid < nworkers) {
      if (tmaState == 0) tmaState = ncclNvlsTmaScatterSetup(ncclShmemPerWarp, tid < WARP_SIZE) ? 2 : 1;
      if (tid == 0) ncclShmem.groups[group].srcs[0] = (T*)ncclShmem.groups[group].userInput + inpIx;
      int realSize = max(0, peerElem);
      waitPeer<0, 0, 0, 1, 1, 0>(0, 0, 0, realSize);
      subBarrier();
      for (int j = 0; j < fan.nsend(); j++) {
        int i = (j + shift) % fan.nsend();
        ssize_t pOffset = i * peerOffset;
        if (skip >= 0 && i >= skip) pOffset += peerOffset;
        ssize_t count = ncclShmem.aborted ? 0 : max(ssize_t(0), min(ssize_t(realSize), totalElem - pOffset));
        if (count == 0) continue;
        T* src = (T*)ncclShmem.groups[group].srcs[0] + pOffset;
        T* dst = (T*)ncclShmem.groups[group].dsts[i];
        if (dst == nullptr) continue;

        size_t bytes = count * sizeof(T);
        ncclNvlsTmaScatterSpan span = ncclNvlsTmaScatterSplit(uintptr_t(dst), uintptr_t(src), bytes);
        if (span.prefix != 0) {
          void* src0 = src;
          void* dst0 = dst;
          reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, 0>(tid, nworkers, 0, false, 1, &src0, 1, &dst0,
                                                            ssize_t(span.prefix / sizeof(T)));
        }
        if (tmaState == 2)
          ncclNvlsTmaScatterCopy(ncclShmemPerWarp, tileBytes, (char*)dst + span.prefix, (const char*)src + span.prefix,
                                 span.bulk);
        __syncwarp();
        if (span.suffix != 0) {
          void* src0 = (char*)src + span.prefix + span.bulk;
          void* dst0 = (char*)dst + span.prefix + span.bulk;
          reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, 0>(tid, nworkers, 0, false, 1, &src0, 1, &dst0,
                                                            ssize_t(span.suffix / sizeof(T)));
        }
        dataStored = true;
      }
      if (tmaState == 2) ncclNvlsTmaScatterWait();
      __syncwarp();
    }
    dataStored = barrierAny(dataStored);
    postPeer<0, 1>(dataStored);
  }
#endif

public:
  __device__ Primitives(int tid, int nthreads, int const* recvPeers, int const* sendPeers, void const* inputBuf,
                        void* outputBuf, uint64_t redOpArg, uint8_t group = 0, uint8_t connIndexRecv = 0,
                        uint8_t connIndexSend = 0, struct ncclDevWorkColl* collWork = nullptr,
                        struct ncclDevWorkP2p* p2pWork = nullptr, int stepSize_ = 0, int mode = primsModeDefault)
    : tid(tid), nthreads(nthreads), tidInBlock(threadIdx.x), group(group),
      stepSize(stepSize_ == 0 ? ncclShmem.comm.buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS / sizeof(T) : stepSize_) {
    int peer = -1;
    flags = 0;
    index = -1;
    if (mode == primsModeDefault) {
      // Connect to ranks in sendPeers/recvPeers
      // For send operations, we need an extra warp to overlap the threadfence and the copy
      this->nworkers = nthreads - (MaxSend > 0 && nthreads >= NCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE ? WARP_SIZE : 0);

      int nrecv = 0, nsend = 0;
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      while (nrecv < MaxRecv && recvPeers[nrecv] != -1) nrecv++;
      // coverity[dead_error_line]
      while (nsend < MaxSend && sendPeers[nsend] != -1) nsend++;
      this->fan = Fan(nrecv, nsend);

      constexpr int ThreadPerSync =
        // NVLS may have an arity > 8. In that case increase the size of the groups
        MaxSend >= 16 || MaxRecv >= 16 ?
          32 :
        MaxSend >= 8 || MaxRecv >= 8 ?
          16 :
          8; // Allows for all roles (WaitRecv/WaitSend/PostRecv/PostSend) within a single warp
      static_assert(MaxSend <= ThreadPerSync && MaxRecv <= ThreadPerSync, "Not enough threads to cover all peers");

      assert(2 * (nrecv + nsend) <= nthreads); // Ensure no thread is assigned more than one role.
      // Coverity assumes that index will equal tid based on the line below, but it doesn't consider the setting
      // of flags.  This results in multiple false positive overruns being reported here and in all_reduce.h.
      // Unfortunately, we've been unsuccessful in trying to silence them with a single directive here so
      // instead it's being done at the callers.
      // coverity[assignment:FALSE]
      if (tid < nrecv) {
        flags |= RoleWaitRecv;
        index = tid;
      }
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_begin]
      else if (tid < nrecv + nsend) {
        flags |= RoleWaitSend;
        index = tid - nrecv;
      } else if (nthreads - nsend <= tid) {
        flags |= RolePostSend;
        index = tid - (nthreads - nsend);
      } else if (nthreads - nrecv - nsend <= tid) {
        flags |= RolePostRecv;
        index = tid - (nthreads - nrecv - nsend);
      }

      if (flags & (RoleWaitRecv | RolePostRecv)) peer = recvPeers[index];
      if (flags & (RoleWaitSend | RolePostSend)) peer = sendPeers[index];

      // Coverity thinks that index could be -1 here but that's not actually the case.
      // coverity[negative_returns:FALSE]
      int sendIpcReg;
      int recvIpcReg;
      int sendNetReg;
      int recvNetReg;
      if (P2p) {
        sendIpcReg = p2pWork ? p2pWork->sendIpcReg : 0;
        recvIpcReg = p2pWork ? p2pWork->recvIpcReg : 0;
        sendNetReg = p2pWork ? p2pWork->sendNetReg : 0;
        recvNetReg = p2pWork ? p2pWork->recvNetReg : 0;
      } else {
        recvIpcReg = sendIpcReg = collWork ? collWork->regUsed : 0;
        recvNetReg = sendNetReg = collWork ? collWork->netRegUsed : 0;
      }

      // coverity[overrun-call] => Coverity think prims.index can be greater than 1
      if (flags & (RoleWaitRecv | RolePostRecv))
        loadRecvConn(ncclShmem.channel.peers[peer], connIndexRecv, collWork ? collWork->direct : 0, recvIpcReg,
                     recvNetReg);
      // coverity[overrun-call] => Coverity think prims.index can be greater than 1
      if (flags & (RoleWaitSend | RolePostSend))
        loadSendConn(ncclShmem.channel.peers[peer], connIndexSend, collWork ? collWork->direct : 0, sendIpcReg,
                     sendNetReg);

      // coverity[negative_returns:FALSE] => coverity thinks that index could be -1 but that's not actually the case
      // coverity[var_deref_model] => coverity thinks work can dereferenced if NULL but this is not the case
      setDataPtrs(inputBuf, outputBuf, redOpArg, (struct ncclDevWorkCollReg*)collWork, sendIpcReg || recvIpcReg, peer);
      // coverity[uninit_member] => coverity thinks fan.n is not initialized

      if (barrierAny(flags & NetDeviceUnpack)) {
        flags |= AnyNetDeviceUnpack;
        // RoleWaitRecv starts at tid=0, so this creates the bitmask of which recv peers
        // have NetDeviceUnpack.
        uint32_t mask = __ballot_sync(~0u, ((flags & RoleWaitRecv) && (flags & NetDeviceUnpack)) ? 1 : 0);
        if (tid == 0) {
          ncclShmem.groups[this->group].devicePlugin.unpack.unpackNetDeviceIndexMask = mask;
        }
      }
    } else if (mode == primsModePatRs || mode == primsModePatAg) {
      // Connect to all ranks that are at nodes +/- 2^n
      struct ncclPatPeer* recvDims = (struct ncclPatPeer*)recvPeers;
      struct ncclPatPeer* sendDims = (struct ncclPatPeer*)sendPeers;
      flags |= PatMode;

      const int roles[5] = {RoleWaitRecv, RolePostRecv, RoleWaitSend, RolePostSend, RoleInput | RoleOutput};
      if (tid < 5) flags |= roles[tid];

      int nranks = ncclShmem.comm.nRanks;
      int nNodes = ncclShmem.comm.nNodes;
      int localRanks = nranks / nNodes;

      if (tid < NCCL_PAT_NDIMS && ((1UL << tid) < nNodes)) {
        int node = ncclShmem.comm.node;
        uint32_t mask = 1 << tid;
        int denseLocalRank = localRanks > 1 ? ncclShmem.channel.nvls.headRank : 0;
        int prevDensePeer = ((node + nNodes - mask) % nNodes) * localRanks + denseLocalRank;
        int nextDensePeer = ((node + mask) % nNodes) * localRanks + denseLocalRank;
        int prevPeer = prevDensePeer;
        int nextPeer = nextDensePeer;
        if (localRanks > 1) {
          int* denseToUserRank = ncclShmem.comm.denseToUserRank;
          prevPeer = denseToUserRank[prevDensePeer];
          nextPeer = denseToUserRank[nextDensePeer];
        }
        int recvPeer = mode == primsModePatRs ? prevPeer : nextPeer;
        int sendPeer = mode == primsModePatAg ? prevPeer : nextPeer;

        // Load recv peer
        struct ncclPatPeer* peer = recvDims + tid;
        struct ncclConnInfo* conn = peer->conn = ncclShmem.channel.peers[recvPeer]->recv + connIndexRecv;
        peer->step = conn->step;
        peer->buff = conn->buffs[NCCL_PROTO_SIMPLE];
        peer->stepCache = loadStepValue(peer->tailPtr = conn->tail);
        peer->headPtr = conn->head;
        peer->accSize = 0;
        peer->connStepSize = conn->stepSize / sizeof(T);
        // Load send peer
        peer = sendDims + tid;
        conn = peer->conn = ncclShmem.channel.peers[sendPeer]->send + connIndexSend;
        peer->step = conn->step;
        peer->connFifo = conn->connFifo;
        peer->buff = conn->buffs[NCCL_PROTO_SIMPLE];
        peer->stepCache = loadStepValue(peer->headPtr = conn->head);
        peer->tailPtr = conn->tail;
        peer->accSize = 0;
        peer->connStepSize = conn->stepSize / sizeof(T);
      }
      if (tid == 0) {
        ncclShmem.groups[group].userInput = (void*)inputBuf;
        ncclShmem.groups[group].userOutput = (void*)outputBuf;
        ncclShmem.groups[group].redOpArgs = redOpArg; // scaler for local input
      }

      if (localRanks > 1) {
        if (mode == primsModePatAg) this->fan = Fan(0, 1);
        if (group == 0) {
          if (mode == primsModePatAg) {
            // Initialize state for the local NVLS broadcast. tid 5 waits,
            // and the last tid loads its state and posts.
            initPatNvlsState<primsModePatAg>(sendDims);
          } else if (mode == primsModePatRs) {
            // Initialize state for the local NVLS reduction. The last tid
            // loads its state, waits, and posts its step.
            initPatNvlsState<primsModePatRs>(recvDims);
          }
        }
      }
      if (localRanks > 1) {
        patBarrier</*isHierarchical=*/true>();
      } else {
        patBarrier</*isHierarchical=*/false>();
      }
    }
  }

  __device__ ~Primitives() {
#if NCCL_CUDA_ARCH_RUBIN_AND_LATER(__CUDA_ARCH__)
    if (tmaState == 2) ncclNvlsTmaScatterRelease(ncclShmemPerWarp);
#endif
    if (flags & PatMode) {
      if (patNvlsPeer != NULL) patNvlsPeer->conn->step = patNvlsPeer->step;
      return;
    }
    // Save steps for the next operation
    if (flags & (RolePostSend | RolePostRecv)) conn->step = step;
    if ((flags & NetRegMode) && (flags & RoleWaitSend)) {
      // Make sure we wait until the proxy has sent data before we return.
      // We don't want the next CUDA kernel to overwrite the send buffer which
      // was accessed directly.
      uint64_t prevStep = step - StepPerSlice;
      volatile ssize_t* ptr = &(connFifo[prevStep % NCCL_STEPS].size);
      int spins = 0;
      while (*ptr != -1) {
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }

    if (flags & NetDeviceUnpack) {
      ncclNetDeviceSaveHead(netDeviceHandle, group, index);
    }

    // Make sure all threads are done writing back conn->step and done using
    // ncclShmem.groups[group]
    barrier();

    if ((flags & DirectRead) && (flags & RoleWaitSend) && P2p) {
      // For sendrecv DirectRead, sender needs to wait for receiver reading data from src.
      // This has to be done after barrier() since post thread might have contention with
      // this check.
      int spins = 0;
      volatile uint64_t* tail = conn->tail;
      volatile uint64_t* head = conn->head;
      while (*tail > *head) {
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
  }

  __device__ void setDataPtrs(void const* inputBuf, void* outputBuf, uint64_t redOpArg, struct ncclDevWorkCollReg* work,
                              uint8_t ipcReg, int peer) {
    if (tid == 0) {
      ncclShmem.groups[group].userInput = (void*)inputBuf;
      ncclShmem.groups[group].userOutput = (void*)outputBuf;
      ncclShmem.groups[group].redOpArgs = redOpArg; // scaler for local input
    }

    if (Direct && ipcReg) {
      bool recvProvider = (flags & RoleWaitRecv) && (flags & DirectWrite);
      bool sendAcceptor = (flags & RoleWaitSend) && (flags & DirectWrite);
      // sender provides direct buffer (to be fetched)
      bool sendProvider = (flags & RoleWaitSend) && (flags & DirectRead);
      bool recvAcceptor = (flags & RoleWaitRecv) && (flags & DirectRead); // receiver accepts direct buffer
      if (recvProvider) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].recvConns[index]->ptrExchange;
        // Wait for consumer to consume previous value before trampling it.
        if (slot) {
          T* exchgPtr;
          directBuff = (T*)outputBuf;
          while (*slot != nullptr && !checkAbort(flags, Aborted, spins));
          if (P2p) {
            exchgPtr = (T*)outputBuf;
          } else {
            // For cross-clique P2P, use peer rank directly to avoid localRank conflicts between cliques
            int localPeer = ncclShmem.comm.p2pCrossClique ? peer : ncclShmem.comm.rankToLocalRank[peer];
            // coverity[deref_parm:FALSE] => work cannot be NULL if ipcReg != NULL
            exchgPtr = (T*)(work->coll.recvbuffOffset + work->coll.recvbuffRmtAddrs[localPeer]);
          }
          *slot = reinterpret_cast<void*>(exchgPtr);
        }
      }
      if (sendAcceptor) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].sendConns[index]->ptrExchange;
        void* ptr;
        while (slot) {
          ptr = *slot;
          if (ptr != nullptr || checkAbort(flags, Aborted, spins)) break;
        }

        if (slot) {
          directBuff = reinterpret_cast<T*>(ptr);
          *slot = nullptr;
        } else {
          // coverity[var_deref_op]
          directBuff = (T*)work->dnOutputs[index];
        }
      }
      if (sendProvider) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].sendConns[index]->ptrExchange;
        // Wait for consumer to consume previous value before trampling it.
        if (slot) {
          T* exchgPtr;
          while ((*slot != nullptr) && !checkAbort(flags, Aborted, spins));
          // If there is no recv, then we are directly pulling from input buffer (e.g. directScatter)
          // Otherwise, we are pulling from output buffer (e.g. recvCopyDirectSend)
          directBuff = MaxRecv == 0 ? (T*)inputBuf : (T*)outputBuf;
          if (P2p) {
            exchgPtr = MaxRecv == 0 ? (T*)inputBuf : (T*)outputBuf;
          } else {
            // For cross-clique P2P, use peer rank directly to avoid localRank conflicts between cliques
            int localPeer = ncclShmem.comm.p2pCrossClique ? peer : ncclShmem.comm.rankToLocalRank[peer];
            if (MaxRecv == 0)
              // coverity[var_deref_op]
              exchgPtr = (T*)(work->coll.sendbuffOffset + work->coll.sendbuffRmtAddrs[localPeer]);
            else
              // coverity[var_deref_op]
              exchgPtr = (T*)(work->coll.recvbuffOffset + work->coll.recvbuffRmtAddrs[localPeer]);
          }

          // Exchange pre-scalers for use in direct pull
          *slot = reinterpret_cast<T*>(exchgPtr);
        }
      }
      if (recvAcceptor) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].recvConns[index]->ptrExchange;
        void* ptr;
        while (slot) {
          ptr = *slot;
          if (ptr != nullptr || checkAbort(flags, Aborted, spins)) break;
        }

        if (slot) {
          directBuff = reinterpret_cast<T*>(ptr);
          *slot = nullptr;
        } else {
          // Coverity complains about work being possibly NULL below.  However, slot
          // being NULL means that the NVLS buffer is registered (regUsed == 1)
          // so work can't be NULL in this code path.
          // coverity[var_deref_op]
          directBuff = (T*)work->dnInputs[index];
        }
      }
    }
  }

  __device__ void moveDataPtrs(intptr_t delta) {
    if (tid == 0) {
      ncclShmem.groups[group].userInput = (T*)ncclShmem.groups[group].userInput + delta;
      ncclShmem.groups[group].userOutput = (T*)ncclShmem.groups[group].userOutput + delta;
    }
  }

  __device__ __forceinline__ void send(intptr_t inpIx, int eltN) {
    genericOp<0, 0, 0, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ __forceinline__ void sendFromOutput(intptr_t outIx, int eltN) {
    genericOp<0, 0, 0, 1, Output, -1>(outIx, -1, eltN, false);
  }
  __device__ __forceinline__ void directSend(intptr_t inpIx, intptr_t outIx, int eltN) {
    genericOp<0, 1, 0, 1, Input, -1>(inpIx, outIx, eltN, false);
  }
  __device__ __forceinline__ void directSendFromOutput(intptr_t outIx, int eltN) {
    genericOp<0, 1, 0, 1, Output, -1>(outIx, outIx, eltN, false);
  }

  __device__ __forceinline__ void recv(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 0, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecv(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 0, -1, Output>(outIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvCopy(intptr_t inpIx, intptr_t outIx, int eltN) {
    genericOp<1, 0, 1, 0, -1, Output>(inpIx, outIx, eltN, /*postOp=*/false);
  }

  __device__ __forceinline__ void copySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvSend(int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, -1, -1>(-1, -1, eltN, postOp);
  }
  __device__ __forceinline__ void recvCopySend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN,
                                                           bool postOp = false) {
    genericOp<1, 1, 1, 1, -1, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 1, 1, 1, -1, -1>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void recvDirectSend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 1, 1, -1, -1>(-1, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvSend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 1, -1, -1>(outIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void recvCopyDirectSend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvReduceSend(intptr_t inpIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, Input, -1>(inpIx, -1, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceSend(intptr_t inpIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 1, Input, -1>(inpIx, -1, eltN, postOp);
  }
  __device__ __forceinline__ void recvReduceDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 1, 1, Input, -1>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN,
                                                             bool postOp = false) {
    genericOp<1, 1, 1, 1, Input, -1>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvReduceCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void recvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN,
                                                           bool postOp = false) {
    // Direct is only for the send part
    genericOp<0, 1, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN,
                                                                 bool postOp = false) {
    genericOp<1, 1, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void scatter(intptr_t inpIx, ssize_t totalElem, int peerElem, ssize_t peerOffset, int skip,
                                          int shift, uint32_t tmaTileBytes = 0) {
#if NCCL_CUDA_ARCH_RUBIN_AND_LATER(__CUDA_ARCH__)
    if (NvlsTmaScatterCapable && tmaTileBytes != 0) {
      tmaScatter(inpIx, totalElem, peerElem, peerOffset, skip, shift, tmaTileBytes);
      return;
    }
#endif
    ScatterGatherOp<0, 0, 0, 1>(inpIx, -1, totalElem, peerElem, peerOffset, skip, shift, /*postOp=*/false);
  }
  // Like scatter(), but remaps each peer's source offset through `remap` (e.g. the NVLS
  // dense-head-index -> user-rank table). Assumes skip < 0.
  __device__ __forceinline__ void scatterRemap(intptr_t inpIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                               int skip, int shift, const int* remap) {
    ScatterGatherOp<0, 0, 0, 1, /*Remap=*/true>(inpIx, -1, totalElem, peerElem, peerOffset, skip, shift,
                                                /*postOp=*/false, remap);
  }
  __device__ __forceinline__ void directScatter(intptr_t inpIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                                int skip, int shift) {
    ScatterGatherOp<0, 1, 0, 1>(inpIx, -1, totalElem, peerElem, peerOffset, skip, shift, /*postOp=*/false);
  }

  __device__ __forceinline__ size_t nvlsDenseToUserOffset(size_t denseOffset, size_t count) {
    if (count == 0) return 0;
    int denseRank = (int)(denseOffset / count);
    size_t rankOffset = denseOffset - (size_t)denseRank * count;
    int* denseToUserRank = ncclShmem.comm.denseToUserRank;
    int userRank = denseToUserRank[denseRank];
    return (size_t)userRank * count + rankOffset;
  }

  // PAT scatter/gather cannot reuse ScatterGatherOp: parallel PAT groups share
  // an NVLS step, but use per-group offsets and completion metadata.
  // Scatter one PAT step from user input into the local NVLS send FIFOs.
  __device__ __forceinline__ void patScatter(struct ncclPatStep* ps, struct ncclPatShmem* shmem, int psIdx,
                                             int parallelFactor, int localRanks, size_t count) {
    int localIdx = psIdx % parallelFactor;
    bool skipped = ps->flags & PatSkipped;
    int nelem = skipped ? 0 : (ps->nelem < 0 ? 0 : ps->nelem);
    T* userInput = (T*)ncclShmem.groups[group].userInput;

    if (flags & RoleWaitSend) {
      if (localIdx == 0) {
        int spins = 0;
        while (connStepCache + NCCL_STEPS < step + StepPerSlice) {
          connStepCache = loadStepValue(connStepPtr);
          if (checkAbort(flags, Aborted, spins)) break;
        }
      }
      shmem->patScatterDsts[index] = (void*)(connEltsFifo + (step % NCCL_STEPS) * connStepSize + ps->nvlsOffset);
    }
    barrier();

    // Primitives reserves the final warp for send/fence overlap. Those threads
    // still participate in the full-group barriers below, but not in the copy.
    if (!skipped && tid < nworkers) {
      for (int i = 0; i < fan.nsend(); i++) {
        ssize_t remaining = (ssize_t)localRanks * (ssize_t)count - (ssize_t)i * (ssize_t)count;
        ssize_t realSize = min((ssize_t)nelem, remaining);
        int workSize = (ncclShmem.aborted || realSize < 0) ? 0 : (int)realSize;
        if (workSize > 0) {
          size_t inpIx = nvlsDenseToUserOffset(ps->inpIx + (size_t)i * count, count);
          void* src = (void*)(userInput + inpIx);
          void* dst = shmem->patScatterDsts[i];
          reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/1>(tid, nworkers,
                                                                          ncclShmem.groups[group].redOpArgs,
                                                                          /*postOp=*/false, 1, &src, 1, &dst, workSize);
        }
      }
    }

    if (localIdx == 0 && tid == 0) shmem->patGroupFenceNeeded = false;
    bool stepStoredData = barrierAny(!skipped && nelem > 0);
    if (tid == 0 && stepStoredData) shmem->patGroupFenceNeeded = true;
    if (localIdx == parallelFactor - 1 && (flags & (RoleWaitSend | RolePostSend))) {
      step += StepPerSlice;
    }
    barrier();
    if (localIdx == parallelFactor - 1 && (flags & RolePostSend)) {
      if (shmem->patGroupFenceNeeded || (flags & ConnFifoEnabled)) fence_acq_rel_sys();
      st_relaxed_sys_global(connStepPtr, step);
    }
  }

  __device__ __forceinline__ void gather(intptr_t outIx, ssize_t totalElem, int peerElem, ssize_t peerOffset, int skip,
                                         int shift, bool postOp = false) {
    ScatterGatherOp<0, 0, 1, 0>(-1, outIx, totalElem, peerElem, peerOffset, skip, shift, postOp);
  }
  // Like gather(), but remaps each peer's destination offset through `remap` (e.g. the NVLS
  // dense-head-index -> user-rank table). Assumes skip < 0.
  __device__ __forceinline__ void gatherRemap(intptr_t outIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                              int skip, int shift, const int* remap, bool postOp = false) {
    ScatterGatherOp<0, 0, 1, 0, /*Remap=*/true>(-1, outIx, totalElem, peerElem, peerOffset, skip, shift, postOp, remap);
  }
  __device__ __forceinline__ void directGather(intptr_t outIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                               int skip, int shift) {
    ScatterGatherOp<1, 0, 1, 0>(-1, outIx, totalElem, peerElem, peerOffset, skip, shift, /*postOp=*/false);
  }

  // Use the local NVLS reduction as this PAT-RS step's local input.
  template <bool needsNvlsReduce = false>
  __device__ __forceinline__ void patReduce(struct ncclPatStep* ps, struct ncclPatShmem* shmem) {
    struct ncclPatPeer* nvlsReducePeer = shmem->recvDims + NCCL_PAT_NDIMS;
    bool nvlsWaiter = needsNvlsReduce && (flags & RoleWaitPatNvls);
    bool nvlsPoster = needsNvlsReduce && (flags & RolePostPatNvls);
    uint64_t nvlsStep = needsNvlsReduce ? nvlsReducePeer->step : 0;
    if (nvlsWaiter) {
      int spins = 0;
      while (nvlsReducePeer->stepCache < nvlsStep + StepPerSlice) {
        nvlsReducePeer->stepCache = loadStepValue(nvlsReducePeer->tailPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (ps->flags & PatSkipped) {
      patBarrier</*isHierarchical=*/needsNvlsReduce>();
      if (nvlsPoster) {
        nvlsReducePeer->step += StepPerSlice;
      }
      patBarrier</*isHierarchical=*/needsNvlsReduce>();
      if (nvlsPoster) {
        st_relaxed_sys_global(nvlsReducePeer->headPtr, nvlsReducePeer->step);
      }
      return;
    } // Skipped
    int nelem = ps->nelem < 0 ? 0 : ps->nelem;
    T* userInput = (T*)ncclShmem.groups[group].userInput;
    T* userOutput = (T*)ncclShmem.groups[group].userOutput;
    T* localInput = needsNvlsReduce ? ((T*)nvlsReducePeer->buff) +
                                        (nvlsStep % NCCL_STEPS) * nvlsReducePeer->connStepSize + ps->nvlsOffset :
                                      userInput + ps->inpIx;

    bool recv = ps->recvDim >= 0 && (flags & (RolePostRecv | RoleWaitRecv));
    bool send = ps->sendDim >= 0 && (flags & (RolePostSend | RoleWaitSend));
    bool postRecv = ps->postRecv && recv;
    bool postSend = ps->postSend && send;
    struct ncclPatPeer* peer = NULL;
    if (recv) {
      peer = shmem->recvDims + ps->recvDim;
      step = peer->step;
    }
    if (send) {
      peer = shmem->sendDims + ps->sendDim;
      step = peer->step;
    }

    if (recv && (flags & RoleWaitRecv)) {
      ncclShmem.groups[group].srcs[needsNvlsReduce ? 1 : 0] =
        ((T*)peer->buff) + (step % NCCL_STEPS) * peer->connStepSize + ps->recvOffset;
      int spins = 0;
      while (peer->stepCache < step + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->tailPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (send && (flags & RoleWaitSend)) {
      int spins = 0;
      while (peer->stepCache + NCCL_STEPS < step + ps->stepOffset + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->headPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
      ncclShmem.groups[group].dsts[0] =
        ((T*)peer->buff) + ((step + ps->stepOffset) % NCCL_STEPS) * peer->connStepSize + ps->sendOffset;
      if (peer->accSize < ps->sendOffset + nelem + (step + ps->stepOffset) * peer->connStepSize) {
        // New data, add our own data to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = localInput;
      } else {
        // There is already data in there, accumulate instead of writing to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = ncclShmem.groups[group].dsts[0];
      }
    }
    long long int localAccSize = shmem->localAccSize;
    if (ps->sendDim < 0 && (flags & RoleOutput)) {
      // Destination is our own local buffer
      ncclShmem.groups[group].dsts[0] = userOutput + ps->outIx;
      if (localAccSize < ps->outIx + nelem) {
        // New data, add our own data to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = localInput;
        localAccSize = ps->outIx + nelem;
      } else {
        // There is already data in there, accumulate instead of writing to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = ncclShmem.groups[group].dsts[0];
      }
    }
    patBarrier</*isHierarchical=*/needsNvlsReduce>();
    int nSrcs = (ps->recvDim < 0) ? 1 : 2;
    void** srcs =
      needsNvlsReduce ? ncclShmem.groups[group].srcs : ncclShmem.groups[group].srcs + (ps->recvDim < 0 ? 1 : 0);

    int workSize = ncclShmem.aborted ? 0 : nelem;

    if (needsNvlsReduce && srcs[0] == localInput) {
      reduceCopy<Unroll, RedOp, T, 1, 1, 2, 0, 1, 1, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, nSrcs, srcs, 1,
                                                                      ncclShmem.groups[group].dsts, workSize);
    } else {
      reduceCopy<Unroll, RedOp, T, 0, 1, 2, 0, 1, 1, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, nSrcs, srcs, 1,
                                                                      ncclShmem.groups[group].dsts, workSize);
    }

    // Store conn step here inside the two barriers to make sure next reload will see the update.
    if (postSend && (flags & RolePostSend)) {
      if (peer->connFifo) {
        peer->connFifo[step % NCCL_STEPS].size = (ps->sendOffset + nelem) * sizeof(T);
      }
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step);
    }
    if (postRecv && (flags & RolePostRecv)) {
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step); // Also save in global mem for next op
    }

    // Update accSize
    if (ps->sendDim < 0 && (flags & RoleOutput)) atomicMax(&shmem->localAccSize, localAccSize);
    if (ps->sendDim >= 0 && (flags & RoleWaitSend))
      atomicMax(&peer->accSize, ps->sendOffset + nelem + (step + ps->stepOffset) * peer->connStepSize);
    if (nvlsPoster) {
      nvlsReducePeer->step += StepPerSlice;
    }

    patBarrier</*isHierarchical=*/needsNvlsReduce>();

    if (postSend && (flags & RolePostSend)) {
      if (nelem > 0 || peer->connFifo) fence_acq_rel_sys();
      st_relaxed_sys_global(peer->tailPtr, step);
    }
    if (postRecv && (flags & RolePostRecv)) {
      st_relaxed_sys_global(peer->headPtr, step);
    }
    if (nvlsPoster) {
      st_relaxed_sys_global(nvlsReducePeer->headPtr, nvlsReducePeer->step);
    }
  }

  __device__ __forceinline__ void patNvlsBcast(struct ncclPatStep* ps, struct ncclPatShmem* shmem, int workSize,
                                               bool skipped) {
    struct ncclPatPeer* nvlsBcastPeer = shmem->sendDims + NCCL_PAT_NDIMS;

    if (flags & RoleWaitPatNvls) {
      int spins = 0;
      while (nvlsBcastPeer->stepCache + NCCL_STEPS < nvlsBcastPeer->step + StepPerSlice) {
        nvlsBcastPeer->stepCache = loadStepValue(nvlsBcastPeer->headPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (tid == 1) {
      ncclShmem.groups[group].dsts[1] =
        ((T*)nvlsBcastPeer->buff) + (nvlsBcastPeer->step % NCCL_STEPS) * nvlsBcastPeer->connStepSize + ps->nvlsOffset;
    }
    patBarrier</*isHierarchical=*/true>();
    if (workSize > 0) {
      reduceCopy<Unroll, RedOp, T, 0, 1, 1, 1, 1, 1, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, 1, ncclShmem.groups[group].srcs,
                                                                      1, ncclShmem.groups[group].dsts + 1, workSize);
    }
    patBarrier</*isHierarchical=*/true>();

    if (flags & RolePostPatNvls) {
      nvlsBcastPeer->step += StepPerSlice;
      if (workSize > 0 || skipped) fence_acq_rel_sys();
      st_relaxed_sys_global(nvlsBcastPeer->tailPtr, nvlsBcastPeer->step);
    }
  }

  // Forward PAT-AG output through the local NVLS broadcast when requested.
  template <bool needsBcast = false>
  __device__ __forceinline__ void patCopy(struct ncclPatStep* ps, struct ncclPatShmem* shmem) {
    bool skipped = ps->flags & PatSkipped;
    if (skipped) {
      patBarrier</*isHierarchical=*/needsBcast>();
      patBarrier</*isHierarchical=*/needsBcast>();
      if (needsBcast) patNvlsBcast(ps, shmem, 0, /*skipped=*/true);
      return;
    } // Skipped
    int nelem = ps->nelem < 0 ? 0 : ps->nelem;
    T* userInput = (T*)ncclShmem.groups[group].userInput;
    T* userOutput = (T*)ncclShmem.groups[group].userOutput;

    bool recv = ps->recvDim >= 0 && (flags & (RolePostRecv | RoleWaitRecv));
    bool send = ps->sendDim >= 0 && (flags & (RolePostSend | RoleWaitSend));
    bool postRecv = ps->postRecv && recv;
    bool postSend = ps->postSend && send;
    struct ncclPatPeer* peer = NULL;
    if (recv) {
      peer = shmem->recvDims + ps->recvDim;
      step = peer->step;
    }
    if (send) {
      peer = shmem->sendDims + ps->sendDim;
      step = peer->step;
    }

    if (recv && (flags & RoleWaitRecv)) {
      ncclShmem.groups[group].srcs[0] =
        ((T*)peer->buff) + ((step + ps->stepOffset) % NCCL_STEPS) * peer->connStepSize + ps->recvOffset;
      int spins = 0;
      while (peer->stepCache < step + ps->stepOffset + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->tailPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }

      if (!needsBcast) {
        if (peer->accSize < ps->recvOffset + nelem + (step + ps->stepOffset) * peer->connStepSize) {
          // New data, copy to our output buffer.
          ncclShmem.groups[group].dsts[1] = userOutput + ps->outIx;
        } else {
          ncclShmem.groups[group].dsts[1] = ncclShmem.groups[group].srcs[0]; // Already done
        }
      }
    }
    if (send && (flags & RoleWaitSend)) {
      int spins = 0;
      while (peer->stepCache + NCCL_STEPS < step + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->headPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
      ncclShmem.groups[group].dsts[0] = ((T*)peer->buff) + (step % NCCL_STEPS) * peer->connStepSize + ps->sendOffset;
    }
    long long int localAccSize = shmem->localAccSize;
    if (ps->recvDim < 0 && (flags & RoleInput)) {
      // Source is our own local buffer
      ncclShmem.groups[group].srcs[0] = userInput + ps->inpIx;
      if (localAccSize < ps->inpIx + nelem) {
        if (!needsBcast) ncclShmem.groups[group].dsts[1] = userOutput + ps->outIx;
        localAccSize = ps->inpIx + nelem;
      } else if (!needsBcast) {
        ncclShmem.groups[group].dsts[1] = ncclShmem.groups[group].srcs[0]; // Already done
      }
    }
    patBarrier</*isHierarchical=*/needsBcast>();

    int workSize = ncclShmem.aborted ? 0 : nelem;

    if (needsBcast) {
      if (ps->sendDim >= 0) {
        reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs*/ 0>(
          tid, nthreads, ncclShmem.groups[group].redOpArgs,
          /*postOp=*/false, 1, ncclShmem.groups[group].srcs, 1, ncclShmem.groups[group].dsts, workSize);
      }
    } else {
      int nDsts = 2;
      void** dsts = ncclShmem.groups[group].dsts;
      if (ps->sendDim < 0) {
        dsts++;
        nDsts--;
      } // No peer to send to, remove one dest
      if (ncclShmem.groups[group].srcs[0] == ncclShmem.groups[group].dsts[1]) nDsts--; // In-place or already done.

      reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 2, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, 1, ncclShmem.groups[group].srcs,
                                                                      nDsts, dsts, workSize);
    }

    // Store conn step here inside the two barriers to make sure next reload will see the update.
    if (postSend && (flags & RolePostSend)) {
      if (peer->connFifo) {
        peer->connFifo[step % NCCL_STEPS].size = (ps->sendOffset + nelem) * sizeof(T);
      }
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step);
    }
    if (postRecv && (flags & RolePostRecv)) {
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step);
    }

    // Update accSize
    if (ps->recvDim < 0 && (flags & RoleInput)) atomicMax(&shmem->localAccSize, localAccSize);
    if (ps->recvDim >= 0 && (flags & RoleWaitRecv))
      atomicMax(&peer->accSize, ps->recvOffset + nelem + (step + ps->stepOffset) * peer->connStepSize);

    patBarrier</*isHierarchical=*/needsBcast>();

    if (postSend && (flags & RolePostSend)) {
      if (nelem > 0 || peer->connFifo) fence_acq_rel_sys();
      st_relaxed_sys_global(peer->tailPtr, step);
    }
    if (needsBcast) {
      patNvlsBcast(ps, shmem, workSize, /*skipped=*/false);
    }
    if (postRecv && (flags & RolePostRecv)) {
      st_relaxed_sys_global(peer->headPtr, step);
    }
  }

  // Gather one PAT step from the local NVLS recv FIFOs into user-rank order.
  __device__ __forceinline__ void patGather(struct ncclPatStep* ps, struct ncclPatShmem* shmem, int psIdx,
                                            int parallelFactor, size_t count) {
    int localIdx = psIdx % parallelFactor;
    if ((flags & RoleWaitRecv) && localIdx == 0) {
      int spins = 0;
      while (connStepCache < step + StepPerSlice) {
        connStepCache = loadStepValue(connStepPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (ps->flags & PatSkipped) {
      barrier();
      if (localIdx == parallelFactor - 1 && (flags & (RoleWaitRecv | RolePostRecv))) {
        step += StepPerSlice;
      }
      barrier();
      if (localIdx == parallelFactor - 1 && (flags & RolePostRecv)) {
        st_relaxed_sys_global(connStepPtr, step);
      }
      return;
    }

    int nelem = ps->nelem < 0 ? 0 : ps->nelem;
    T* userOutput = (T*)ncclShmem.groups[group].userOutput;

    if (flags & RoleWaitRecv) {
      shmem->patGatherSrcs[index] = (void*)(connEltsFifo + (step % NCCL_STEPS) * connStepSize + ps->nvlsOffset);
    }
    barrier();

    int workSize = ncclShmem.aborted ? 0 : nelem;
    for (int i = 0; i < fan.nrecv(); i++) {
      void* src = shmem->patGatherSrcs[i];
      size_t outIx = nvlsDenseToUserOffset(ps->outIx + (size_t)i * count, count);
      void* dst = (void*)(userOutput + outIx);
      reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, 1, &src, 1, &dst, workSize);
    }

    if (localIdx == parallelFactor - 1 && (flags & (RoleWaitRecv | RolePostRecv))) {
      step += StepPerSlice;
    }
    barrier();

    if (localIdx == parallelFactor - 1 && (flags & RolePostRecv)) {
      st_relaxed_sys_global(connStepPtr, step);
    }
  }
};
