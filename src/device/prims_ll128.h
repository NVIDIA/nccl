/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "op128.h"

#define NCCL_LL128_FLAGTHREAD (NCCL_LL128_LINEELEMS - 1)

template <typename T, typename RedOp, typename Fan, int Direct, int P2p, bool isNetOffload, int MultiBuf>
class Primitives<T, RedOp, Fan, Direct, ProtoLL128, P2p, isNetOffload, MultiBuf>
  : public PrimitivesWithoutDirect<Primitives<T, RedOp, Fan, Direct, ProtoLL128, P2p, isNetOffload, MultiBuf>>,
    public ncclMultiBufHolder<MultiBuf> {
  static constexpr int MaxRecv = Fan::MaxRecv, MaxSend = Fan::MaxSend;
  static constexpr int Input = 0, Output = 1;
  RedOp redOp;
  const int tid; // thread index in primitives group
  const int nthreads; // thread count in primitives group
  const int wid; // lane index in warp
  const int stepSize;
  const int warp; // warp index in primitives group
  const int warpInBlock; // warp index in thread block
  const bool flagThread;
  const int group;
  Fan fan;
  T* userBufs[2];
  struct ncclConnInfo* recvConn = NULL;
  volatile uint64_t* recvConnHeadPtr = NULL;
  uint64_t recvConnHead;

  struct ncclConnInfo* sendConn = NULL;
  volatile struct ncclConnFifo* sendConnFifo = NULL;
  volatile uint64_t* sendConnTailPtr = NULL;
  uint64_t sendConnTail;
  volatile uint64_t* sendConnHeadPtr = NULL;
  uint64_t sendConnHead;
  uint64_t sendConnHeadCache; // Cache last seen value

  uint64_t recvStep[MaxRecv];
  uint64_t sendStep[MaxSend];
  uint64_t* recvBuff[MaxRecv];
  uint64_t* sendBuff[MaxSend];

  inline __device__ int recvOffset(int i) {
    return (recvStep[i] % NCCL_STEPS) * stepSize;
  }
  inline __device__ int sendOffset(int i) {
    return (sendStep[i] % NCCL_STEPS) * stepSize;
  }
  inline __device__ uint64_t* recvPtr(int i) {
    return recvBuff[i] + recvOffset(i);
  }
  inline __device__ uint64_t* sendPtr(int i) {
    return sendBuff[i] + sendOffset(i);
  }
  inline __device__ uint64_t recvFlag(int i) {
    return recvStep[i] + 1;
  }
  inline __device__ uint64_t sendFlag(int i) {
    return sendStep[i] + 1;
  }

  inline __device__ void barrier() {
    barrier_sync(15 - group, nthreads);
  }

  int abort = 0;

  inline __device__ void waitSend(int nbytes) {
    if (sendConnHeadPtr) {
      int spins = 0;
      while (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1) {
        sendConnHeadCache = *sendConnHeadPtr;
        if (checkAbort(abort, 1, spins)) break;
      }
      if (sendConnFifo) {
        sendConnFifo[sendStep[wid] % NCCL_STEPS].size = nbytes;
      }
      sendConnHead += 1;
    }
  }

  inline __device__ void postRecv() {
    if (recvConnHeadPtr) *recvConnHeadPtr = recvConnHead += 1;
  }
  inline __device__ void postSend() {
    if (sendConnTailPtr) {
#if __CUDA_ARCH__ >= 900
      __threadfence_system();
#else
      __threadfence();
#endif
      *sendConnTailPtr = sendConnTail += 1;
    }
  }

  // Element-wise access to the first n elements of a 16-byte unit at an address that may not be
  // 16-byte aligned. The unit is assembled in registers (lo, hi) with shifts so nothing spills.
  using EltBits = typename std::conditional<
    sizeof(T) == 1, uint8_t,
    typename std::conditional<sizeof(T) == 2, uint16_t,
                              typename std::conditional<sizeof(T) == 4, uint32_t, uint64_t>::type>::type>::type;
  __device__ __forceinline__ void loadUnaligned16B(T const* p, int n, uint64_t& lo, uint64_t& hi) {
    constexpr int EltPer16B = 16 / sizeof(T);
    lo = hi = 0;
    NVCC_PRAGMA_UNROLL_AUTO
    for (int k = 0; k < EltPer16B; k++) {
      if (k < n) {
        uint64_t bits = *(EltBits const*)(p + k);
        int bit = k * 8 * (int)sizeof(T);
        if (bit < 64) lo |= bits << bit;
        else hi |= bits << (bit - 64);
      }
    }
  }
  __device__ __forceinline__ void storeUnaligned16B(T* p, int n, uint64_t lo, uint64_t hi) {
    constexpr int EltPer16B = 16 / sizeof(T);
    NVCC_PRAGMA_UNROLL_AUTO
    for (int k = 0; k < EltPer16B; k++) {
      if (k < n) {
        int bit = k * 8 * (int)sizeof(T);
        *(EltBits*)(p + k) = (EltBits)(bit < 64 ? lo >> bit : hi >> (bit - 64));
      }
    }
  }

  // MultiBuf: (blk, pos) is the virtual (rank block, in-block position) of element 0 of this
  // warp's slice. Slices start 16-byte aligned in the virtual pack and buffer sizes are 16-byte
  // multiples, so each 16-byte unit lies inside one buffer. The register layout matches
  // loadRegsBegin/storeRegs. A buffer whose address isn't 16-byte aligned is accessed per element.
  // Address of a warp's slice [pos, pos + eltN) of rank block blk if it lies inside one buffer,
  // else nullptr.
  template <bool IsInput>
  __device__ __forceinline__ T* mapSlice(uint64_t blk, uint64_t pos, int eltN) {
    ncclMultiBufMap const& m = this->mb();
    int i = m.find(pos, 0);
    if (pos + eltN > m.tab[i].prefix + m.tab[i].count) return nullptr;
    int hint = i;
    return m.template mapBlk<T, IsInput>(blk, pos, hint);
  }

  template <bool IsInput, int WordPerThread>
  __device__ __forceinline__ void loadRegsBeginMulti(uint64_t (&regs)[WordPerThread], uint64_t blk, uint64_t pos,
                                                     int eltN) {
    constexpr int EltPer16B = 16 / sizeof(T);
    int hint = 0;
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < WordPerThread / 2; g++) {
      int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
      if ((!flagThread || g % 2 == 0) && ix * EltPer16B < eltN) {
        T const* p = this->mb().template mapBlk<T, IsInput>(blk, pos + ix * EltPer16B, hint);
        int n = min(EltPer16B, eltN - ix * EltPer16B);
        if (n == EltPer16B && reinterpret_cast<uintptr_t>(p) % 16 == 0) {
          load128((uint64_t*)p, regs[2 * g + 0], regs[2 * g + 1]);
        } else {
          loadUnaligned16B(p, n, regs[2 * g + 0], regs[2 * g + 1]);
        }
      }
    }
  }

  template <bool IsInput, int WordPerThread>
  __device__ __forceinline__ void storeRegsMulti(uint64_t blk, uint64_t pos, uint64_t (&regs)[WordPerThread],
                                                 int eltN) {
    constexpr int EltPer16B = 16 / sizeof(T);
    // Reverse Finish() register permutation.
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 1; g < WordPerThread / 2; g += 2) {
      if (flagThread) regs[2 * g - 1] = regs[2 * g];
    }
    int hint = 0;
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < WordPerThread / 2; g++) {
      int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
      if ((!flagThread || g % 2 == 0) && ix * EltPer16B < eltN) {
        T* p = this->mb().template mapBlk<T, IsInput>(blk, pos + ix * EltPer16B, hint);
        int n = min(EltPer16B, eltN - ix * EltPer16B);
        if (n == EltPer16B && reinterpret_cast<uintptr_t>(p) % 16 == 0) {
          store128((uint64_t*)p, regs[2 * g + 0], regs[2 * g + 1]);
        } else {
          storeUnaligned16B(p, n, regs[2 * g + 0], regs[2 * g + 1]);
        }
      }
    }
  }

  template <int WordPerThread>
  __device__ __forceinline__ void loadRegsBegin(uint64_t (&regs)[WordPerThread], T const* src, int eltN) {
    constexpr int EltPer16B = 16 / sizeof(T);
    if (reinterpret_cast<uintptr_t>(src) % 16 == 0) {
      /* We are aligned to 16 bytes, so load directly to registers no shmem.
       * Flag threads load half as much data which gets shuffled to the even
       * registers during Finish. The point of splitting into two phases is to
       * defer that shuffle, which incurs a dependency stall, until after other
       * memops are launched by the caller.
       */
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++) {
        int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
        if (!flagThread || g % 2 == 0) {
          if (ix * EltPer16B < eltN) load128((uint64_t*)(src + ix * EltPer16B), regs[2 * g + 0], regs[2 * g + 1]);
        }
      }
    } else {
      // Not aligned. Stage the smallest 16 byte aligned region subsuming the
      // buffer into shmem.
      int misalignment = reinterpret_cast<uintptr_t>(src) % 16;
      uint64_t* src8 = reinterpret_cast<uint64_t*>(reinterpret_cast<uintptr_t>(src) & -uintptr_t(16));
      uint64_t* shm8 = shmemCvtPtr((uint64_t*)ncclScratchForWarp(warpInBlock));
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++)
        if ((g * WARP_SIZE + wid) * 16 < misalignment + eltN * sizeof(T))
          load128(src8 + 2 * (g * WARP_SIZE + wid), regs[2 * g + 0], regs[2 * g + 1]);
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++)
        storeShmem128(shm8 + 2 * (g * WARP_SIZE + wid), regs[2 * g + 0], regs[2 * g + 1]);

      __syncwarp();

      // Now load from shmem stage to regs. Preserve the same pre-shuffled layout
      // as the aligned case since Finish() will be applied regardless.
      T* shm = (T*)shm8 + misalignment / sizeof(T);
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++) {
        int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
        if (!flagThread || g % 2 == 0) {
          if (ix * EltPer16B < eltN) loadShmemMisaligned128(shm + ix * EltPer16B, regs[2 * g + 0], regs[2 * g + 1]);
        }
      }
    }
  }

  template <int WordPerThread>
  __device__ __forceinline__ void loadRegsFinish(uint64_t (&regs)[WordPerThread]) {
    // Move data out of flag registers into the vacant registers.
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 1; g < WordPerThread / 2; g += 2) {
      if (flagThread) regs[2 * g] = regs[2 * g - 1];
    }
  }

  template <int WordPerThread>
  __device__ __forceinline__ void storeRegs(T* dst, uint64_t (&regs)[WordPerThread], int eltN) {
    constexpr int EltPer16B = 16 / sizeof(T);
    // Reverse Finish() register permuatation.
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 1; g < WordPerThread / 2; g += 2) {
      if (flagThread) regs[2 * g - 1] = regs[2 * g];
    }
    // Write to dst if 16-byte aligned, shmem otherwise.
    int misalignment = reinterpret_cast<uintptr_t>(dst) % 16;
    uint64_t* shm8 = shmemCvtPtr((uint64_t*)ncclScratchForWarp(warpInBlock));
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < WordPerThread / 2; g++) {
      int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
      if (!flagThread || g % 2 == 0) {
        if (misalignment == 0 && (ix + 1) * EltPer16B <= eltN)
          store128((uint64_t*)(dst + ix * EltPer16B), regs[2 * g + 0], regs[2 * g + 1]);
        else storeShmem128(shm8 + 2 * ix, regs[2 * g + 0], regs[2 * g + 1]);
      }
    }
    __syncwarp();
    // Write rest from shmem to dst. No need to coalesce stores to 16-bytes,
    // the hardware keeps up fine.
    T* shm = (T*)ncclScratchForWarp(warpInBlock);
    int skip = misalignment == 0 ? eltN & -EltPer16B : 0;
    for (int i = skip + wid; i < eltN; i += WARP_SIZE) dst[i] = shm[i];
  }

#define WARP_MASK 0xffffffff

  template <int ELEMS_PER_THREAD, int RECV, int SEND, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void recvReduceSendCopy(uint64_t (&v)[ELEMS_PER_THREAD], int ll128Offset, bool postOp) {
    constexpr int SRC = SrcBuf != -1 ? 1 : 0;
    uint64_t vr[ELEMS_PER_THREAD];

    __syncwarp();
    /************************ Wait first recv ********************/
    if (RECV) {
      uint64_t* ptr = recvPtr(0) + ll128Offset;
      uint64_t flag = recvFlag(0);
      bool needReload;
      int spins = 0;
      do {
        needReload = false;
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
          needReload |= flagThread && (vr[u + 1] != flag);
        }
        needReload &= (0 == checkAbort(abort, 1, spins));
      } while (__any_sync(WARP_MASK, needReload));

      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < ELEMS_PER_THREAD; u += 2) load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
    }

    /************* Finish register load **************/
    if (SRC) {
      // By deferring register shuffle here we've overlapped spinning on first
      // peer's data with memory loads of src data.
      loadRegsFinish(v);
      if (SrcBuf == Input) {
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          v[u] = applyPreOp(redOp, v[u]);
          if (!flagThread) v[u + 1] = applyPreOp(redOp, v[u + 1]);
        }
      }
    }

    /************************ Recv rest *********************/
    if (RECV) {
      { // Consume data from first recv
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          v[u] = SRC ? applyReduce(redOp, vr[u], v[u]) : vr[u];
          v[u + 1] = SRC ? applyReduce(redOp, vr[u + 1], v[u + 1]) : vr[u + 1];
        }
      }

      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      for (int i = 1; i < MaxRecv && i < fan.nrecv(); i++) {
        uint64_t flag = recvFlag(i);
        uint64_t* ptr = recvPtr(i) + ll128Offset;
        bool needReload;
        int spins = 0;
        do {
          needReload = false;
          NVCC_PRAGMA_UNROLL_AUTO
          for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
            load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
            needReload |= flagThread && (vr[u + 1] != flag);
          }
          needReload &= (0 == checkAbort(abort, 1, spins));
        } while (__any_sync(WARP_MASK, needReload));

        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);

        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          v[u] = applyReduce(redOp, vr[u], v[u]);
          v[u + 1] = applyReduce(redOp, vr[u + 1], v[u + 1]);
        }
      }
    }
    /********************** End Recv ************************/

    if (postOp) {
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
        v[u] = applyPostOp(redOp, v[u]);
        v[u + 1] = applyPostOp(redOp, v[u + 1]);
      }
    }

    /************************ Send **************************/
    if (SEND) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      for (int i = 1; i < MaxSend && i < fan.nsend(); i++) {
        uint64_t flag = sendFlag(i);
        uint64_t* ptr = sendPtr(i) + ll128Offset;
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          store128(ptr + u * WARP_SIZE, v[u], flagThread ? flag : v[u + 1]);
        }
      }
      uint64_t flag = sendFlag(0);
      uint64_t* ptr = sendPtr(0) + ll128Offset;
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
        store128(ptr + u * WARP_SIZE, v[u], flagThread ? flag : v[u + 1]);
      }
    }
    /********************** End Send ************************/
  }

  static constexpr int WireWordPerSlice = WARP_SIZE * NCCL_LL128_SHMEM_ELEMS_PER_THREAD;
  static constexpr int DataEltPerSlice =
    (WireWordPerSlice - WireWordPerSlice / NCCL_LL128_LINEELEMS) * (sizeof(uint64_t) / sizeof(T));

  template <int RECV, int SEND, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void GenericOp(intptr_t srcIx, intptr_t dstIx, int nelem, bool postOp) {
    constexpr int SRC = SrcBuf != -1 ? 1 : 0;
    constexpr int DST = DstBuf != -1 ? 1 : 0;
    T const* srcPtr = SrcBuf == -1 ? nullptr : userBufs[SrcBuf] + srcIx;
    T* dstPtr = DstBuf == -1 ? nullptr : userBufs[DstBuf] + dstIx;
    int wireOffset = WireWordPerSlice * warp + 2 * wid;
    const int nwarps = nthreads / WARP_SIZE;
    nelem = nelem < 0 ? 0 : nelem;

    if (SEND) waitSend(divUp(nelem, DataEltPerSlice) * WireWordPerSlice * sizeof(uint64_t));
    barrier();
    nelem -= DataEltPerSlice * warp;
    srcPtr += DataEltPerSlice * warp;
    dstPtr += DataEltPerSlice * warp;
    // MultiBuf: an op stays inside one rank block, so split the virtual index once.
    uint64_t srcBlk = 0, srcPos = srcIx, dstBlk = 0, dstPos = dstIx;
    if (MultiBuf && SrcBuf == Input) {
      srcBlk = srcIx / this->mb().C;
      srcPos = srcIx - srcBlk * this->mb().C;
    }
    if (MultiBuf && DstBuf == Input) {
      dstBlk = dstIx / this->mb().C;
      dstPos = dstIx - dstBlk * this->mb().C;
    }
    uint64_t eltOffset = DataEltPerSlice * warp;
    while (nelem > 0) {
      const int eltInSlice = min(nelem, DataEltPerSlice);
      uint64_t regs[NCCL_LL128_SHMEM_ELEMS_PER_THREAD];
      // MultiBuf: a slice inside one buffer (the common case for large buffers) takes the
      // contiguous path; only slices that straddle buffers are mapped per 16-byte unit.
      T* srcMapped = nullptr;
      T* dstMapped = nullptr;
      if (MultiBuf && SRC) srcMapped = mapSlice<SrcBuf == Input>(srcBlk, srcPos + eltOffset, eltInSlice);
      if (MultiBuf && DST) dstMapped = mapSlice<DstBuf == Input>(dstBlk, dstPos + eltOffset, eltInSlice);
      if (SRC) {
        if (!MultiBuf) loadRegsBegin(regs, srcPtr, eltInSlice);
        else if (srcMapped) loadRegsBegin(regs, srcMapped, eltInSlice);
        else loadRegsBeginMulti<SrcBuf == Input>(regs, srcBlk, srcPos + eltOffset, eltInSlice);
      }
      recvReduceSendCopy<NCCL_LL128_SHMEM_ELEMS_PER_THREAD, RECV, SEND, SrcBuf, DstBuf>(regs, wireOffset, postOp);
      if (DST) {
        if (!MultiBuf) storeRegs(dstPtr, regs, eltInSlice);
        else if (dstMapped) storeRegs(dstMapped, regs, eltInSlice);
        else storeRegsMulti<DstBuf == Input>(dstBlk, dstPos + eltOffset, regs, eltInSlice);
      }

      wireOffset += WireWordPerSlice * nwarps;
      srcPtr += DataEltPerSlice * nwarps;
      dstPtr += DataEltPerSlice * nwarps;
      eltOffset += DataEltPerSlice * nwarps;
      nelem -= DataEltPerSlice * nwarps;
    }

    barrier();
    if (SEND) {
      for (int i = 0; i < MaxSend; i++) sendStep[i] += 1;
      postSend();
    }
    if (RECV) {
      for (int i = 0; i < MaxRecv; i++) recvStep[i] += 1;
      postRecv();
    }
  }

  __device__ __forceinline__ void loadRecvConn(struct ncclConnInfo* conn, int i) {
    recvBuff[i] = (uint64_t*)conn->buffs[NCCL_PROTO_LL128];
    recvStep[i] = conn->step;
    if (wid == i) recvConn = conn;
  }
  __device__ __forceinline__ void loadRecvSync() {
    if (tid >= nthreads - WARP_SIZE && wid < fan.nrecv()) {
      recvConnHeadPtr = recvConn->head;
      recvConnHead = recvConn->step;
    }
  }

  __device__ __forceinline__ void loadSendConn(struct ncclConnInfo* conn, int i) {
    sendBuff[i] = (uint64_t*)conn->buffs[NCCL_PROTO_LL128];
    sendStep[i] = conn->step;
    if (wid == i) sendConn = conn;
  }
  __device__ __forceinline__ void loadSendSync() {
    if (tid < fan.nsend()) {
      sendConnHeadPtr = sendConn->head;
      sendConnHeadCache = *sendConnHeadPtr;
      sendConnHead = sendConn->step;
      sendConnFifo = sendConn->connFifo;
    }
    if (tid >= nthreads - WARP_SIZE && wid < fan.nsend()) {
      if (sendConn->connFifo) {
        sendConnTailPtr = sendConn->tail;
        sendConnTail = sendConn->step;
      }
    }
  }

public:
  __device__ Primitives(const int tid, const int nthreads, int const* recvPeers, int const* sendPeers,
                        void const* inputBuf, void* outputBuf, uint64_t redOpArg, uint8_t group = 0,
                        uint8_t connIndexRecv = 0, uint8_t connIndexSend = 0, struct ncclDevWorkColl* e = nullptr,
                        bool ipcReg = false, bool netReg = false, int stepSize_ = 0)
    : redOp(redOpArg), tid(tid), nthreads(nthreads), wid(tid % WARP_SIZE), warp(tid / WARP_SIZE),
      warpInBlock(threadIdx.x / WARP_SIZE), flagThread((tid % 8) == 7), group(group),
      stepSize(ncclShmem.comm.buffSizes[NCCL_PROTO_LL128] / NCCL_STEPS / sizeof(uint64_t)) {
    auto* channel = &ncclShmem.channel;
    int nrecv = 0, nsend = 0;
    while (nrecv < MaxRecv && recvPeers[nrecv] >= 0) {
      loadRecvConn(&channel->peers[recvPeers[nrecv]]->recv[connIndexRecv], nrecv);
      nrecv++;
    }
    while (nsend < MaxSend && sendPeers[nsend] >= 0) {
      loadSendConn(&channel->peers[sendPeers[nsend]]->send[connIndexSend], nsend);
      nsend++;
    }
    this->fan = Fan(nrecv, nsend);
    // Coverity reports recvConn and sendConn being possibly NULL at this point but that won't actually
    // happen given the two "while" loops just above.
    // coverity[var_deref_model:FALSE]
    loadRecvSync();
    // coverity[var_deref_model:FALSE]
    loadSendSync();
    setDataPtrs(inputBuf, outputBuf);
  }

  __device__ ~Primitives() {
    // Save steps for the next operation
    if (tid >= nthreads - WARP_SIZE && wid < fan.nrecv()) recvConn->step = recvConnHead;
    if (tid < fan.nsend()) sendConn->step = sendConnHead;
    // Ensure all steps written back
    barrier();
  }

  __device__ void setDataPtrs(void const* inputBuf, void* outputBuf) {
    userBufs[Input] = (T*)inputBuf;
    userBufs[Output] = (T*)outputBuf;
  }

  __device__ void moveDataPtrs(intptr_t delta) {
    userBufs[Input] += delta;
    userBufs[Output] += delta;
  }

  __device__ void send(intptr_t inpIx, int eltN) {
    return GenericOp<0, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void sendFromOutput(intptr_t outIx, int eltN) {
    return GenericOp<0, 1, Output, -1>(outIx, -1, eltN, false);
  }
  __device__ void recv(intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 0, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceSend(intptr_t inpIx, int eltN) {
    return GenericOp<1, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void recvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void copySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void recvCopySend(intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
};
