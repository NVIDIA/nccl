/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef NCCL_DEVICE_FLOW__LL_FUNCS_H_
#define NCCL_DEVICE_FLOW__LL_FUNCS_H_

#include "../flow.h"
#include "../utility.h"
#include <cassert>

#ifdef __CUDACC__
NCCL_DEVICE_INLINE uint64_t ncclFlowLLLoad(ncclLLFifoLine* src, uint32_t flag, uint32_t* abortFlag) {
  uint32_t data1, flag1, data2, flag2;
  uint32_t spins = 0;
  while (true) {
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(data1), "=r"(flag1), "=r"(data2), "=r"(flag2)
                 : "l"(&src->i4)
                 : "memory");
    if (flag1 == flag && flag2 == flag) break;
    if (nccl::utility::testAbort(abortFlag, spins)) break;
  }
  return data1 + ((uint64_t)data2 << 32);
}

NCCL_DEVICE_INLINE void ncclFlowLLStore(ncclLLFifoLine* dst, uint64_t data, uint32_t flag) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(&dst->i4), "r"((uint32_t)data), "r"(flag),
               "r"((uint32_t)(data >> 32)), "r"(flag)
               : "memory");
}

NCCL_DEVICE_INLINE bool ncclFlowLLNeedsCleanup(uint32_t flag, int nSlices) {
#ifdef TEST_LL_CLEANUP
  uint32_t const flagMask = NCCL_LL_FLAG_MAX - 1;
#else
  uint32_t const flagMask = ~uint32_t(0);
#endif
  // Modular distance from this flag to zero. The final nSlices operations visit and clean every FIFO slice once.
  uint32_t const stepsUntilWrap = (-flag) & flagMask;
  return stepsUntilWrap < (uint32_t)nSlices;
}

template <typename T>
NCCL_DEVICE_INLINE T ncclFlowLLLoadData(T* src) {
  union {
    T elt;
    uint16_t u2;
    uint32_t u4;
    uint64_t u8;
  } value;
  if (sizeof(T) == 1) asm volatile("ld.volatile.global.b8 %0,[%1];" : "=r"(value.u4) : "l"(src) : "memory");
  else if (sizeof(T) == 2) asm volatile("ld.volatile.global.b16 %0,[%1];" : "=h"(value.u2) : "l"(src) : "memory");
  else if (sizeof(T) == 4) asm volatile("ld.volatile.global.b32 %0,[%1];" : "=r"(value.u4) : "l"(src) : "memory");
  else asm volatile("ld.volatile.global.b64 %0,[%1];" : "=l"(value.u8) : "l"(src) : "memory");
  return value.elt;
}

template <typename T, bool SmallType = (sizeof(T) < 4)>
struct ncclFlowLLDataLoader;

template <typename T>
struct ncclFlowLLDataLoader<T, /*SmallType=*/true> {
  uint32_t u4[3];
  int shift;

  NCCL_DEVICE_INLINE void begin(T* src, int nElts, int misalign4) {
    shift = 8 * misalign4;
    // Every word loaded holds a source byte, so reading outside the source cannot fault.
    uint32_t* p = reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
    int const totalBytes = misalign4 + nElts * (int)sizeof(T);
    u4[0] = ncclFlowLLLoadData(p + 0);
    u4[1] = totalBytes > 4 ? ncclFlowLLLoadData(p + 1) : 0;
    u4[2] = totalBytes > 8 ? ncclFlowLLLoadData(p + 2) : 0;
  }

  NCCL_DEVICE_INLINE uint64_t finish() {
    uint32_t const lo = __funnelshift_r(u4[0], u4[1], shift);
    uint32_t const hi = __funnelshift_r(u4[1], u4[2], shift);
    return (uint64_t)lo | ((uint64_t)hi << 32);
  }
};

template <typename T>
struct ncclFlowLLDataLoader<T, /*SmallType=*/false> {
  static constexpr int EltPerLine = sizeof(uint64_t) / sizeof(T);
  union {
    uint64_t u8;
    T elt[EltPerLine];
  };

  NCCL_DEVICE_INLINE void begin(T* src, int nElts, int /*misalign4*/) {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int i = 0; i < EltPerLine; i++) {
      if (i == 0 || i < nElts) elt[i] = ncclFlowLLLoadData(src + i);
    }
  }

  NCCL_DEVICE_INLINE uint64_t finish() {
    return u8;
  }
};

template <typename T>
NCCL_DEVICE_INLINE void ncclFlowLLStoreData(T* dst, uint64_t data, int nElts, int misalign4) {
  constexpr int EltPerLine = sizeof(uint64_t) / sizeof(T);
  if NCCL_IF_CONSTEXPR (sizeof(T) < 4) {
    if (nElts == EltPerLine && misalign4 == 0) {
      ((uint32_t*)dst)[0] = (uint32_t)data;
      ((uint32_t*)dst)[1] = (uint32_t)(data >> 32);
      return;
    }
  }
  union {
    uint64_t u8;
    T elt[EltPerLine];
  } value;
  value.u8 = data;
  NVCC_PRAGMA_UNROLL_AUTO
  for (int i = 0; i < EltPerLine; i++) {
    if (i == 0 || i < nElts) dst[i] = value.elt[i];
  }
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
template <int MaxSend, int MaxRecv, bool Send, bool DirectSend, bool Recv, bool DirectRecv, typename T,
          typename SrcLambda, typename DstLambda, typename RedOp>
NCCL_DEVICE_INLINE void ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::process(
  bool sendDirect, bool recvDirect, ncclSymPtr<T> /*input*/, ncclSymPtr<T> /*output*/, SrcLambda srcLambda, int nSrc,
  DstLambda dstLambda, int nDst, RedOp const& redOp, size_t nElts, ncclFlowProtocolTag<ncclFlowProtocolLL>) {
  static_assert(!DirectSend && !DirectRecv, "LL Flow does not support direct operations");
  assert(!sendDirect && !recvDirect);
  static_assert(SlicesPerChunk == 1, "LL Flow processes one FIFO slice per call");
  static_assert(sizeof(T) <= sizeof(uint64_t) && sizeof(uint64_t) % sizeof(T) == 0,
                "T must divide the eight-byte LL payload");
  constexpr int EltPerLine = sizeof(uint64_t) / sizeof(T);
  Backend& backend = *static_cast<Backend*>(this);
  ncclFlowPartShmem& shmem = *partShmem;
  int const nLines = (int)nccl::utility::divUp(nElts, (size_t)EltPerLine);
  int const sliceSteps = ncclFlowFifoSlots / nSlices;
  int const sliceLines = (int)(stepSize * sliceSteps / sizeof(ncclLLFifoLine));
  bool const isWorker = role == RoleWorker || role == RoleSendWait || role == RoleRecvWait;
  int const chunkSendPeers = Send ? nSendPeers : 0;
  int const chunkRecvPeers = Recv ? nRecvPeers : 0;
  bool const isPostSend = (Send && role == RoleSendPost);
  bool const isPostRecv = (Recv && role == RoleRecvPost);
  assert((stepSize * sliceSteps) % sizeof(ncclLLFifoLine) == 0);
  assert(0 <= nLines && nLines <= sliceLines);
  assert(0 <= nSrc && nSrc <= 1);
  assert(0 <= nDst && nDst <= 1);
  assert(0 < nSrc + chunkRecvPeers);
  assert(0 < nDst + chunkSendPeers);

  if (isWorker) {
    constexpr int SendSlots = (Send && MaxSend > 0) ? MaxSend : 1;
    constexpr int RecvSlots = (Recv && MaxRecv > 0) ? MaxRecv : 1;
    void* sendBuf[SendSlots];
    void* recvBuf[RecvSlots];
    uint32_t sendFlag[SendSlots], recvFlag[RecvSlots];
    if (Send && role == RoleSendWait) {
      shmem.sendBuf[rolePeer] = backend.waitSend();
      shmem.sendFlag[rolePeer] = backend.stepFlag();
    }
    if (Recv && role == RoleRecvWait) {
      shmem.recvBuf[rolePeer] = backend.advanceSlice();
      shmem.recvFlag[rolePeer] = backend.stepFlag();
    }
    workers.sync();
    if NCCL_IF_CONSTEXPR (Send) {
      if NCCL_IF_CONSTEXPR (MaxSend == 1) {
        if (chunkSendPeers > 0) {
          sendBuf[0] = shmem.sendBuf[0];
          sendFlag[0] = (uint32_t)shmem.sendFlag[0];
        }
      } else {
        for (int peer = 0; peer < chunkSendPeers && peer < SendSlots; peer++) {
          sendBuf[peer] = shmem.sendBuf[peer];
          sendFlag[peer] = (uint32_t)shmem.sendFlag[peer];
        }
      }
    }
    if NCCL_IF_CONSTEXPR (Recv) {
      if NCCL_IF_CONSTEXPR (MaxRecv == 1) {
        if (chunkRecvPeers > 0) {
          recvBuf[0] = shmem.recvBuf[0];
          recvFlag[0] = (uint32_t)shmem.recvFlag[0];
        }
      } else {
        for (int peer = 0; peer < chunkRecvPeers && peer < RecvSlots; peer++) {
          recvBuf[peer] = shmem.recvBuf[peer];
          recvFlag[peer] = (uint32_t)shmem.recvFlag[peer];
        }
      }
    }

    int srcMisalign4 = 0, dstMisalign4 = 0;
    if NCCL_IF_CONSTEXPR (sizeof(T) < 4) {
      if (nSrc != 0) srcMisalign4 = reinterpret_cast<uintptr_t>(srcLambda(0)) % 4;
      if (nDst != 0) dstMisalign4 = reinterpret_cast<uintptr_t>(dstLambda(0)) % 4;
    }

    int line = workers.thread_rank();
    int const eltOffset = line * EltPerLine;
    int const eltIncrement = workers.size() * EltPerLine;
    T* src;
    if (nSrc != 0) src = srcLambda(0) + eltOffset;
    T* dst;
    if (nDst != 0) dst = dstLambda(0) + eltOffset;
    for (int remainingElts = (int)nElts - eltOffset; remainingElts > 0;
         remainingElts -= eltIncrement, line += workers.size()) {
      int const lineElts = EltPerLine < remainingElts ? EltPerLine : remainingElts;
      uint64_t data;
      bool dataValid = (nSrc != 0);
      ncclFlowLLDataLoader<T> loader;
      if (dataValid) {
        loader.begin(src, lineElts, srcMisalign4);
        src += eltIncrement;
      }
      if NCCL_IF_CONSTEXPR (Recv) {
        if NCCL_IF_CONSTEXPR (MaxRecv == 1) {
          if (chunkRecvPeers > 0) {
            uint64_t const peerData = ncclFlowLLLoad((ncclLLFifoLine*)recvBuf[0] + line, recvFlag[0], abortFlag);
            data = dataValid ? backend.operations.reducePacked(redOp, peerData, loader.finish()) : peerData;
            dataValid = true;
          } else if (dataValid) {
            data = loader.finish();
          }
        } else {
          bool needFinish = dataValid;
          for (int peer = 0; peer < chunkRecvPeers && peer < RecvSlots; peer++) {
            uint64_t const peerData = ncclFlowLLLoad((ncclLLFifoLine*)recvBuf[peer] + line, recvFlag[peer], abortFlag);
            if (needFinish) {
              data = loader.finish();
              needFinish = false;
            }
            data = dataValid ? backend.operations.reducePacked(redOp, peerData, data) : peerData;
            dataValid = true;
          }
          if (needFinish) data = loader.finish();
        }
      } else if (dataValid) {
        data = loader.finish();
      }
      if NCCL_IF_CONSTEXPR (Send) {
        if NCCL_IF_CONSTEXPR (MaxSend == 1) {
          if (chunkSendPeers > 0) {
            ncclFlowLLStore((ncclLLFifoLine*)sendBuf[0] + line, data, sendFlag[0]);
          }
        } else {
          for (int peer = 0; peer < chunkSendPeers && peer < SendSlots; peer++) {
            ncclFlowLLStore((ncclLLFifoLine*)sendBuf[peer] + line, data, sendFlag[peer]);
          }
        }
      }
      if (nDst != 0) {
        ncclFlowLLStoreData(dst, data, lineElts, dstMisalign4);
        dst += eltIncrement;
      }
    }

    if NCCL_IF_CONSTEXPR (Send) {
      if NCCL_IF_CONSTEXPR (MaxSend == 1) {
        if (chunkSendPeers > 0 && ncclFlowLLNeedsCleanup(sendFlag[0], nSlices)) {
          for (int cleanLine = line; cleanLine < sliceLines; cleanLine += workers.size()) {
            ncclFlowLLStore((ncclLLFifoLine*)sendBuf[0] + cleanLine, 0, sendFlag[0]);
          }
        }
      } else {
        for (int peer = 0; peer < chunkSendPeers && peer < SendSlots; peer++) {
          if (ncclFlowLLNeedsCleanup(sendFlag[peer], nSlices)) {
            for (int cleanLine = line; cleanLine < sliceLines; cleanLine += workers.size()) {
              ncclFlowLLStore((ncclLLFifoLine*)sendBuf[peer] + cleanLine, 0, sendFlag[peer]);
            }
          }
        }
      }
    }
  } else if (isPostSend || isPostRecv) {
    backend.advanceStep();
  }
  partThreads.sync();
  hasSyncedPart = true;
  if (isPostSend) {
    size_t const sendBytes = ncclFlowLLNeedsCleanup((uint32_t)backend.stepFlag(), nSlices) ?
                               stepSize * sliceSteps :
                               (size_t)nLines * sizeof(ncclLLFifoLine);
    backend.postSend(sendBytes);
  }
  if (isPostRecv) {
    backend.postRecv();
  }
}
#endif

#endif // NCCL_DEVICE_FLOW__LL_FUNCS_H_
