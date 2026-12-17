/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef NCCL_DEVICE_FLOW__LL128_FUNCS_H_
#define NCCL_DEVICE_FLOW__LL128_FUNCS_H_

#include "../flow.h"
#include "../utility.h"
#include <cassert>

#ifdef __CUDACC__
NCCL_DEVICE_INLINE void ncclFlowLL128Load128(uint64_t const* src, uint64_t& lo, uint64_t& hi) {
  asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(src) : "memory");
}

NCCL_DEVICE_INLINE void ncclFlowLL128Store128(uint64_t* dst, uint64_t lo, uint64_t hi) {
  asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(dst), "l"(lo), "l"(hi) : "memory");
}

// The data loader and store below take FastMisaligned, which compiles in the faster paths for buffers that are not
// 16-byte aligned. Without it such a buffer is still handled correctly, element by element. A processor leaves the
// faster paths out when its FlowOps expects aligned buffers (ncclFlowLL128ExpectsAligned): inlined next to the
// aligned path they change how that path is compiled, and some kernels then run slower on aligned buffers.
template <bool FastMisaligned, typename T>
NCCL_DEVICE_INLINE uint64_t ncclFlowLL128LoadDataWord(T* src, int nElts, int misalign4) {
  if (nElts <= 0) return 0;
  constexpr int EltPerWord = sizeof(uint64_t) / sizeof(T);
  if (FastMisaligned && sizeof(T) < 4 && misalign4 == 0) {
    // This may over-read at the end of the source buffer, but we don't cross the alignment boundary, hence we also
    // stay within the same page -- no fault possible.
    uint64_t word = ncclFlowLLLoadData((uint32_t*)src);
    if (nElts * sizeof(T) > 4) word |= (uint64_t)ncclFlowLLLoadData((uint32_t*)src + 1) << 32;
    return word;
  }
  ncclFlowLLDataLoader<T> loader;
  loader.begin(src, nElts < EltPerWord ? nElts : EltPerWord, misalign4);
  return loader.finish();
}

// Extract the 16 bytes that start misalign16 bytes into the four words w0 to w3.
NCCL_DEVICE_INLINE void ncclFlowLL128JoinMisaligned128(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3, uint64_t& lo,
                                                       uint64_t& hi, int misalign16) {
  int shift = 8 * misalign16;
  if (shift >= 64) {
    w0 = w1;
    w1 = w2;
    w2 = w3;
    shift -= 64;
  }
  if (shift != 0) {
    lo = (w0 >> shift) | (w1 << (64 - shift));
    hi = (w1 >> shift) | (w2 << (64 - shift));
  } else {
    lo = w0;
    hi = w1;
  }
}

// Load 16 bytes from a source that is not 16-byte aligned as the two aligned 128-bit words that hold them. Both
// words hold at least one of the 16 bytes, so neither load leaves the pages of the source buffer.
NCCL_DEVICE_INLINE void ncclFlowLL128LoadMisaligned128(void const* src, uint64_t& lo, uint64_t& hi, int misalign16) {
  uint64_t const* base = (uint64_t const*)((char const*)src - misalign16);
  uint64_t w0, w1, w2, w3;
  ncclFlowLL128Load128(base, w0, w1);
  ncclFlowLL128Load128(base + 2, w2, w3);
  ncclFlowLL128JoinMisaligned128(w0, w1, w2, w3, lo, hi, misalign16);
}

template <bool FastMisaligned, typename T>
NCCL_DEVICE_INLINE void ncclFlowLL128LoadDataBegin(uint64_t (&data)[NCCL_LL128_SHMEM_ELEMS_PER_THREAD], T* src,
                                                   int nElts, int lane, bool flagThread, int misalign16,
                                                   int misalign4) {
  constexpr int EltPerWord = sizeof(uint64_t) / sizeof(T);
  constexpr int EltPer128 = 2 * EltPerWord;
  // The number of data elements a warp moves per pass, as in process().
  constexpr int DataEltsPerWarp =
    32 * NCCL_LL128_SHMEM_ELEMS_PER_THREAD * NCCL_LL128_DATAELEMS / NCCL_LL128_LINEELEMS * EltPerWord;
  if (misalign16 == 0) {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g++) {
      int const ix = g * 32 - 4 * (g / 2) + lane - (g % 2) * (lane / 8);
      int const eltOffset = ix * EltPer128;
      int const remaining = nElts - eltOffset;
      if ((!flagThread || g % 2 == 0) && remaining > 0) {
        // This may over-read at the end of the source buffer, but we don't cross the alignment boundary, hence we also
        // stay within the same page -- no fault possible.
        ncclFlowLL128Load128((uint64_t*)(src + eltOffset), data[2 * g], data[2 * g + 1]);
      } else {
        // These stores should not be necessary for correctness but they help keep warps converged.
        data[2 * g] = 0;
        data[2 * g + 1] = 0;
      }
    }
  } else if (FastMisaligned && nElts == DataEltsPerWarp) {
    // A whole pass: every group of every thread is full. A thread issues all of its loads before it uses the first
    // value, so that it waits for memory once per pass and not once per group.
    uint64_t w[NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2][4];
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g++) {
      int const ix = g * 32 - 4 * (g / 2) + lane - (g % 2) * (lane / 8);
      if (!flagThread || g % 2 == 0) {
        uint64_t const* base = (uint64_t const*)((char const*)(src + ix * EltPer128) - misalign16);
        ncclFlowLL128Load128(base, w[g][0], w[g][1]);
        ncclFlowLL128Load128(base + 2, w[g][2], w[g][3]);
      }
      // No else: the words of a group that is not loaded are not read below.
    }
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g++) {
      if (!flagThread || g % 2 == 0) {
        ncclFlowLL128JoinMisaligned128(w[g][0], w[g][1], w[g][2], w[g][3], data[2 * g], data[2 * g + 1], misalign16);
      } else {
        // These stores should not be necessary for correctness but they help keep warps converged.
        data[2 * g] = 0;
        data[2 * g + 1] = 0;
      }
    }
  } else {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g++) {
      int const ix = g * 32 - 4 * (g / 2) + lane - (g % 2) * (lane / 8);
      int const eltOffset = ix * EltPer128;
      int const remaining = nElts - eltOffset;
      if (FastMisaligned && (!flagThread || g % 2 == 0) && remaining >= EltPer128) {
        ncclFlowLL128LoadMisaligned128(src + eltOffset, data[2 * g], data[2 * g + 1], misalign16);
      } else if ((!flagThread || g % 2 == 0) && remaining > 0) {
        data[2 * g] = ncclFlowLL128LoadDataWord<FastMisaligned>(src + eltOffset, remaining, misalign4);
        data[2 * g + 1] =
          remaining > EltPerWord ?
            ncclFlowLL128LoadDataWord<FastMisaligned>(src + eltOffset + EltPerWord, remaining - EltPerWord, misalign4) :
            0;
      } else {
        // These stores should not be necessary for correctness but they help keep warps converged.
        data[2 * g] = 0;
        data[2 * g + 1] = 0;
      }
    }
  }
}

NCCL_DEVICE_INLINE void ncclFlowLL128LoadDataFinish(uint64_t (&data)[NCCL_LL128_SHMEM_ELEMS_PER_THREAD],
                                                    bool flagThread) {
  NVCC_PRAGMA_UNROLL_AUTO
  for (int g = 1; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g += 2) {
    if (flagThread) data[2 * g] = data[2 * g - 1];
  }
}

// Store the low sizeof(Piece) bytes of the 16-byte value {lo, hi} at p and drop them from the value, for a piece of
// less than 8 bytes. Last is set for the pieces after the 16-byte boundary, where what is left of the value is in
// lo alone.
template <typename Piece, bool Last>
NCCL_DEVICE_INLINE void ncclFlowLL128StorePiece(char*& p, uint64_t& lo, uint64_t& hi) {
  static_assert(sizeof(Piece) < sizeof(uint64_t), "an 8-byte piece is stored with ncclFlowLL128StorePiece64");
  *(Piece*)p = (Piece)lo;
  p += sizeof(Piece);
  if NCCL_IF_CONSTEXPR (Last) {
    lo >>= 8 * sizeof(Piece);
  } else {
    lo = (lo >> (8 * sizeof(Piece))) | (hi << (64 - 8 * sizeof(Piece)));
    hi >>= 8 * sizeof(Piece);
  }
}

// The same for the 8-byte piece, which leaves the high word of the value.
NCCL_DEVICE_INLINE void ncclFlowLL128StorePiece64(char*& p, uint64_t& lo, uint64_t hi) {
  *(uint64_t*)p = lo;
  p += sizeof(uint64_t);
  lo = hi;
}

// Store 16 bytes to a destination that is not 16-byte aligned as the fewest naturally aligned stores: pieces of 1,
// 2, 4 and 8 bytes up to the next 16-byte boundary, then pieces of 8, 4, 2 and 1 bytes after it (at most five total).
// misalign16 must be a multiple of the element size, so that no piece is smaller than an element.
NCCL_DEVICE_INLINE void ncclFlowLL128StoreMisaligned128(void* dst, uint64_t lo, uint64_t hi, int misalign16) {
  char* p = (char*)dst;
  int const head = 16 - misalign16;
  if (head & 1) ncclFlowLL128StorePiece<uint8_t, false>(p, lo, hi);
  if (head & 2) ncclFlowLL128StorePiece<uint16_t, false>(p, lo, hi);
  if (head & 4) ncclFlowLL128StorePiece<uint32_t, false>(p, lo, hi);
  if (head & 8) ncclFlowLL128StorePiece64(p, lo, hi);
  if (misalign16 & 8) ncclFlowLL128StorePiece64(p, lo, hi);
  if (misalign16 & 4) ncclFlowLL128StorePiece<uint32_t, true>(p, lo, hi);
  if (misalign16 & 2) ncclFlowLL128StorePiece<uint16_t, true>(p, lo, hi);
  if (misalign16 & 1) ncclFlowLL128StorePiece<uint8_t, true>(p, lo, hi);
}

template <bool FastMisaligned, typename T>
NCCL_DEVICE_INLINE void ncclFlowLL128StoreData(T* dst, uint64_t (&data)[NCCL_LL128_SHMEM_ELEMS_PER_THREAD], int nElts,
                                               int lane, bool flagThread, int misalign16, int misalign4) {
  constexpr int EltPerWord = sizeof(uint64_t) / sizeof(T);
  constexpr int EltPer128 = 2 * EltPerWord;
  NVCC_PRAGMA_UNROLL_AUTO
  for (int g = 1; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g += 2) {
    if (flagThread) data[2 * g - 1] = data[2 * g];
  }
  if (misalign16 == 0 && nElts % EltPer128 == 0) {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g++) {
      int const ix = g * 32 - 4 * (g / 2) + lane - (g % 2) * (lane / 8);
      int const eltOffset = ix * EltPer128;
      int const remaining = nElts - eltOffset;
      if ((!flagThread || g % 2 == 0) && remaining >= EltPer128) {
        ncclFlowLL128Store128((uint64_t*)(dst + eltOffset), data[2 * g], data[2 * g + 1]);
      }
    }
  } else {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < NCCL_LL128_SHMEM_ELEMS_PER_THREAD / 2; g++) {
      int const ix = g * 32 - 4 * (g / 2) + lane - (g % 2) * (lane / 8);
      int const eltOffset = ix * EltPer128;
      int const remaining = nElts - eltOffset;
      bool const fullWord = remaining >= EltPer128;
      if (!flagThread || g % 2 == 0) {
        if (fullWord && misalign16 == 0) {
          ncclFlowLL128Store128((uint64_t*)(dst + eltOffset), data[2 * g], data[2 * g + 1]);
        } else if (FastMisaligned && fullWord && sizeof(T) < 4 && misalign4 != 0) {
          // A 4-byte aligned destination is faster with the four 32-bit stores below than with three pieces. Larger
          // elements are always 4-byte aligned; the size test keeps this arm out of their kernels.
          ncclFlowLL128StoreMisaligned128(dst + eltOffset, data[2 * g], data[2 * g + 1], misalign16);
        } else {
          int const loElts = remaining < EltPerWord ? remaining : EltPerWord;
          int const hiRemaining = remaining - EltPerWord;
          int const hiElts = hiRemaining < EltPerWord ? hiRemaining : EltPerWord;
          if (loElts > 0) ncclFlowLLStoreData(dst + eltOffset, data[2 * g], loElts, misalign4);
          if (hiElts > 0) {
            ncclFlowLLStoreData(dst + eltOffset + EltPerWord, data[2 * g + 1], hiElts, misalign4);
          }
        }
      }
    }
  }
}

// Whether FlowOps declares `static constexpr bool LL128ExpectAlignedBuffers = true`. Its processor is then built
// without the faster paths for misaligned buffers (see FastMisaligned above).
template <typename FlowOps, typename = void>
struct ncclFlowLL128ExpectsAligned {
  static constexpr bool value = false;
};
template <typename FlowOps>
struct ncclFlowLL128ExpectsAligned<FlowOps, decltype(void(FlowOps::LL128ExpectAlignedBuffers))> {
  static constexpr bool value = FlowOps::LL128ExpectAlignedBuffers;
};

// Load a flag from the part's shared memory.
NCCL_DEVICE_INLINE uint64_t ncclFlowLL128LoadSharedFlag(uint64_t const* sharedFlag) {
  uint64_t flag;
  asm volatile("ld.volatile.shared.u64 %0, [%1];" : "=l"(flag) : "l"(__cvta_generic_to_shared(sharedFlag)) : "memory");
  return flag;
}

NCCL_DEVICE_INLINE void ncclFlowLL128LoadWire(uint64_t (&data)[NCCL_LL128_SHMEM_ELEMS_PER_THREAD], uint64_t* src,
                                              uint64_t const* sharedFlag, bool flagThread, uint32_t* abortFlag) {
  uint32_t spins = 0;
  while (true) {
    NVCC_PRAGMA_UNROLL_AUTO
    for (int u = 0; u < NCCL_LL128_SHMEM_ELEMS_PER_THREAD; u += 2) {
      ncclFlowLL128Load128(src + u * 32, data[u], data[u + 1]);
    }
    uint64_t const flag = (uint32_t)ncclFlowLL128LoadSharedFlag(sharedFlag);
    bool needReload = false;
    NVCC_PRAGMA_UNROLL_AUTO
    for (int u = 0; u < NCCL_LL128_SHMEM_ELEMS_PER_THREAD; u += 2) {
      needReload |= data[u + 1] != flag;
    }
    needReload &= flagThread;
    if (!__any_sync(0xffffffffu, needReload)) break;
    if (nccl::utility::testAbort(abortFlag, spins)) break;
  }

  NVCC_PRAGMA_UNROLL_AUTO
  for (int u = 0; u < NCCL_LL128_SHMEM_ELEMS_PER_THREAD; u += 2) {
    ncclFlowLL128Load128(src + u * 32, data[u], data[u + 1]);
  }
}

NCCL_DEVICE_INLINE void ncclFlowLL128StoreWire(uint64_t* dst, uint64_t const (&data)[NCCL_LL128_SHMEM_ELEMS_PER_THREAD],
                                               uint64_t flag, bool flagThread) {
  NVCC_PRAGMA_UNROLL_AUTO
  for (int u = 0; u < NCCL_LL128_SHMEM_ELEMS_PER_THREAD; u += 2) {
    ncclFlowLL128Store128(dst + u * 32, data[u], flagThread ? flag : data[u + 1]);
  }
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
template <int MaxSend, int MaxRecv, bool Send, bool DirectSend, bool Recv, bool DirectRecv, typename T,
          typename SrcLambda, typename DstLambda, typename RedOp>
NCCL_DEVICE_INLINE void ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::process(
  bool sendDirect, bool recvDirect, ncclSymPtr<T> /*input*/, ncclSymPtr<T> /*output*/, SrcLambda srcLambda, int nSrc,
  DstLambda dstLambda, int nDst, RedOp const& redOp, size_t nElts, ncclFlowProtocolTag<ncclFlowProtocolLL128>) {
  static_assert(!DirectSend && !DirectRecv, "LL128 Flow does not support direct operations");
  assert(!sendDirect && !recvDirect);
  static_assert(SlicesPerChunk == 1, "LL128 Flow processes one FIFO slice per call");
  static_assert(sizeof(T) <= sizeof(uint64_t) && sizeof(uint64_t) % sizeof(T) == 0,
                "T must divide the eight-byte LL128 payload word");
  constexpr int WireWordsPerWarp = 32 * NCCL_LL128_SHMEM_ELEMS_PER_THREAD;
  constexpr int DataWordsPerWarp = WireWordsPerWarp * NCCL_LL128_DATAELEMS / NCCL_LL128_LINEELEMS;
  constexpr int DataEltsPerWarp = DataWordsPerWarp * sizeof(uint64_t) / sizeof(T);
  Backend& backend = *static_cast<Backend*>(this);
  constexpr bool FastMisaligned = !ncclFlowLL128ExpectsAligned<decltype(backend.operations)>::value;
  ncclFlowPartShmem& shmem = *partShmem;
  int const nWorkerWarps = workers.size() / 32;
  int const nDataElts = (int)nElts;
  int const nWireSlices = (nDataElts + DataEltsPerWarp - 1) / DataEltsPerWarp;
  size_t const wireBytes = (size_t)nWireSlices * WireWordsPerWarp * sizeof(uint64_t);
  bool const isWorker = role == RoleWorker || role == RoleSendWait || role == RoleRecvWait;
  int const chunkSendPeers = Send ? nSendPeers : 0;
  int const chunkRecvPeers = Recv ? nRecvPeers : 0;
  bool const isPostSend = (Send && role == RoleSendPost);
  bool const isPostRecv = (Recv && role == RoleRecvPost);
  assert((size_t)nDataElts == nElts);
  assert(workers.size() % 32 == 0);
#ifndef NDEBUG
  int const sliceSteps = ncclFlowFifoSlots / nSlices;
#endif
  assert((stepSize * sliceSteps) % NCCL_LL128_LINESIZE == 0);
  assert(wireBytes <= stepSize * sliceSteps);
  assert(0 <= nSrc && nSrc <= 1);
  assert(0 <= nDst && nDst <= 1);
  assert(0 < nSrc + chunkRecvPeers);
  assert(0 < nDst + chunkSendPeers);

  if (isWorker) {
    constexpr int SendSlots = (Send && MaxSend > 0) ? MaxSend : 1;
    constexpr int RecvSlots = (Recv && MaxRecv > 0) ? MaxRecv : 1;
    void* sendBuf[SendSlots];
    void* recvBuf[RecvSlots];
    uint32_t sendFlag[SendSlots];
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
        if (chunkRecvPeers > 0) recvBuf[0] = shmem.recvBuf[0];
      } else {
        for (int peer = 0; peer < chunkRecvPeers && peer < RecvSlots; peer++) recvBuf[peer] = shmem.recvBuf[peer];
      }
    }

    int srcMisalign16 = 0, srcMisalign4 = 0, dstMisalign16 = 0, dstMisalign4 = 0;
    if (nSrc != 0) {
      srcMisalign16 = reinterpret_cast<uintptr_t>(srcLambda(0)) % 16;
      if NCCL_IF_CONSTEXPR (sizeof(T) <= 4) srcMisalign4 = srcMisalign16 % 4;
    }
    if (nDst != 0) {
      dstMisalign16 = reinterpret_cast<uintptr_t>(dstLambda(0)) % 16;
      if NCCL_IF_CONSTEXPR (sizeof(T) <= 4) dstMisalign4 = dstMisalign16 % 4;
    }

    int const workerThread = workers.thread_rank();
    int const warp = workerThread / 32;
    int const lane = workerThread % 32;
    bool const flagThread = lane % (NCCL_LL128_LINEELEMS / 2) == NCCL_LL128_LINEELEMS / 2 - 1;
    int eltOffset = DataEltsPerWarp * warp;
    int wireOffset = WireWordsPerWarp * warp + 2 * lane;
    int const eltIncrement = DataEltsPerWarp * nWorkerWarps;
    int const wireIncrement = WireWordsPerWarp * nWorkerWarps;
    T* src;
    if (nSrc != 0) src = srcLambda(0) + eltOffset;
    T* dst;
    if (nDst != 0) dst = dstLambda(0) + eltOffset;
    for (int remaining = nDataElts - eltOffset; remaining > 0;
         remaining -= eltIncrement, eltOffset += eltIncrement, wireOffset += wireIncrement) {
      int const sliceElts = remaining < DataEltsPerWarp ? remaining : DataEltsPerWarp;
      uint64_t data[NCCL_LL128_SHMEM_ELEMS_PER_THREAD];
      bool dataValid = nSrc != 0;
      if (dataValid) {
        ncclFlowLL128LoadDataBegin<FastMisaligned>(data, src, sliceElts, lane, flagThread, srcMisalign16, srcMisalign4);
        src += eltIncrement;
      }

      if NCCL_IF_CONSTEXPR (Recv) {
        if NCCL_IF_CONSTEXPR (MaxRecv == 1) {
          if (chunkRecvPeers > 0) {
            if (!dataValid) {
              ncclFlowLL128LoadWire(data, (uint64_t*)recvBuf[0] + wireOffset, &shmem.recvFlag[0], flagThread,
                                    abortFlag);
            } else {
              uint64_t peerData[NCCL_LL128_SHMEM_ELEMS_PER_THREAD];
              ncclFlowLL128LoadWire(peerData, (uint64_t*)recvBuf[0] + wireOffset, &shmem.recvFlag[0], flagThread,
                                    abortFlag);
              ncclFlowLL128LoadDataFinish(data, flagThread);
              NVCC_PRAGMA_UNROLL_AUTO
              for (int u = 0; u < NCCL_LL128_SHMEM_ELEMS_PER_THREAD; u++) {
                data[u] = backend.operations.reducePacked(redOp, peerData[u], data[u]);
              }
            }
          } else if (dataValid) {
            ncclFlowLL128LoadDataFinish(data, flagThread);
          }
        } else {
          uint64_t peerData[NCCL_LL128_SHMEM_ELEMS_PER_THREAD];
          for (int peer = 0; peer < chunkRecvPeers && peer < RecvSlots; peer++) {
            // The receive flags stay in shared memory: the role threads write them before workers.sync() above and
            // not again before every worker has left this loop.
            ncclFlowLL128LoadWire(peerData, (uint64_t*)recvBuf[peer] + wireOffset, &shmem.recvFlag[peer], flagThread,
                                  abortFlag);
            if (peer == 0 && dataValid) ncclFlowLL128LoadDataFinish(data, flagThread);
            NVCC_PRAGMA_UNROLL_AUTO
            for (int u = 0; u < NCCL_LL128_SHMEM_ELEMS_PER_THREAD; u++) {
              data[u] = dataValid ? backend.operations.reducePacked(redOp, peerData[u], data[u]) : peerData[u];
            }
            dataValid = true;
          }
        }
      } else if (dataValid) {
        ncclFlowLL128LoadDataFinish(data, flagThread);
      }

      if NCCL_IF_CONSTEXPR (Send) {
        if NCCL_IF_CONSTEXPR (MaxSend == 1) {
          if (chunkSendPeers > 0) {
            ncclFlowLL128StoreWire((uint64_t*)sendBuf[0] + wireOffset, data, sendFlag[0], flagThread);
          }
        } else {
          for (int peer = 0; peer < chunkSendPeers && peer < SendSlots; peer++) {
            ncclFlowLL128StoreWire((uint64_t*)sendBuf[peer] + wireOffset, data, sendFlag[peer], flagThread);
          }
        }
      }
      if (nDst != 0) {
        ncclFlowLL128StoreData<FastMisaligned>(dst, data, sliceElts, lane, flagThread, dstMisalign16, dstMisalign4);
        dst += eltIncrement;
      }
    }
  } else if (isPostSend || isPostRecv) {
    backend.advanceStep();
  }
  partThreads.sync();
  if (isPostSend) backend.postSend(wireBytes);
  if (isPostRecv) backend.postRecv();
}
#endif

#endif // NCCL_DEVICE_FLOW__LL128_FUNCS_H_
