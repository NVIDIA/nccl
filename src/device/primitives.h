/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_PRIMITIVES_H_
#define NCCL_PRIMITIVES_H_

#include <type_traits>
#include "reduce_kernel.h" // for reduction funcs
#include "common_kernel.h"
#include "common.h"

#define NCCL_SPINS_BEFORE_CHECK_ABORT 10000

/* Protocol classes: ProtoSimple, ProtoLL, ProtoLL128
 * We use these as template args to the Primtiives class instead of integral
 * enums (e.g. NCCL_PROTO_LL) because for SIMPLE we need to carry a few extra
 * numbers. Also these types hold methods which let us compute numbers important
 * to how that protocol operates with a consistent interface so that our
 * algorithm code can operate protocol parametrically.
 */
template <int SlicePerChunk_1, int StepPerSlice_1, int Unroll_1 = COLL_UNROLL, int MultimemSrcs_1 = 0,
          int MultimemDsts_1 = 0>
struct ProtoSimple {
  static constexpr int Id = NCCL_PROTO_SIMPLE;
  static constexpr int SlicePerChunk = SlicePerChunk_1;
  static constexpr int StepPerSlice = StepPerSlice_1;
  static constexpr int Unroll = Unroll_1;
  static constexpr int MultimemSrcs = MultimemSrcs_1;
  static constexpr int MultimemDsts = MultimemDsts_1;

  // Data bytes (no flags etc) in one step of the fifo queue.
  __device__ static int calcBytePerStep() {
    return ncclShmem.comm.buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  }
  // Granularity of data bytes transferred per thread.
  __device__ static int calcBytePerGrain() {
    return sizeof(uint64_t); // Bogus value? Nobody queries this metric for simple.
  }
  // Group width is how many consecutive group values a subchannel occupies.
  static constexpr int MaxGroupWidth = 2;
};

struct ProtoLL {
  static constexpr int Id = NCCL_PROTO_LL;

  // Data bytes (no flags etc) in one step of the fifo queue.
  __device__ static int calcBytePerStep() {
    return ncclShmem.comm.buffSizes[NCCL_PROTO_LL] / NCCL_STEPS / 2; // Half is data
  }
  // Granularity of data bytes transferred per thread.
  __device__ static int calcBytePerGrain() {
    return sizeof(uint64_t); // One 16-byte line has 8-bytes of data
  }
  // Group width is how many consecutive group values a subchannel occupies.
  static constexpr int MaxGroupWidth = 1;
};

struct ProtoLL128 {
  static constexpr int Id = NCCL_PROTO_LL128;

  // Data bytes (no flags etc) in one step of the fifo queue.
  __device__ static int calcBytePerStep() {
    return (ncclShmem.comm.buffSizes[NCCL_PROTO_LL128] / NCCL_STEPS) * NCCL_LL128_DATAELEMS / NCCL_LL128_LINEELEMS;
  }
  // Granularity of data bytes transferred per thread.
  __device__ static int calcBytePerGrain() {
    return NCCL_LL128_SHMEM_ELEMS_PER_THREAD * NCCL_LL128_DATAELEMS * sizeof(uint64_t) / NCCL_LL128_LINEELEMS;
  }
  // Group width is how many consecutive group values a subchannel occupies.
  static constexpr int MaxGroupWidth = 1;
};

/* Fan (as in fan-in & fan-out) classes hold recv and send counts. The template
 * arguments are static bounds on the maximum values. Asymmetric counts are
 * independent. Symmetric is a static guarantee that nrecv==nsend, so it only
 * stores one value at runtime. This optimization save 32-bit register, but more
 * importantly uses fewer predicate registers when unrolling loops.
 */
template <int MaxRecv_, int MaxSend_>
struct FanAsymmetric {
  static constexpr int MaxRecv = MaxRecv_, MaxSend = MaxSend_;
  int nr, ns;
  FanAsymmetric() = default;
  __device__ FanAsymmetric(int nrecv, int nsend) : nr(nrecv), ns(nsend) {
    // assert(nrecv <= MaxRecv && nsend <= MaxSend);
  }
  __device__ int nrecv() const {
    return MaxRecv ? nr : 0;
  }
  __device__ int nsend() const {
    return MaxSend ? ns : 0;
  }
};

template <int MaxArity>
struct FanSymmetric {
  static constexpr int MaxRecv = MaxArity, MaxSend = MaxArity;
  int n;
  FanSymmetric() = default;
  __device__ FanSymmetric(int nrecv, int nsend) : n(nrecv) {
    // assert(nrecv == nsend && nrecv <= MaxArity);
  }
  __device__ int nrecv() const {
    return n;
  }
  __device__ int nsend() const {
    return n;
  }
};

// Address map for a fused reduce-scatter (MultiBuf primitives). The user input and output
// are the virtual rank-major pack of the buffers in an ncclDevMultiBufEntry table: input
// index x = s*C + p is rank block s, in-block position p. The table lives in shared memory.
struct ncclMultiBufMap {
  struct ncclDevMultiBufEntry const* tab;
  int n;
  uint64_t C; // elements per rank block: the sum of the buffers' counts
  // Buffer holding in-block position p. hint is the buffer found last time; consecutive
  // lookups almost always hit it or need only the short search.
  __device__ __forceinline__ int find(uint64_t p, int hint) const {
    if (tab[hint].prefix <= p && p < tab[hint].prefix + tab[hint].count) return hint;
    int lo = 0, hi = n - 1;
    while (lo < hi) {
      int mid = (lo + hi + 1) >> 1;
      if (tab[mid].prefix <= p) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }
  // Address of in-block position p of rank block s (s is ignored for the output).
  template <typename T, bool IsInput>
  __device__ __forceinline__ T* mapBlk(uint64_t s, uint64_t p, int& hint) const {
    int i = hint = find(p, hint);
    T* base = (T*)(IsInput ? tab[i].sendbuff : tab[i].recvbuff);
    return base + (IsInput ? s * tab[i].count : 0) + (p - tab[i].prefix);
  }
  // Address of virtual index x, and the number of elements left in that buffer's piece.
  template <typename T, bool IsInput>
  __device__ __forceinline__ T* map(uint64_t x, int& hint, uint64_t& left) const {
    uint64_t s = 0, p = x;
    if (IsInput) {
      s = x / C;
      p = x - s * C;
    }
    int i = hint = find(p, hint);
    left = tab[i].prefix + tab[i].count - p;
    T* base = (T*)(IsInput ? tab[i].sendbuff : tab[i].recvbuff);
    return base + (IsInput ? s * tab[i].count : 0) + (p - tab[i].prefix);
  }
};

// Base of the Primitives classes holding their ncclMultiBufMap. Only MultiBuf=1 stores one, so
// other primitives keep their size. With MultiBuf=0, mb() only appears in code that is dead.
template <int MultiBuf>
struct ncclMultiBufHolder {
  ncclMultiBufMap mbMap;
  __device__ __forceinline__ ncclMultiBufMap& mb() {
    return mbMap;
  }
  __device__ void setMultiBuf(struct ncclDevMultiBufEntry const* tab, int n, uint64_t C) {
    mbMap.tab = tab;
    mbMap.n = n;
    mbMap.C = C;
  }
};
template <>
struct ncclMultiBufHolder<0> {
  __device__ __forceinline__ ncclMultiBufMap mb() const {
    return ncclMultiBufMap{};
  }
  __device__ void setMultiBuf(struct ncclDevMultiBufEntry const* tab, int n, uint64_t C) {}
};

// The primitives class. Specialized per protocol in the other headers.
// MultiBuf=1 addresses user memory through an ncclMultiBufMap (Simple, LL and LL128 only).
template <typename T, typename RedOp, typename Fan, int Direct, typename Proto, int P2p, bool isNetOffload = false,
          int MultiBuf = 0>
class Primitives;

// Used by LL & LL128 to implement direct members in the naive way.
template <typename RealPrimitives>
struct PrimitivesWithoutDirect {
  __device__ void directSend(intptr_t inpIx, intptr_t outIx, int eltN) {
    static_cast<RealPrimitives*>(this)->send(inpIx, eltN);
  }
  __device__ void directSendFromOutput(intptr_t outIx, int eltN) {
    static_cast<RealPrimitives*>(this)->sendFromOutput(outIx, eltN);
  }
  __device__ void directRecv(intptr_t outIx, int eltN) {
    static_cast<RealPrimitives*>(this)->recv(outIx, eltN, /*postOp=*/false);
  }
  __device__ void directCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    static_cast<RealPrimitives*>(this)->copySend(inpIx, outIx, eltN, postOp);
  }
  __device__ void directRecvCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    static_cast<RealPrimitives*>(this)->recvCopySend(outIx, eltN, /*postOp=*/false);
  }
  __device__ void directRecvDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return;
  }
  __device__ void recvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    // Direct is only for the send part
    static_cast<RealPrimitives*>(this)->recvReduceCopySend(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN,
                                                             bool postOp = false) {
    static_cast<RealPrimitives*>(this)->recvReduceSend(inpIx, eltN);
  }
  __device__ __forceinline__ void directRecvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN,
                                                                 bool postOp = false) {
    static_cast<RealPrimitives*>(this)->recvReduceCopySend(inpIx, outIx, eltN, postOp);
  }
};

__device__ inline int checkAbort(int& abortCache, const int abortValue, int& spins) {
  if (abortCache & abortValue) return 1;
  if (++spins < NCCL_SPINS_BEFORE_CHECK_ABORT) return 0;
  spins = 0;
  int abort = *ncclShmem.comm.abortFlag;
  if (abort) {
    ncclShmem.aborted = abort;
    abortCache |= abortValue;
  }
  return abort;
}

#include "prims_simple.h"
#include "prims_ll.h"
#include "prims_ll128.h"
#endif
