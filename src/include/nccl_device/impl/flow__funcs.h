/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef NCCL_DEVICE_FLOW__FUNCS_H_
#define NCCL_DEVICE_FLOW__FUNCS_H_

#include "../flow.h"
#include "lsa_flow__funcs.h"
#if !defined(NCCL_OS_WINDOWS)
#include "gin_flow__funcs.h"
#endif

#if defined(__CUDACC__) && defined(__CUDACC_EXTENDED_LAMBDA__)
#include <cassert>
#include <new>

template <typename Backend, int SlicesPerChunk, int MaxPeers>
NCCL_DEVICE_INLINE int ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::threadRole(
  int nWorkerWarps, int nSendPeers, int nRecvPeers, int nParts, int part, int const* partWorkerWarps, int* rolePeer) {
  constexpr int warpSize = 32;
  int const signalWarpsPerPart = ncclFlowGetSignalWarpsPerPart(Backend::Protocol, nParts);
  int const t = (int)threadIdx.x;
  int const workerWarp0 = ncclFlowPartWorkerWarp0(nWorkerWarps, nParts, part, partWorkerWarps, signalWarpsPerPart);
  int const workerWarps = ncclFlowPartWorkerWarps(nWorkerWarps, nParts, part, partWorkerWarps);
  int const workerThread = t - workerWarp0 * warpSize;
  int const sendWaitLane = workerThread;
  if (0 <= sendWaitLane && sendWaitLane < nSendPeers) {
    *rolePeer = sendWaitLane;
    return RoleSendWait;
  }
  int const recvWaitLane = workerThread - warpSize;
  if (0 <= recvWaitLane && recvWaitLane < nRecvPeers) {
    *rolePeer = recvWaitLane;
    return RoleRecvWait;
  }
  int const signalThread = (workerWarp0 + workerWarps) * warpSize;
  int const sendPostLane = t - signalThread;
  if (0 <= sendPostLane && sendPostLane < nSendPeers) {
    *rolePeer = sendPostLane;
    return RoleSendPost;
  }
  int const recvPostLane = t - signalThread - (signalWarpsPerPart == 1 ? warpSize / 2 : warpSize);
  if (0 <= recvPostLane && recvPostLane < nRecvPeers) {
    *rolePeer = recvPostLane;
    return RoleRecvPost;
  }
  *rolePeer = -1;
  return 0 <= workerThread && workerThread < workerWarps * warpSize ? RoleWorker : RoleIdle;
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
NCCL_DEVICE_INLINE int ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::roleType(int role) {
  if (role == RoleSendWait || role == RoleSendPost) return ncclFlowTypeSend;
  if (role == RoleRecvWait || role == RoleRecvPost) return ncclFlowTypeRecv;
  return ncclFlowTypeNone;
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
NCCL_DEVICE_INLINE ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::ncclFlowBase(
  uint32_t* abortFlag_, size_t stepSize_, int nSlices_, int nWorkerWarps_, int nSendPeers_, int nRecvPeers_,
  int nParts_, int part_, ncclFlowConnIndex const* sendIndices, ncclFlowConnIndex const* recvIndices,
  ncclFlowShmem& shmem, int const* partWorkerWarps)
  : role(RoleIdle), rolePeer(-1), roleLocalIndex(-1), rolePeerIndex(-1), nSendPeers(nSendPeers_),
    nRecvPeers(nRecvPeers_), abortFlag(abortFlag_), stepSize(stepSize_), nSlices(nSlices_),
    partShmem(&shmem.parts[part_]),
    workers(/*warp0=*/ncclFlowPartWorkerWarp0(nWorkerWarps_, nParts_, part_, partWorkerWarps,
                                              ncclFlowGetSignalWarpsPerPart(Backend::Protocol, nParts_)),
            /*nWarps=*/ncclFlowPartWorkerWarps(nWorkerWarps_, nParts_, part_, partWorkerWarps),
            /*id=*/part_),
    partThreads(/*warp0=*/ncclFlowPartWorkerWarp0(nWorkerWarps_, nParts_, part_, partWorkerWarps,
                                                  ncclFlowGetSignalWarpsPerPart(Backend::Protocol, nParts_)),
                /*nWarps=*/ncclFlowPartWorkerWarps(nWorkerWarps_, nParts_, part_, partWorkerWarps) +
                  ncclFlowGetSignalWarpsPerPart(Backend::Protocol, nParts_),
                /*id=*/nParts_ + part_),
    hasSyncedPart(false) {
  assert(0 < nWorkerWarps_);
  assert(0 < nSlices);
  assert(ncclFlowFifoSlots % nSlices == 0);
  assert(0 < nParts_ && nParts_ <= NCCL_FLOW_MAX_PARTS);
  assert(0 <= part_ && part_ < nParts_);
  assert(2 * nParts_ <= nWorkerWarps_);
  assert((int)blockDim.x == 32 * (nWorkerWarps_ + nParts_ * ncclFlowGetSignalWarpsPerPart(Backend::Protocol, nParts_)));
  assert(part_ == ncclFlowThreadPart(nWorkerWarps_, nParts_, partWorkerWarps,
                                     ncclFlowGetSignalWarpsPerPart(Backend::Protocol, nParts_)));
  assert(0 <= nSendPeers && nSendPeers <= MaxPeers);
  assert(0 <= nRecvPeers && nRecvPeers <= MaxPeers);
  assert(0 < stepSize);
  role = threadRole(nWorkerWarps_, nSendPeers, nRecvPeers, nParts_, part_, partWorkerWarps, &rolePeer);
  if (role == RoleSendWait || role == RoleSendPost) {
    roleLocalIndex = sendIndices == nullptr ? rolePeer : sendIndices[rolePeer].local;
    rolePeerIndex = sendIndices == nullptr ? rolePeer : sendIndices[rolePeer].peer;
  }
  if (role == RoleRecvWait || role == RoleRecvPost) {
    roleLocalIndex = recvIndices == nullptr ? rolePeer : recvIndices[rolePeer].local;
    rolePeerIndex = recvIndices == nullptr ? rolePeer : recvIndices[rolePeer].peer;
  }
  assert(roleLocalIndex == -1 || 0 <= roleLocalIndex && roleLocalIndex < nParts_ * MaxPeers);
  assert(rolePeerIndex == -1 || 0 <= rolePeerIndex && rolePeerIndex < nParts_ * MaxPeers);
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
NCCL_DEVICE_INLINE void ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::initShmem() {
  if (partThreads.thread_rank() == 0) {
    for (int peer = 0; peer < MaxPeers; peer++) {
      partShmem->sendBuf[peer] = nullptr;
      partShmem->recvBuf[peer] = nullptr;
      partShmem->sendFlag[peer] = 0;
      partShmem->recvFlag[peer] = 0;
      partShmem->sendUsesFifo[peer] = false;
      partShmem->recvUsesFifo[peer] = false;
    }
  }
  partThreads.sync();
  hasSyncedPart = true;
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
NCCL_DEVICE_INLINE void ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::close() {
  if NCCL_IF_CONSTEXPR (!ncclFlowTrait<Backend::Protocol>::InitShmem) {
    if (!hasSyncedPart) partThreads.sync();
  }
  if (role != RoleSendPost && role != RoleRecvPost) return;
  static_cast<Backend*>(this)->closeBackend();
}

template <typename Backend, int SlicesPerChunk, int MaxPeers>
template <bool Send, bool DirectSend, int SendAtMost, bool Recv, bool DirectRecv, int RecvAtMost, typename T,
          typename SrcLambda, typename DstLambda, typename RedOp>
NCCL_DEVICE_INLINE void ncclFlowBase<Backend, SlicesPerChunk, MaxPeers>::process(
  ncclFlowSendTag<Send, DirectSend, SendAtMost> send, ncclFlowRecvTag<Recv, DirectRecv, RecvAtMost> recv,
  ncclSymPtr<T> input, ncclSymPtr<T> output, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst,
  RedOp const& redOp, size_t nElts) {
  if (nElts == 0) return;
  // A tag without a promise leaves the processor's bound.
  constexpr int MaxSend = SendAtMost != 0 ? SendAtMost : MaxPeers;
  constexpr int MaxRecv = RecvAtMost != 0 ? RecvAtMost : MaxPeers;
  process<MaxSend, MaxRecv, Send, DirectSend, Recv, DirectRecv, T>(send.direct, recv.direct, input, output, srcLambda,
                                                                   nSrc, dstLambda, nDst, redOp, nElts,
                                                                   ncclFlowProtocolTag<Backend::Protocol>{});
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<0, Protocol>::construct(
  ncclDevComm const& comm, ncclFlowConfig<0> const& config, int peer, int localIndex, int peerIndex, int maxPeers,
  int channelId, int nParts, int type, bool waitRole, bool recvPost) {
  int const nSlices = config.nSlices;
  assert(config.channelSize % (ncclFlowFifoSlots * nParts * maxPeers) == 0);
  size_t const stepSize = config.channelSize / (ncclFlowFifoSlots * nParts * maxPeers);
  size_t const channelOffset = (size_t)channelId * config.channelSize;
  size_t const localFifoOffset = channelOffset + (size_t)localIndex * ncclFlowFifoSlots * stepSize;
  size_t const peerFifoOffset = channelOffset + (size_t)peerIndex * ncclFlowFifoSlots * stepSize;
  assert(localIndex < config.connStatesPerChannel && peerIndex < config.connStatesPerChannel);
  size_t const stateBase = (size_t)channelId * config.connStatesPerChannel;
  ::new (&storage.lsa)
    ncclLsaFlowConn<Protocol>(comm, config.recvBuffer + localFifoOffset, config.recvBuffer + peerFifoOffset,
                              config.connState + stateBase + localIndex, config.connState + stateBase + peerIndex, peer,
                              nSlices, stepSize, type, recvPost, waitRole);
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<0, Protocol>::close() {
  storage.lsa.close();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclFlowConnection<0, Protocol>::waitSend() {
  return storage.lsa.waitSend();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<0, Protocol>::postSend(size_t bytes) {
  storage.lsa.postSend(bytes);
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<0, Protocol>::postSend(
  size_t bytes, bool /*direct*/, ncclSymPtr<char> /*output*/, ncclSymPtr<char> /*source*/) {
  storage.lsa.postSend(bytes);
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclFlowConnection<0, Protocol>::waitRecv() {
  return storage.lsa.waitRecv();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<0, Protocol>::postRecv() {
  storage.lsa.postRecv();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<0, Protocol>::advanceStep() {
  storage.lsa.advanceStep();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclFlowConnection<0, Protocol>::advanceSlice() {
  return storage.lsa.advanceSlice();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE uint64_t ncclFlowConnection<0, Protocol>::stepFlag() const {
  return storage.lsa.stepFlag();
}

template <ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE bool ncclFlowConnection<0, Protocol>::usesGin() const {
  return false;
}

#if !defined(NCCL_OS_WINDOWS)
template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<GinBackendMask, Protocol>::construct(
  ncclDevComm const& comm, ncclFlowConfig<GinBackendMask> const& config, int peer, int localIndex, int peerIndex,
  int maxPeers, int channelId, int nParts, int type, bool waitRole, bool recvPost) {
  int const nSlices = config.nSlices;
  assert(config.channelSize % (ncclFlowFifoSlots * nParts * maxPeers) == 0);
  size_t const stepSize = config.channelSize / (ncclFlowFifoSlots * nParts * maxPeers);
  size_t const localOffset = (size_t)localIndex * ncclFlowFifoSlots * stepSize;
  size_t const peerOffset = (size_t)peerIndex * ncclFlowFifoSlots * stepSize;
  size_t const channelOffset = (size_t)channelId * config.channelSize;
  assert(localIndex < config.connStatesPerChannel && peerIndex < config.connStatesPerChannel);
  size_t const stateBase = (size_t)channelId * config.connStatesPerChannel;
  ncclSymPtr<char> localFifo = config.recvBuffer + channelOffset + localOffset;
  ncclSymPtr<char> peerFifo = config.recvBuffer + channelOffset + peerOffset;
  ncclSymPtr<ncclFlowConnState> state = config.connState + stateBase + localIndex;

  ncclTeam const world = ncclTeamWorld(comm);
  useGin = !ncclDevCommCanGetPeerPointer(comm, peer);
  if (useGin) {
    assert(ncclTeamRankIsMember(config.ginTeam, world, peer));
    int const ginPeer = ncclTeamRankToTeam(config.ginTeam, world, peer);
    ncclSymPtr<char> sendFifo;
    if (type == ncclFlowTypeSend) {
      assert(config.ginBuffer.window != nullptr);
      sendFifo = config.ginBuffer + localOffset;
    }
    int const contextId = config.ginContextIndex % comm.ginContextCount;
    ::new (&storage.gin)
      ncclGinFlowConn<GinBackendMask, Protocol>(comm, contextId, config.ginTeam, ginPeer, localFifo, peerFifo, sendFifo,
                                                state, config.ginSignal0, stateBase + localIndex, stateBase + peerIndex,
                                                nSlices, stepSize, type, waitRole, recvPost);
  } else {
    ::new (&storage.lsa)
      ncclLsaFlowConn<Protocol>(comm, localFifo, peerFifo, state, config.connState + stateBase + peerIndex, peer,
                                nSlices, stepSize, type, recvPost, waitRole);
  }
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<GinBackendMask, Protocol>::close() {
  if (useGin) storage.gin.close();
  else storage.lsa.close();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclFlowConnection<GinBackendMask, Protocol>::waitSend() {
  return useGin ? storage.gin.waitSend() : storage.lsa.waitSend();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<GinBackendMask, Protocol>::postSend(size_t bytes) {
  if (useGin) storage.gin.postSend(bytes);
  else storage.lsa.postSend(bytes);
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<GinBackendMask, Protocol>::postSend(
  size_t bytes, bool direct, ncclSymPtr<char> output, ncclSymPtr<char> source) {
  if (useGin) {
    if (direct) storage.gin.postSendDirect(bytes, output, source);
    else if (source.window != nullptr) storage.gin.postSendFrom(bytes, source);
    else storage.gin.postSend(bytes);
  } else {
    storage.lsa.postSend(bytes);
  }
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclFlowConnection<GinBackendMask, Protocol>::waitRecv() {
  return useGin ? storage.gin.waitRecv() : storage.lsa.waitRecv();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<GinBackendMask, Protocol>::postRecv() {
  if (useGin) storage.gin.postRecv();
  else storage.lsa.postRecv();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void ncclFlowConnection<GinBackendMask, Protocol>::advanceStep() {
  if (useGin) storage.gin.advanceStep();
  else storage.lsa.advanceStep();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE void* ncclFlowConnection<GinBackendMask, Protocol>::advanceSlice() {
  return useGin ? storage.gin.advanceSlice() : storage.lsa.advanceSlice();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE uint64_t ncclFlowConnection<GinBackendMask, Protocol>::stepFlag() const {
  return useGin ? storage.gin.stepFlag() : storage.lsa.stepFlag();
}

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
NCCL_DEVICE_INLINE bool ncclFlowConnection<GinBackendMask, Protocol>::usesGin() const {
  return useGin;
}
#endif

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::ncclFlowProcessor(
  FlowOps const& ops, ncclDevComm const& comm, ncclFlowConfig<GinBackendMask> const& config, int const* sendPeers,
  int nSendPeers, int const* recvPeers, int nRecvPeers, int channelId, int nWorkerWarps, ncclFlowShmem& shmem,
  int nParts, ncclFlowConnIndex const* sendIndices, ncclFlowConnIndex const* recvIndices, int const* partWorkerWarps)
  : Base(comm.abortFlag, config.channelSize / ((size_t)ncclFlowFifoSlots * nParts * MaxPeers), config.nSlices,
         nWorkerWarps, nSendPeers, nRecvPeers, nParts,
         ncclFlowThreadPart(nWorkerWarps, nParts, partWorkerWarps, ncclFlowGetSignalWarpsPerPart(Protocol, nParts)),
         sendIndices, recvIndices, shmem, partWorkerWarps),
    conn(), operations(ops) {
  this->simpleTwoSlice = (comm.ginContextCount == 0 || comm.lsaSize == comm.nRanks);
  this->simpleTwoSliceMinBytes = 0;
  assert(0 < config.nSlices);
  assert(SlicesPerChunk <= config.nSlices);
  assert(0 < nParts && nParts <= NCCL_FLOW_MAX_PARTS);
  assert(config.channelSize % ((size_t)ncclFlowFifoSlots * nParts * MaxPeers) == 0);
  assert(nSendPeers == 0 || sendPeers != nullptr);
  assert(nRecvPeers == 0 || recvPeers != nullptr);
  int const type = this->roleType(this->role);
  if (type != ncclFlowTypeNone) {
    bool const send = type == ncclFlowTypeSend;
    int const peer = send ? sendPeers[this->rolePeer] : recvPeers[this->rolePeer];
    bool const waitRole = this->role == Base::RoleSendWait || this->role == Base::RoleRecvWait;
    conn.construct(comm, config, peer, this->roleLocalIndex, this->rolePeerIndex, MaxPeers, channelId, nParts, type,
                   waitRole, this->role == Base::RoleRecvPost);
  }
  if NCCL_IF_CONSTEXPR (ncclFlowTrait<Protocol>::InitShmem) this->initShmem();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::closeBackend() {
  conn.close();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void* ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::waitSend() {
  return conn.waitSend();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::postSend(
  size_t bytes) {
  conn.postSend(bytes);
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::postSend(
  size_t bytes, bool direct, ncclSymPtr<char> output, ncclSymPtr<char> source) {
  conn.postSend(bytes, direct, output, source);
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void* ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::waitRecv() {
  return conn.waitRecv();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::postRecv() {
  conn.postRecv();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::advanceStep() {
  conn.advanceStep();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE void*
ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::advanceSlice() {
  return conn.advanceSlice();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE uint64_t
ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::stepFlag() const {
  return conn.stepFlag();
}

template <unsigned GinBackendMask, int SlicesPerChunk, int MaxPeers, ncclFlowProtocol Protocol, typename FlowOps>
NCCL_DEVICE_INLINE bool ncclFlowProcessor<GinBackendMask, SlicesPerChunk, MaxPeers, Protocol, FlowOps>::usesGin()
  const {
  return conn.usesGin();
}

#include "flow__simple_funcs.h"
#include "flow__ll_funcs.h"
#include "flow__ll128_funcs.h"
#endif // __CUDACC__ && __CUDACC_EXTENDED_LAMBDA__

#endif // NCCL_DEVICE_FLOW__FUNCS_H_
