/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

#ifndef NCCL_DEVICE_FLOW__INTERNALS_H_
#define NCCL_DEVICE_FLOW__INTERNALS_H_

// Included by flow.h after its public tags and configuration types.
#include "../lsa_flow.h"
#if !defined(NCCL_OS_WINDOWS)
#include "../gin_flow.h"
#endif

#ifdef __CUDACC__
template <ncclFlowProtocol Protocol>
struct ncclFlowProtocolTag {};

// Common processing protocol for point-to-point backends. Backend must provide:
//   waitSend()          wait for and return the next writable slice
//   waitRecv()          wait for and return a readable slice
//   advanceSlice()      advance and return the next FIFO slice without waiting
//   advanceStep()       mirror the FIFO advancement in a post role
//   postSend(bytes)     publish the written slice
//   postRecv()          make the consumed slice eligible for credit return
//   stepFlag()          return the current protocol readiness flag
// Connections count credits in common steps. Simple and LL128 derive FIFO offsets from that step; LL keeps an
// independent wrapping sequence for its slices and embedded flags.
// The CTA consists of nWorkerWarps divided between nParts, with protocol-specific signaling warps appended to each
// part. An optional partWorkerWarps array gives the number of contiguous worker warps assigned to each part and must
// sum to nWorkerWarps; the default divides workers evenly. Within each part, the first worker warp waits for send
// buffers and the second waits for receive buffers. Separate signaling warps normally publish sends and receives;
// LL128 and LL with several parts use the lower and upper halves of one warp. Each part uses independent shared
// state and named barriers.
template <typename Backend, int SlicesPerChunk, int MaxPeers>
struct ncclFlowBase {
  static_assert(0 < SlicesPerChunk, "ncclFlowProcessor must process at least one slice");
  static_assert(0 < MaxPeers && MaxPeers <= NCCL_FLOW_MAX_PEERS, "ncclFlowProcessor max peer count is out of range");

  NCCL_DEVICE_INLINE ncclFlowBase(uint32_t* abortFlag, size_t stepSize, int nSlices, int nWorkerWarps, int nSendPeers,
                                  int nRecvPeers, int nParts, int part, ncclFlowConnIndex const* sendIndices,
                                  ncclFlowConnIndex const* recvIndices, ncclFlowShmem& shmem,
                                  int const* partWorkerWarps);

  // Save persistent connection state and drain GIN accesses to external source windows. Every thread may call
  // this function; only send-post and receive-post roles act.
  NCCL_DEVICE_INLINE void close();

  template <bool Send, bool DirectSend, int SendAtMost, bool Recv, bool DirectRecv, int RecvAtMost, typename T,
            typename SrcLambda, typename DstLambda, typename RedOp>
  NCCL_DEVICE_INLINE void process(ncclFlowSendTag<Send, DirectSend, SendAtMost> send,
                                  ncclFlowRecvTag<Recv, DirectRecv, RecvAtMost> recv, ncclSymPtr<T> input,
                                  ncclSymPtr<T> output, SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst,
                                  RedOp const& redOp, size_t nElts);

  // Simple splits only chunks of at least this many bytes; the default splits every chunk. Every rank must pass
  // the same value.
  NCCL_DEVICE_INLINE void setSimpleTwoSliceMinBytes(size_t bytes) {
    simpleTwoSliceMinBytes = bytes;
  }

protected:
  enum {
    RoleWorker,
    RoleSendWait,
    RoleRecvWait,
    RoleSendPost,
    RoleRecvPost,
    RoleIdle
  };

  int role;
  int rolePeer;
  int roleLocalIndex;
  int rolePeerIndex;
  const int nSendPeers;
  const int nRecvPeers;
  uint32_t* const abortFlag;
  const size_t stepSize;
  const int nSlices;
  ncclFlowPartShmem* const partShmem;
  ncclCoopWarpSpan workers;
  ncclCoopWarpSpan partThreads;
  bool hasSyncedPart; // The part has taken a barrier; LL takes none at construction.
  // True on an all-LSA communicator. Decided per communicator so that both ends of a connection slice alike.
  bool simpleTwoSlice;
  size_t simpleTwoSliceMinBytes;

  NCCL_DEVICE_INLINE void initShmem();
  NCCL_DEVICE_INLINE static int threadRole(int nWorkerWarps, int nSendPeers, int nRecvPeers, int nParts, int part,
                                           int const* partWorkerWarps, int* rolePeer);
  NCCL_DEVICE_INLINE static int roleType(int role);

  template <int MaxSend, int MaxRecv, bool Send, bool DirectSend, bool Recv, bool DirectRecv, typename T,
            typename SrcLambda, typename DstLambda, typename RedOp>
  NCCL_DEVICE_INLINE void process(bool sendDirect, bool recvDirect, ncclSymPtr<T> input, ncclSymPtr<T> output,
                                  SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, RedOp const& redOp,
                                  size_t nElts, ncclFlowProtocolTag<ncclFlowProtocolSimple>);
  template <int MaxSend, int MaxRecv, bool Send, bool DirectSend, bool Recv, bool DirectRecv, typename T,
            typename SrcLambda, typename DstLambda, typename RedOp>
  NCCL_DEVICE_INLINE void process(bool sendDirect, bool recvDirect, ncclSymPtr<T> input, ncclSymPtr<T> output,
                                  SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, RedOp const& redOp,
                                  size_t nElts, ncclFlowProtocolTag<ncclFlowProtocolLL>);
  template <int MaxSend, int MaxRecv, bool Send, bool DirectSend, bool Recv, bool DirectRecv, typename T,
            typename SrcLambda, typename DstLambda, typename RedOp>
  NCCL_DEVICE_INLINE void process(bool sendDirect, bool recvDirect, ncclSymPtr<T> input, ncclSymPtr<T> output,
                                  SrcLambda srcLambda, int nSrc, DstLambda dstLambda, int nDst, RedOp const& redOp,
                                  size_t nElts, ncclFlowProtocolTag<ncclFlowProtocolLL128>);
};

template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
struct ncclFlowConnection;

// Direct LSA connection adapter. Since GinBackendMask is zero, neither its object state nor its call graph can contain
// GIN.
template <ncclFlowProtocol Protocol>
struct ncclFlowConnection<0, Protocol> {
  union Storage {
    ncclLsaFlowConn<Protocol> lsa;

    NCCL_DEVICE_INLINE Storage() {}
    NCCL_DEVICE_INLINE ~Storage() {}
  } storage;

  NCCL_DEVICE_INLINE ncclFlowConnection() {}
  NCCL_DEVICE_INLINE void construct(ncclDevComm const& comm, ncclFlowConfig<0> const& config, int peer, int localIndex,
                                    int peerIndex, int maxPeers, int channelId, int nParts, int type, bool waitRole,
                                    bool recvPost);
  NCCL_DEVICE_INLINE void close();
  NCCL_DEVICE_INLINE void* waitSend();
  NCCL_DEVICE_INLINE void postSend(size_t bytes);
  NCCL_DEVICE_INLINE void postSend(size_t bytes, bool direct, ncclSymPtr<char> output, ncclSymPtr<char> source);
  NCCL_DEVICE_INLINE void* waitRecv();
  NCCL_DEVICE_INLINE void postRecv();
  NCCL_DEVICE_INLINE void advanceStep();
  NCCL_DEVICE_INLINE void* advanceSlice();
  NCCL_DEVICE_INLINE uint64_t stepFlag() const;
  NCCL_DEVICE_INLINE bool usesGin() const;
};

#if !defined(NCCL_OS_WINDOWS)
// Runtime LSA/GIN connection adapter. Each connection-role thread constructs exactly one member of Storage according
// to whether its world peer is accessible through ncclGetPeerPointer. Other workers construct neither member.
template <unsigned GinBackendMask, ncclFlowProtocol Protocol>
struct ncclFlowConnection {
  static_assert(GinBackendMask != 0, "A GIN-capable Flow connection requires a nonzero backend mask");

  union Storage {
    ncclLsaFlowConn<Protocol> lsa;
    ncclGinFlowConn<GinBackendMask, Protocol> gin;

    NCCL_DEVICE_INLINE Storage() {}
    NCCL_DEVICE_INLINE ~Storage() {}
  } storage;
  bool useGin;

  NCCL_DEVICE_INLINE ncclFlowConnection() : useGin(false) {}
  NCCL_DEVICE_INLINE void construct(ncclDevComm const& comm, ncclFlowConfig<GinBackendMask> const& config, int peer,
                                    int localIndex, int peerIndex, int maxPeers, int channelId, int nParts, int type,
                                    bool waitRole, bool recvPost);
  NCCL_DEVICE_INLINE void close();
  NCCL_DEVICE_INLINE void* waitSend();
  NCCL_DEVICE_INLINE void postSend(size_t bytes);
  NCCL_DEVICE_INLINE void postSend(size_t bytes, bool direct, ncclSymPtr<char> output, ncclSymPtr<char> source);
  NCCL_DEVICE_INLINE void* waitRecv();
  NCCL_DEVICE_INLINE void postRecv();
  NCCL_DEVICE_INLINE void advanceStep();
  NCCL_DEVICE_INLINE void* advanceSlice();
  NCCL_DEVICE_INLINE uint64_t stepFlag() const;
  NCCL_DEVICE_INLINE bool usesGin() const;
};
#endif
#endif

#endif // NCCL_DEVICE_FLOW__INTERNALS_H_
