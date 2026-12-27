/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "bootstrap.h"
#include "channel.h"
#include "enqueue.h"
#include "group.h"
#include "register.h"
#include "transport.h"
#include <map>
#include <tuple>
#include <vector>

#define P2P_NET_REG_TAG 0x4e000000

ncclResult_t ncclRegisterP2pNetBuffer(
  struct ncclComm* comm, void* userbuff, size_t size, struct ncclConnector* conn, int* regFlag, void** handle,
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue) {
  ncclResult_t ret = ncclSuccess;

  *regFlag = 0;
  if (comm->netDeviceType != NCCL_NET_DEVICE_UNPACK) {
    if (ncclCudaGraphValid(comm->planner.capturingGraph) && comm->netGraphRegister) {
      ncclNetGraphRegisterBuffer(comm, userbuff, size, &conn, 1, regFlag, handle, cleanupQueue, NULL);
    }
    if (*regFlag == 0 && ncclParamLocalRegister()) {
      ncclNetLocalRegisterBuffer(comm, userbuff, size, &conn, 1, regFlag, handle);
    }
  }
  return ret;
}

ncclResult_t ncclRegisterP2pIpcBuffer(
  struct ncclComm* comm, void* userbuff, size_t size, int peerRank, int* regFlag, void** regAddr,
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue) {
  ncclResult_t ret = ncclSuccess;
  uintptr_t offset = 0;
  uintptr_t* peerRmtAddrs = NULL;

  *regFlag = 0;
  if (comm->planner.persistent && ncclParamGraphRegister()) {
    ncclIpcGraphRegisterBuffer(comm, userbuff, size, &peerRank, 1, NCCL_IPC_SENDRECV, regFlag, &offset, &peerRmtAddrs,
                               reinterpret_cast<void*>(cleanupQueue), NULL);
  }
  if (*regFlag == 0 && ncclParamLocalRegister()) {
    ncclIpcLocalRegisterBuffer(comm, userbuff, size, &peerRank, 1, NCCL_IPC_SENDRECV, regFlag, &offset, &peerRmtAddrs);
  }

  if (*regFlag) *regAddr = (void*)((uintptr_t)peerRmtAddrs + offset);
  return ret;
}

// Whether this rank has registered the buffer of a captured send or recv
struct ncclP2pNetReg {
  struct ncclTaskP2p* task;
  uint32_t seq; // Number of this send to, or recv from, the peer
  bool registered;
};

// The answer to one peer, for up to 64 successive sends or recvs
struct p2pNetRegMsg {
  int rank;
  int isSend;
  uint32_t seq; // Of the first one
  int n;
  uint64_t registered;
};

struct ncclP2pNetRegState {
  std::vector<uint32_t> seq; // Next number for every peer and direction
  std::map<std::tuple<int, int, uint32_t>, bool> fromPeers; // Answers not used yet: rank, isSend, seq
};

void ncclP2pNetRegFree(struct ncclComm* comm) {
  delete comm->p2pNetRegState;
}

static ncclResult_t sendP2pNetRegs(struct ncclAsyncJob* job_) {
  struct ncclNetRegJob* job = (struct ncclNetRegJob*)job_;
  for (int i = 0; i < job->nRegs;) {
    struct ncclTaskP2p* task = job->regs[i].task; // Tasks with the same peer and direction follow each other
    struct p2pNetRegMsg msg = {job_->comm->rank, task->func == ncclFuncSend, job->regs[i].seq, 0, 0};
    for (; i < job->nRegs && msg.n < 64; i++) {
      if (job->regs[i].task->root != task->root || job->regs[i].task->func != task->func) break;
      msg.registered |= (uint64_t)job->regs[i].registered << msg.n++;
    }
    NCCLCHECK(bootstrapSend(job_->comm->bootstrap, task->root, P2P_NET_REG_TAG, &msg, sizeof(msg)));
  }
  return ncclSuccess;
}

// Both ends skip the same tasks, because they agreed on the transport and on GPU Direct RDMA when they connected.
static ncclResult_t registerP2pNetTask(struct ncclComm* comm, struct ncclTaskP2p* task, uint8_t channelBase) {
  constexpr int connIndex = 1;
  struct ncclKernelPlanner* planner = &comm->planner;
  bool isSend = task->func == ncclFuncSend;
  struct ncclTransportComm* transportComm = isSend ? &netTransport.send : &netTransport.recv;
  struct ncclConnector* conns[MAXCHANNELS];
  int regFlag = 0;
  if (task->root == comm->rank || !task->allowUB || task->bytes == 0 || task->netHandles) return ncclSuccess;
  for (int part = 0; part < comm->p2pnChannelsPerPeer; part++) {
    int channelId = ncclP2pChannelForPart(comm->p2pnChannels, channelBase, part);
    struct ncclChannelPeer* peer = comm->channels[channelId].peers[task->root];
    conns[part] = isSend ? &peer->send[connIndex] : &peer->recv[connIndex];
    if (!conns[part]->connected || conns[part]->transportComm != transportComm) return ncclSuccess;
    if (!(conns[part]->conn.flags & NCCL_DIRECT_NIC)) {
      task->allowUB = false; // Or addP2pToPlan() would register the other channels without asking the peer
      return ncclSuccess;
    }
  }
  task->netHandles = ncclMemoryStackAlloc<void*>(&comm->memScoped, comm->p2pnChannelsPerPeer);
  for (int part = 0; part < comm->p2pnChannelsPerPeer; part++) {
    regFlag = 0;
    if (conns[part]->proxyConn.sameProcess) {
      NCCLCHECK(ncclRegisterP2pNetBuffer(comm, task->buff, task->bytes, conns[part], &regFlag, &task->netHandles[part],
                                         &planner->collCleanupQueue));
    }
    if (regFlag == 0) break;
  }
  uint32_t seq = comm->p2pNetRegState->seq[2 * task->root + isSend]++;
  planner->p2pNetRegs[planner->nP2pNetRegs++] = {task, seq, regFlag != 0};
  return ncclSuccess;
}

// A registered end of a send/recv transfers up to 1 GiB per channel in one message, an unregistered end sends chunks
// and may use more channels. Registration can fail on one end only, e.g. without DMA-BUF if a buffer consists of
// several physical segments. So both ends of a captured send/recv tell each other whether it succeeded, and use the
// registration only if it did on both.
// This registers the buffers of all sends and receives that have a connection by now, and starts to send the answers.
ncclResult_t ncclP2pNetRegStart(struct ncclComm* comm) {
  struct ncclKernelPlanner* planner = &comm->planner;
  int nStarted = planner->nP2pNetRegs;
  if (planner->nTasksP2p == 0 || !comm->netGraphRegister || !ncclCudaGraphValid(planner->capturingGraph)) {
    return ncclSuccess;
  }
  if (comm->p2pNetRegState == nullptr) {
    NEW_NOTHROW(comm->p2pNetRegState, ncclP2pNetRegState);
    comm->p2pNetRegState->seq.resize(2 * comm->nRanks);
  }
  if (planner->p2pNetRegs == nullptr) {
    planner->p2pNetRegs = ncclMemoryStackAlloc<struct ncclP2pNetReg>(&comm->memScoped, planner->nTasksP2p);
  }
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  for (int round = 0; round < comm->nRanks; round++) {
    uint8_t base = ncclP2pChannelBaseForRound(comm, round);
    struct ncclTaskP2p* task = ncclIntruQueueHead(&planner->peers[comm->p2pSchedule[round].recvRank].recvQueue);
    for (; task != nullptr; task = task->next) NCCLCHECK(registerP2pNetTask(comm, task, base));
    task = ncclIntruQueueHead(&planner->peers[comm->p2pSchedule[round].sendRank].sendQueue);
    for (; task != nullptr; task = task->next) NCCLCHECK(registerP2pNetTask(comm, task, base));
  }
  if (planner->nP2pNetRegs == nStarted) return ncclSuccess;
  return ncclNetRegJobStart(comm, sendP2pNetRegs, planner->p2pNetRegs + nStarted, planner->nP2pNetRegs - nStarted);
}

ncclResult_t ncclP2pNetRegRecv(struct ncclAsyncJob* job_) {
  struct ncclNetRegJob* job = (struct ncclNetRegJob*)job_;
  struct ncclComm* comm = job_->comm;
  auto& fromPeers = comm->p2pNetRegState->fromPeers;
  for (int i = 0; i < job->nRegs; i++) {
    struct ncclP2pNetReg* reg = &job->regs[i];
    struct ncclTaskP2p* task = reg->task;
    bool isSend = task->func == ncclFuncSend;
    auto it = fromPeers.find({task->root, !isSend, reg->seq});
    while (it == fromPeers.end()) {
      // Messages arrive in any order, and may be for a later group. Keep them, but not their connections.
      struct p2pNetRegMsg msg;
      NCCLCHECK(bootstrapRecv(comm->bootstrap, -1, P2P_NET_REG_TAG, &msg, sizeof(msg)));
      for (int k = 0; k < msg.n; k++) fromPeers[{msg.rank, msg.isSend, msg.seq + k}] = msg.registered >> k & 1;
      it = fromPeers.find({task->root, !isSend, reg->seq});
    }
    bool peerRegistered = it->second;
    fromPeers.erase(it);
    if (reg->registered && peerRegistered) continue;
    task->allowUB = false;
    INFO(NCCL_REG, "rank %d - NET registration of %s buffer %p size %zu not used, registered %d, on peer %d %d",
         comm->rank, isSend ? "send" : "recv", task->buff, task->bytes, reg->registered, task->root, peerRegistered);
  }
  return ncclSuccess;
}
