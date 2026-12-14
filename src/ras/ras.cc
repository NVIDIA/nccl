/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <cstddef>
#include <mutex>
#include <poll.h>
#include <unistd.h>

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "diagnostics_log.h"
#include "diagnostics.h"
#include "diagnostics_checks.h"
#include "nccl.h"
#include "param/param.h"
#include "profiler.h"
#include "utils.h"
#include "ras_internal.h"
#include "os.h"
#include "os_socket_pair.h"

// Type of a notification from a local NCCL thread.
typedef enum {
  RAS_ADD_RANKS = 0,
  RAS_TERMINATE = 1,
  RAS_RUN_DIAG = 2
} rasNotificationType;

// Used for communication from local NCCL threads to the RAS thread.
struct rasNotification {
  rasNotificationType type;
  union {
    struct {
      struct rasRankInit* ranks;
      int nranks;
    } addRanks;
    struct {
      struct rasDiagnosticsContext ctx;
    } runDiag;
  };
};
static_assert(sizeof(struct rasNotification) <= PIPE_BUF, "The rasNotification structure is too large");

// These ensure that we get only one RAS port/thread per process.
static std::mutex rasInitMutex;
static bool rasInitialized = false;
static int rasInitRefCount = 0;

// The RAS network listening socket of this RAS thread (random port).
struct ncclSocket rasNetListeningSocket;

static std::thread rasThread;

// Used for communication from regular NCCL threads to the RAS thread.
static std::mutex rasNotificationMutex;
static ncclSocketPairDescriptor rasNotificationPipe[2] = {NCCL_SOCKET_PAIR_INVALID, NCCL_SOCKET_PAIR_INVALID};

// Data for the main poll() in the RAS thread.
struct pollfd* rasPfds;
static int nRasPfds;

// We use it all over the place; no point in wasting the stack...
char rasLine[SOCKET_NAME_MAXLEN + 1];

// An array holding the addresses of all NCCL communicators.  Modified by the NCCL threads (hence the mutex), read by
// the RAS thread.
std::mutex ncclCommsMutex;
struct ncclComm** ncclComms = nullptr;
int nNcclComms = 0;
bool ncclCommsSorted = false; // Whether the array is currently sorted. We sort by the comms' commHash and rank.

static ncclResult_t rasLocalNotify(const struct rasNotification* msg);
static ncclResult_t rasLocalHandle(bool* terminate);
static void rasThreadCleanup();

static ncclResult_t rasMsgHandleConnInit(const struct rasMsg* msg, struct rasSocket* sock);
static ncclResult_t rasMsgHandleConnInitAck(const struct rasMsg* msg, struct rasSocket* sock);
static ncclResult_t rasNetSendNack(struct rasSocket* sock);

static void* rasThreadMain(void*);

static void rasTerminate();

// enable to run passive RAS diagnostics
NCCL_PARAM(RasDiagnostics, "RUN_RAS_DIAGNOSTICS", 0);
NCCL_PARAM(RasEnable, "RAS_ENABLE", 1);

//////////////////////////////////////////////////
// Functions invoked from regular NCCL threads. //
//////////////////////////////////////////////////

// Invoked by regular NCCL threads on every (non-split) comm initialization.  This is the first function to call.
// The myRank structure should be passed with the addr element initialized to the IP address of the bootstrap
// network interface to use.  On a successful return, the address will be updated with the port number of the
// RAS network listening socket.
ncclResult_t ncclRasInit(struct rasRankInit* myRank) {
  ncclResult_t ret = ncclSuccess;
  if (!rasInitialized) {
    std::lock_guard<std::mutex> lock(rasInitMutex);
    if (!rasInitialized) {
      union ncclSocketAddress addr;

      memcpy(&addr, &myRank->addr, sizeof(addr));
      (addr.sa.sa_family == AF_INET ? addr.sin.sin_port : addr.sin6.sin6_port) = htons(0);
      NCCLCHECKGOTO(ncclSocketInit(&rasNetListeningSocket, &addr, ncclSocketDefaultMagic(), ncclSocketTypeRasNetwork,
                                   /*abortFlag*/ nullptr, /*asyncFlag*/ 1),
                    ret, fail);
      NCCLCHECKGOTO(ncclSocketListen(&rasNetListeningSocket), ret, fail);
      INFO(NCCL_RAS, "RAS network listening socket at %s", ncclSocketToString(&rasNetListeningSocket.addr, rasLine));

      (void)rasClientInitSocket();

      NCCLCHECKGOTO(ncclOsSocketPairCreate(rasNotificationPipe), ret, fail);

      rasDiagnosticsInit();
      rasThread = std::thread(rasThreadMain, nullptr);
      ncclSetThreadName(rasThread, "NCCL RAS");

      rasInitialized = true;

      atexit(rasTerminate);
    }
  }
  memcpy(&myRank->addr, &rasNetListeningSocket.addr, sizeof(myRank->addr));

exit:
  return ret;
fail:
  (void)ncclOsSocketPairClose(rasNotificationPipe);
  (void)close(rasClientListeningSocket);
  (void)ncclSocketClose(&rasNetListeningSocket);
  goto exit;
}

// Invoked by regular NCCL threads once a comm's peerInfo has been filled in by the bootstrap allgather.
ncclResult_t ncclRasCommInit(struct ncclComm* comm) {
  if (!rasInitialized) return ncclSuccess;

  std::lock_guard<std::mutex> lock(ncclCommsMutex);

  int i;
  for (i = 0; i < nNcclComms; i++) {
    if (ncclComms[i] == nullptr) break;
  }
  if (i == nNcclComms) {
    NCCLCHECK(ncclRealloc(&ncclComms, nNcclComms, nNcclComms + RAS_INCREMENT * 8));
    nNcclComms += RAS_INCREMENT * 8;
  }
  ncclComms[i] = comm;
  ncclCommsSorted = false;
  ncclAtomicRefCountIncrement(&rasInitRefCount);

  return ncclSuccess;
}

// Invoked by regular NCCL threads on every comm termination.  The comm may never have been registered.
ncclResult_t ncclRasCommFini(const struct ncclComm* comm) {
  if (!rasInitialized) return ncclSuccess;
  {
    std::lock_guard<std::mutex> lock(ncclCommsMutex);
    for (int i = 0; i < nNcclComms; i++) {
      if (ncclComms[i] == comm) {
        ncclComms[i] = nullptr;
        ncclCommsSorted = false;
        ncclAtomicRefCountDecrement(&rasInitRefCount);
        break;
      }
    }
  }
  return ncclSuccess;
}

// Global destructor.  Notifies the RAS thread to release all the resources
// and terminate.  Waits for the thread to terminate.
static void rasTerminate() {
  struct rasNotification msg;
  if (!rasInitialized) return;
  memset(&msg, '\0', sizeof(msg));
  msg.type = RAS_TERMINATE;
  if (rasLocalNotify(&msg) == ncclSuccess) rasThread.join();
}

// Invoked by regular NCCL threads on every (non-split) comm initialization.  Provides info on all the ranks within
// the communicator.
ncclResult_t ncclRasAddRanks(struct rasRankInit* ranks, int nranks) {
  struct rasNotification msg;
  memset(&msg, '\0', sizeof(msg));
  msg.type = RAS_ADD_RANKS;
  msg.addRanks.ranks = ranks;
  msg.addRanks.nranks = nranks;
  NCCLCHECK(rasLocalNotify(&msg));
  return ncclSuccess;
}

// Requests the RAS thread to run RAS diagnostics for this communicator.
ncclResult_t ncclRunRasDiagnostics(struct ncclComm* comm) {
  struct rasNotification msg;
  ncclResult_t ret = ncclSuccess;

  if (ncclParamRasEnable() != 1) {
    DIAG_PRINT("NCCL DIAG INFO RAS diagnostics skipped: NCCL_RAS_ENABLE=0");
    return ncclSuccess;
  }

  memset(&msg, '\0', sizeof(msg));
  msg.type = RAS_RUN_DIAG;
  ret = rasDiagnosticsContextInit(&msg.runDiag.ctx, comm);
  if (ret == ncclSuccess) {
    if (comm != nullptr && comm->rank == 0) DIAG_PRINT("NCCL DIAG === RAS Diagnostics ===");
    ret = rasLocalNotify(&msg);
  }
  if (ret != ncclSuccess) {
    if (comm != nullptr) {
      INFO(NCCL_RAS, "RAS diagnostics trigger returned %d for comm 0x%lx", ret, comm->commHash);
    } else {
      INFO(NCCL_RAS, "RAS diagnostics trigger returned %d", ret);
    }
  }
  return ret;
}

// Internal function running on regular NCCL threads -- asynchronously notifies the RAS thread.
static ncclResult_t rasLocalNotify(const struct rasNotification* msg) {
  if (!rasInitialized) return ncclSuccess;

  // Take an exclusive lock here to avoid multiplexing between multiple user threads (not sure if it's
  // strictly required, but it won't hurt)...
  std::lock_guard<std::mutex> lock(rasNotificationMutex);
  size_t done = 0;
  while (done < sizeof(*msg)) {
    size_t written;
    NCCLCHECK(ncclOsSocketPairWrite(rasNotificationPipe[1], (char*)msg + done, sizeof(*msg) - done, &written));
    done += written;
  }
  return ncclSuccess;
}

/////////////////////////////////////////////////////////////////////////////////
// Functions related to the handling of local notifications from NCCL threads. //
/////////////////////////////////////////////////////////////////////////////////

// Handles asynchronous local notifications arriving from regular NCCL threads.
static ncclResult_t rasLocalHandle(bool* terminate) {
  struct rasNotification msg;

  size_t done = 0;
  while (done < sizeof(msg)) {
    size_t nread;
    NCCLCHECK(ncclOsSocketPairRead(rasNotificationPipe[0], (char*)&msg + done, sizeof(msg) - done, &nread));
    if (nread == 0) {
      // EOF
      return ncclSystemError;
    }
    done += nread;
  }

  if (msg.type == RAS_ADD_RANKS) {
    (void)rasLocalHandleAddRanks(msg.addRanks.ranks, msg.addRanks.nranks);
    // Not great if the above fails, but it shouldn't be critical; better to keep going.
  } else if (msg.type == RAS_RUN_DIAG) {
    ncclResult_t ret = rasLocalHandleRunDiag(&msg.runDiag.ctx);
    if (ret != ncclSuccess) INFO(NCCL_RAS, "RAS diagnostics returned %d", ret);
  } else if (msg.type == RAS_TERMINATE) {
    INFO(NCCL_RAS, "RAS handling local termination request");
    *terminate = true;
  } else {
    WARN("RAS received unknown notification type %d", msg.type);
    return ncclInternalError;
  }

  return ncclSuccess;
}

// Cleans up local RAS state, normally in response to a RAS_TERMINATE notification.
static void rasThreadCleanup() {
  rasClientSupportTerminate();
  rasNetTerminate();
  rasCollectivesTerminate();
  rasPeersTerminate();

  {
    std::lock_guard<std::mutex> lock(rasInitMutex);
    (void)ncclOsSocketPairClose(rasNotificationPipe);
    // rasClientListeningSocket is taken care of by rasClientSupportTerminate().
    (void)ncclSocketClose(&rasNetListeningSocket);
    rasInitRefCount = 0;
    rasInitialized = false;
  }

  {
    std::lock_guard<std::mutex> lock(ncclCommsMutex);
    free(ncclComms);
    ncclComms = nullptr;
    nNcclComms = 0;
    ncclCommsSorted = false;
  }

  free(rasPfds);
  rasPfds = nullptr;
  nRasPfds = 0;
}

////////////////////////////////////////////////
// Generic functions related to RAS messages. //
////////////////////////////////////////////////

// Allocates a RAS message of the desired length for sending.
// Behind the scenes allocates encapsulating rasMsgMeta structure, which includes local metadata stored in front
// of the message.
// Must use rasMsgFree to free.
// ncclCallocQuiet is limited to rasMsgAlloc/rasMsgRecv: routine and keep-alive traffic otherwise floods ALLOC_HOST.
ncclResult_t rasMsgAlloc(struct rasMsg** msg, size_t msgLen) {
  struct rasMsgMeta* meta = nullptr;
  NCCLCHECK(ncclCallocQuiet((char**)&meta, offsetof(struct rasMsgMeta, msg) + msgLen));
  *msg = &meta->msg;
  // coverity[leaked_storage:FALSE] => rasMsgFree is used to free it
  return ncclSuccess;
}

// To be used only with messages allocated with rasMsgAlloc.  I.e., it should be used for sent messages, not
// for received ones.
void rasMsgFree(struct rasMsg* msg) {
  if (msg) {
    struct rasMsgMeta* meta = (struct rasMsgMeta*)((char*)msg - offsetof(struct rasMsgMeta, msg));
    free(meta);
  }
}

// Enqueues a message for sending down a RAS connection.
void rasConnEnqueueMsg(struct rasConnection* conn, struct rasMsg* msg, size_t msgLen, bool front) {
  // Get to the metadata of this message.
  struct rasMsgMeta* meta = (struct rasMsgMeta*)((char*)msg - offsetof(struct rasMsgMeta, msg));
  bool ready = false;

  meta->enqueueTime = clockNano();
  meta->offset = 0;
  meta->length = msgLen;

  if (front) ncclIntruQueueEnqueueFront(&conn->sendQ, meta);
  else ncclIntruQueueEnqueue(&conn->sendQ, meta);

  if (conn->sock) {
    if (conn->sock->status == RAS_SOCK_READY ||
        (conn->sock->status == RAS_SOCK_HANDSHAKE && msg->type == RAS_MSG_CONNINIT)) {
      rasPfds[conn->sock->pfd].events |= POLLOUT;
      ready = true;
    }
  }
  if (!ready) {
    // It's not a bug, unless it's for things like keep-alive messages...
    INFO(NCCL_RAS,
         "RAS enqueued message type %d on a non-ready connection with %s "
         "(experiencingDelays %d, startRetryTime %.2fs, socket status %d)",
         msg->type, ncclSocketToString(&conn->addr, rasLine), conn->experiencingDelays,
         (conn->startRetryTime ? (double)(clockNano() - conn->startRetryTime) / CLOCK_UNITS_PER_SEC : 0.0),
         (conn->sock ? conn->sock->status : -1));
  }
}

// Sends what is queued on a connection now instead of at the next poll.  Leftovers and errors are left to the main
// loop's POLLOUT handling.
void rasConnFlush(struct rasConnection* conn) {
  bool closed = false;
  bool allSent = false;
  if (conn == nullptr || conn->sock == nullptr || conn->sock->status != RAS_SOCK_READY) return;
  if (rasConnSendMsg(conn, &closed, &allSent) != ncclSuccess || closed || !allSent) return;
  conn->sock->lastSendTime = clockNano();
  rasPfds[conn->sock->pfd].events &= ~POLLOUT;
}

// Attempts to send the queued RAS messages to another RAS thread.
ncclResult_t rasConnSendMsg(struct rasConnection* conn, bool* closed, bool* allSent) {
  struct rasMsgMeta* meta;
  *closed = false;
  while ((meta = ncclIntruQueueHead(&conn->sendQ)) != nullptr) {
    if (conn->sock->status == RAS_SOCK_HANDSHAKE && meta->msg.type != RAS_MSG_CONNINIT) {
      // We don't send anything beyond the handshake at this point.
      meta = nullptr;
      break;
    }
    if (meta->offset < sizeof(meta->length)) {
      // Send the length of the message.
      NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_SEND, &conn->sock->sock, &meta->length, sizeof(meta->length),
                                   &meta->offset, closed));
      if (*closed) return ncclSuccess;
      if (meta->offset < sizeof(meta->length)) break;
    }
    // Send the body of the message.
    NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_SEND, &conn->sock->sock, ((char*)&meta->msg) - sizeof(meta->length),
                                 meta->length + sizeof(meta->length), &meta->offset, closed));
    if (*closed) return ncclSuccess;
    if (meta->offset < meta->length + sizeof(meta->length)) break;
    ncclIntruQueueDequeue(&conn->sendQ);
    free(meta);
  }

  *allSent = !meta;

  return ncclSuccess;
}

// Attempts to receive a message through a RAS socket.
ncclResult_t rasMsgRecv(struct rasSocket* sock, struct rasMsg** msg, bool* closed) {
  *closed = false;
  if (sock->recvOffset < sizeof(sock->recvLength)) {
    // Receive the length of the message.
    NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_RECV, &sock->sock, &sock->recvLength, sizeof(sock->recvLength),
                                 &sock->recvOffset, closed));
    if (*closed || sock->recvOffset < sizeof(sock->recvLength)) return ncclSuccess;
    NCCLCHECK(ncclCallocQuiet((char**)&sock->recvMsg, sock->recvLength));
  }
  // Receive the body of the message.
  NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_RECV, &sock->sock, ((char*)sock->recvMsg) - sizeof(sock->recvLength),
                               sock->recvLength + sizeof(sock->recvLength), &sock->recvOffset, closed));
  if (*closed || sock->recvOffset < sock->recvLength + sizeof(sock->recvLength)) return ncclSuccess;

  *msg = sock->recvMsg;
  sock->recvMsg = nullptr;
  sock->recvOffset = sock->recvLength = 0;

  return ncclSuccess;
}

//////////////////////////////////////////////////////////////////
// Functions related to the handling of specific message types. //
//////////////////////////////////////////////////////////////////

// Invoked from the main RAS thread to dispatch incoming messages to the appropriate handler.
ncclResult_t rasMsgHandle(struct rasMsg* msg, struct rasSocket* sock) {
  if (msg->type == RAS_MSG_CONNINIT) {
    NCCLCHECK(rasMsgHandleConnInit(msg, sock));
  } else if (msg->type == RAS_MSG_CONNINITACK) {
    NCCLCHECK(rasMsgHandleConnInitAck(msg, sock));
  } else if (msg->type == RAS_MSG_KEEPALIVE) {
    NCCLCHECK(rasMsgHandleKeepAlive(msg, sock));
  } else if (msg->type == RAS_MSG_PEERSUPDATE) {
    NCCLCHECK(rasMsgHandlePeersUpdate(msg, sock));
  } else if (msg->type == RAS_MSG_COLLREQ) {
    NCCLCHECK(rasMsgHandleCollReq(msg, sock));
  } else if (msg->type == RAS_MSG_COLLRESP) {
    NCCLCHECK(rasMsgHandleCollResp(msg, sock));
  } else {
    WARN("RAS received unknown message type (%d) from %s", msg->type, ncclSocketToString(&sock->sock.addr, rasLine));
    return ncclInternalError;
  }

  return ncclSuccess;
}

// Handles the first message sent over a RAS socket as part of the handshake.
static ncclResult_t rasMsgHandleConnInit(const struct rasMsg* msg, struct rasSocket* sock) {
  ncclResult_t ret = ncclSuccess;
  struct rasConnection* conn = nullptr;
  int peerIdx;
  struct rasMsg* newMsg = nullptr;
  int newMsgLen;
  char line[SOCKET_NAME_MAXLEN + 1];
  char versionLocal[16], versionRemote[16];

  INFO(NCCL_RAS, "RAS handling connInit from %s (version %s, listeningAddr %s, peersHash 0x%lx, deadPeersHash 0x%lx)",
       ncclSocketToString(&sock->sock.addr, rasLine),
       ncclVersionToString(msg->connInit.ncclVersion, versionRemote, sizeof(versionRemote)),
       ncclSocketToString(&msg->connInit.listeningAddr, line), msg->connInit.peersHash, msg->connInit.deadPeersHash);

  if (msg->connInit.ncclVersion != NCCL_VERSION_CODE) {
    // Close any such sockets immediately!  This is basically unrecoverable...
    WARN("NCCL version mismatch with remote peer %s (local: %s, remote %s)",
         ncclSocketToString(&sock->sock.addr, rasLine),
         ncclVersionToString(NCCL_VERSION_CODE, versionLocal, sizeof(versionLocal)),
         ncclVersionToString(msg->connInit.ncclVersion, versionRemote, sizeof(versionRemote)));
    rasNetSendNack(sock);
    rasSocketTerminate(sock, /*finalize*/ true);
    ret = ncclInvalidUsage;
    goto exit;
  }

  if (rasPeerIsDead(&msg->connInit.listeningAddr)) {
    // A peer long declared dead is suddenly alive again?!
    INFO(NCCL_RAS, "RAS connection from peer %s that is considered dead!",
         ncclSocketToString(&msg->connInit.listeningAddr, rasLine));
    rasNetSendNack(sock);
    rasSocketTerminate(sock, /*finalize*/ true);
    goto exit;
  }

  // Check for any existing connection with that RAS thread (could happen due to a network issue, or possibly a race).
  conn = rasConnFind(&msg->connInit.listeningAddr);
  if (conn) {
    INFO(NCCL_RAS,
         "RAS found a matching existing connection (sendQ %sempty, experiencingDelays %d, startRetryTime %.2fs)",
         (ncclIntruQueueEmpty(&conn->sendQ) ? "" : "not "), conn->experiencingDelays,
         (conn->startRetryTime ? (double)(clockNano() - conn->startRetryTime) / CLOCK_UNITS_PER_SEC : 0.0));

    if (conn->sock) {
      INFO(NCCL_RAS, "RAS found an alternative existing socket (status %d, createTime %.2fs)", conn->sock->status,
           (double)(clockNano() - conn->sock->createTime) / CLOCK_UNITS_PER_SEC);
      // In general we prefer to keep the newer connection, but "newer" can be a relative term: we may have
      // a race where both sides attempt to establish a connection at roughly the same time, so the other side's
      // incoming connection ends up looking newer than the locally-initiated one -- for *both* of them.
      // If each side closed the "old" one, both would end up being closed.
      // As we normally try to initiate connections from the side with a lower address (precisely to avoid such
      // situations), we'll follow the same logic here: the "lower" side will reject the new connection (as it
      // came from the "wrong" side), whereas the "higher" side will keep the new one (as it came from the correct
      // side) and terminate the old one (that it presumably just opened).
      if (ncclSocketsCompare(&rasNetListeningSocket.addr, &conn->addr) < 0) {
        INFO(NCCL_RAS, "RAS terminating the new socket");
        rasSocketTerminate(sock, /*finalize*/ true);
        goto exit;
      } else {
        INFO(NCCL_RAS, "RAS keeping the new socket and terminating the existing one");
        rasSocketTerminate(conn->sock);
      }
    }
  } else {
    // conn == nullptr
    NCCLCHECK(getNewConnEntry(&conn));
    memcpy(&conn->addr, &msg->connInit.listeningAddr, sizeof(conn->addr));
  }

  sock->status = RAS_SOCK_READY;
  // rasConnResume will reset any experiencingDelays, startRetryTime, etc.

  {
    struct rasEventNotification event = {
      .eventType = "PEER_CONNECTING", .details = "", .peerInfo = nullptr, .peerAddr = &msg->connInit.listeningAddr
    };
    rasClientsNotifyEvent(RAS_EVENT_TRACE, &event);
  }

  conn->sock = sock;
  sock->conn = conn;
  memcpy(&sock->sock.addr, &msg->connInit.listeningAddr, sizeof(sock->sock.addr));

  // Make sure that the connection is part of the right links forming the RAS network.  At this point we only
  // update the expected (non-external) connections; external ones will be added during keep-alive handling.
  peerIdx = rasPeerFind(&conn->addr);
  // Note: it's possible for peerIdx to be -1 at this point if, due to races, the connInit arrives before
  // the peers update.
  if (peerIdx != -1) {
    (void)rasLinkConnUpdate(&rasNextLink, conn, peerIdx);
    (void)rasLinkConnUpdate(&rasPrevLink, conn, peerIdx);
  }

  // Send a confirmation to the server that requested the connection (so that the resilience code can mark
  // the connection as live).
  newMsgLen = rasMsgLength(RAS_MSG_CONNINITACK);
  NCCLCHECK(rasMsgAlloc(&newMsg, newMsgLen));
  newMsg->type = RAS_MSG_CONNINITACK;
  newMsg->connInitAck.nack = 0;
  rasConnEnqueueMsg(conn, newMsg, newMsgLen, /*front*/ true);

  conn->lastRecvPeersHash = msg->connInit.peersHash;
  conn->lastRecvDeadPeersHash = msg->connInit.deadPeersHash;

  if (msg->connInit.peersHash != rasPeersHash || msg->connInit.deadPeersHash != rasDeadPeersHash) {
    // Send my rasPeers and request the same in return.
    INFO(NCCL_RAS, "RAS connInit hash mismatch (my peersHash 0x%lx, deadPeersHash 0x%lx); sending my (dead) peers",
         rasPeersHash, rasDeadPeersHash);
    NCCLCHECK(rasConnSendPeersUpdate(conn, rasPeers, nRasPeers));
  }
exit:
  return ret;
}

// Handles the second message sent over a RAS socket as part of the handshake.
static ncclResult_t rasMsgHandleConnInitAck(const struct rasMsg* msg, struct rasSocket* sock) {
  INFO(NCCL_RAS, "RAS handling connInitAck from %s (nack %d)", ncclSocketToString(&sock->sock.addr, rasLine),
       msg->connInitAck.nack);

  if (msg->connInitAck.nack) {
    // The remote peer doesn't want to talk to us.  The easiest way to prevent it is by declaring it dead.
    // We make a copy of the address because rasConnDisconnect will terminate the rasSocket.
    union ncclSocketAddress addr;
    memcpy(&addr, &sock->sock.addr, sizeof(addr));
    rasConnDisconnect(&addr);
    (void)rasPeerDeclareDead(&addr);

    return ncclSuccess;
  }

  sock->status = RAS_SOCK_READY;
  // rasConnResume will reset any experiencingDelays, startRetryTime, etc.

  return ncclSuccess;
}

// Handles the deadPeer broadcast.
void rasMsgHandleBCDeadPeer(struct rasCollRequest** pReq, size_t* pReqLen, bool* pDone) {
  INFO(NCCL_RAS, "RAS handling deadPeer (addr %s)", ncclSocketToString(&(*pReq)->deadPeer.addr, rasLine));

  *pReqLen = rasCollDataLength(RAS_BC_DEADPEER);
  if (!rasPeerIsDead(&(*pReq)->deadPeer.addr)) {
    rasConnDisconnect(&(*pReq)->deadPeer.addr);
    (void)rasPeerDeclareDead(&(*pReq)->deadPeer.addr);
    *pDone = false;
  } else {
    INFO(NCCL_RAS, "RAS already knew it was dead");
    // No point in re-broadcasting what's already known.
    *pDone = true;
  }
}

// Handles the profilerMask broadcast.
void rasMsgHandleBCProfilerMask(struct rasCollRequest** pReq, size_t* pReqLen, bool* pDone) {
  INFO(NCCL_RAS, "RAS handling profilerMask (mask 0x%x)", (*pReq)->profilerMask.eventMask);
  *pReqLen = rasCollDataLength(RAS_BC_PROFILER_MASK);
  ncclProfilerSetRasOverride((*pReq)->profilerMask.eventMask);
  // A mask value has no "already known" terminal state, so keep propagating to every peer; the
  // rootAddr/rootId history still bounds the broadcast.
  *pDone = false;
}

// Attempts to immediately send a fatal NACK connInitAck response to a socket.  A bit of a hack (as it doesn't
// follow our usual message queuing and polling convention) but, since this can be invoked only for newly opened
// connections, and the message is tiny, it should be OK.  We can't use the regular path because the socket is
// about to be terminated.
static ncclResult_t rasNetSendNack(struct rasSocket* sock) {
  struct rasMsg msg;
  int length = rasMsgLength(RAS_MSG_CONNINITACK);
  bool closed = false;
  int offset;

  INFO(NCCL_RAS, "RAS sending NACK to %s", ncclSocketToString(&sock->sock.addr, rasLine));

  memset(&msg, '\0', sizeof(msg));
  msg.type = RAS_MSG_CONNINITACK;
  msg.connInitAck.nack = 1;
  offset = 0;
  NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_SEND, &sock->sock, &length, sizeof(length), &offset, &closed));
  if (closed || offset < sizeof(length)) return ncclSuccess;
  offset = 0;
  NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_SEND, &sock->sock, &msg, length, &offset, &closed));
  // We are closing this socket anyway -- it doesn't matter to us if we succeeded or not.

  return ncclSuccess;
}

/////////////////////////////////////////////////////////////////
// Functions related to the main event loop of the RAS thread. //
/////////////////////////////////////////////////////////////////

// Main function of the RAS thread.
static void* rasThreadMain(void*) {
  ncclResult_t ret = ncclSuccess; // Unused.
  int pfd;
  int rasNetListeningSocketFd;

  INFO(NCCL_RAS, "RAS thread started");

  // Initialize the global pollfd with the file descriptors we already have (the pipe and the listening socket).
  NCCLCHECKGOTO(rasGetNewPollEntry(&pfd), ret, exit);
  rasPfds[pfd].fd = rasNotificationPipe[0];
  rasPfds[pfd].events = POLLIN;

  NCCLCHECKGOTO(rasGetNewPollEntry(&pfd), ret, exit);
  NCCLCHECKGOTO(ncclSocketGetFd(&rasNetListeningSocket, &rasNetListeningSocketFd), ret, exit);
  rasPfds[pfd].fd = rasNetListeningSocketFd;
  rasPfds[pfd].events = POLLIN;

  NCCLCHECKGOTO(rasGetNewPollEntry(&pfd), ret, exit);
  rasPfds[pfd].fd = rasClientListeningSocket;
  rasPfds[pfd].events = POLLIN;

  // Main event loop of the RAS thread.
  for (int64_t nextWakeup = 0;;) {
    int timeoutMs, nEvents;
    int64_t now = clockNano();
    if (nextWakeup > 0) {
      // The "1" below helps avoid round-downs and especially zeroes.
      timeoutMs = std::max(nextWakeup - now, (int64_t)0) / (CLOCK_UNITS_PER_SEC / 1000) + 1;
    } else {
      timeoutMs = rasTimeoutFactorSec(1) * 1000;
    }
    timeoutMs = std::min(timeoutMs, 1000); // At most 1 actual second.

    nEvents = poll(rasPfds, nRasPfds, timeoutMs);

    nextWakeup = clockNano() + rasTimeoutFactorNs(1); // 1 second (possibly stretched).
    if (nEvents == -1 && errno != EINTR) {
      INFO(NCCL_RAS, "RAS continuing in spite of an unexpected error from poll: %s", strerror(errno));
    }

    // Handle any poll-related events.
    for (int pollIdx = 0; pollIdx < nRasPfds && nEvents > 0; pollIdx++) {
      if (rasPfds[pollIdx].revents) {
        nEvents--;
        if (rasPfds[pollIdx].revents & POLLNVAL) {
          // We passed an invalid file descriptor.  For now mark it to be ignored at the next iteration.  Hopefully
          // in the meantime one of the event handlers will terminate it.
          INFO(NCCL_RAS, "RAS poll returned POLLNVAL on pollIdx %d (fd %d) -- internal error?", pollIdx,
               rasPfds[pollIdx].fd);
          rasPfds[pollIdx].fd = POLL_FD_IGNORE;
        }
        if (rasPfds[pollIdx].fd == rasNotificationPipe[0]) {
          bool terminate = false;
          NCCLCHECKGOTO(rasLocalHandle(&terminate), ret, exit);
          if (terminate) goto exit;
        } else if (rasPfds[pollIdx].fd == rasNetListeningSocketFd) {
          (void)rasNetAcceptNewSocket();
        } else if (rasPfds[pollIdx].fd == rasClientListeningSocket) {
          (void)rasClientAcceptNewSocket();
        } else {
          // Check if it's one of the RAS sockets.
          struct rasSocket* sock;
          for (sock = rasSocketsHead; sock;) {
            struct rasSocket* sockNext = sock->next;
            if (rasPfds[pollIdx].fd == sock->sock.socketDescriptor) {
              rasSockEventLoop(sock, pollIdx);
              break;
            }
            sock = sockNext;
          } // for (sock)

          if (sock == nullptr) {
            // Try a client socket instead.
            for (struct rasClient* client = rasClientsHead; client;) {
              struct rasClient* clientNext = client->next;
              if (rasPfds[pollIdx].fd == client->sock) {
                rasClientEventLoop(client, pollIdx);
                break;
              }
              client = clientNext;
            } // for (client)
          } // if (sock == nullptr)
        } // dynamic fds
      } // if (revents)
    } // for (pollIdx)

    now = clockNano();

    rasSocksHandleTimeouts(now, &nextWakeup);

    rasConnsHandleTimeouts(now, &nextWakeup);

    rasNetHandleTimeouts(now, &nextWakeup);

    rasCollsHandleTimeouts(now, &nextWakeup);
  } // for (;;)

exit:
  rasThreadCleanup();
  INFO(NCCL_RAS, "RAS thread terminating");
  return nullptr;
}

// Returns the index of the first available entry in the rasPfds array, enlarging the array if necessary.
ncclResult_t rasGetNewPollEntry(int* index) {
  int i;
  for (i = 0; i < nRasPfds; i++)
    if (rasPfds[i].fd == NCCL_INVALID_SOCKET) break;
  if (i == nRasPfds) {
    NCCLCHECK(ncclRealloc(&rasPfds, nRasPfds, nRasPfds + RAS_INCREMENT));
    nRasPfds += RAS_INCREMENT;
    for (int j = i; j < nRasPfds; j++) rasPfds[j].fd = NCCL_INVALID_SOCKET;
  }

  memset(rasPfds + i, '\0', sizeof(*rasPfds));
  rasPfds[i].fd = NCCL_INVALID_SOCKET;

  *index = i;
  return ncclSuccess;
}
