/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_RAS_INTERNAL_H_
#define NCCL_RAS_INTERNAL_H_

#include "ras_param.h"

#define NCCL_RAS_CLIENT_PORT 28028
#define NCCL_RAS_CLIENT_PROTOCOL 2

#define RAS_COLLECTIVE_LEG_TIMEOUT_SEC 5
#define RAS_COLLECTIVE_EXTRA_TIMEOUT_SEC RAS_COLLECTIVE_LEG_TIMEOUT_SEC

// End of the client section; everything below is meant for the NCCL threads only.
#ifndef NCCL_RAS_CLIENT

#include <mutex>

#include "nccl.h"
#include "progress_monitor.h"
#include "ras.h"
#include "socket.h"
#include "utils.h"

// Default progress age threshold in seconds, also used in place of non-positive values.
#define RAS_AGE_THRESHOLD_SEC_DEFAULT 30

// Type of a RAS network or client message.
typedef enum {
  RAS_MSG_CONNINIT = 1,
  RAS_MSG_CONNINITACK = 2,
  RAS_MSG_KEEPALIVE = 3,
  RAS_MSG_PEERSUPDATE = 4,
  RAS_MSG_COLLREQ = 5,
  RAS_MSG_COLLRESP = 6,
} rasMsgType;

// Type of a RAS network collective message.
typedef enum {
  RAS_MSG_NONE = 0,
  RAS_BC_DEADPEER = 1,
  RAS_BC_PROFILER_MASK = 2, // Set the NCCL profiler event mask on every process (out-of-band, job-wide).
  // Broadcast operations above this line; collective operations below (1000 is the demarcation line).
  RAS_COLL_CONNS = 1001, // Collect data about all RAS connections.
  RAS_COLL_COMMS = 1002, // Collect data about all communicators.
  RAS_COLL_DIAG = 1003, // Gather variable-size per-peer diagnostics payloads to the requester.
} rasCollectiveType;

// Unique communicator identifier.  commHash by itself is definitely not guaranteed to be unique.
// Combined with the two other hashes, the chance is much better...
// All three fields are used for sorting.
struct rasCommId {
  uint64_t commHash;
  uint64_t hostHash, pidHash; // These are the hashes of the *first* rank (comm->peerInfo[0]).
};

// Payload of a collective request message (RAS_MSG_COLLREQ).
struct rasCollRequest {
  union ncclSocketAddress rootAddr;
  uint64_t rootId;

  int64_t timeout;
  rasCollectiveType type;
  union {
    struct {
      union ncclSocketAddress addr;
    } deadPeer;
    struct {
      int eventMask; // New NCCL profiler event mask to apply on every process.
    } profilerMask;
    struct {
    } conns;
    struct {
      int nSkipMissingRanksComms; // Number of elements in the array below.
      // Communicators for which we do *not* need the missingRanks data in the responses
      // (see struct rasCollCommsMissingRank later).
#if defined(NCCL_OS_WINDOWS)
      struct rasCommId skipMissingRanksComms[1]; // Variable length, sorted. [1] for MSVC.
#else
      struct rasCommId skipMissingRanksComms[0]; // Variable length, sorted.
#endif
    } comms;
    struct {
      bool hasCommFilter;          // If true, only the communicator below contributes diagnostics.
      struct rasCommId commFilter; // Valid only when hasCommFilter is true.
    } diag;
  };
};

// Payload of a collective response message (RAS_MSG_COLLRESP).
struct rasCollResponse {
  union ncclSocketAddress rootAddr;
  uint64_t rootId;

  int nLegTimeouts; // If >0, indicates incomplete data.
  int nPeers;
  int nData; // Size of data in bytes.
#if defined(NCCL_OS_WINDOWS)
  union ncclSocketAddress peers[1]; // Variable length. [1] for MSVC.
#else
  union ncclSocketAddress peers[0]; // Variable length.
#endif
  // The peers array is followed by:
  // alignas(int64_t) char data[0]; // Variable length, collective-dependent.
};

// Describes a peer NCCL process.  Every RAS thread keeps an (identical) array of them, one entry for each
// NCCL process.
struct rasPeerInfo {
  union ncclSocketAddress addr;
  ncclPid_t pid;
  uint64_t cudaDevs; // Bitmask.  This is for local devices so 64 bits is enough.
  uint64_t nvmlDevs; // Same, but not affected by CUDA_VISIBLE_DEVICES.
  uint64_t hostHash, pidHash; // Taken from ncclComm, but with the commHash subtracted to make it
                              // communicator-independent.
};

// Describes a RAS message.  Every message is preceded by a (32-bit) message length.  All data in the host
// byte order.  Depending on the message type, the length of the message will vary.
struct rasMsg {
  rasMsgType type;
  union {
    struct {
      int ncclVersion;
      union ncclSocketAddress listeningAddr;
      uint64_t peersHash;
      uint64_t deadPeersHash;
    } connInit; // Sent by the connecting side as the first message.
    struct {
      int nack; // If non-0, we should stop trying to reconnect.
    } connInitAck; // Response from the accepting side to the above.
    struct {
      uint64_t peersHash;
      uint64_t deadPeersHash;
      int linkMask; // What links at the destination peer should the connection be part of
                    // (bit 0: nextLink; bit 1: prevLink).
      struct timespec realTime; // Wallclock time at the source, for statistical purposes (in principle there's
                                // no guarantee that the nodes have synchronized clocks so we can't really rely
                                // on it for anything important)..
      int nack; // If non-0, it means that this message is a response to an unexpected keepAlive message.
    } keepAlive;
    struct {
      uint64_t peersHash;
      uint64_t deadPeersHash;
      int nPeers;
      int nDeadPeers;
      struct rasPeerInfo peers[0]; // Variable length.
      // The peers array is followed by:
      // union ncclSocketAddress deadPeers[0]; // Variable length.
    } peersUpdate;
    struct {
      int protocol; // Protocol version, sent to the client.
    } clientInit;
    struct {
      int nData;
      char data[0]; // Variable length.
    } clientDump;
    struct rasCollRequest collReq; // Variable length.
    struct rasCollResponse collResp; // Variable length.
  };
};

// Returns the size of the collective portion of a collective request message.
static inline size_t rasCollDataLength(rasCollectiveType type) {
  struct rasCollRequest* data;
  switch (type) {
  case RAS_BC_DEADPEER:
    return offsetof(struct rasCollRequest, deadPeer) + sizeof(data->deadPeer);
  case RAS_BC_PROFILER_MASK:
    return offsetof(struct rasCollRequest, profilerMask) + sizeof(data->profilerMask);
  case RAS_COLL_CONNS:
    return offsetof(struct rasCollRequest, conns) + sizeof(data->conns);
  case RAS_COLL_COMMS:
    return offsetof(struct rasCollRequest, comms) + sizeof(data->comms);
  case RAS_COLL_DIAG:
    return offsetof(struct rasCollRequest, diag) + sizeof(data->diag);
  case RAS_MSG_NONE:
    return 0;
  };
  return 0;
}

// Returns the size for a message of a particular type.
static inline size_t rasMsgLength(rasMsgType type, rasCollectiveType collType = RAS_MSG_NONE) {
  struct rasMsg* msg;
  switch (type) {
  case RAS_MSG_CONNINIT:
    return offsetof(struct rasMsg, connInit) + sizeof(msg->connInit);
  case RAS_MSG_CONNINITACK:
    return offsetof(struct rasMsg, connInitAck) + sizeof(msg->connInitAck);
  case RAS_MSG_KEEPALIVE:
    return offsetof(struct rasMsg, keepAlive) + sizeof(msg->keepAlive);
  case RAS_MSG_PEERSUPDATE:
    return offsetof(struct rasMsg, peersUpdate) + sizeof(msg->peersUpdate);
  case RAS_MSG_COLLREQ:
    return offsetof(struct rasMsg, collReq) + rasCollDataLength(collType);
  case RAS_MSG_COLLRESP:
    return offsetof(struct rasMsg, collResp) + sizeof(msg->collResp);
  };
  return 0;
}

// How much to enlarge any RAS array by if we run out of space.
#define RAS_INCREMENT 4

// Magic file descriptor number when we want poll() to ignore an entry.  Anything negative would do, but
// I didn't want to use -1 because it has a special meaning for us.
#define POLL_FD_IGNORE -2

// Our clock has nanosecond resolution.
#define CLOCK_UNITS_PER_SEC (1000000000LL)

// Keep-alive messages are sent no sooner than a second after the last message was sent down a particular connection.
#define RAS_KEEPALIVE_INTERVAL rasTimeoutFactorNs(1)

// If no message arrives in 5 seconds via a particular connection that uses keep-alive messages, generate a warning
// and try alternative connections.
#define RAS_KEEPALIVE_TIMEOUT_WARN rasTimeoutFactorNs(5)

// Abort a socket that uses keep-alive messages if no message arrives in 20 seconds.
// We will try to re-establish communication via that connection (until RAS_PEER_DEAD_TIMEOUT).
#define RAS_KEEPALIVE_TIMEOUT_ERROR RAS_STUCK_TIMEOUT

// Retry connecting on failing sockets (ECONNREFUSED, etc.) once a second.
#define RAS_CONNECT_RETRY rasTimeoutFactorNs(1)

// If we can't connect in 5 seconds, we generate a warning and try alternative connections.
#define RAS_CONNECT_WARN RAS_KEEPALIVE_TIMEOUT_WARN

// Abort a busy socket (one we are trying to send on, or one that was being established) if there's been
// no sign of progress in 20 second.  We will try to re-establish communication (up to RAS_PEER_DEAD_TIMEOUT).
#define RAS_STUCK_TIMEOUT rasTimeoutFactorNs(20)

// Terminate ad-hoc connections that have not been used in 60 seconds.
#define RAS_IDLE_TIMEOUT rasTimeoutFactorNs(60)

// If the socket is closed by peer within 5 seconds from the idle timeout, do not attempt to re-establish.
#define RAS_IDLE_GRACE_PERIOD rasTimeoutFactorNs(5)

// Declare a peer as dead and don't retry communicating with it if we couldn't reach it for 60 seconds.
#define RAS_PEER_DEAD_TIMEOUT rasTimeoutFactorNs(60)

// Abort a leg of a collective operation if the response takes more than 5 seconds to arrive *and* one of the
// connections experiences delays.
#define RAS_COLLECTIVE_LEG_TIMEOUT rasTimeoutFactorNs(RAS_COLLECTIVE_LEG_TIMEOUT_SEC)

// Abort a whole collective operation after at most RAS_COLLECTIVE_LEG_TIMEOUT+RAS_COLLECTIVE_EXTRA_TIMEOUT (10s).
#define RAS_COLLECTIVE_EXTRA_TIMEOUT rasTimeoutFactorNs(RAS_COLLECTIVE_EXTRA_TIMEOUT_SEC)

// Structure used for tracking the progress of sending a RAS message.
struct rasMsgMeta {
  struct rasMsgMeta* next;
  int64_t enqueueTime;
  int offset; // Progress sending the message (including the message size itself (an int, which is sent first)).
  int length; // Length of the message (*excluding* the message size).
  struct rasMsg msg; // Variable length.
};

// Describes an ongoing collective RAS operation (apart from broadcasts, which don't need a response).
// For every collective operation, each participating RAS thread will create its own.
struct rasCollective {
  struct rasCollective* next;
  struct rasCollective* prev;

  union ncclSocketAddress rootAddr;
  uint64_t rootId;

  rasCollectiveType type;

  int64_t timeout;
  bool timeoutWarned;

  int64_t startTime; // For timeout calculations.
  struct rasConnection* fromConn; // The connection we received the request from.

  struct rasConnection** fwdConns; // Connections we forwarded the request to; replaced by nullptr's as the
                                   // responses arrive.
  int nFwdSent; // Count of the above (local process only).
  int nFwdRecv; // Count of the responses received or timeouts (local process only).

  int nLegTimeouts; // Collective (from this process and the responses we received).

  union ncclSocketAddress* peers; // Collective (from this process and the responses we received).  Unsorted.
  int nPeers;

  char* data; // Collective (from this process and the responses we received).
  int nData;
};

// Collective data in RAS_COLL_CONNS responses.
struct rasCollConns {
  int64_t travelTimeMin;
  int64_t travelTimeMax;
  int64_t travelTimeSum;
  int64_t travelTimeCount;
  int nConns;
  int nNegativeMins;
  struct negativeMin {
    union ncclSocketAddress source;
    union ncclSocketAddress dest;
    int64_t travelTimeMin;
  }
#if defined(NCCL_OS_WINDOWS)
  negativeMins[1]; // Variable length. [1] for MSVC.
#else
  negativeMins[0]; // Variable length.
#endif
};

// Collective data in RAS_COLL_COMMS responses.
struct rasCollComms {
  int nComms;
  struct comm {
    struct rasCommId commId;
    int commNRanks; // >= nRanks + nMissingRanks
    int nRanks; // Number of elements in the ranks array below, *not* in the communicator.
    int nMissingRanks; // Number of elements in the missingRanks array below.
    struct rank {
      int commRank;
      int peerIdx; // Index within rasCollective->peers, *not* rasPeers.
      uint64_t enqueuedCollOpCounts[NCCL_NUM_FUNCTIONS]; // Host-enqueued counts for the five legacy collective types.
      uint64_t completedOpCounts[NCCL_NUM_PROGRESS_COUNTERS]; // GPU-completed work counts per slot.
      uint64_t activeSlotMask; // OR of the per-channel GPU active masks.
      uint64_t uninstrumentedSlotMask; // Slots with work not covered by the generic-kernel counters.
      uint64_t hostCountGraphUnsafeMask; // Slots whose host count omits graph-replayed operations.
      uint32_t devCounterSnapshotAgeMs; // Age since sample read began, or first-sample wait after setup.
      struct {
        ncclResult_t initState:4;
        ncclResult_t asyncError:4;
        bool finalizeCalled:1;
        bool destroyFlag:1;
        bool abortFlag:1;
      } status;
      uint16_t noProgressSecAgo[NCCL_NUM_PROGRESS_COUNTERS]; // Current monitor-observed pending interval.
      uint16_t completedAgeSec[NCCL_NUM_FUNCTIONS]; // Age of each legacy slot's current completed count.
      uint8_t devCounterEnabled; // GPU progress-counter storage exists for this communicator.
      uint8_t devCounterSnapshotFresh; // The published snapshot is within the configured freshness threshold.
      uint8_t devCounterMonitorState; // ncclCounterMonitorState, including query-derived freshness.
      char cudaDev;
      char nvmlDev;
    }
#if defined(NCCL_OS_WINDOWS)
    ranks[1]; // Variable length. [1] for MSVC.
#else
    ranks[0]; // Variable length. Sorted by commRank.  Optimized for 1 GPU/process.
#endif
    // The ranks array is followed by:
    // struct rasCollCommsMissingRank missingRanks[0]; // Variable length.  Sorted by commRank.
  }
#if defined(NCCL_OS_WINDOWS)
  comms[1]; // Variable length. [1] for MSVC.
#else
  comms[0]; // Variable length.  Sorted by commId.
#endif
};
static_assert(sizeof(struct rasCollComms::comm::rank) <= 256, "RAS_COLL_COMMS per-rank entry exceeds 256 bytes");

// Provides info about missing ranks.  An array of these structures can be part of struct rasCollComms above.
// Because the arrays are of variable length, we can't describe them in C.  To ensure that adding
// rasCollCommsMissingRank structures doesn't mess up the alignment, we explicitly request one.
struct alignas(struct rasCollComms) rasCollCommsMissingRank {
  int commRank;
  union ncclSocketAddress addr;
  // We don't need pid here as we can look it up in rasPeers via addr.
  char cudaDev;
  char nvmlDev;
};

// Holds data needed to keep track of a connection belonging to a RAS network link (either the primary one
// or one of the fallbacks).
struct rasLinkConn {
  struct rasLinkConn* next;
  int peerIdx; // Index in the rasPeers array of the peer this entry describes.  Could be -1 (an entry initiated
               // by an as of yet unknown peer -- should be a temporary situation that resolves via peer updates).
  struct rasConnection* conn; // The connection to the above peer.  Could be nullptr (a placeholder for a connection
                              // to be started by the remote peer).
  bool external; // true if the entry exists only due to an external request (requested by a remote peer, most
                 // likely as part of fault recovery).  Such connections are kept as fallbacks even if there's a
                 // valid primary connection, in order to ensure that keep-alive messages are sent.
};

// Describes a link that forms the backbone of the RAS network.  Links focus on direction (previous/next in
// case of 1-D topology) rather than a particular destination.  They are implemented using rasConnections, but
// they are persistent through the life of the RAS threads, whereas rasConnections can be terminated if the RAS
// network is reconfigured or a peer dies.
struct rasLink {
  int direction; // 1 for nextLink, -1 for prevLink.

  // First element is the primary connection; any additional ones are fallbacks (that get created if we are having
  // problems with the primary connection).  The highest-preference elements come first; the list is de-facto sorted
  // by peerIdx, though peerIdx values can wrap around (given the ring/torus topology) and they can also be -1
  // (the latter are stored at the end).
  struct rasLinkConn* conns;

  // Keep track of a timeout in case we did not create a connection during the last peers update (because we expect
  // the peer on the other side to do so) but that peer failed to initiate.
  int64_t lastUpdatePeersTime;
};

// Describes a connection to another peer on the RAS network.  It is meant to be more persistent than a volatile
// socket (described by the rasSocket structure), which can be affected by transient network issues.
struct rasConnection {
  struct rasConnection* next;
  struct rasConnection* prev;

  union ncclSocketAddress addr;

  // Pointer to the current rasSocket.  Note that multiple rasSocket entries may point back
  // to a single entry here, for sockets that are in the process of being terminated and re-established.
  // nullptr if there is no such socket.
  struct rasSocket* sock;

  // We keep the rasPeersHash of remote connections to minimize the number of needless exchanges.
  // There is a subtle difference in the meaning of lastSentPeersHash and lastRecvPeersHash.
  // lastSentPeersHash stores *our* rasPeersHash from the time we last sent a peers *update* through this connection
  // (which is different than sending just the hash, like we do in KEEPALIVE, etc.).
  // lastRecvPeersHash stores the latest known rasPeersHash of the peer (received via KEEPALIVE, etc.).
  uint64_t lastSentPeersHash;
  uint64_t lastRecvPeersHash;

  // Same but for rasDeadPeersHash.
  uint64_t lastSentDeadPeersHash;
  uint64_t lastRecvDeadPeersHash;

  // Queue of messages to send.
  struct ncclIntruQueue<struct rasMsgMeta, &rasMsgMeta::next> sendQ;

  // Used for keeping track of timeouts that may extend beyond the lifetime of a socket.
  // The timeout starts when the connection is being created (and is turned off when the initialization is completed
  // successfully) or when we detect a problem, such as a socket timeout (in the latter case, we may need to
  // retroactively calculate the start time).
  // A value of 0 indicates that they are not currently in use.
  int64_t startRetryTime;
  int64_t lastRetryTime;

  bool experiencingDelays; // A flag indicating that the connection is currently subject to RAS_KEEPALIVE_TIMEOUT_WARN
                           // or RAS_CONNECT_WARN timeout.  If set, the warnings have been issued and the fallbacks
                           // have been initiated if needed.
  bool linkFlag; // Used within rasNet* calls to mark whether this connection was already handled when iterating over
                 // multiple links (since a connection can belong to more than one link).
  // The below four fields are for statistical purposes only.
  int64_t travelTimeMin;
  int64_t travelTimeMax;
  int64_t travelTimeSum;
  int64_t travelTimeCount;
};

// Status of a RAS socket.
typedef enum {
  RAS_SOCK_CLOSED = 0,
  RAS_SOCK_CONNECTING = 1,
  RAS_SOCK_HANDSHAKE = 2,
  RAS_SOCK_READY = 3,
  RAS_SOCK_TERMINATING = 4
} rasSocketStatus;

// Describes a socket implementing communication between two peers.
struct rasSocket {
  struct rasSocket* next;
  struct rasSocket* prev;

  struct ncclSocket sock;

  rasSocketStatus status;

  int pfd; // Index in the rasPfds array.

  // Pointer to the corresponding entry in the rasConns array.
  // nullptr if there is no connection (a normal condition on the accept side before the connInit message).
  struct rasConnection* conn;

  int64_t createTime;
  int64_t lastSendTime;
  int64_t lastRecvTime;

  // Data on the message currently being received.
  int recvOffset;
  int recvLength;
  struct rasMsg* recvMsg;
};

// Status of a RAS client.
typedef enum {
  RAS_CLIENT_CLOSED = 0,
  RAS_CLIENT_CONNECTED = 1,
  RAS_CLIENT_INIT = 2,
  RAS_CLIENT_CONNS = 3,
  RAS_CLIENT_COMMS = 4,
  RAS_CLIENT_DIAG_INIT = 5,
  RAS_CLIENT_DIAG_FINI = 6,
  RAS_CLIENT_FINISHED = 99
} rasClientStatus;

// Output format enum for different data export types.
// This is shared between client and server.
typedef enum {
  RAS_OUTPUT_TEXT = 0,    // Default human-readable format.
  RAS_OUTPUT_JSON = 1     // JSON format (always verbose).
} rasOutputFormat;

// Event group for monitoring notifications.
// Used to filter what events are shown to monitoring clients.
typedef enum {
  RAS_EVENT_LIFECYCLE = 0x01,  // Lifecycle events (peer join/leave/death).
  RAS_EVENT_TRACE = 0x02,      // Trace events (connection attempts, timeouts, retries, detailed diagnostics).
  RAS_EVENT_ALL = 0xFF         // All events.
} rasEventGroup;

struct rasEventNotification {
  const char* eventType;
  const char* details;
  const struct rasPeerInfo* peerInfo;  // If non-NULL, peer information (used when peer not yet in global array).
  const union ncclSocketAddress* peerAddr;  // If non-NULL and peerInfo is NULL, peer address to look up.
};
struct rasDiagnosticsClientState;

// Describes a RAS client.
struct rasClient {
  struct rasClient* next;
  struct rasClient* prev;

  int sock; // File descriptor.
  bool internal; // True for RAS operations started without a client socket.

  rasClientStatus status;

  int pfd; // Index in the rasPfds array.

  char recvBuffer[1024];
  int recvOffset;

  // Queue of messages to send.
  struct ncclIntruQueue<struct rasMsgMeta, &rasMsgMeta::next> sendQ;

  int verbose;
  int64_t timeout;

  rasOutputFormat outputFormat;
  uint8_t monitorMask; // If 0, not in monitor mode; otherwise, contains the event mask.

  // State stored during asynchronous operations such as collectives.
  struct rasCollective* coll;
  // Opaque diagnostics state kept out of the generic client struct.
  struct rasDiagnosticsClientState* diagnostics;
};

// ras.cc
extern struct pollfd* rasPfds;
extern struct ncclSocket rasNetListeningSocket;
extern std::mutex ncclCommsMutex;
extern struct ncclComm** ncclComms;
extern int nNcclComms;
extern bool ncclCommsSorted;
extern char rasLine[SOCKET_NAME_MAXLEN + 1];

ncclResult_t rasMsgAlloc(struct rasMsg** msg, size_t msgLen);
void rasMsgFree(struct rasMsg* msg);
void rasConnEnqueueMsg(struct rasConnection* conn, struct rasMsg* msg, size_t msgLen, bool front = false);
ncclResult_t rasConnSendMsg(struct rasConnection* conn, bool* closed, bool* allSent);
void rasConnFlush(struct rasConnection* conn);
ncclResult_t rasMsgRecv(struct rasSocket* sock, struct rasMsg** msg, bool* closed);
ncclResult_t rasMsgHandle(struct rasMsg* msg, struct rasSocket* sock);
void rasMsgHandleBCDeadPeer(struct rasCollRequest** pReq, size_t* pReqLen, bool* pDone);
void rasMsgHandleBCProfilerMask(struct rasCollRequest** pReq, size_t* pReqLen, bool* pDone);
ncclResult_t rasGetNewPollEntry(int* index);

// rasnet.cc
extern struct rasLink rasNextLink, rasPrevLink;
extern struct rasConnection* rasConnsHead;
extern struct rasConnection* rasConnsTail;
extern struct rasSocket* rasSocketsHead;
extern struct rasSocket* rasSocketsTail;

ncclResult_t getNewConnEntry(struct rasConnection** pConn);
ncclResult_t rasConnCreate(const union ncclSocketAddress* addr, struct rasConnection** pConn);
struct rasConnection* rasConnFind(const union ncclSocketAddress* addr);
void rasConnsHandleTimeouts(int64_t now, int64_t* nextWakeup);
void rasConnDisconnect(const union ncclSocketAddress* addr);
ncclResult_t rasNetAcceptNewSocket();
void rasSocksHandleTimeouts(int64_t now, int64_t* nextWakeup);
void rasSocketTerminate(struct rasSocket* sock, bool finalize = false, uint64_t startRetryOffset = 0,
                        bool retry = true);
void rasSockEventLoop(struct rasSocket* sock, int pollIdx);
void rasNetHandleTimeouts(int64_t now, int64_t* nextWakeup);
ncclResult_t rasMsgHandleKeepAlive(const struct rasMsg* msg, struct rasSocket* sock);
ncclResult_t rasLinkAddFallback(struct rasLink* link, const struct rasConnection* conn);
ncclResult_t rasLinkConnUpdate(struct rasLink* link, struct rasConnection* conn, int peerIdx);
void rasNetTerminate();

// peers.cc
extern struct rasPeerInfo* rasPeers;
extern int nRasPeers;
extern uint64_t rasPeersHash;
extern union ncclSocketAddress* rasDeadPeers;
extern int nRasDeadPeers;
extern uint64_t rasDeadPeersHash;

ncclResult_t rasLocalHandleAddRanks(struct rasRankInit* ranks, int nranks);
int rasPeerFind(const union ncclSocketAddress* addr);
ncclResult_t rasConnSendPeersUpdate(struct rasConnection* conn, const struct rasPeerInfo* peers, int nPeers);
ncclResult_t rasMsgHandlePeersUpdate(struct rasMsg* msg, struct rasSocket* sock);
int rasLinkCalculatePeer(const struct rasLink* link, int peerIdx, bool isFallback = false);
ncclResult_t rasPeerDeclareDead(const union ncclSocketAddress* addr);
bool rasPeerIsDead(const union ncclSocketAddress* addr);
const char* rasPeerToString(const union ncclSocketAddress* addr, char* buf, size_t size);
int ncclSocketsCompare(const void* p1, const void* p2);
bool ncclSocketsSameNode(const union ncclSocketAddress* a1, const union ncclSocketAddress* a2);
void rasPeersTerminate();

// collectives.cc
extern struct rasCollective* rasCollectivesHead;
extern struct rasCollective* rasCollectivesTail;

void rasCollReqInit(struct rasCollRequest* req);
ncclResult_t rasNetSendCollReq(const struct rasCollRequest* req, bool* pAllDone = nullptr,
                               struct rasCollective** pColl = nullptr, struct rasConnection* fromConn = nullptr);
ncclResult_t rasMsgHandleCollReq(struct rasMsg* msg, struct rasSocket* sock);
ncclResult_t rasMsgHandleCollResp(struct rasMsg* msg, struct rasSocket* sock);
void rasCollsPurgeConn(struct rasConnection* conn);
void rasCollRecordHistory(const struct rasCollective* coll);
void rasCollFree(struct rasCollective* coll);
void rasCollsHandleTimeouts(int64_t now, int64_t* nextWakeup);
void rasCollectivesTerminate();

// client_support.cc
extern int rasClientListeningSocket;
extern struct rasClient* rasClientsHead;
extern struct rasClient* rasClientsTail;

ncclResult_t rasClientInitSocket();
ncclResult_t rasClientAcceptNewSocket();
ncclResult_t rasClientResume(struct rasCollective* coll);
void rasClientEventLoop(struct rasClient* client, int pollIdx);
const char* rasGpuDevsToString(uint64_t cudaDevs, uint64_t nvmlDevs, char* buf, size_t size);
const char* ncclSocketToHost(const union ncclSocketAddress* addr, char* buf, size_t size);
const char* rasPeerInfoToString(const struct rasPeerInfo* peer, char* buf, size_t size);
void rasClientsNotifyEvent(rasEventGroup group, const struct rasEventNotification* event);
void rasClientSupportTerminate();

// GPU progress diagnostics (progress_diagnostics.cc).
struct rasProgressClassification {
  bool anyCounterEnabled;
  bool deviceCounterUnavailable;
  bool counterMirrorStale;
  int nUsableRanks; // Ranks with fresh snapshots; only these support GPU-derived verdicts.
  uint64_t uninstrumentedSlotMask;
  uint64_t hostMismatchMask;
  uint64_t ungatedHostMismatchMask; // Host mismatch reported without the no-progress age gate.
  uint64_t qualifiedHostMismatchMask; // Host mismatch which passed the age gate.
  uint64_t observedCounterMismatchMask;
  uint64_t qualifiedCounterMismatchMask;
  uint64_t observedDeviceMismatchMask;
  uint64_t qualifiedDeviceMismatchMask;
  uint64_t stuckSlotMask;
  uint64_t blockedSlotMask;
};

// Keep thresholds below the 16-bit age saturation so saturated ages can qualify.
static inline uint64_t rasProgressAgeThresholdSec(int64_t sec) {
  if (sec <= 0) return RAS_AGE_THRESHOLD_SEC_DEFAULT;
  return sec < UINT16_MAX ? (uint64_t)sec : UINT16_MAX - 1;
}

// Setup failures are not runtime stalls. Derive timeliness without a CUDA/GDR call.
uint8_t rasProgressMonitorStateForQuery(ncclCounterMonitorState state, uint64_t refreshed, uint64_t started,
                                        uint64_t now, uint64_t staleNs);

const char* rasProgressMonitorReason(uint8_t state);

// The rank has a fresh snapshot. Every other enabled rank is either stale or unavailable.
static inline bool rasProgressSnapshotUsable(const struct rasCollComms::comm::rank* rank) {
  return rank->devCounterEnabled && rank->devCounterSnapshotFresh;
}

static inline bool rasProgressCounterStale(const struct rasCollComms::comm::rank* rank) {
  if (!rank->devCounterEnabled) return false;
  uint8_t state = rank->devCounterMonitorState;
  return state == ncclCounterSnapshotStale || state == ncclCounterFirstSampleStale;
}

// Counters are enabled, but setup has not succeeded or the first sample is still pending.
static inline bool rasProgressCounterUnavailable(const struct rasCollComms::comm::rank* rank) {
  return rank->devCounterEnabled && !rasProgressSnapshotUsable(rank) && !rasProgressCounterStale(rank);
}

static inline const char* rasProgressCounterStatus(const struct rasCollComms::comm::rank* rank) {
  return !rank->devCounterEnabled        ? "disabled" :
         rasProgressSnapshotUsable(rank) ? "available" :
         rasProgressCounterStale(rank)   ? "stale" :
                                           "unavailable";
}

// The slot's completed count is fresh and covers all of this rank's work on the slot.
static inline bool rasProgressSlotUsable(const struct rasCollComms::comm::rank* rank, int slot) {
  return rasProgressSnapshotUsable(rank) && !(rank->uninstrumentedSlotMask & (1ULL << slot));
}

// Raw GPU active bit; callers check the snapshot and coverage first.
static inline bool rasProgressSlotActive(const struct rasCollComms::comm::rank* rank, int slot) {
  return (rank->activeSlotMask & (1ULL << slot)) != 0;
}

// A set active bit is evidence even with incomplete coverage; a clear one is not.
static inline bool rasProgressSlotActivityUsable(const struct rasCollComms::comm::rank* rank, int slot) {
  return rasProgressSnapshotUsable(rank) &&
         (!(rank->uninstrumentedSlotMask & (1ULL << slot)) || rasProgressSlotActive(rank, slot));
}

// Host and GPU counts cover the same operations: a legacy slot, full coverage, no graph replays.
static inline bool rasProgressHostDeviceCountsComparable(const struct rasCollComms::comm::rank* rank, int slot) {
  return slot < NCCL_NUM_FUNCTIONS &&
         !((rank->hostCountGraphUnsafeMask | rank->uninstrumentedSlotMask) & (1ULL << slot));
}

// Classify one communicator's progress. Ranks without a fresh snapshot are treated like missing ranks:
// STUCK needs fresh snapshots from every rank; MISMATCH and BLOCKED may use the fresh subset.
void rasClassifyProgress(const struct rasCollComms::comm::rank* ranks, int nRanks, bool completeRankSet,
                         uint64_t thresholdSec, struct rasProgressClassification* out);

#endif // !NCCL_RAS_CLIENT

#endif // !NCCL_RAS_INTERNAL_H_
