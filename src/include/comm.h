/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_COMM_H_
#define NCCL_COMM_H_

// #include "transport.h"
#include "p2p.h"
#include "collectives.h"
#include "nccl_tuner.h"
#include "proxy.h"
#include "strongstream.h"
#include "nccl_net.h"
#include "register.h"
#include "graph.h"
#include "profiler.h"
#include "progress_monitor.h"
#include "allocator.h"
#include "dev_runtime.h"
#include "sym_kernels.h"
#include "ce_coll.h"
#include "rma/rma.h"
#include "argcheck.h"
#include "mem_manager.h"
#include "tuning.h"
#include "enqueue/raw_task.h"
#include "enqueue/task_pretuning.h"
#include "enqueue/task_classify.h"
#include "enqueue/task_posttuning.h"
#include "enqueue/mgmt_task_enq.h"

#if defined(NCCL_OS_WINDOWS)
#include "gin/gin_host_win_stub.h"
#endif

#if CUDART_VERSION < 9000
struct cudaLaunchParams {
  void* func;
  dim3 gridDim;
  dim3 blockDim;
  void** args;
  size_t sharedMem;
  cudaStream_t stream;
};
#endif

#define CACHE_LINE_SIZE 128
#define MEM_ALIGN 4096
#define CUDA_IPC_MIN 2097152UL

// Channels / LL tuning
#define NCCL_LL_THREAD_THRESHOLD 8
#define NCCL_LL128_THREAD_THRESHOLD 8
#define NCCL_SIMPLE_THREAD_THRESHOLD 64

struct ncclSendMem {
  union {
    struct {
      uint64_t head;
      char pad1[CACHE_LINE_SIZE - sizeof(uint64_t)];
      void* ptrExchange;
      uint64_t redOpArgExchange[2];
      char pad2[CACHE_LINE_SIZE - sizeof(void*) - 2 * sizeof(uint64_t)];
      int offsFifo[NCCL_STEPS];
    };
    char pad3[MEM_ALIGN];
  };
};

struct ncclRecvMem {
  union {
    struct {
      uint64_t tail;
      char pad1[CACHE_LINE_SIZE - sizeof(uint64_t)];
      struct ncclConnFifo connFifo[NCCL_STEPS];
      int flush; // For GDRCopy-based flush
    };
    char pad4[MEM_ALIGN];
  };
};

enum helperThreadState {
  ThreadStart,
  ThreadStop
};

struct ncclUserRedOp {
  int freeNext; // -1=allocated, otherwise index of next free entry in array
  ncclDataType_t datatype;
  ncclDevRedOpFull opFull;
};

struct ncclNodeRanks {
  int localRanks;
  int* localRankToRank;
};

struct cliqueInfo {
  int id;
  int size;
  int* ranks;
};

struct ncclDestructor {
  struct ncclDestructor* next;
  void* obj;
  struct ncclComm* comm;
  ncclResult_t (*fn)(struct ncclDestructor* me);
};

struct ncclCommCallback {
  struct ncclCommCallback* next;
  ncclResult_t (*fn)(struct ncclComm* comm, struct ncclCommCallback* cb);
};
// Host callback queued for the scheduler thread. fn may free args.
// ncclSchedPollCallbacks frees the callback after fn returns.
struct ncclSchedCallback {
  struct ncclSchedCallback* next;
  ncclResult_t (*fn)(struct ncclComm* comm, void* args);
  void* args;
};
struct ncclCommEventCallback {
  struct ncclCommEventCallback* next;
  cudaEvent_t event;
  ncclResult_t (*fn)(struct ncclComm* comm, struct ncclCommEventCallback* cb);
};

struct ncclUncapturedStreamPoolNode {
  cudaStream_t stream;
  struct ncclUncapturedStreamPoolNode* next;
};

struct ncclUncapturedStreamPool {
  struct ncclUncapturedStreamPoolNode* head;
};

ncclResult_t ncclUncapturedStreamPoolAcquire(struct ncclUncapturedStreamPool* pool, cudaStream_t* stream);
ncclResult_t ncclUncapturedStreamPoolDestroy(struct ncclUncapturedStreamPool* pool);

struct ncclSharedResources {
  int refCount;
  struct ncclComm* owner; /* comm which creates this shared res. */
  struct ncclChannelPeer* peers[MAXCHANNELS];
  struct ncclDevChannelPeer* devPeers[MAXCHANNELS];
  /* devPeers[c < devPeersSlabChannels] are slices of devPeersSlab */
  struct ncclDevChannelPeer* devPeersSlab;
  int devPeersSlabChannels;
  /* P2P operation counter, one per channel */
  uint64_t p2pOpCount[MAXCHANNELS];
  /* Collective operation counter */
  uint64_t collOpCount;
  int tpNRanks;
  int tpNLocalRanks;
  int tpNChannels;
  int tpP2pNChannels;
  int tpP2pChunkSize;
  uint64_t magic;

  // top parent rank to localRank translation table
  int* tpRankToLocalRank;
  // Internal streams
  struct ncclStrongStream deviceStream, hostStream;
  int persistentRefs;
  cudaEvent_t launchEvent, scratchEvent;
  struct ncclUncapturedStreamPool uncapturedStreamPool;

  /* proxy related shared res */
  struct ncclProxyState* proxyState;
};

struct ncclChannel {
  struct ncclChannelPeer** peers;
  struct ncclDevChannelPeer** devPeers;
  /* devPeer pointer array used for host side access */
  struct ncclDevChannelPeer** devPeersHostPtr;
  struct ncclRing ring;
  int* devRingUserRanks;
  struct ncclTree tree;

  struct ncclTree collnetChain;
  struct ncclDirect collnetDirect;

  struct ncclNvls nvls;

  int id; // index of this channel
  uint32_t workFifoProduced; // +1 successor of last used work fifo byte

  /* comm split sharable resources */
  struct ncclChannelPeer* collnetPeers;
  struct ncclDevChannelPeer* collnetDevPeers;
  struct ncclChannelPeer* nvlsPeers;
  struct ncclDevChannelPeer* nvlsDevPeers;
};

struct ncclWorkBatchList {
  struct ncclWorkBatchList* next;
  struct ncclDevWorkBatch batch;
};
struct alignas(16) ncclWorkList {
  struct ncclWorkList* next;
  enum ncclDevWorkType workType;
  int size; // Size of struct following this node
  // ncclDevWorkColl, ncclDevWorkColLReg, ncclDevWorkP2p[]...
};

struct ncclCollnetHandleList {
  struct ncclCollnetHandleList* next;
  void* collnetHandle;
  size_t size;
  const void* buffer;
  struct ncclProxyConnector* proxyconn;
};

struct ncclTaskColl {
  struct ncclTaskColl* next;
  ncclFunc_t func;
  void const* sendbuff;
  void* recvbuff;
  size_t count;
  int root;
  ncclDataType_t datatype;
  ncclRedOp_t opHost;
  struct ncclDevRedOpFull opDev;
  int chunkSteps, sliceSteps;
  int minChunkPayloadBytes;
  int chunkSizeBytes;
  // Computed later:
  size_t trafficBytes;
  int32_t nMaxChannels:8;
  int32_t nWarps:8;
  int32_t algorithm:8, protocol:8;
  uint32_t isCollnet:1, isNvls:1, isSymLast:1;
  uint32_t devFuncId:29;
  int regBufType;
  bool nvlsTmaScatter;
  cudaEvent_t launchCompletionEvent;
  // number of elements in planner->ipcMemQueue associated with this collective
  int nCleanupQueueElts;

  struct ncclDevrWindow* sendWin;
  struct ncclDevrWindow* recvWin;
  int ceMethodId; // Selected CE method; Auto defers legacy UC/MC selection.
  ncclHierCeCopyModes hierCeCopy;
  ncclSymRegType_t winRegType;
  void* sendMhandle;
  void* recvMhandle;
  void** sendNetHandles;
  void** recvNetHandles;
  void** srecvNetHandles;
  // index for IPC record lookup
  uintptr_t sendbuffOffset;
  uintptr_t recvbuffOffset;
  uintptr_t* sendbuffRmtAddrs;
  uintptr_t* recvbuffRmtAddrs;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef apiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
  // Inclusive channel range this task ran on; mirrors devWork->channelLo/Hi.
  uint8_t channelLo;
  uint8_t channelHi;

  // Per-collective config related members
  bool aggIsolate; // Whether task needs to be isolated from aggregation because of config options.
                   // Config options related to resource and algorithm usually need the isolation.
  int minCTAs;
  int maxCTAs;
  int nvlsCTAs;
  int cgaClusterSize;
  // Resolved algorithm selection, captured at append time for the same reason.
  ncclTuningMask algMask; // set bit == algorithm allowed by the filter; 0 == automatic (no filter)
  int forceAlgSelection; // 1 (default) == error on unsatisfiable selection; 0 == fall back to automatic
  int CTAPolicy;  // resolved effective CTAPolicy for this task
  // Per-call profiler annotation (0 == untagged), resolved at task-append time and
  // delivered verbatim to profiler plugins.
  uint64_t profilerTag;
};

struct ncclTaskBcast {
  struct ncclTaskBcast* next;
  ncclFunc_t func;
  void* recvbuff;
  const void* sendbuff;
  size_t count;
  ncclDataType_t datatype;
  int root;
  int ringDepth;

  // what computes after...
  int32_t algorithm:8, protocol:8;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef apiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
  uint64_t profilerTag; // Per-call profiler annotation (0 == untagged)
};

struct ncclTaskP2p {
  struct ncclTaskP2p* next;
  ncclFunc_t func;
  ncclFunc_t collAPI;
  void* buff;
  size_t count;
  ncclDataType_t datatype;
  int root;
  size_t bytes;
  bool allowUB;
  int maxCTAs;
  int collOpCount; // Zero for explicit P2P; otherwise identifies the originating collective.
  cudaEvent_t launchCompletionEvent;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef apiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
  uint64_t profilerTag; // Per-call profiler annotation (0 == untagged)
  // Per-direction channels used by this task; read by the profiler to emit and
  // advertise KernelCh per direction (StartTaskEvents / PostPlanWork).
  uint64_t channelMask;
  // Shared by both tasks of an addP2pToPlan() pair; 0 = unassigned.
  uint16_t p2pPairId;
};

struct ncclTaskRma {
  struct ncclTaskRma* next;
  ncclFunc_t func;
  int ctx;
  size_t count;
  ncclDataType_t datatype;
  size_t bytes;

  void const* srcBuff;
  size_t srcWinOffset;
  struct ncclDevrWindow* srcWinHost;

  int peer;
  size_t peerWinOffset;
  struct ncclDevrWindow* peerWinHost;

  // Signal operations
  ncclSignalMode_t signalMode;
  int signalIdx;

  // WaitSignal operations
  int* peers;
  int* nsignals;
  int* signalIdxs;
  int npeers;

  // Profiler plugin
  int eActivationMask;
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef apiEventHandle;
  struct ncclProfilerEventRef eventHandle;
  uint8_t nChannels;
};

struct ncclKernelPlan {
  // A kernel plan is also a callback that reclaims itself. Hence this must
  // be the first member.
  struct ncclCommCallback reclaimer;

  struct ncclComm* comm;
  struct ncclKernelPlan* next;

  bool persistent; // aka captured in a graph
  bool isHostCbEnq;
  bool isSymColl;
  bool isCeColl;
  bool isRma;
  enum ncclDevWorkStorageType workStorageType;
  bool kernelSpecialized;
  int kernelDynSmem; // only for symmetric kernels
  void* kernelFn;
  union {
    struct ncclDevKernelArgs* kernelArgs;
    void* kernelSymArgs;
    struct ncclCeCollArgs* ceCollArgs;
    struct ncclRmaArgs* rmaArgs;
  };
  size_t kernelArgsSize;
  uint64_t channelMask; // bitset of which channels are present
  bool hasProxyOps; // does any channel have a non-empty proxyOpQueue
  // Any task with ncclProfileKernelCh; gates the captured host callback.
  bool hasProfilerOps;
  // Source of ncclTaskP2p::p2pPairId; incremented per addP2pToPlan() call.
  uint16_t p2pPairCounter;
  int threadPerBlock;
  int cgaClusterSize;  // per-launch CGA cluster size; defaults to comm->config.cgaClusterSize
  cudaEvent_t launchCompletionEvent;

  int collOpCount; // Number of collectives in this plan.
  int nWorkBatches; // Number of work batches.
  int nTasksBcast; // Number of bcast tasks in this plan.
  size_t workBytes; // Sum size of all work (in the fifo) in bytes.
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> workQueue;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next> cleanupQueue;
  void* workBufPersistent;

  struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> p2pTaskQueue;
  struct ncclIntruQueue<struct ncclTaskBcast, &ncclTaskBcast::next> bcastTaskQueue;
  struct ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next> rmaTaskQueueProxy;
  struct ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next> rmaTaskQueueCe;
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collTaskQueue;
  struct ncclIntruQueue<struct ncclProxyOp, &ncclProxyOp::enqNext> proxyOpQueue;

  // Profiler plugin
  struct ncclProfilerEventRef groupApiEventHandle;
  struct ncclProfilerEventRef kernelLaunchEventHandle;
  struct ncclProfilerEventRef groupEventHandle;
};

////////////////////////////////////////////////////////////////////////////////
// Roughly sorts ncclTaskColl's by their size descending. This structure is
// self-referential, meaning that pointers it contains internally may point
// into the structure itself. This means that it is NOT memcpy-moveable:

struct ncclTaskCollSorter {
  static constexpr int UnitLog2 = 10; // 1K
  static constexpr size_t UnitSize = 1 << UnitLog2;
  static constexpr int MaxLog2 = 30; // 1GB
  static constexpr size_t MaxSize = 1ull << MaxLog2;
  // Number of bins between powers of 2. For 4 bins, the worst case out-of-order
  // relative magnitude is (5/4)-1 = 25%
  static constexpr int BitsPerPow2 = 2;
  static constexpr int BinsPerPow2 = 1 << BitsPerPow2;
  static constexpr int BinCount = 1 + (MaxLog2 - UnitLog2) * BinsPerPow2;

  struct ncclTaskColl* head;
  struct ncclTaskColl* tail;
  // Least bin such that it and all above are empty.
  int binEdge;
  // Pointer to the pointer to this bin's head node which is either the
  // previous node's `next` field or `head`.
  struct ncclTaskColl** bins[BinCount];
};

inline void ncclTaskCollSorterInsert(struct ncclTaskCollSorter* me, struct ncclTaskColl* x, size_t size) {
  constexpr int UnitLog2 = ncclTaskCollSorter::UnitLog2;
  constexpr size_t MaxSize = ncclTaskCollSorter::MaxSize;
  constexpr int BitsPerPow2 = ncclTaskCollSorter::BitsPerPow2;
  constexpr int BinCount = ncclTaskCollSorter::BinCount;
  // Value is bounded by MaxSize>>UnitLog2 which fits in uint32_t
  int bin = u32fpEncode(static_cast<uint32_t>(std::min(MaxSize, size) >> UnitLog2), BitsPerPow2);
  bin = BinCount - 1 - bin; // descending bin

  if (me->bins[bin] == nullptr) {
    if (me->binEdge <= bin) {
      me->binEdge = bin + 1;
      me->bins[bin] = me->tail ? &me->tail->next : &me->head;
      me->tail = x;
    } else {
      // Find successor non-empty bin after this one.
      int succ = bin + 1;
      while (me->bins[succ] == nullptr) succ++;
      // What was our successor's head's previous is now our head's previous.
      me->bins[bin] = me->bins[succ];
      // The first node we insert is our tail, so that becomes our successor's
      // head's new previous.
      me->bins[succ] = &x->next;
    }
  }
  // Push a new head for this bin.
  x->next = *me->bins[bin];
  *me->bins[bin] = x;
}

inline bool ncclTaskCollSorterEmpty(struct ncclTaskCollSorter* me) {
  return me->head == nullptr;
}

// Reset sorter and return sorted linked list of its coll tasks.
inline struct ncclTaskColl* ncclTaskCollSorterDequeueAll(struct ncclTaskCollSorter* me) {
  struct ncclTaskColl* head = me->head;
  if (head != nullptr) memset(me, 0, sizeof(*me));
  return head;
}

// Restore descending size-bin order, preserving the input order within each bin.
// The sorter must be empty on entry.
inline struct ncclTaskColl* ncclTaskCollSorterStableSort(
    struct ncclTaskCollSorter* me, struct ncclTaskColl* head) {
  struct ncclTaskColl* reversed = nullptr;
  while (head != nullptr) {
    struct ncclTaskColl* next = head->next;
    head->next = reversed;
    reversed = head;
    head = next;
  }
  while (reversed != nullptr) {
    struct ncclTaskColl* next = reversed->next;
    ncclTaskCollSorterInsert(me, reversed, reversed->trafficBytes);
    reversed = next;
  }
  return ncclTaskCollSorterDequeueAll(me);
}


////////////////////////////////////////////////////////////////////////////////

struct ncclCudaStreamList {
  struct ncclCudaStreamList* next;
  cudaStream_t stream;
};

struct ncclKernelPlanner {
  //////////////////////////////////////////////////////////////////////////////
  // State for accumulating tasks between ncclGroupStart/End()
  //////////////////////////////////////////////////////////////////////////////

  struct Peer {
    bool sendSeen, recvSeen;
    struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> sendQueue;
    struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> recvQueue;
    struct ncclIntruQueue<struct ncclTaskBcast, &ncclTaskBcast::next> bcastQueue;
  };
  struct ncclTaskCollSorter collSorter;
  struct Peer* peers /*[nRanks]*/;
  int nTasksColl, nTasksP2p, nTasksBcast, nTasksRma;
  int nTasksP2pSend, nTasksP2pRecv;
  int p2pCollOpCount;
  bool p2pCollNeedsIsolation;
  struct ncclIntruQueue<struct ncclTaskP2p, &ncclTaskP2p::next> p2pCollTaskQueue;
  int nCollConfigLaunchCompletionEvents; // Original event-bearing collective requests in this group.

  struct {
    int minBcastPeer;  /* initialized to INT_MAX */
    int maxBcastPeer;  /* initialized to INT_MIN */
    int BcastPeers;  /* initialized to 0 */
  } bcast_info;

  bool persistent;
  // The list of user streams aggregated over all tasks present.
  struct ncclCudaStreamList* streams;
  // The most recent user stream. Ignored if streams==nullptr
  cudaStream_t streamRecent;
  // The graph capturing all user streams or invalid if none. Thus we restrict the
  // user that all streams must be captured in the same graph or not captured
  // at all. Technically we could probably relax this, but that would mean
  // collecting a different `ncclTasks` per graph and one for non-graph.
  struct ncclCudaGraph capturingGraph;

  //////////////////////////////////////////////////////////////////////////////
  // Lists of tasks to be assembled into plans.
  //////////////////////////////////////////////////////////////////////////////

  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collTaskQueue;
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collCeTaskQueue;
  struct ncclIntruQueue<struct ncclTaskRma, &ncclTaskRma::next>* rmaTaskQueues; // Per-context queue for RMA tasks
  struct ncclIntruQueue<struct ncclTaskColl, &ncclTaskColl::next> collSymTaskQueue;
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> collWorkQueue;
  struct ncclIntruQueue<struct ncclWorkList, &ncclWorkList::next> tmpCollWorkQueue;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next> collCleanupQueue;

  //////////////////////////////////////////////////////////////////////////////
  // State for building current (Work-In-Progress) plan:
  //////////////////////////////////////////////////////////////////////////////

  struct WipPlan {
    struct Channel {
      struct {
        int workBytes; // Sum size of work metadata referenced by this batch.
        int nP2ps; // Number of p2p works in this batch
        int nBcasts; // Number of bcast works in this batch
        int p2pEpoch;
        int p2pRounds[NCCL_MAX_DEV_WORK_P2P_PER_BATCH]; // which rounds are present in this batch.
      } wipBatch; // work-in-progress batch which will be next tail of workBatchQueue
      int nWorkBatchesP2p; // number of p2p batches for this channel.
      int nWorkBatchesBcast; // number of bcast batches for this channel.
      struct ncclIntruQueue<struct ncclWorkBatchList, &ncclWorkBatchList::next> workBatchQueue;
      struct ncclIntruQueue<struct ncclProxyOp, &ncclProxyOp::enqNext> proxyOpQueue;
    } channels[MAXCHANNELS];
  } wipPlan;

  //////////////////////////////////////////////////////////////////////////////
  // State for launching built plans:
  //////////////////////////////////////////////////////////////////////////////

  // List of kernel plans built form tasks.
  struct ncclIntruQueue<struct ncclKernelPlan, &ncclKernelPlan::next> planQueue;
  // First of the unlaunched kernels in `planQueue`
  struct ncclKernelPlan* unlaunchedPlansHead;
};

#define NCCL_MAGIC 0x0280028002800280 // Nickel atomic number is 28.
#define NCCL_COMM_SIMULATION_SKIP 0x01

// Which enqueue path a communicator takes while the rearch path is enabled; decided in
// ncclTaskPrepare.
enum ncclEnqueuePath {
  ncclEnqueuePathRearch = 0,
  ncclEnqueuePathPending, // some process holds several ranks: decided at the first collective
  ncclEnqueuePathLegacy,  // one thread drives several ranks
};

typedef enum ncclGroupTaskType {
  ncclGroupTaskTypeCollective = 0,
  ncclGroupTaskTypeSymRegister = 1,
  ncclGroupTaskTypeRawTask = 2,
  ncclGroupTaskTypeMgmtTask = 3,
  ncclGroupTaskTypeDestroyTask = 4, // comms being destroyed; dropped at group end instead of left
  ncclGroupTaskTypeNum = 5,
} ncclGroupTaskType_t;

struct ncclCommSymTeams;

// NCCL_CHECK_MODE=DEBUG_LOCAL/DEBUG_GLOBAL
// ncclCheckModeDebugLocal : check the input args/pointers locally, it replaces ncclParamCheckPointers()
// ncclCheckModeDebugGlobal : check the input args globally such as symmetric buffer check, etc.
typedef enum ncclCheckMode {
  ncclCheckModeDefault = 0,
  ncclCheckModeDebugLocal = 1,
  ncclCheckModeDebugGlobal = 2,
} ncclCheckMode_t;

struct ncclComm {
  uint64_t startMagic;
  struct ncclMemoryStack memPermanent, memScoped;
  // List of destructors to run when comm is destructed
  struct ncclDestructor* destructorHead;

  struct ncclCudaContext* context;
  struct ncclSharedResources* sharedRes;
  /* map to top parent ranks. */
  int* topParentRanks;
  int* topParentLocalRanks;
  struct ncclChannel channels[MAXCHANNELS];
  /* devPeers and devRingUserRanks of all channels */
  char* channelMetadata;
  int channelMetadataNumChannels;
  struct ncclPeerInfo* peerInfo;
  struct ncclTopoSystem* topo;
  struct ncclProxyConnector* gproxyConn;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next> legacyRegCleanupQueue;
  bool peerInfoValid;
  int minNetCount; // Minimum number of network devices local to a rank
  float minLocalNetBw; // Minimum total network bandwidth local to a GPU
  float minNetBw; // Minimum bw of any network device local to a rank
  int maxDevsPerNic; // Maximum number of physical devices in any merged network device

  ncclNet_t* ncclNet;
  void* netContext;
  void* rmaContext;
  int netPluginIndex;
  int rmaPluginIndex;
  int ncclNetVer;
  ncclNetDeviceType netDeviceType;
  ncclCollNet_t* ncclCollNet;
  void* collNetContext;
  int collNetUBDirect; // All ranks support CUDA application buffers without registration handles
  void* bootstrap;
  bool isGrow; // true if this comm is created via ncclCommGrow
  // Bitmasks for ncclTransportP2pSetup
  uint64_t* connectSend;
  uint64_t* connectRecv;
  struct ncclTopoGraph graphs[NCCL_NUM_ALGORITHMS];
  int maxTreePattern;
  bool initAlgoChannels[NCCL_NUM_ALGORITHMS];
  bool runtimeConn; // if dynamic connection is supported
  bool directMode; // if any process manages more than one local rank
  int cuMemSupport;

  uint64_t magic; // Magic number for all network communication. Not a security key -- only goal is to detect
                  // mismatches.

  uint64_t commHash;
  int rank;    // my rank in the communicator
  int nRanks;  // number of GPUs in communicator
  int cudaDev; // my cuda device index
  int nvmlDev; // my nvml device index
  int compCap; // compute capability of the GPU
  int minCompCap, maxCompCap; // min/max compute capability in the communicator
  int64_t busId;   // my PCI bus ID in int format
  ncclAffinity cpuAffinity; // CPU affinity of the GPU
  int cudaArch; // matches __CUDA_ARCH__ of device
  int maxSharedMemOptin; // cudaDevAttrMaxSharedMemoryPerBlockOptin for cudaDev
  int minDriverVersion; // min CUDA driver version
  bool cuMemGdrSupport;  // global cuMem GDR support

  int cpuArch;   // architecture - As defined in src/include/graph.h, e.g. x86/arm/ppc/mixed
  int cpuVendor; // vendor - As defined in src/include/graph.h

  int node;
  int nNodes;
  int localRank;
  int localRanks;
  int maxLocalRanks;
  int minLocalRanks;
  int* rankToNode;
  int* rankToLocalRank;
  int* localRankToRank;
  // localRanks and localRanktoRank for all nodes
  struct ncclNodeRanks* nodeRanks;
  // MNNVL: Multi-Node NVLink
  int MNNVL; // true when MNNVL is available
  struct cliqueInfo clique; // Our MNNVL clique information
  int cliqueRank; // Our rank within the MNNVL clique
  int contiguousRanksPerHost; // Number contiguous ranks per host. INT_MAX if non-uniform.

  // NVL Domain info
  ncclNvlDomainInfo_v5_t nvlDomainInfo;

  ncclCheckMode_t checkMode;
  bool dmaBufSupport;
  bool ccEnable;

  // Counter for tracking CUDA launches (P2P and collectives included)
  uint64_t opCount;
  // Collective operation counter
  uint64_t collOpCount;

  // Channels for collectives
  int nChannels; // connection nChannels
  int collChannels; // enqueue nChannels
  int nvlsChannels; // enqueue nChannels
  int nvlsTreeMaxChunkSize;

  // all nvls heads stored to check if we can splitShare
  int nvlsHeads[MAXCHANNELS];
  // Channels (per peer) for p2p
  int p2pnChannels;
  int p2pnChannelsPerPeer;
  int p2pSchedGroupSize;
  int p2pMaxPeers;
  // A2A NET peer envelope derived from the P2P channel schedule.
  int p2pA2aMinPeers;
  int p2pA2aMaxPeers;

  // Should this comm allocate LL buffers for network P2P connections?
  bool allocP2pNetLLBuffers;

  // Buffer sizes
  int buffSizes[NCCL_NUM_PROTOCOLS];
  int p2pChunkSize;
  int nvlsChunkSize;
  int nvlsTmaScatterTileBytes;

  // Cross-clique P2P: when true, use global rank for IPC buffer indexing
  bool p2pCrossClique;
  // NVL Domain size: number of ranks in the same NVLink domain (same clusterUuid)
  int nvlDomainSize;

  // Tuner values
  struct ncclTuningContext_t tuningContext;
  ncclTuningMask defaultAlgoMask; // NCCL_TUNING_MASK_ALL minus NVLS ids disabled by nvlsHostMode

  /* This attribute can indicate the states of communicators and return code of
   * asynchronous NCCL operations. */
  ncclResult_t asyncResult;

  // Flag to ask NCCL kernels to abort
  uint32_t* abortFlag;
  uint32_t* abortFlagDev;
  int* abortFlagRefCount;
  uint32_t* childAbortFlag;
  uint32_t* childAbortFlagDev;
  uint32_t destroyFlag;
  uint32_t revokedFlag;

  // Device side of the communicator (for cudaFree's)
  struct ncclKernelComm* devComm; // actually = &ncclKernelCommAndChannels::comm

  uint32_t workArgsBytes; // max size of kernel args
  uint32_t workFifoBytes; // size of workFifoBuf, power of 2
  void* workFifoBuf;
  void* workFifoBufDev;
  void* workFifoBufGdrHandle;

  // Monotonic number of bytes (mod 1<<32) sent to fifo.
  uint32_t workFifoProduced;
  uint32_t workFifoProducedLastRecorded;
  uint32_t workFifoConsumed;

  // Intra-process sync
  struct ncclComm* intraComm0; // leader of intra-process comms (self possible)
  struct ncclComm* intraNext; // next of intra-process comms, intraComm0 is head
  int intraRank;
  int intraRanks;
  enum ncclEnqueuePath enqueuePath;
  uint32_t intraBarrierPhase;
  char intraPad1[64 - sizeof(uint64_t)];
  uint64_t intraBarrierCounter; // only used if this is intraComm0
  char intraPad2[64 - sizeof(uint64_t)];
  uint64_t intraBarrierGate; // only used if this is intraComm0

  struct ncclProxyState* proxyState;
  int proxyRefCountOld; /* store proxy post-atomic-sub refcount */
  // Whether this communicator uses collNet
  bool isOneRPN;
  uint8_t collNetSupportMatrix[4 /*sum,prod,max,min*/][ncclNumTypes];
  int* collNetHeads;
  int collNetHeadsNum;
  int collNetChainSupport;
  // Node-major rank order with transport heads first on each node.
  int* denseToUserRank;
  /* sharable collNet proxy progress resource. */
  struct ncclCollNetSharedRes* collNetSharedRes;

  // NVLink SHARP (NVLS) support
  int nvlsSupport; // NVLS multicast capability, including device runtime use. NCCL_NVLS_ENABLE can override.
  int nvlsRegSupport; // host NVLS user-buffer registration supported
  /* sharable NVLS resource. */
  struct ncclNvlsSharedRes* nvlsResources;

  // pools backed by comm->memPermanent
  struct ncclMemoryPool memPool_ncclTaskBcast;
  struct ncclMemoryPool memPool_ncclTaskColl;
  struct ncclMemoryPool memPool_ncclTaskP2p;
  struct ncclMemoryPool memPool_ncclTaskRma;
  struct ncclMemoryPool memPool_ncclRawTask;
  struct ncclMemoryPool memPool_ncclProxyOp;
  struct ncclMemoryPool memPool_ncclKernelPlan;

  // Next comm in this thread's active ncclGroup[Start|End](). Holds "0x1" when
  // this comm is not yet in a group.
  struct ncclComm* groupNext[ncclGroupTaskTypeNum];
  // Subset of those in groupNext list. Holds 0x1 if not needing preconnect.
  struct ncclComm* preconnectNext;
  int localPersistentRefs; // number of persistent plan-lists capturing this comm
  int captureRef; // number of captured CE and RMA launches referencing this comm
  struct P2pSchedulePair {
    int sendRank;
    int recvRank;
  }* p2pSchedule;

  struct ncclKernelPlanner planner;
  struct ncclRawTaskQueue rawTaskQueue;
  struct ncclClassifiedTaskQueues classifiedTaskQueues;
  // Queue of management tasks (comm init/destroy/finalize/etc.) enqueued for this
  // comm during a ncclGroup[Start|End]() scope.
  struct ncclIntruQueue<struct ncclAsyncJob, &ncclAsyncJob::next> mgmtTaskQueue;
  bool simulationMode;
  void* ringTasks; // An array of nRanks pointers used in ring sorting rooted collectives (bcast)

  cudaMemPool_t memPool;
  // Queue of events and associated callbacks for cleaning up asynchronous work.
  // Using this is preferable to using CUDA host callbacks because host callbacks
  // won't allow the work following the callback to run until the callback completes,
  // which comes at expense to perf.
  struct ncclIntruQueue<struct ncclCommEventCallback, &ncclCommEventCallback::next> eventCallbackQueue;

  // user-created reduction ops
  int userRedOpCapacity, userRedOpFreeHead;
  ncclUserRedOp* userRedOps;

  // Queue of things for the main thread to do
  int reclaimSteps;
  struct ncclIntruQueueMpsc<struct ncclCommCallback, &ncclCommCallback::next> callbackQueue;
  // Captured descriptors reclaimed by ncclSchedPollCallbacks.
  // The CUDA graph destructor only enqueues the callback.
  struct ncclIntruQueueMpsc<struct ncclSchedCallback, &ncclSchedCallback::next> schedCallbackQueue;

  ncclConfig_t config;
  // initState is to more conveniently reclaim resources when errors happen.
  ncclResult_t initState;
  // flag to indicate if ncclCommFinalize() is called
  bool finalizeCalled;
  // shared structures for finalization
  int finalizeRankCnt;
  // group job to support multi-thread FT
  struct ncclGroupJob* groupJob;

  // Flag indicating if this communicator shares resources with parent or children
  bool shareResources;

  // Tuning plugin
  int tunerPluginLoaded;
  int tunerOobCapable; // The tuner plugin implements an API version that receives OOB collectives
  ncclTuner_t* tuner;
  void* tunerContext;
  // OOB collectives offered to the tuner plugin, on a bootstrap state private to the tuner.
  struct ncclTunerOobContext* tunerOob;
  // Sticky abort flag of the tuner OOB state: set on comm abort/revoke and before tuner finalize, never reset.
  uint32_t tunerOobAbortFlag;

  // Profiler plugin
  void* profilerContext;
  // Host-side collective sequence counters maintained by profiler support and
  // also used by RAS; they are independent of GPU completed-work counters.
  uint64_t seqNumber[NCCL_NUM_FUNCTIONS];
  struct ncclProfilerCommState profiler;

  // RAS GPU-resident counters support
  // Host mirror published under ncclCommsMutex after a successful, within-budget sample.
  struct ncclProgressCountersBlock* hostCountersBlock;
  // Sticky mask of slots with work not covered by the generic-kernel counters.
  static_assert(NCCL_NUM_PROGRESS_COUNTERS <= 32, "Uninstrumented-slot mask is too small");
  uint32_t rasCounterUninstrumentedSlotMask;
  // Sticky mask of slots whose seqNumber omits graph replays.
  static_assert(NCCL_NUM_FUNCTIONS <= 32, "Host-count graph-unsafe mask is too small");
  uint32_t rasHostCountGraphUnsafeMask;
  // The sampler writes the following three fields and the RAS gather reads them, both under ncclCommsMutex.
  // Start of each slot's current no-progress episode; zero if none.
  uint64_t rasCounterNoProgressSinceNs[NCCL_NUM_PROGRESS_COUNTERS];
  // When each legacy slot's completed count was first observed at its current value; zero if never.
  uint64_t rasCounterCompletedChangedNs[NCCL_NUM_FUNCTIONS];
  // Start of the published sample's read window, so freshness includes read time; zero before the first sample.
  uint64_t rasCounterLastRefreshNs;
  ncclCounterMonitorState rasCounterMonitorState;
  uint64_t rasCounterMonitorStartNs; // Successful setup; bounds first-sample waiting.
  struct ncclGpuProgressCounterMonitor* progressCounterMonitor;
  struct ncclProgressCountersBlock* mappedCountersBlock;
  // Intrusive link in the per-device progress-counter registration list.
  struct ncclComm* nextProgressRegistration;

  // RMA state
  struct ncclRmaState rmaState;
  struct ncclIntruQueue<struct ncclRmaCeInitTask, &ncclRmaCeInitTask::next> rmaCeInitTaskQueue;

  // GIN state
  struct ncclGinState ginState;

  // Debug check
  struct ncclIntruQueue<struct ncclArgsInfo, &ncclArgsInfo::next> argsInfoQueue;

  // CE Collective
  struct ncclCeColl ceColl;
  struct ncclIntruQueue<struct ncclCeInitTask, &ncclCeInitTask::next> ceInitTaskQueue;

  // buffer registration cache
  struct ncclRegCache regCache;
  int isAllNvlink;
  bool isAllDirectP2p; // Subject to NCCL_P2P_LEVEL (for local ranks only).
  bool isAllCudaP2p; // Raw CUDA capability (for local ranks only).
  bool isAllDirectNvlink; // All GPUs are directly connected to each other through NVLink.
  int symmetricSupport;
  int gpuCftSupport;
  bool gpuCftMulticastSupport;
  bool gpuCftCountedSupport;
  bool useNetPXN;
  bool useGdr;
  bool hasMloPart; // if mlopart is used
  bool hasMultiRankNvml; // if multiple ranks are using the NVML device
  ncclGinConnectionType_t globalGinSupport;
  bool globalRmaProxySupport;
  bool hostRmaSupport;

  int rmaBaseStride;      // determined by NIC
  uint32_t rmaBaseStride_rcp32; // idivRcp32(rmaBaseStride) for idivFast32 on the proxy hot path
  int rmaUserCtxStride;   // determined by NVLD/user environment variable

  int childCount;

  struct ncclDevrState devrState; // The symmetric runtime state
  struct ncclSymkState symkState; // The symmetric kernels state (built on previous)

  struct ncclMemManager* memManager;  // Memory manager
  struct ncclIntruQueue<struct ncclMemManagerTask, &ncclMemManagerTask::next> suspendTaskQueue;
  struct ncclIntruQueue<struct ncclMemManagerTask, &ncclMemManagerTask::next> resumeTaskQueue;

  uint64_t endMagic;
};

int64_t ncclParamEnqueueRearchEnable();

// A communicator with several ranks driven by one thread takes the legacy enqueue path: the
// rearch group end spawns a thread per rank of the clique, which costs far more than the launch.
inline bool ncclCommEnqueueRearch(const struct ncclComm* comm) {
  return ncclParamEnqueueRearchEnable() && comm->enqueuePath != ncclEnqueuePathLegacy;
}

inline bool ncclNvlsTransportEnabled(const struct ncclComm* comm) {
  return comm->nvlsSupport && !(comm->config.nvlsHostMode & ncclNvlsHostModeDisableTransport);
}

inline bool ncclNvlsSymmetricMultimemEnabled(const struct ncclComm* comm) {
  return comm->nvlsSupport && !(comm->config.nvlsHostMode & ncclNvlsHostModeDisableSymmetricMultimem);
}

inline ncclTuningMask ncclCommDefaultAlgoMask(const struct ncclComm* comm) {
  return comm->defaultAlgoMask != 0 ? comm->defaultAlgoMask : NCCL_TUNING_MASK_ALL;
}

static_assert(offsetof(struct ncclComm, startMagic) == 0, "startMagic must be the first field of ncclComm");
static_assert(offsetof(struct ncclComm, endMagic) == sizeof(struct ncclComm) - sizeof(uint64_t),
              "endMagic must be the last field of ncclComm");

enum ncclLaunchMode {
  ncclLaunchModeInvalid = 0,
  ncclLaunchModeParallel,
  ncclLaunchModeGroup
};
extern enum ncclLaunchMode ncclParamLaunchMode;

void ncclCommPushFree(struct ncclComm* comm, void* buf);
void ncclCommPushCudaFree(struct ncclComm* comm, void* buf);
void ncclCommPushCudaHostFree(struct ncclComm* comm, void* buf);
void ncclCommPushCudaGdrFree(struct ncclComm* comm, void* handle);

inline ncclResult_t ncclCommPollCallbacks(struct ncclComm* comm, bool waitSome) {
  ncclResult_t result = ncclSuccess;
  struct ncclCommCallback* cb = ncclIntruQueueMpscDequeueAll(&comm->callbackQueue, waitSome);
  while (cb != nullptr) {
    struct ncclCommCallback* next = cb->next;
    ncclResult_t res1 = cb->fn(comm, cb); // may reclaim memory of cb
    if (res1 != ncclSuccess) result = res1;
    cb = next;
  }
  NCCLCHECK(result);
  return ncclSuccess;
}

inline int ncclCommNMaxChannels(struct ncclComm* comm, int isCollNet, int isNvls) {
  if (isCollNet && isNvls) return std::min(comm->nChannels, comm->nvlsChannels);
  if (isCollNet /* &&!isNvls */) return comm->nChannels;
  if (/* !isCollNet&& */ isNvls) return comm->nvlsChannels;
  /*if ( !isCollNet&& !isNvls)*/ return comm->nChannels;
}

inline ncclResult_t ncclCommPollEventCallbacks(struct ncclComm* comm, bool waitSome) {
  ncclResult_t result = ncclSuccess;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  while (true) {
    struct ncclCommEventCallback* cb = ncclIntruQueueHead(&comm->eventCallbackQueue);
    if (cb == nullptr) break;
    cudaError_t ok;
    if (waitSome) {
      ok = cudaEventSynchronize(cb->event);
      waitSome = false;
    } else {
      ok = cudaEventQuery(cb->event);
      if (ok == cudaErrorNotReady) break;
    }
    ncclIntruQueueDequeue(&comm->eventCallbackQueue);
    if (ok == cudaSuccess) {
      NCCLCHECKGOTO(cb->fn(comm, cb), result, finish);
    } else {
      CUDACHECKGOTO(ok, result, finish);
    }
  }
finish:
  CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  return ncclSuccess;
}

inline void ncclCommIntraBarrierIn(struct ncclComm* comm, uint32_t x) {
  int phase = comm->intraBarrierPhase;
  if (comm->intraRanks == 1) {
    // Release everyone (just me).
    comm->intraBarrierGate = (uint64_t(x) << 32) | (phase ^ 1);
  } else {
    struct ncclComm* comm0 = comm->intraComm0;
    uint64_t count =
      COMPILER_ATOMIC_ADD_FETCH(&comm0->intraBarrierCounter, (uint64_t(x) << 32) + 1, std::memory_order_release);
    if (uint32_t(count) == uint32_t(comm->intraRanks)) {
      // Reset.
      COMPILER_ATOMIC_STORE(&comm0->intraBarrierCounter, 0ULL, std::memory_order_relaxed);
      // Release everyone.
      COMPILER_ATOMIC_STORE(&comm0->intraBarrierGate, (count >> 32 << 32) | (phase ^ 1), std::memory_order_release);
    }
  }
}

// returns sum of x values contributed to ncclCommIntraBarrierIn(comm, x)
inline uint32_t ncclCommIntraBarrierOut(struct ncclComm* comm) {
  struct ncclComm* comm0 = comm->intraComm0;
  comm->intraBarrierPhase ^= 1;
  uint32_t phase = comm->intraBarrierPhase;
  uint64_t gate = COMPILER_ATOMIC_LOAD(&comm0->intraBarrierGate, std::memory_order_relaxed);
  if ((gate & 1) != phase) {
    uint64_t t0 = clockNano();
    do {
      // Spin vigorously for first 5us.
      if (clockNano() - t0 >= 5 * 1000) std::this_thread::yield();
      gate = COMPILER_ATOMIC_LOAD(&comm0->intraBarrierGate, std::memory_order_relaxed);
    } while ((gate & 1) != phase);
  }
  if (comm->intraRanks != 1) std::atomic_thread_fence(std::memory_order_acquire);
  return gate >> 32;
}

// Scrambles the bits of non-builtin values of ncclRedOp_t according to the
// communicator memory address. Used to catch bugs so that integer handles
// associated with this communicator won't collide with handles of other
// communicatrs. This function is its own inverse.
static inline ncclRedOp_t ncclUserRedOpMangle(ncclComm* comm, ncclRedOp_t op) {
  // Preserve the built-in values.
  if (int(op) < int(ncclNumOps)) return op;
  uint64_t h = reinterpret_cast<uint64_t>(comm);
  h ^= h >> 32;
  h *= 0x9e3779b97f4a7c13u; // Knuth's 64-bit magical hash constant
  h >>= 32; // h is now an excellent 32-bit hash of the comm pointer
  h &= int(ncclMaxRedOp); // ncclMaxRedOp is a power of 2 minus 1
  int op1 = int(h) ^ int(op);
  // Since builtin values are preserved, we also have to preserve their preimage.
  return op1 < int(ncclNumOps) ? op : ncclRedOp_t(op1);
}

ncclResult_t ncclCommEnsureReady(ncclComm_t comm);
ncclResult_t ncclCommSetAsyncError(ncclComm_t comm, ncclResult_t nextState);
ncclResult_t ncclComputeBuffSizes(struct ncclComm* comm);
ncclResult_t ncclParseCommConfig(ncclComm_t comm, ncclConfig_t* config);

// Process-wide NCCL_CTA_POLICY env override, or NCCL_CONFIG_UNDEF_INT when unset/invalid.
int ncclGetEnvCtaPolicy();

#endif
