/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_RUNTIME_H_
#define NCCL_DEVICE_RUNTIME_H_
#include "nccl.h"
#include "nccl_device.h"
#include "nccl_common.h"
#include "allocator.h"
#include "bitops.h"
#include "utils.h"
#include "multicast.h"

////////////////////////////////////////////////////////////////////////////////
// ncclDevr[_]: runtime implements for symmetric API.

constexpr size_t ncclCftCountedMaxSize = size_t(256ULL << 30);

struct ncclDevrMemory;

// No public NCCL_WIN_REGISTER_* flag means all capabilities. Specifying one or more
// registration flags selects only those capabilities. Add future public flags here.
enum ncclDevrRegisterCapability {
  ncclDevrRegisterGin = 1 << 0,
  ncclDevrRegisterLsa = 1 << 1,
  ncclDevrRegisterCft = 1 << 2,
  ncclDevrRegisterRma = 1 << 3,
  ncclDevrRegisterAll = ncclDevrRegisterGin | ncclDevrRegisterLsa | ncclDevrRegisterCft | ncclDevrRegisterRma,
};

bool ncclDevrWinRegEnabled(int winFlags, enum ncclDevrRegisterCapability capability);

struct ncclDevrWindow {
  struct ncclDevrMemory* memory;
  void* userPtr;
  size_t size;
  size_t bigOffset; // Offset in big VA space.
  int winFlags;
  void* localRegHandle;
  struct ncclWindow_vidmem* vidmem; // key for intrusive map
  struct ncclDevrWindow* next; // next for intrusive map
  struct ncclComm* comm; // comm for intrusive map window <> comm look up
};
struct ncclDevrWindowSorted;
struct ncclDevrTeam;

struct ncclDevrRegTask {
  struct ncclDevrRegTask* next;
  void* userPtr;
  size_t userSize;
  int winFlags;
  ncclWindow_t* outWinDev;
};

struct ncclDevrCommCreateTask {
  struct ncclDevrCommCreateTask* next;
  struct ncclDevCommRequirements* reqs;
  struct ncclDevComm* outDevComm;
  uint32_t deviceCodeVersion;
  bool isInternal;
};

struct ncclDevrStateCftUc {
  ncclCftLeId baseId;
};

struct ncclDevrState {
  // A complete set of LSA ranks (with pointer access via CUDA P2P), in ascending communicator-rank order.
  // This is the local node normally, the MNNVL clique when MNNVL is active, and the full NVLink fabric domain when
  // cross-clique P2P is enabled.
  int lsaDomainSelf;
  int lsaDomainSize;
  int* lsaDomainRankList;

  // Like lsaDomainSelf/lsaDomainSize except the team ranks must be consecutive in the world
  // and all the lsa teams within a communicator have the same number of ranks. If any condition is
  // false then the lsa team is just the singleton of self.
  int lsaTeamSelf;
  int lsaTeamSize;
  int* lsaTeamRankList; // Part of lsaDomainRankList -- watch out when free()ing!
  int nLsaTeams;

  int cftSelf;
  int cftSize;
  int cftMcSelf;
  int cftMcSize;
  struct ncclDevrStateCftUc le[2]; // 0: UC LE ID base, 1: Counted UC LE ID base (rank_i le = base + i)

  int* lsaPeerDelta4GDev;

  size_t granularity; // cuMemGetAllocationGranularity
  bool ginEnabled;
  bool rmaProxyEnabled;
  struct ncclDevrMemory* memHead;
  uint64_t nextRegistryId; // next value for ncclDevrMemory::registryId
  struct ncclDevrWindowSorted* winSorted;
  int winSortedCapacity, winSortedCount;
  struct ncclDevrTeam* teamHead;
  size_t bigSize; // size of our big logical space (128GB?)
  // bigSize slice of the NVLS transport's MC group, for a multimem team over exactly the comm's
  // local ranks. Empty on a comm that reuses a parent's NVLS resources instead of building the group.
  struct ncclMcPartition nvlsMcPartition;
  struct ncclSpace bigSpace; // allocates our big VA space.
  void* lsaFlatBase; // base ptr for all LSA-domain ranks' big VAs: size = lsaDomainSize*bigSize
  struct ncclShadowPool shadows;
  struct ncclDevCommWindowTable* windowTable;

  struct ncclIntruQueue<struct ncclDevrRegTask, &ncclDevrRegTask::next> regTaskQueue;
  struct ncclIntruQueue<struct ncclDevrCommCreateTask, &ncclDevrCommCreateTask::next> commCreateTaskQueue;

  struct ncclDevErrorQueue* errorQueue; // mapped host memory
  struct ncclDevAsyncError* asyncError; // device memory
};

struct ncclGinBackendState;

struct ncclDevCommCompat {
  int minVersion, maxVersion;
  ncclResult_t (*commPropertiesFilter)(ncclComm_t comm, struct ncclCommProperties* props);
  ncclResult_t (*devCommRequirementsFilter)(ncclComm_t comm, ncclDevCommRequirements_t* reqs);
  ncclResult_t (*devCommCopyNewToOld)(ncclComm_t comm, void* oldDevComm, struct ncclDevComm const* newDevComm);
  ncclResult_t (*devCommCopyOldToNew)(ncclComm_t comm, struct ncclDevComm* newDevComm, void const* oldDevComm);
  ncclResult_t (*ginSignalsPerBarrier)(ncclComm_t comm, struct ncclGinBackendState const* backend, int nRanks,
                                       int* outSlots);
};

// ginSignalsPerBarrier implementations. Device code before 2.32.4 strides by the team size; from 2.32.4 on it
// strides by ncclGinBarrierSlots() of the selected backend's barrier preference.
ncclResult_t ncclDevCommGinSignalsPerBarrier_v22902(ncclComm_t comm, struct ncclGinBackendState const* backend,
                                                    int nRanks, int* outSlots);
ncclResult_t ncclDevCommGinSignalsPerBarrier_v23204(ncclComm_t comm, struct ncclGinBackendState const* backend,
                                                    int nRanks, int* outSlots);

// Consumes and prints the next error reported by device code through ncclDeviceAsyncError into `deviceError`, and sets
// `fromQueue`. When the queue is empty, `deviceError` is ncclInvalidUsage if an entry was consumed before, otherwise
// ncclSuccess.
ncclResult_t ncclDevrPollDeviceError(struct ncclComm* comm, ncclResult_t* deviceError, bool* fromQueue);
// ncclInvalidUsage once a device error has been consumed by ncclDevrPollDeviceError.
ncclResult_t ncclDevrReportedDeviceError(struct ncclComm* comm);
// Frees the device error queue. Called after ncclRasCommFini, since RAS reads the queue.
ncclResult_t ncclDevrErrorQueueFree(struct ncclComm* comm);

// Copy hooks for device code built against 2.31.0 through 2.32.7, whose devComm ends before asyncError.
ncclResult_t ncclDevCommCopyNewToOld_v23100(ncclComm_t comm, void* oldDevComm, struct ncclDevComm const* newDevComm);
ncclResult_t ncclDevCommCopyOldToNew_v23100(ncclComm_t comm, struct ncclDevComm* newDevComm, void const* oldDevComm);

// One of NCCL's own GIN barrier requirements; ncclGinDevCommSetup re-sizes it for each backend it tries.
struct ncclGinBarrierReq {
  struct ncclDevResourceRequirements* req;
  struct ncclTeam team;
  int nBarriers;
};
ncclResult_t ncclGinBarrierSizeRequirement(struct ncclComm* comm, struct ncclGinBackendState const* backend,
                                           struct ncclDevCommCompat const* devCompat,
                                           struct ncclGinBarrierReq const* barrierReq);

// Check if GIN resources have been requested as part of `reqs`.
bool ncclGinResourcesRequested(struct ncclDevCommRequirements const* reqs);

int computeLsaTeamSize(struct ncclComm* comm);
ncclResult_t computeCftSizes(struct ncclComm* comm, int* cftSize, int* cftMcSize);
// Compute the symmetric VA size (bigSize) from the comm's peer info without any side effects.
size_t computeBigSize(struct ncclComm* comm);

// Check if there is only one LSA team. This function uses the cached value of comm or computes the
// value from the comm topology.
bool ncclDevrIsOneLsaTeam(struct ncclComm* comm);

// Returns the CUDA version supported by CFT on this GPU, or 0 when CFT is unsupported.
ncclResult_t ncclGpuCftSupport(struct ncclComm* comm, int* gpuCftSupport, bool* gpuCftMulticastSupport,
                               bool* gpuCftCountedSupport);
ncclResult_t ncclGpuGetCliqueIds(CUdevice dev, uint32_t* unicastId, uint32_t* multicastId);

// We assume ncclComm has a `ncclDevrState symState` member.
ncclResult_t ncclDevrInitOnce(struct ncclComm* comm);
ncclResult_t ncclDevrFinalize(struct ncclComm* comm);

// suspend/resume
ncclResult_t ncclDevrSuspendCheck(struct ncclComm* comm);
ncclResult_t ncclDevrSuspend(struct ncclComm* comm);
ncclResult_t ncclDevrResume(struct ncclComm* comm);

// If found *outWinHost will be populated and *outWinId >= 0, otherwise *outWinId == -1
ncclResult_t ncclDevrFindWindow(struct ncclComm* comm, void const* userPtr, struct ncclDevrWindow** outWin);

ncclResult_t ncclDevrWindowRegisterInGroup(struct ncclComm* comm, void* ptr, size_t size, int winFlags,
                                           ncclWindow_t* outWinDev);

ncclResult_t ncclDevrCommCreateInternal(struct ncclComm* comm, struct ncclDevCommRequirements* reqs,
                                        struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion);
// Queues the creation for the group launch of the caller's enqueue path: the new one when
// enqueueRearch is true, the legacy one otherwise.
ncclResult_t ncclDevrCommCreateAsync(struct ncclComm* comm, struct ncclDevCommRequirements const* reqs,
                                     struct ncclDevComm* outDevComm, bool isInternal, uint32_t deviceCodeVersion,
                                     bool enqueueRearch);
void freeDevCommRequirements(struct ncclDevCommRequirements* reqs);

bool ncclDevrWindowIsMultiSegment(struct ncclDevrWindow* win);
bool ncclDevrWindowHasSysmemSegment(struct ncclDevrWindow* win);

// Get the corresponding pointer in another lsa rank's symmetric memory window
ncclResult_t ncclDevrGetLsaRankPtr(struct ncclComm* comm, struct ncclDevrWindow* winHost, size_t offset, int lsaRank,
                                   void** outPtr);

// Convert a world rank to an LSA rank.
ncclResult_t ncclDevrWorldToLsaRank(struct ncclComm* comm, int peerWorldRank, int* peerLsaRank);

// Get the RMA window handle for a specific context
void* ncclDevrGetRmaWin(struct ncclDevrWindow* winHost, int ctx);

// Get the byte offset of a window within its backing memory allocation.
size_t ncclDevrGetWinOffset(struct ncclDevrWindow* winHost);

// Get the multicast address for a given team
ncclResult_t ncclDevrGetLsaTeamPtrMC(struct ncclComm* comm, struct ncclDevrWindow* winHost, size_t offset,
                                     struct ncclTeam lsaTeam, void** outPtr);

#endif
