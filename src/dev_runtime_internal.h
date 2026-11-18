/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_RUNTIME_INTERNAL_H_
#define NCCL_DEVICE_RUNTIME_INTERNAL_H_

#include "dev_runtime.h"
#include "nccl_device/core.h"
#include "multicast.h"
#include <cuda.h>
#include <cuda_runtime.h>

struct ncclComm;
struct ncclSegmentWindow;
struct ncclWindow_vidmem;

// Complete type for dev_runtime.h's forward declaration.
struct ncclDevrTeam {
  struct ncclDevrTeam* next;
  struct ncclTeam team;
  struct ncclMcGroup* mcGroup;         // team-owned MC object; NULL when mcPartition borrows the NVLS group
  struct ncclMcPartition mcPartition;  // .ptr is the team's MC base VA; NULL until multimem is enabled
  ncclCftLeId ucLeId[2]; // 0: UC LE ID, 1: counted UC LE ID
  ncclCftLeId mcLeId[2]; // 0: MC LE ID, 1: counted MC LE ID
#if defined(NCCL_OS_WINDOWS)
  int worldRankList[1]; // Variable length. [1] for MSVC.
#else
  int worldRankList[];
#endif
};

// Non-static functions in dev_runtime.cc also called from cft_dev_runtime.cc:
ncclResult_t symTeamObtain(struct ncclComm* comm, struct ncclTeam team, bool multimem, bool counted, bool wantsLeUc,
                           bool wantsLeMc, struct ncclDevrTeam** outTeam, bool* needBarrier);
ncclResult_t findCommAndHostWindowFromDeviceWindow(ncclWindow_t devWindow, ncclComm_t* foundComm,
                                                   struct ncclDevrWindow** hostWindow);

// Functions in cft_dev_runtime.cc called from dev_runtime.cc:
ncclResult_t computeCftSizes(struct ncclComm* comm, int* cftSize, int* cftMcSize);
ncclResult_t symBindTeamLe(struct ncclComm* comm, struct ncclDevrMemory* mem, ncclCftLeId le);
ncclResult_t symUnbindTeamLe(struct ncclComm* comm, struct ncclDevrMemory* mem, ncclCftLeId le);
ncclResult_t symTeamObtainUcLe(struct ncclComm* comm, struct ncclDevrTeam* t, struct ncclDevrState* devr,
                               bool* needBarrier, bool counted);
ncclResult_t symTeamObtainMcLe(struct ncclComm* comm, struct ncclDevrTeam* t, struct ncclDevrState* devr,
                               bool* needBarrier, bool counted);

struct ncclDevrGinSegmentInfo {
  void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS];
  ncclGinWindow_t ginDevWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS];
  CUmemLocationType memType;
  size_t segmentSize;
};

struct ncclDevrLsaMapping {
  CUdeviceptr addr;
  size_t size;
  bool mapped;
};

// Complete type for src/include/dev_runtime.h's forward declaration.
struct ncclDevrMemory {
  int refCount;
  // Communicator-wide identity of this backing registration: backing registrations are created
  // collectively in the same order on every rank, so equal ids denote the same registration.
  uint64_t registryId;
  struct ncclDevrMemory* next;
  CUmemGenericAllocationHandle* memHandles;
  bool ownsBacking; // Device communicator resource storage, rather than an application allocation.
  struct ncclDevrLsaMapping* lsaMappings;
  int nLsaMappings;
  void* primaryAddr; // What we hope is the VA of this memory's first mapping.
  size_t size;
  size_t bigOffset; // offset in big VA space
  void* ginHostWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS];
  ncclGinWindow_t ginDevWins[NCCL_GIN_MAX_CONNECTIONS * NCCL_GIN_MAX_ACTIVE_BACKENDS];
  void* rmaHostWins[NCCL_GIN_MAX_CONNECTIONS];
  int winFlags;
  // Per-rank info derived from this rank's own allocation.
  int numSegments;         // number of physical segments backing this rank's buffer
  bool hasSysmemSegment;   // true if any segment is CPU-backed (HOST_NUMA memory type)
  size_t* segmentSizes;    // size of each segment, length numSegments
  // Communicator-wide aggregates over all nRanks, populated via bootstrapAllGather.
  int maxGlobalNumSegments;    // max(numSegments) across all communicator ranks
  bool globalHasSysmemSegment; // true if any communicator rank has a sysmem segment
  // LSA-domain aggregates, derived from a global allgather.
  int* lsaNumSegments; // numSegments for each LSA-domain rank, length lsaDomainSize
  size_t lsaMinSize;   // min size across LSA-domain ranks, used for team bindings
  size_t lsaMaxSize;   // max size across LSA-domain ranks, used for ncclSpaceAlloc/Free
  // GIN registration state.
  int numGinSegments;                              // 1 unless GIN needs multiple per-segment windows
  struct ncclDevrGinSegmentInfo* ginSegmentInfos;  // per-GIN-segment info
};

ncclResult_t ncclDevrPopulateSegmentSizes(struct ncclDevrMemory* mem, int numSegments);

ncclResult_t ncclDevrCheckRegistrationSupport(void* userPtr, size_t userSize, struct ncclComm* comm,
                                              bool hasSysmemSegment, int winFlags);

ncclResult_t ncclDevrValidateHandleLocationType(CUmemGenericAllocationHandle memHandle, int segment);

ncclResult_t ncclDevrVerifySegmentLayouts(struct ncclDevrMemory* mem, struct ncclComm* comm);

ncclResult_t ncclDevrBuildGinSegmentInfos(struct ncclDevrMemory* mem);

ncclResult_t ncclDevrAllocAndPopulateSegmentWindows(struct ncclDevrState* devr, struct ncclDevrMemory* mem,
                                                    cudaStream_t stream,
                                                    struct ncclSegmentWindow** outSegmentWindowsDev);

#endif
