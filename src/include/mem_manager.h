/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_MEM_MANAGER_H_
#define NCCL_MEM_MANAGER_H_

#include "nccl.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdbool.h>
#include <mutex>

#ifdef __cplusplus
extern "C" {
#endif

#if CUDART_VERSION < 12030
// MNNVL: FABRIC handle support lifted from CUDA 12.3
#define CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED ((CUdevice_attribute)128)
#define CU_MEM_HANDLE_TYPE_FABRIC ((CUmemAllocationHandleType)0x8ULL)
#ifndef CU_IPC_HANDLE_SIZE
#define CU_IPC_HANDLE_SIZE 64
#endif
typedef struct CUmemFabricHandle_st {
  unsigned char data[CU_IPC_HANDLE_SIZE];
} CUmemFabricHandle_v1;
typedef CUmemFabricHandle_v1 CUmemFabricHandle;
#endif

struct ncclComm;

// Initial capacity for exported peers array
#define NCCL_MEM_EXPORT_PEERS_INIT 8

// Mutually exclusive ownership/content types.
typedef enum {
  ncclMemScratch = 0,  // NCCL-owned; discard contents and recreate backing
  ncclMemOffload = 1,  // NCCL-owned; preserve contents across suspension
  ncclMemImported = 2  // Peer-owned; reconstruct our mapping/reference
} ncclMemType_t;

// Independent properties, combined with bitwise OR.
enum {
  ncclMemNoFlags = 0,
  ncclMemPersistHint = 1 << 0,  // Prefer retaining backing/views during MEM only
  ncclMemNicRegistered = 1 << 1 // Backing is NIC-registered; registration records remain with the backend
};

// Memory entry state
typedef enum {
  ncclDynMemStateActive = 0,  // Memory is allocated and usable
  ncclDynMemStateReleased = 1   // Memory has been released
} ncclDynMemState_t;

// Local owned memory descriptor
typedef struct ncclDynMemLocalDesc {
  // Peer tracking for P2P exports
  int numExportedPeers;
  int exportedPeersCapacity;
  int* exportedPeerRanks;
} ncclDynMemLocalDesc;

// Imported from peer memory descriptor
typedef struct ncclDynMemImportDesc {
  int ownerRank;     // Rank that owns the original buffer
  int ownerDev;      // CUDA device of the owner
  void* ownerPtr;      // Owner's virtual address
} ncclDynMemImportDesc;

// Tracked owned backing or imported view
typedef struct ncclDynMemEntry {
  void* ptr;           // GPU virtual address
  size_t size;          // Allocation size
  CUmemGenericAllocationHandle handle;        // Physical memory handle
  CUmemAllocationHandleType handleType;
  CUmemAllocationProp allocationProp; // Preserve local backing properties when recreating it.
  ncclMemType_t memType;
  unsigned flags;
  ncclDynMemState_t state;
  int cudaDev;

  // CPU backup for OFFLOAD type memory
  void* cpuBackup;     // Host memory for offloaded data

  // Ownership type and type-specific data
  union {
    ncclDynMemLocalDesc local;
    ncclDynMemImportDesc imported;
  } desc;

  // Linked list pointer
  struct ncclDynMemEntry* next;
} ncclDynMemEntry;

// P2P Handle Exchange Structure
typedef struct ncclDynMemP2pHandleInfo {
  void* ptr;
  int ownerRank;
  int ownerDev;
  size_t size;
  int handleType;
  union {
    uint64_t handleData;
    CUmemFabricHandle fabricHandle;
  };
} ncclDynMemP2pHandleInfo;

// Memory manager attached to ncclComm
typedef struct ncclMemManager {
  ncclDynMemEntry* entries;  // All tracked allocations and views
  int gdrMappingCount; // Live GPU-backed CPU aliases; unsupported for GPU suspend
  int numEntries;
  std::mutex lock;
  int released;
  int suspendMode; // 0, NCCL_SUSPEND_MEM, NCCL_SUSPEND_GPU
  int initialized;
  int refCount;
  CUmemAllocationHandleType cuMemHandleType;

  size_t totalPersist; // Legacy public statistic: owned bytes retained during MEM.
  size_t totalImported;
  size_t totalScratch;
  size_t totalOffload;
  size_t cpuBackupUsage;

  int commCudaDev;
} ncclMemManager;

struct ncclMemManagerTask {
  struct ncclMemManagerTask* next;
  struct ncclComm* comm;
  int suspendMode;
};

// Initialize memory manager
ncclResult_t ncclMemManagerInit(struct ncclComm* comm);

// Destroy memory manager and free all resources
ncclResult_t ncclMemManagerDestroy(struct ncclComm* comm);

// Track owned backing with independent property flags.
ncclResult_t ncclMemTrack(struct ncclMemManager* manager, void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                          CUmemAllocationHandleType handleType, ncclMemType_t memType, unsigned flags = ncclMemNoFlags);

// Track a peer view. Only flags are accepted; the type is always Imported.
ncclResult_t ncclMemTrackImportFromPeer(struct ncclMemManager* manager, void* ptr, size_t size,
                                        CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                        unsigned flags, int ownerRank, int ownerDev, void* ownerPtr);

struct ncclMemUntrackInfo {
  bool found;
  ncclMemType_t memType;
  unsigned flags;
  ncclDynMemState_t dynMemState;
  size_t dynMemSize;
};

// Remove a backing/view entry.
ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager* manager, void* ptr, struct ncclMemUntrackInfo* info);

// Track peers whose device access must be restored after owned backing is recreated.
ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank);

// MEM currently honors the hint. GPU ignores it; imported views are always released.
static inline bool ncclMemReleaseOnSuspend(const ncclDynMemEntry* entry, int mode) {
  if (mode == NCCL_SUSPEND_MEM) return !(entry->flags & (ncclMemPersistHint | ncclMemNicRegistered));
  return entry->memType == ncclMemScratch || entry->memType == ncclMemImported;
}

ncclResult_t ncclCommMemSuspend(struct ncclComm* comm, int flags);
ncclResult_t ncclCommMemResume(struct ncclComm* comm);

#ifdef __cplusplus
}
#endif

#endif /* NCCL_MEM_MANAGER_H_ */
