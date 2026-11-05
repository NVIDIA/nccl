/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "alloc.h"
#include "checks.h"
#include "argcheck.h"
#include "cudawrap.h"
#include "debug.h"
#include "bootstrap.h"
#include "proxy.h"
#include "transport.h"
#include "net.h"
#include "nvtx.h"
#include "param.h"
#include "group.h"
#include "enqueue.h"
#include "compiler.h"
#include "gdrwrap.h"
#include "progress_monitor.h"
#include "rma/rma_proxy.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <string.h>
#include <stdlib.h>
#include <mutex>

// Internal parameter to disable memory manager for testing
NCCL_PARAM(MemManagerDisable, "DISABLE_MEM_MANAGER", 0);

// Initialize memory manager
ncclResult_t ncclMemManagerInit(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (comm == nullptr) return ncclInvalidArgument;

  ncclMemManager* mgr;
  NCCLCHECK(ncclCalloc(&mgr, 1));
  // Explicitly construct std::mutex using placement new
  new (&mgr->lock) std::mutex();

  mgr->entries = nullptr;
  mgr->numEntries = 0;
  mgr->released = 0;
  mgr->refCount = 1;
  mgr->cuMemHandleType = comm->cuMemHandleType;
  mgr->totalPersist = 0;
  mgr->totalImported = 0;
  mgr->totalScratch = 0;
  mgr->totalOffload = 0;
  mgr->cpuBackupUsage = 0;
  mgr->commCudaDev = comm->cudaDev;

  COMPILER_ATOMIC_STORE(&mgr->initialized, 1, std::memory_order_release);

  comm->memManager = mgr;

  INFO(NCCL_ALLOC, "MemManager: Initialized for device %d", comm->cudaDev);
  return ncclSuccess;
}

// Destroy memory manager and free all resources
ncclResult_t ncclMemManagerDestroy(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclSuccess;

  ncclMemManager* mgr = comm->memManager;

  if (!COMPILER_ATOMIC_LOAD(&mgr->initialized, std::memory_order_acquire)) {
    comm->memManager = nullptr;
    return ncclSuccess;
  }

  // Decrement reference count
  int refCount = ncclAtomicRefCountDecrement(&mgr->refCount);

  if (refCount > 0) {
    // Other comms still using this manager
    INFO(NCCL_ALLOC, "MemManager: Decremented refCount to %d", refCount);
    comm->memManager = nullptr;  // Clear this comm's pointer
    return ncclSuccess;
  }

  // refCount == 0, at this point proxy threads should be joined
  INFO(NCCL_ALLOC, "MemManager: Destroying (refCount=0)");
  COMPILER_ATOMIC_STORE(&mgr->initialized, 0, std::memory_order_release);

  ncclDynMemEntry* entry = mgr->entries;
  while (entry != nullptr) {
    ncclDynMemEntry* next = entry->next;

    // Free CPU backup if exists
    if (entry->cpuBackup != nullptr) {
      ncclCudaHostFree(entry->cpuBackup);
    }

    // Only local entries have exportedPeerRanks (imported entries use desc.imported union member)
    if (entry->memType != ncclMemImported && entry->desc.local.exportedPeerRanks != nullptr) {
      free(entry->desc.local.exportedPeerRanks);
    }

    // Free the entry itself
    free(entry);
    entry = next;
  }

  mgr->entries = nullptr;
  mgr->numEntries = 0;

  // Explicitly call destructor for std::mutex
  mgr->lock.~mutex();
  // Free the manager struct
  free(mgr);
  comm->memManager = nullptr;

  INFO(NCCL_ALLOC, "MemManager: Destroyed");
  return ncclSuccess;
}

// Keep the public memory-stat buckets compatible while separating flags from type.
static size_t* memStatCounter(ncclMemManager* manager, ncclMemType_t type, unsigned flags) {
  if (type == ncclMemImported) return &manager->totalImported;
  if (flags & (ncclMemPersistHint | ncclMemNicRegistered)) return &manager->totalPersist;
  return type == ncclMemScratch ? &manager->totalScratch : &manager->totalOffload;
}

static ncclResult_t ncclMemTrackInternal(ncclMemManager* manager, void* ptr, size_t size,
                                         CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                         ncclMemType_t memType, unsigned flags, int ownerRank, int ownerDev,
                                         void* ownerPtr) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) return ncclInternalError;
  if (memType != ncclMemScratch && memType != ncclMemOffload && memType != ncclMemImported) return ncclInvalidArgument;

  ncclDynMemEntry* entry;
  NCCLCHECK(ncclCalloc(&entry, 1));
  entry->ptr = ptr;
  entry->size = size;
  entry->handle = handle;
  entry->handleType = handleType;
  entry->memType = memType;
  entry->flags = flags;
  entry->state = ncclDynMemStateActive;
  entry->cudaDev = manager->commCudaDev;
  if (memType == ncclMemScratch || memType == ncclMemOffload) {
    CUresult result = CUPFN(cuMemGetAllocationPropertiesFromHandle(&entry->allocationProp, handle));
    if (result != CUDA_SUCCESS) {
      free(entry);
      return ncclUnhandledCudaError;
    }
  }
  if (memType == ncclMemImported) {
    entry->desc.imported.ownerRank = ownerRank;
    entry->desc.imported.ownerDev = ownerDev;
    entry->desc.imported.ownerPtr = ownerPtr;
  }
  {
    std::lock_guard<std::mutex> lock(manager->lock);
    entry->next = manager->entries;
    manager->entries = entry;
    manager->numEntries++;
    COMPILER_ATOMIC_ADD_FETCH(memStatCounter(manager, memType, entry->flags), size, std::memory_order_relaxed);
  }
  TRACE(NCCL_ALLOC, "MemManager: Track ptr=%p size=%zu type=%d flags=%x", ptr, size, memType, entry->flags);
  return ncclSuccess;
}

ncclResult_t ncclMemTrack(ncclMemManager* manager, void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                          CUmemAllocationHandleType handleType, ncclMemType_t memType, unsigned flags) {
  if (memType != ncclMemScratch && memType != ncclMemOffload) return ncclInvalidArgument;
  return ncclMemTrackInternal(manager, ptr, size, handle, handleType, memType, flags, -1, -1, nullptr);
}

ncclResult_t ncclMemTrackImportFromPeer(ncclMemManager* manager, void* ptr, size_t size,
                                        CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                        unsigned flags, int ownerRank, int ownerDev, void* ownerPtr) {
  return ncclMemTrackInternal(manager, ptr, size, handle, handleType, ncclMemImported, flags, ownerRank, ownerDev,
                              ownerPtr);
}

ncclResult_t ncclMemUntrackDynamic(ncclMemManager* manager, void* ptr, ncclMemUntrackInfo* info) {
  if (info) *info = {};
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) return ncclInternalError;
  std::lock_guard<std::mutex> lock(manager->lock);
  ncclDynMemEntry** link = &manager->entries;
  while (*link && (*link)->ptr != ptr) link = &(*link)->next;
  ncclDynMemEntry* entry = *link;
  if (!entry) return ncclSuccess;
  if (info) {
    info->found = true;
    info->memType = entry->memType;
    info->flags = entry->flags;
    info->dynMemState = entry->state;
    info->dynMemSize = entry->size;
  }
  *link = entry->next;
  manager->numEntries--;
  COMPILER_ATOMIC_SUB_FETCH(memStatCounter(manager, entry->memType, entry->flags), entry->size,
                            std::memory_order_relaxed);
  if (entry->cpuBackup) {
    manager->cpuBackupUsage -= entry->size;
    ncclCudaHostFree(entry->cpuBackup);
  }
  if (entry->memType != ncclMemImported) {
    free(entry->desc.local.exportedPeerRanks);
  }
  free(entry);
  return ncclSuccess;
}

// Track owner peers so MEM resume can restore same-process device access.
ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot mark export for ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }
  std::lock_guard<std::mutex> lock(manager->lock);

  // Find the owned allocation entry.
  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr && entry->ptr != ptr) {
    entry = entry->next;
  }

  if (entry == nullptr) {
    WARN("MemManager: Cannot mark export for ptr=%p - not found in tracked entries. "
         "Exported backing must have a memory-manager entry.",
         ptr);
    return ncclInternalError;
  }

  // Verify this is a local entry, not an imported one
  if (entry->memType == ncclMemImported) {
    WARN("MemManager: Cannot mark export for ptr=%p - this is an imported buffer, not a local one", ptr);
    return ncclInternalError;
  }

  // Check if peer already exists
  for (int i = 0; i < entry->desc.local.numExportedPeers; i++) {
    if (entry->desc.local.exportedPeerRanks[i] == peerRank) {
      WARN("MemManager: Buffer ptr=%p already exported to peer rank %d", ptr, peerRank);
      return ncclInternalError;
    }
  }

  if (entry->desc.local.numExportedPeers >= entry->desc.local.exportedPeersCapacity) {
    int newCapacity = entry->desc.local.exportedPeersCapacity == 0 ? NCCL_MEM_EXPORT_PEERS_INIT :
                                                                     entry->desc.local.exportedPeersCapacity * 2;
    ncclResult_t ret =
      ncclRealloc(&entry->desc.local.exportedPeerRanks, entry->desc.local.exportedPeersCapacity, newCapacity);
    if (ret != ncclSuccess) {
      WARN("MemManager: Failed to grow exportedPeerRanks array for ptr=%p", ptr);
      return ret;
    }
    entry->desc.local.exportedPeersCapacity = newCapacity;
  }

  // Add peer to export list
  entry->desc.local.exportedPeerRanks[entry->desc.local.numExportedPeers++] = peerRank;

  TRACE(NCCL_ALLOC, "MemManager: ExportToPeer ptr=%p peerRank=%d numExportedPeers=%d", ptr, peerRank,
        entry->desc.local.numExportedPeers);
  return ncclSuccess;
}

static ncclResult_t gpuSuspendPreflight(struct ncclComm* comm);

/*
 * Internal: Suspend all dynamic memory with P2P coordination
 *
 * Order of operations:
 * 1. First pass: Unmap all peer-imported buffers
 * 2. Release owned scratch in either mode; MEM also offloads owned offload buffers
 */
ncclResult_t ncclCommMemSuspend(struct ncclComm* comm, int flags) {
  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: Suspend failed, memory manager is disabled");
    return ncclInvalidUsage;
  }
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclInvalidUsage;
  ncclMemManager* manager = comm->memManager;

  if (flags != NCCL_SUSPEND_MEM && flags != NCCL_SUSPEND_GPU) return ncclInvalidArgument;
  if (manager->suspendMode >= NCCL_SUSPEND_GPU || (manager->released && flags == NCCL_SUSPEND_MEM)) {
    WARN("MemManager: Already suspended");
    return ncclInvalidUsage;
  }

  ncclResult_t ret = ncclSuccess;
  size_t releasedScratch = 0;
  size_t releasedOffload = 0;
  size_t releasedPeerImport = 0;
  int releasedCount = 0;
  int peerImportCount = 0;
  ncclDynMemEntry* entry = nullptr;

  if (flags >= NCCL_SUSPEND_GPU) {
    NCCLCHECK(gpuSuspendPreflight(comm));
    manager->suspendMode = flags;
    CUDACHECK(cudaDeviceSynchronize());
    NCCLCHECK(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0x4751));
    NCCLCHECK(ncclProxySuspend(comm));
    NCCLCHECK(ncclProgressCounterMonitorDestroy(comm));
    NCCLCHECK(ncclDevrSuspend(comm));
    NCCLCHECK(ncclGdrCloseIdle());
  }
  manager->suspendMode = flags;
  // Escalation preserves existing MEM backups; CUDA Checkpoint saves active owned backing.

  CUDACHECK(cudaDeviceSynchronize());
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF), ret, fail);

  // Step 1: Unmap all peer-imported buffers first
  entry = manager->entries;
  while (entry != nullptr) {
    if (entry->memType == ncclMemImported && entry->state == ncclDynMemStateActive &&
        ncclMemReleaseOnSuspend(entry, flags)) {
      TRACE(NCCL_ALLOC, "MemManager: Unmapping peer-imported buffer ptr=%p from rank %d", entry->ptr,
            entry->desc.imported.ownerRank);

      // Unmap our local mapping of the peer's memory
      CUCHECKGOTO(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size), ret, fail);

      // Release our reference to the peer's handle if we have one
      // For same-process imports, handle may be 0 if the reference was already released after mapping
      if (entry->handle != 0) {
        CUCHECKGOTO(cuMemRelease(entry->handle), ret, fail);
        entry->handle = 0;  // Clear invalid handle
      }

      entry->state = ncclDynMemStateReleased;
      releasedPeerImport += entry->size;
      peerImportCount++;
    }
    entry = entry->next;
  }

  // Step 2: Discard owned scratch in either mode. Only MEM offloads owned state.
  entry = manager->entries;
  while (entry != nullptr) {
    // Skip buffer imported from peer
    if (entry->memType == ncclMemImported) {
      entry = entry->next;
      continue;
    }

    // Skip already released
    if (entry->state == ncclDynMemStateReleased) {
      entry = entry->next;
      continue;
    }

    if (!ncclMemReleaseOnSuspend(entry, flags)) {
      entry = entry->next;
      continue;
    }

    // For OFFLOAD type: copy to CPU backup first
    if (entry->memType == ncclMemOffload) {
      NCCLCHECKGOTO(ncclCudaHostCalloc((char**)&entry->cpuBackup, entry->size), ret, fail);
      if (entry->cpuBackup == nullptr) {
        WARN("MemManager: Failed to allocate CPU backup for offload");
        ret = ncclSystemError;
        goto fail;
      }

      // Copy GPU to CPU
      cudaError_t err = cudaMemcpy(entry->cpuBackup, entry->ptr, entry->size, cudaMemcpyDeviceToHost);
      if (err != cudaSuccess) {
        ncclCudaHostFree(entry->cpuBackup);
        entry->cpuBackup = nullptr;
        WARN("MemManager: Failed to copy to CPU backup: %s", cudaGetErrorString(err));
        ret = ncclUnhandledCudaError;
        goto fail;
      }

      manager->cpuBackupUsage += entry->size;
      releasedOffload += entry->size;
    } else {
      releasedScratch += entry->size;
    }

    // Keep the VA reservation so resume can recreate backing at the same address.
    CUCHECKGOTO(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size), ret, fail);
    CUCHECKGOTO(cuMemRelease(entry->handle), ret, fail);

    // Release physical memory handle
    entry->handle = 0;  // Clear invalid handle

    entry->state = ncclDynMemStateReleased;
    releasedCount++;

    entry = entry->next;
  }

  manager->released = 1;

  INFO(NCCL_ALLOC,
       "MemManager: rank %d suspended %d local + %d peer entries (scratch=%zu, offload=%zu, peerImport=%zu, "
       "cpuBackup=%zu)",
       comm->rank, releasedCount, peerImportCount, releasedScratch, releasedOffload, releasedPeerImport,
       manager->cpuBackupUsage);

  if (flags >= NCCL_SUSPEND_GPU) {
    NCCLCHECK(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0x4750));
  }
  return ncclSuccess;

fail:
  return ret;
}

static ncclResult_t ncclCommMemResumeReimport(struct ncclComm* comm, ncclDynMemEntry* entry,
                                              ncclDynMemP2pHandleInfo* matchedInfo);

/*
 * Internal: Resume previously suspended dynamic memory with P2P coordination
 *
 * Order of operations:
 * 1. First pass: Resume local memory (re-allocate, re-map, restore offloaded data)
 * 2. Exchange: Request fresh owner exports for all released imports
 * 3. Second pass: Re-import peer buffers using new handles
 */
ncclResult_t ncclCommMemResume(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: Resume failed, memory manager is disabled");
    return ncclInvalidUsage;
  }
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclInvalidUsage;
  ncclMemManager* manager = comm->memManager;

  if (!manager->released) {
    WARN("MemManager: Not in suspended state");
    return ncclInvalidUsage;
  }
  if (comm->bootstrap == nullptr) {
    WARN("MemManager: communicator has no bootstrap network");
    return ncclInvalidUsage;
  }

  ncclResult_t ret = ncclSuccess;
  bool gpuResume = manager->suspendMode >= NCCL_SUSPEND_GPU;
  int restoredLocalCount = 0;
  int restoredPeerCount = 0;
  size_t restoredLocalBytes = 0;
  size_t restoredPeerBytes = 0;

  int localRequestCount = 0;
  int remoteRequestCount = 0;
  int* importCountByRank = nullptr;
  ncclDynMemP2pHandleInfo* localInfos = nullptr;
  ncclDynMemP2pHandleInfo* remoteInfos = nullptr;
  int localInfoSize = 0;
  int remoteInfoSize = 0;
  ncclDynMemEntry** restoreEntries = nullptr;
  ncclDynMemEntry* entry = nullptr;
  int entryCount = 0;

  CUmemGenericAllocationHandle* exportedHandles = nullptr;
  size_t exportedHandleCount = 0;
  size_t exportedHandleCapacity = 0;

  NCCLCHECKGOTO(ncclCalloc(&importCountByRank, comm->nRanks), ret, fail);
  for (entry = manager->entries; entry != nullptr; entry = entry->next) {
    entryCount++;
    if (entry->memType == ncclMemImported && entry->state == ncclDynMemStateReleased) {
      importCountByRank[entry->desc.imported.ownerRank]++;
    }
  }

  // Step 1: Restore all local memory
  entry = manager->entries;
  while (entry != nullptr) {
    // Skip peer-imported entries
    if (entry->memType == ncclMemImported) {
      entry = entry->next;
      continue;
    }

    // Skip entries that weren't released
    if (entry->state != ncclDynMemStateReleased) {
      entry = entry->next;
      continue;
    }

    // Re-create physical allocation
    CUmemAllocationProp prop = entry->allocationProp;

    CUmemGenericAllocationHandle newHandle;
    CUCHECKGOTO(cuMemCreate(&newHandle, entry->size, &prop, 0), ret, fail);

    // Re-map to the same virtual address and set access permissions for local device
    ret = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, entry->cudaDev);
    if (ret != ncclSuccess) {
      CUCHECKIGNORE(cuMemRelease(newHandle));
      entry->handle = 0;  // Clear to avoid dangling handle
      goto fail;
    }

    // Update handle before restoring peer access, which may fail.
    entry->handle = newHandle;

    // Restore peer access for all previously exported peers
    for (int i = 0; i < entry->desc.local.numExportedPeers; i++) {
      int peerRank = entry->desc.local.exportedPeerRanks[i];
      if (peerRank >= 0 && peerRank < comm->nRanks) {
        // Only set access for peers on the same node and same process
        if (comm->peerInfo[peerRank].pidHash == comm->peerInfo[comm->rank].pidHash &&
            comm->peerInfo[peerRank].hostHash == comm->peerInfo[comm->rank].hostHash) {
          int peerDev = comm->peerInfo[peerRank].cudaDev;
          CUmemAccessDesc peerAccessDesc = {};
          peerAccessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
          peerAccessDesc.location.id = peerDev;
          peerAccessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)entry->ptr, entry->size, &peerAccessDesc, 1), ret, fail);
          TRACE(NCCL_ALLOC, "MemManager: Restored peer access for ptr=%p to rank %d dev %d", entry->ptr, peerRank,
                peerDev);
        }
      }
    }

    // For OFFLOAD type: restore data from CPU backup
    if (entry->memType == ncclMemOffload && entry->cpuBackup != NULL) {
      CUDACHECKGOTO(cudaMemcpy(entry->ptr, entry->cpuBackup, entry->size, cudaMemcpyHostToDevice), ret, fail);
      // Free CPU backup on successful restore
      NCCLCHECKGOTO(ncclCudaHostFree(entry->cpuBackup), ret, fail);
      entry->cpuBackup = nullptr;
      manager->cpuBackupUsage -= entry->size;
    }

    entry->state = ncclDynMemStateActive;
    restoredLocalCount++;
    restoredLocalBytes += entry->size;

    TRACE(NCCL_ALLOC, "MemManager: Resumed local buffer ptr=%p size=%zu numExportedPeers=%d", entry->ptr, entry->size,
          entry->desc.local.numExportedPeers);

    entry = entry->next;
  }

  // Step 3: Importers request fresh handles for their released views.

  // allocate buffers:
  for (int i = 0; i < comm->nRanks; i++) {
    localInfoSize = localInfoSize < importCountByRank[i] ? importCountByRank[i] : localInfoSize;
  }
  NCCLCHECKGOTO(ncclCalloc(&localInfos, localInfoSize), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&restoreEntries, localInfoSize), ret, fail);
  remoteInfoSize = localInfoSize; // Estimate. We can re-alloc later.
  NCCLCHECKGOTO(ncclCalloc(&remoteInfos, remoteInfoSize), ret, fail);

  // Iterate from 1:Nranks-1
  //  <build request>
  //  send to self+r: importRequestCount and then importRequests
  //  recv from self-r: exportRequestCount and then exportRequests
  //  <build response>
  //  send to self-r: importRequestResponse
  //  recv from self+r: exportRequestResponse
  //  <import>

  for (int peerOffset = 1; peerOffset < comm->nRanks; peerOffset++) {
    int nextRank = (comm->rank + peerOffset) % comm->nRanks;
    int prevRank = (comm->rank - peerOffset + comm->nRanks) % comm->nRanks;

    entry = manager->entries;
    localRequestCount = 0;
    while (entry != nullptr) {
      if (entry->memType == ncclMemImported && entry->state == ncclDynMemStateReleased &&
          entry->desc.imported.ownerRank == nextRank) {
        localInfos[localRequestCount].ptr = entry->desc.imported.ownerPtr;
        localInfos[localRequestCount].ownerRank = entry->desc.imported.ownerRank;
        localInfos[localRequestCount].ownerDev = entry->desc.imported.ownerDev;
        localInfos[localRequestCount].size = entry->size;
        localInfos[localRequestCount].handleType = entry->handleType;
        restoreEntries[localRequestCount] = entry;
        localRequestCount++;
      }
      entry = entry->next;
    }

    // Bootstrap messages use separate connections; distinguish count, request,
    // and response so matching does not depend on connection arrival order.
    // Send: count, then infos
    NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, nextRank, 0xF0D0, &localRequestCount, sizeof(localRequestCount)), ret,
                  fail);
    if (localRequestCount > 0) {
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, nextRank, 0xF0D1, localInfos,
                                  localRequestCount * sizeof(*localInfos)),
                    ret, fail);
    }

    // Recv count, then infos
    NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, prevRank, 0xF0D0, &remoteRequestCount, sizeof(remoteRequestCount)),
                  ret, fail);
    if (remoteRequestCount > remoteInfoSize) {
      NCCLCHECKGOTO(ncclRealloc(&remoteInfos, remoteInfoSize, remoteRequestCount), ret, fail);
      remoteInfoSize = remoteRequestCount;
    }
    if (remoteRequestCount > 0) {
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, prevRank, 0xF0D1, remoteInfos,
                                  remoteRequestCount * sizeof(*remoteInfos)),
                    ret, fail);

      // Keep one retained reference per request until all peers finish importing.
      if (exportedHandleCount + remoteRequestCount > exportedHandleCapacity) {
        size_t capacity = exportedHandleCapacity * 2;
        if (capacity < exportedHandleCount + remoteRequestCount) capacity = exportedHandleCount + remoteRequestCount;
        NCCLCHECKGOTO(ncclRealloc(&exportedHandles, exportedHandleCapacity, capacity), ret, fail);
        exportedHandleCapacity = capacity;
      }
      // fill response: export our memory
      for (int jreq = 0; jreq < remoteRequestCount; jreq++) {
        ncclDynMemP2pHandleInfo* info = &remoteInfos[jreq];
        CUmemGenericAllocationHandle handle;
        CUCHECKGOTO(cuMemRetainAllocationHandle(&handle, info->ptr), ret, fail);
        exportedHandles[exportedHandleCount++] = handle;

        info->ownerDev = comm->cudaDev;
        if (info->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
          CUCHECKGOTO(cuMemExportToShareableHandle(&info->fabricHandle, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0), ret,
                      fail);
        } else {
          memcpy(&info->handleData, &handle, sizeof(handle));
        }
      }

      // Send response:
      NCCLCHECKGOTO(bootstrapSend(comm->bootstrap, prevRank, 0xF0D2, remoteInfos,
                                  remoteRequestCount * sizeof(*remoteInfos)),
                    ret, fail);
    }

    // recv our own request response, and re-map.
    if (localRequestCount > 0) {
      NCCLCHECKGOTO(bootstrapRecv(comm->bootstrap, nextRank, 0xF0D2, localInfos,
                                  localRequestCount * sizeof(*localInfos)),
                    ret, fail);

      for (int jreq = 0; jreq < localRequestCount; jreq++) {
        entry = restoreEntries[jreq];
        NCCLCHECKGOTO(ncclCommMemResumeReimport(comm, entry, &localInfos[jreq]), ret, fail);
        restoredPeerCount++;
        restoredPeerBytes += entry->size;
        TRACE(NCCL_ALLOC, "MemManager: Successfully re-imported peer buffer ptr=%p from rank %d", entry->ptr,
              entry->desc.imported.ownerRank);
      }
    }
  }

  manager->released = 0;

  // Final barrier to ensure all ranks have completed peer import setup
  INFO(NCCL_ALLOC, "MemManager: rank %d resumed %d local + %d peer entries (%zu + %zu bytes)", comm->rank,
       restoredLocalCount, restoredPeerCount, restoredLocalBytes, restoredPeerBytes);
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xCAFE), ret, fail);

  if (gpuResume) {
    NCCLCHECKGOTO(ncclDevrResume(comm), ret, fail);
    NCCLCHECKGOTO(ncclProgressCounterMonitorInit(comm), ret, fail);
    // FD exchanges use the service threads, which remain live while progress is parked.
    NCCLCHECKGOTO(ncclProxyResume(comm), ret, fail);
  }
  manager->suspendMode = 0;

exit:
  for (size_t i = 0; i < exportedHandleCount; i++) {
    CUCHECKIGNORE(cuMemRelease(exportedHandles[i]));
  }
  free(exportedHandles);
  free(importCountByRank);
  free(localInfos);
  free(remoteInfos);
  free(restoreEntries);
  return ret;

fail:
  goto exit;
}

static ncclResult_t ncclCommMemResumeReimport(struct ncclComm* comm, ncclDynMemEntry* entry,
                                              ncclDynMemP2pHandleInfo* matchedInfo) {
  ncclResult_t ret = ncclSuccess;
  ncclIpcFd fd = NCCL_INVALID_IPC_FD;
  CUmemGenericAllocationHandle newHandle = 0;
  int peer = entry->desc.imported.ownerRank;

  TRACE(NCCL_ALLOC, "MemManager: Re-importing peer buffer ptr=%p from rank %d (owner ptr=%p)", entry->ptr, peer,
        matchedInfo->ptr);

  if (entry->desc.imported.ownerPtr != matchedInfo->ptr) {
    WARN("While importing peer memory, response ptr does not match request.");
    ret = ncclInternalError;
    goto fail;
  }

  if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    // POSIX FD handles only work within the same node - check hostHash
    if (comm->peerInfo && comm->peerInfoValid && comm->peerInfo[peer].hostHash != comm->peerInfo[comm->rank].hostHash) {
      WARN("MemManager: Cannot re-import peer buffer from rank %d (different node) using POSIX FD", peer);
      ret = ncclInternalError;
      goto fail;
    }

    // For POSIX FD: We need to get the FD from the owner
    // Use proxy to convert cuMem handle to FD
    NCCLCHECKGOTO(ncclProxyClientGetFdBlocking(comm, peer, &matchedInfo->handleData, &fd), ret, fail);

    CUCHECKGOTO(cuMemImportFromShareableHandle(&newHandle, (void*)(uintptr_t)fd,
                                               CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
                ret, fail);
  } else if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
    // For FABRIC: Import directly using the fabric handle
    CUCHECKGOTO(cuMemImportFromShareableHandle(&newHandle, &matchedInfo->fabricHandle, CU_MEM_HANDLE_TYPE_FABRIC), ret,
                fail);
  } else {
    WARN("MemManager: Unknown handle type %d for peer import", matchedInfo->handleType);
    ret = ncclInternalError;
    goto fail;
  }

  // Re-map to the same virtual address and set access permissions
  NCCLCHECKGOTO(ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, comm->cudaDev), ret, fail);
  entry->handle = newHandle;
  entry->state = ncclDynMemStateActive;

exit:
  if (fd != NCCL_INVALID_IPC_FD) {
    /* always close fd after import */
    ncclIpcFdClose(fd);
  }
  return ret;

fail:
  if (newHandle != 0) {
    /* only release handle on failure */
    CUCHECKIGNORE(cuMemRelease(newHandle));
  }
  goto exit;
}

static ncclResult_t gpuSuspendPreflight(struct ncclComm* comm) {
  NCCLCHECK(ncclDevrSuspendCheck(comm));
  if (!ncclCuMemEnable()) {
    WARN("GPU suspend unsupported: cuMem is disabled");
    return ncclInvalidUsage;
  }
  if (comm->collNetSharedRes) {
    WARN("GPU suspend unsupported: CollNet resources are active");
    return ncclInvalidUsage;
  }
  if (comm->rmaState.rmaProxyState.connected) {
    WARN("GPU suspend unsupported: Host-RMA proxy is connected");
    return ncclInvalidUsage;
  }
  if (comm->ginState.connected) {
    WARN("GPU suspend unsupported: GIN is connected");
    return ncclInvalidUsage;
  }
  if (COMPILER_ATOMIC_LOAD(&comm->memManager->gdrMappingCount, std::memory_order_relaxed)) {
    WARN("GPU suspend unsupported: GPU CPU-alias mappings are active");
    return ncclInvalidUsage;
  }
  if (comm->memManager->refCount > 1) {
    WARN("GPU suspend unsupported: memory manager is shared between communicators");
    return ncclInvalidUsage;
  }
  if (comm->proxyState && comm->proxyState->refCount > 1) {
    WARN("GPU suspend unsupported: proxy state is shared between communicators");
    return ncclInvalidUsage;
  }
#if CUDART_VERSION >= 12010
  if (comm->nvlsResources) {
    WARN("GPU suspend unsupported: NVLS resources are active");
    return ncclInvalidUsage;
  }
#endif
  for (int i = 0; i < comm->regCache.population; i++) {
    struct ncclReg* reg = comm->regCache.slots[i];
    if (reg->state & NET_REG_COMPLETE) {
      WARN("GPU suspend unsupported: NET buffer registration is active (registration %d)", i);
      return ncclInvalidUsage;
    }
    if (reg->state & COLLNET_REG_COMPLETE) {
      WARN("GPU suspend unsupported: CollNet buffer registration is active (registration %d)", i);
      return ncclInvalidUsage;
    }
    if (reg->state & NVLS_REG_COMPLETE) {
      WARN("GPU suspend unsupported: NVLS buffer registration is active (registration %d)", i);
      return ncclInvalidUsage;
    }
    // cuMem IPC registrations are tracked peer views. Legacy cudaIpc imports
    // cannot be released and reconstructed by the memory manager.
    for (int peer = 0; peer < reg->ipcInfosSize; peer++) {
      if (reg->ipcInfos[peer] && reg->ipcInfos[peer]->impInfo.legacyIpcCap) {
        WARN("GPU suspend unsupported: legacy CUDA IPC import is active (registration %d, IPC slot %d)", i, peer);
        return ncclInvalidUsage;
      }
    }
  }
  for (struct ncclDynMemEntry* e = comm->memManager->entries; e; e = e->next) {
    if (e->flags & ncclMemNicRegistered) {
      WARN("GPU suspend unsupported: tracked memory is NIC-registered");
      return ncclInvalidUsage;
    }
    if (e->memType == ncclMemImported && e->handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
        e->handleType != CU_MEM_HANDLE_TYPE_FABRIC) {
      WARN("GPU suspend unsupported: imported memory has unsupported handle type %u", (unsigned)e->handleType);
      return ncclInvalidUsage;
    }
  }
  for (int c = 0; c < MAXCHANNELS; c++) {
    struct ncclChannel* channel = comm->channels + c;
    if (channel->id == -1 || !channel->peers) continue;
    for (int r = 0; r < comm->nRanks; r++) {
      struct ncclChannelPeer* peer = channel->peers[r];
      if (!peer) continue;
      for (int b = 0; b < NCCL_MAX_CONNS; b++) {
        struct ncclConnector* conns[] = {peer->send + b, peer->recv + b};
        for (int direction = 0; direction < 2; direction++) {
          struct ncclConnector* conn = conns[direction];
          if (!conn->connected) continue;
          if (conn->transportComm == &netTransport.send || conn->transportComm == &netTransport.recv) {
            // Host-staged internal IB keeps its host buffers, registrations and
            // endpoints alive. GPU-backed NIC registrations are outside the MVP.
            if (comm->ncclNet != &ncclNetIb) {
              WARN("GPU suspend unsupported: NET provider %s is not internal IB", comm->ncclNet->name);
              return ncclInvalidUsage;
            }
            NCCLCHECK(ncclNetCheckGpuSuspend(conn));
          } else if (conn->transportComm != &p2pTransport.send && conn->transportComm != &p2pTransport.recv &&
                     conn->transportComm != &shmTransport.send && conn->transportComm != &shmTransport.recv) {
            WARN("GPU suspend unsupported: channel %d peer %d connection %d %s uses an unsupported transport", c, r, b,
                 direction == 0 ? "send" : "recv");
            return ncclInvalidUsage;
          }
        }
      }
    }
  }
  return ncclSuccess;
}

/*
 * Public Communicator Suspend/Resume APIs
 */

struct ncclMemManagerSuspendAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
  int flags;
};

static void ncclMemManagerSuspendAsyncJobFree(void* _job) {
  delete (struct ncclMemManagerSuspendAsyncJob*)_job;
}

static ncclResult_t ncclCommMemSuspendJob(struct ncclAsyncJob* job_) {
  struct ncclMemManagerSuspendAsyncJob* job = (struct ncclMemManagerSuspendAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclCommMemSuspend(job->comm, job->flags), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

struct ncclMemManagerResumeAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

static void ncclMemManagerResumeAsyncJobFree(void* _job) {
  delete (struct ncclMemManagerResumeAsyncJob*)_job;
}

static ncclResult_t ncclCommMemResumeJob(struct ncclAsyncJob* job_) {
  struct ncclMemManagerResumeAsyncJob* job = (struct ncclMemManagerResumeAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclCommMemResume(job->comm), ret, fail);

exit:
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommSuspend, ncclComm_t comm, int flags);
ncclResult_t ncclCommSuspend(ncclComm_t comm, int flags) {
  NCCL_NVTX3_FUNC_RANGE;

  if (flags != NCCL_SUSPEND_MEM && flags != NCCL_SUSPEND_GPU) return ncclGroupErrCheck(ncclInvalidArgument);
  NCCLCHECK(CommCheck(comm, "ncclCommSuspend", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));
  if (comm->memManager && (comm->memManager->suspendMode >= NCCL_SUSPEND_GPU ||
                           (flags == NCCL_SUSPEND_MEM && comm->memManager->suspendMode)))
    return ncclGroupErrCheck(ncclInvalidUsage);

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  struct ncclMemManagerSuspendAsyncJob* suspendJob = nullptr;
  struct ncclMemManagerTask* task = nullptr;
  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  if (flags == NCCL_SUSPEND_MEM || flags >= NCCL_SUSPEND_GPU) {
    if (ncclParamMemManagerDisable()) {
      WARN("MemManager: Suspend not supported, memory manager is disabled");
      ret = ncclInvalidUsage;
      goto fail;
    }
    // Check if manager is shared
    if (flags == NCCL_SUSPEND_MEM && comm->memManager && comm->memManager->refCount > 1) {
      WARN("Memory suspend not supported with split_share communicators (refCount=%d)", comm->memManager->refCount);
      ret = ncclInvalidUsage;
      goto fail;
    }
    INFO(NCCL_INIT, "ncclCommSuspend: rank %d mode %d", comm->rank, flags);
    if (ncclCommEnqueueRearch(comm)) {
      NEW_NOTHROW_GOTO(suspendJob, ncclMemManagerSuspendAsyncJob, ret, fail);
      suspendJob->comm = comm;
      suspendJob->flags = flags;
      NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)suspendJob, ncclCommMemSuspendJob,
                                        ncclMemManagerSuspendAsyncJobFree, comm),
                    ret, fail);
    } else {
      NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
      task->comm = comm;
      task->suspendMode = flags;
      ncclIntruQueueEnqueue(&comm->suspendTaskQueue, task);
      ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister); // Reuse to avoid creating a new task type
    }
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECKUPDATE(ncclGroupEndInternal(), ret);
  CUDACHECK(cudaSetDevice(saveDev));
  return ret;
fail:
  ncclMemManagerSuspendAsyncJobFree(suspendJob);
  free(task);
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommResume, ncclComm_t comm);
ncclResult_t ncclCommResume(ncclComm_t comm) {
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "ncclCommResume", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));
  if (!comm->memManager || !comm->memManager->released) return ncclGroupErrCheck(ncclInvalidUsage);

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: Resume not supported, memory manager is disabled");
    ret = ncclInvalidUsage;
    goto fail;
  }
  // Check if manager is shared
  if (comm->memManager && comm->memManager->refCount > 1) {
    WARN("Memory resume not supported with split_share communicators (refCount=%d)", comm->memManager->refCount);
    ret = ncclInvalidUsage;
    goto fail;
  }
  INFO(NCCL_INIT, "ncclCommResume: rank %d resuming all resources", comm->rank);
  if (ncclCommEnqueueRearch(comm)) {
    struct ncclMemManagerResumeAsyncJob* resumeJob;
    NEW_NOTHROW_GOTO(resumeJob, ncclMemManagerResumeAsyncJob, ret, fail);
    resumeJob->comm = comm;
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)resumeJob, ncclCommMemResumeJob,
                                      ncclMemManagerResumeAsyncJobFree, comm),
                  ret, fail);
  } else {
    struct ncclMemManagerTask* task;
    NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
    task->comm = comm;
    ncclIntruQueueEnqueue(&comm->resumeTaskQueue, task);
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister); // Reuse to avoid creating a new task type
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECKUPDATE(ncclGroupEndInternal(), ret);
  CUDACHECK(cudaSetDevice(saveDev));
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommMemStats, ncclComm_t comm, ncclCommMemStat_t stat, uint64_t* value);
ncclResult_t ncclCommMemStats(ncclComm_t comm, ncclCommMemStat_t stat, uint64_t* value) {
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "ncclCommMemStats", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));
  if (value == nullptr) return ncclInvalidArgument;

  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: MemStats not supported, memory manager is disabled");
    return ncclInvalidUsage;
  }

  if (comm->memManager == nullptr) {
    *value = 0;
    return ncclSuccess;
  }

  ncclMemManager* manager = comm->memManager;
  switch (stat) {
  case ncclStatGpuMemTotal:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatGpuMemPersist:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatGpuMemSuspend:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatGpuMemSuspended:
    // Boolean: 0=active, 1=suspended
    *value = manager->released ? 1 : 0;
    return ncclSuccess;
  default:
    return ncclInvalidArgument;
  }
}
