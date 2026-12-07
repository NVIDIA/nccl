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
#include "nvtx.h"
#include "param.h"
#include "group.h"
#include "enqueue.h"
#include "compiler.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <string.h>
#include <stdlib.h>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#include <vector>
#include <errno.h>

#define NCCL_MEM_MANAGER_RESUME_MAX_PRODUCERS 8

// Internal parameter to disable memory manager for testing
NCCL_PARAM(MemManagerDisable, "DISABLE_MEM_MANAGER", 0);
NCCL_PARAM(MemManagerResumePipeline, "MEM_MANAGER_RESUME_PIPELINE", 1);
NCCL_PARAM(MemManagerResumeProducers, "MEM_MANAGER_RESUME_PRODUCERS", 4);

namespace {

struct ImportStats {
  int expected = 0, restored = 0, failed = 0;
  size_t expectedBytes = 0, restoredBytes = 0, failedBytes = 0;
};

struct ImportTask {
  ncclDynMemEntry* entry;
  ncclIpcFd fd;
};

struct ImportQueue {
  std::mutex mutex;
  std::condition_variable cond;
  std::deque<ImportTask> tasks;
  int remainingProducers = 0;
  bool done = false;

  void init(int producers) {
    std::lock_guard<std::mutex> lock(mutex);
    remainingProducers = producers;
    done = producers == 0;
  }

  void push(ImportTask task) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      tasks.push_back(task);
    }
    cond.notify_one();
  }

  bool pop(ImportTask* task) {
    std::unique_lock<std::mutex> lock(mutex);
    cond.wait(lock, [&] { return done || !tasks.empty(); });
    if (tasks.empty()) return false;
    *task = tasks.front();
    tasks.pop_front();
    return true;
  }

  void producerDone(int count) {
    bool finished = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      remainingProducers -= count;
      if (remainingProducers == 0) {
        done = true;
        finished = true;
      }
    }
    if (finished) cond.notify_all();
  }
};

struct GetFdTask {
  ncclDynMemEntry* entry;
  CUmemGenericAllocationHandle handle;
};

struct GetFdWorker {
  ImportQueue* queue;
  ncclComm* comm;
  std::vector<GetFdTask> tasks;
  int noWarn;  // Inherit the caller's thread-local warning suppression setting.
  int failed = 0;
  size_t failedBytes = 0;
  ncclResult_t result = ncclSuccess;
};

static ncclDynMemP2pHandleInfo* findPeerInfo(ncclDynMemEntry* entry, ncclDynMemP2pHandleInfo* infos, int count) {
  for (int i = 0; i < count; ++i) {
    if (infos[i].ownerRank == entry->desc.imported.ownerRank &&
        infos[i].ptr == entry->desc.imported.ownerPtr && infos[i].size == entry->size) return infos + i;
  }
  return nullptr;
}

static ncclResult_t importBuffer(const ImportTask& task, int cudaDev, ImportStats* stats) {
  CUmemGenericAllocationHandle handle = 0;
  ncclResult_t result = ncclSuccess, mapResult = ncclSuccess;
  CUresult imported = CUPFN(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)task.fd,
                                                           CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
  int closed = ncclIpcFdClose(task.fd);
  if (closed != 0) WARN("MemManager: Pipeline FD close failed: %s", strerror(errno));
  if (imported != CUDA_SUCCESS) {
    ++stats->failed;
    stats->failedBytes += task.entry->size;
    WARN("MemManager: cuMemImportFromShareableHandle failed for ptr=%p (curet=%d)", task.entry->ptr, imported);
    return ncclUnhandledCudaError;
  }
  if (closed != 0) {
    result = ncclSystemError;
    goto cleanup;
  }
  mapResult = ncclCuMemMapAndSetAccess(task.entry->ptr, task.entry->size, handle, cudaDev);
  if (mapResult != ncclSuccess) {
    result = mapResult;
    goto cleanup;
  }
  task.entry->handle = handle;
  task.entry->state = ncclDynMemStateActive;
  ++stats->restored;
  stats->restoredBytes += task.entry->size;
  TRACE(NCCL_ALLOC, "MemManager: Successfully re-imported peer buffer ptr=%p from rank %d", task.entry->ptr,
        task.entry->desc.imported.ownerRank);
  return ncclSuccess;

cleanup:
  ++stats->failed;
  stats->failedBytes += task.entry->size;
  if (CUPFN(cuMemRelease(handle)) != CUDA_SUCCESS) {
    WARN("MemManager: Pipeline rollback failed ptr=%p handle=%llx", task.entry->ptr, (unsigned long long)handle);
    return result;
  }
  if (mapResult != ncclSuccess) {
    WARN("MemManager: ncclCuMemMapAndSetAccess failed for re-imported ptr=%p", task.entry->ptr);
  }
  return result;
}

static void getFdWorker(GetFdWorker* worker) {
  ncclDebugNoWarn = worker->noWarn;
  for (auto& task : worker->tasks) {
    if (COMPILER_ATOMIC_LOAD(worker->comm->abortFlag, std::memory_order_acquire)) break;
    const int owner = task.entry->desc.imported.ownerRank;
    ncclIpcFd fd = NCCL_INVALID_IPC_FD;
    ncclResult_t got = ncclProxyClientGetFdBlocking(worker->comm, owner, &task.handle, &fd);
    const bool failed = got != ncclSuccess || fd == NCCL_INVALID_IPC_FD;
    const bool aborted = COMPILER_ATOMIC_LOAD(worker->comm->abortFlag, std::memory_order_acquire);
    if (failed || aborted) {
      if (fd != NCCL_INVALID_IPC_FD && ncclIpcFdClose(fd) != 0) {
        WARN("MemManager: Pipeline FD close failed: %s", strerror(errno));
        worker->result = ncclSystemError;
      }
      if (failed) {
        ++worker->failed;
        worker->failedBytes += task.entry->size;
        worker->result = got != ncclSuccess ? got : ncclSystemError;
        WARN("MemManager: Failed to get FD from rank %d for ptr=%p", owner, task.entry->ptr);
      }
      if (aborted || worker->result != ncclSuccess) break;
      continue;
    }
    worker->queue->push({task.entry, fd});
  }
  worker->queue->producerDone(1);
}

static ncclResult_t reimportPeers(ncclComm* comm, ncclDynMemP2pHandleInfo* infos, int count,
                                  bool* pipelineUsed, ImportStats* stats) {
  const int64_t enabled = ncclParamMemManagerResumePipeline();
  const int64_t requestedProducers = ncclParamMemManagerResumeProducers();
  if ((enabled != 0 && enabled != 1) ||
      requestedProducers < 1 || requestedProducers > NCCL_MEM_MANAGER_RESUME_MAX_PRODUCERS) {
    WARN("MemManager: Invalid resume parameters (NCCL_MEM_MANAGER_RESUME_PIPELINE=%lld, "
         "NCCL_MEM_MANAGER_RESUME_PRODUCERS=%lld)",
         (long long)enabled, (long long)requestedProducers);
    return ncclInvalidArgument;
  }
  if (enabled == 0) return ncclSuccess;

  int matchedTasks = 0;
  for (auto* entry = comm->memManager->entries; entry; entry = entry->next) {
    if (!entry->isImportedFromPeer || entry->state != ncclDynMemStateReleased) continue;
    auto* info = findPeerInfo(entry, infos, count);
    // Leave the entire batch to the serial path if any peer handle is not POSIX FD.
    if (entry->handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR ||
        (info && info->handleType != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) return ncclSuccess;
    if (info) ++matchedTasks;
  }
  if (matchedTasks == 0) return ncclSuccess;
  CUcontext current = nullptr;
  if (CUPFN(cuCtxGetCurrent(&current)) != CUDA_SUCCESS || !current) return ncclUnhandledCudaError;

  ncclResult_t result = ncclSuccess;
  std::vector<GetFdTask> pendingTasks;
  std::vector<int> ownerIdx(comm->nRanks, -1), owners;
  for (auto* entry = comm->memManager->entries; entry; entry = entry->next) {
    if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) return ncclInternalError;
    if (!entry->isImportedFromPeer || entry->state != ncclDynMemStateReleased) continue;
    auto* info = findPeerInfo(entry, infos, count);
    const int owner = entry->desc.imported.ownerRank;
    if (!info) {
      ++stats->failed;
      stats->failedBytes += entry->size;
      result = ncclInternalError;
      WARN("MemManager: Could not find matching handle info for ptr=%p from rank %d", entry->ptr, owner);
      continue;
    }
    if (comm->peerInfo && comm->peerInfoValid && comm->peerInfo[owner].hostHash != comm->peerInfo[comm->rank].hostHash) {
      ++stats->failed;
      stats->failedBytes += entry->size;
      result = ncclInvalidUsage;
      WARN("MemManager: Cannot re-import peer buffer from rank %d (different node) using POSIX FD - skipping", owner);
      continue;
    }
    pendingTasks.push_back({entry, info->handleData});
    if (ownerIdx[owner] < 0) {
      ownerIdx[owner] = static_cast<int>(owners.size());
      owners.push_back(owner);
    }
  }
  int readyOwners = 0;
  for (int owner : owners) {
    if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) return ncclInternalError;
    auto* conn = &comm->gproxyConn[owner];
    const ncclResult_t connected = conn->initialized ? ncclSuccess :
      ncclProxyConnect(comm, TRANSPORT_P2P, 1, owner, conn);
    if (connected != ncclSuccess) {
      for (const auto& task : pendingTasks) {
        if (task.entry->desc.imported.ownerRank != owner) continue;
        ++stats->failed;
        stats->failedBytes += task.entry->size;
      }
    }
    if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) return ncclInternalError;
    if (connected != ncclSuccess) {
      result = connected;
      WARN("MemManager: Failed to connect to rank %d for peer FD requests", owner);
      ownerIdx[owner] = -1;
      continue;
    }
    ownerIdx[owner] = readyOwners++;
  }

  ImportQueue queue;
  GetFdWorker getFdWorkers[NCCL_MEM_MANAGER_RESUME_MAX_PRODUCERS];
  int producers = static_cast<int>(requestedProducers);
  if (producers > readyOwners) producers = readyOwners;
  for (const auto& task : pendingTasks) {
    const int slot = ownerIdx[task.entry->desc.imported.ownerRank];
    if (slot < 0) continue;
    getFdWorkers[slot % producers].tasks.push_back(task);
  }
  for (int i = 0; i < producers; ++i) {
    getFdWorkers[i].queue = &queue;
    getFdWorkers[i].comm = comm;
    getFdWorkers[i].noWarn = ncclDebugNoWarn;
  }

  ncclResult_t consumerResult = ncclSuccess;
  std::thread getFdThreads[NCCL_MEM_MANAGER_RESUME_MAX_PRODUCERS];
  int getFdStarted = 0;
  *pipelineUsed = true;
  queue.init(producers);
  for (int i = 0; i < producers; ++i) {
    bool threadFailed = false;
    STDTHREADCREATE_IMPL(getFdThreads[i], getFdWorker, threadFailed = true, &getFdWorkers[i]);
    if (threadFailed) {
      result = ncclSystemError;
      queue.producerDone(producers - i);
      break;
    }
    ++getFdStarted;
  }

  // The calling thread acts as the consumer.
  ImportTask task;
  while (queue.pop(&task)) {
    if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) {
      if (ncclIpcFdClose(task.fd) != 0) {
        WARN("MemManager: Pipeline FD close failed: %s", strerror(errno));
        consumerResult = ncclSystemError;
      }
      break;
    }
    consumerResult = importBuffer(task, comm->cudaDev, stats);
    if (consumerResult != ncclSuccess) break;
  }

  for (int i = 0; i < getFdStarted; ++i) {
    ncclResult_t joinResult = ncclThreadJoin(getFdThreads[i]);
    if (joinResult != ncclSuccess && result == ncclSuccess) result = joinResult;
  }
  for (const auto& task : queue.tasks) {
    if (ncclIpcFdClose(task.fd) != 0) {
      WARN("MemManager: Pipeline FD close failed: %s", strerror(errno));
      result = ncclSystemError;
    }
  }
  for (int i = 0; i < producers; ++i) {
    stats->failed += getFdWorkers[i].failed;
    stats->failedBytes += getFdWorkers[i].failedBytes;
    if (result == ncclSuccess) result = getFdWorkers[i].result;
  }
  if (result == ncclSuccess) result = consumerResult;
  if (result != ncclSuccess) return result;
  return COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) ? ncclInternalError : ncclSuccess;
}

static void freeUnusedBackup(ncclMemManager* manager) {
  if (manager->cpuBackupBuffer == nullptr || manager->cpuBackupUsage != 0) return;
  free(manager->cpuBackupBuffer);
  manager->cpuBackupBuffer = nullptr;
}

}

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
  mgr->totalPersist = 0;
  mgr->totalPersistImported = 0;
  mgr->totalScratch = 0;
  mgr->totalScratchImported = 0;
  mgr->totalOffload = 0;
  mgr->totalOffloadImported = 0;
  mgr->cpuBackupBuffer = nullptr;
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

    // Close shareable FD if valid (defensive cleanup for POSIX FD handle type)
    if (!entry->isImportedFromPeer && entry->desc.local.shareableHandleValid &&
        entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && entry->desc.local.shareableHandle.fd >= 0) {
      close(entry->desc.local.shareableHandle.fd);
      entry->desc.local.shareableHandle.fd = -1;
      entry->desc.local.shareableHandleValid = false;
    }

    // Only local entries have exportedPeerRanks (imported entries use desc.imported union member)
    if (!entry->isImportedFromPeer && entry->desc.local.exportedPeerRanks != nullptr) {
      free(entry->desc.local.exportedPeerRanks);
    }

    // Free the entry itself
    free(entry);
    entry = next;
  }

  free(mgr->cpuBackupBuffer);
  mgr->cpuBackupBuffer = nullptr;
  mgr->cpuBackupUsage = 0;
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

// Internal helper to create and track memory entry
static ncclResult_t ncclMemTrackInternal(struct ncclMemManager* manager, void* ptr, size_t size,
                                         CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                         ncclMemType_t memType, bool isImportedFromPeer, int ownerRank, int ownerDev,
                                         void* ownerPtr) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot track allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  // Persistent memory: atomic update only
  if (memType == ncclMemPersist) {
    if (isImportedFromPeer) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalPersistImported, size, std::memory_order_relaxed);
      TRACE(NCCL_ALLOC, "MemManager: Track Persistent Import ptr=%p size=%zu from rank=%d", ptr, size, ownerRank);
    } else {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalPersist, size, std::memory_order_relaxed);
      TRACE(NCCL_ALLOC, "MemManager: Track Persistent ptr=%p size=%zu dev=%d", ptr, size, manager->commCudaDev);
    }
    return ncclSuccess;
  }

  // Scratch/Offload: create linked list entry
  ncclDynMemEntry* entry = (ncclDynMemEntry*)malloc(sizeof(ncclDynMemEntry));
  if (entry == nullptr) {
    WARN("MemManager: Failed to allocate memory entry");
    return ncclSystemError;
  }

  // Initialize common fields
  memset(entry, 0, sizeof(ncclDynMemEntry));
  entry->ptr = ptr;
  entry->size = size;
  entry->handle = handle;
  entry->handleType = handleType;
  entry->memType = memType;
  entry->state = ncclDynMemStateActive;
  entry->cudaDev = manager->commCudaDev;
  entry->cpuBackup = nullptr;
  entry->isImportedFromPeer = isImportedFromPeer;

  // Initialize ownership-specific fields
  if (isImportedFromPeer) {
    entry->desc.imported.ownerRank = ownerRank;
    entry->desc.imported.ownerDev = ownerDev;
    entry->desc.imported.ownerPtr = ownerPtr;
  } else {
    if (handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      entry->desc.local.shareableHandle.fd = -1;  // avoid using 0 which is stdin
    }
    entry->desc.local.shareableHandleValid = false;
    entry->desc.local.numExportedPeers = 0;
    entry->desc.local.exportedPeersCapacity = 0;
    entry->desc.local.exportedPeerRanks = nullptr;
  }

  { // lock the mutex to add the entry to the linked list
    std::lock_guard<std::mutex> lock(manager->lock);
    // Add to linked list (prepend)
    entry->next = manager->entries;
    manager->entries = entry;
    manager->numEntries++;
  } // lock_guard automatically releases mutex

  // Update statistics
  if (isImportedFromPeer) {
    if (memType == ncclMemScratch) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalScratchImported, size, std::memory_order_relaxed);
    } else if (memType == ncclMemOffload) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffloadImported, size, std::memory_order_relaxed);
    }
    TRACE(NCCL_ALLOC, "MemManager: Track imported ptr=%p size=%zu type=%d from rank=%d entries=%d", ptr, size, memType,
          ownerRank, manager->numEntries);
  } else {
    if (memType == ncclMemScratch) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalScratch, size, std::memory_order_relaxed);
    } else if (memType == ncclMemOffload) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffload, size, std::memory_order_relaxed);
    }
    TRACE(NCCL_ALLOC, "MemManager: Track ptr=%p size=%zu type=%d dev=%d entries=%d", ptr, size, memType,
          manager->commCudaDev, manager->numEntries);
  }

  return ncclSuccess;
}

// Track a new allocation
ncclResult_t ncclMemTrack(struct ncclMemManager* manager, void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                          CUmemAllocationHandleType handleType, ncclMemType_t memType) {
  return ncclMemTrackInternal(manager, ptr, size, handle, handleType, memType, false, -1, -1, nullptr);
}

// Track imported allocation from peer
ncclResult_t ncclMemTrackImportFromPeer(struct ncclMemManager* manager, void* ptr, size_t size,
                                        CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                        ncclMemType_t memType, int ownerRank, int ownerDev, void* ownerPtr) {
  return ncclMemTrackInternal(manager, ptr, size, handle, handleType, memType, true, ownerRank, ownerDev, ownerPtr);
}

// Untrack a dynamic (scratch/offload) allocation
ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager* manager, void* ptr, struct ncclMemUntrackInfo* info) {
  if (info != nullptr) {
    info->memType = ncclMemPersist;
    info->dynMemState = ncclDynMemStateActive;
    info->dynMemSize = 0;
  }

  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;

  // Atomic check to avoid locking destroyed mutex
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot untrack allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  // Variables to save values before releasing lock
  bool found = false;
  size_t entrySize = 0;
  int numEntries COMPILER_ATTRIBUTE_UNUSED = 0;  // May be unused if TRACE compiled out
  bool isImportedFromPeer = false;
  ncclMemType_t memType = ncclMemScratch;

  {
    std::lock_guard<std::mutex> lock(manager->lock);

    ncclDynMemEntry* prev = nullptr;
    ncclDynMemEntry* entry = manager->entries;

    while (entry != nullptr) {
      if (entry->ptr == ptr) {
        // Remove from linked list
        if (prev == nullptr) {
          manager->entries = entry->next;
        } else {
          prev->next = entry->next;
        }
        manager->numEntries--;

        if (entry->cpuBackup != nullptr) {
          manager->cpuBackupUsage -= entry->size;
        }

        // Close shareable FD if valid (defensive cleanup for POSIX FD handle type)
        if (!entry->isImportedFromPeer && entry->desc.local.shareableHandleValid &&
            entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
            entry->desc.local.shareableHandle.fd >= 0) {
          close(entry->desc.local.shareableHandle.fd);
          entry->desc.local.shareableHandle.fd = -1;
          entry->desc.local.shareableHandleValid = false;
        }

        // Only local entries have exportedPeerRanks (imported entries use desc.imported union member)
        if (!entry->isImportedFromPeer && entry->desc.local.exportedPeerRanks != nullptr) {
          free(entry->desc.local.exportedPeerRanks);
        }

        // Save values before unlock for logging (may be unused if TRACE is compiled out)
        found = true;
        entrySize = entry->size;
        numEntries = manager->numEntries;
        isImportedFromPeer = entry->isImportedFromPeer;
        memType = entry->memType;
        if (info != nullptr) {
          info->memType = entry->memType;
          info->dynMemState = entry->state;
          info->dynMemSize = entry->size;
        }

        free(entry);
        freeUnusedBackup(manager);
        break;
      }
      prev = entry;
      entry = entry->next;
    }
  } // lock_guard automatically releases mutex

  // Update statistics for the dynamic entry we just removed (if any)
  if (found) {
    if (isImportedFromPeer) {
      if (memType == ncclMemScratch) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalScratchImported, entrySize, std::memory_order_relaxed);
      } else if (memType == ncclMemOffload) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalOffloadImported, entrySize, std::memory_order_relaxed);
      }
    } else {
      if (memType == ncclMemScratch) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalScratch, entrySize, std::memory_order_relaxed);
      } else if (memType == ncclMemOffload) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalOffload, entrySize, std::memory_order_relaxed);
      }
    }

    TRACE(NCCL_ALLOC, "MemManager: Untrack ptr=%p size=%zu entries=%d", ptr, entrySize, numEntries);
  }

  return ncclSuccess;
}

// Decrement the persistent-memory counter. No linked-list traversal.
ncclResult_t ncclMemUntrackPersist(struct ncclMemManager* manager, void* ptr, size_t size) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;

  // Atomic check to avoid touching a destroyed manager
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot untrack persistent allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  if (size > 0) {
    (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalPersist, size, std::memory_order_relaxed);
    TRACE(NCCL_ALLOC, "MemManager: Untrack Persistent ptr=%p size=%zu", ptr, size);
  }

  return ncclSuccess;
}

// Track that a buffer is being shared with a peer (for suspend/resume coordination)
// NOTE: Only for dynamic memory (scratch/offload) that's in the linked list.
// Persistent memory doesn't need export tracking since it's never suspended.
// Call this after allocating dynamic memory and the peer imports it.
ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot mark export for ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }
  std::lock_guard<std::mutex> lock(manager->lock);

  // Find entry in linked list (only contains scratch/offload, not persistent)
  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr && entry->ptr != ptr) {
    entry = entry->next;
  }

  if (entry == nullptr) {
    WARN("MemManager: Cannot mark export for ptr=%p - not found in tracked entries. "
         "Only dynamic memory (scratch/offload) needs export tracking for suspend/resume.",
         ptr);
    return ncclInternalError;
  }

  // Verify this is a local entry, not an imported one
  if (entry->isImportedFromPeer) {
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

/*
 * Internal: Suspend all dynamic memory with P2P coordination
 *
 * Order of operations:
 * 1. First pass: Unmap all peer-imported buffers
 * 2. Second pass: Offload local buffers to CPU and suspend physical memory
 */
ncclResult_t ncclCommMemSuspend(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: Suspend failed, memory manager is disabled");
    return ncclInvalidUsage;
  }
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclInvalidUsage;
  ncclMemManager* manager = comm->memManager;

  if (manager->released) {
    WARN("MemManager: Already suspended");
    return ncclInvalidUsage;
  }
  if (manager->cpuBackupBuffer != nullptr) {
    WARN("MemManager: Previous CPU backup buffer is still allocated (valid=%zu bytes)", manager->cpuBackupUsage);
    return ncclInvalidUsage;
  }

  ncclResult_t ret = ncclSuccess;
  size_t releasedScratch = 0;
  size_t releasedOffload = 0;
  size_t releasedPeerImport = 0;
  int releasedCount = 0;
  int peerImportCount = 0;
  size_t bufferSize = 0;
  size_t offset = 0;
  ncclDynMemEntry* entry = nullptr;

  CUDACHECK(cudaDeviceSynchronize());
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF), ret, fail);

  // Step 1: Unmap all peer-imported buffers first
  entry = manager->entries;
  while (entry != nullptr) {
    if (entry->isImportedFromPeer && entry->state == ncclDynMemStateActive) {
      TRACE(NCCL_ALLOC, "MemManager: Unmapping peer-imported buffer ptr=%p from rank %d", entry->ptr,
            entry->desc.imported.ownerRank);

      // Unmap our local mapping of the peer's memory
      CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));

      // Release our reference to the peer's handle if we have one
      // For same-process imports, handle may be 0 if the reference was already released after mapping
      if (entry->handle != 0) {
        CUCHECKIGNORE(cuMemRelease(entry->handle));
        entry->handle = 0;  // Clear invalid handle
      }

      entry->state = ncclDynMemStateReleased;
      releasedPeerImport += entry->size;
      peerImportCount++;
    }
    entry = entry->next;
  }

  // Step 2: Offload and release local memory
  for (auto* current = manager->entries; current; current = current->next) {
    if (!current->isImportedFromPeer && current->state != ncclDynMemStateReleased &&
        current->memType == ncclMemOffload) bufferSize += current->size;
  }
  if (bufferSize > 0) {
    NCCLCHECKGOTO(ncclCalloc((char**)&manager->cpuBackupBuffer, bufferSize), ret, fail);
  }
  entry = manager->entries;
  while (entry != nullptr) {
    // Skip buffer imported from peer
    if (entry->isImportedFromPeer) {
      entry = entry->next;
      continue;
    }

    // Skip already released
    if (entry->state == ncclDynMemStateReleased) {
      entry = entry->next;
      continue;
    }

    // For OFFLOAD type: copy to CPU backup first
    if (entry->memType == ncclMemOffload) {
      void* backup = (char*)manager->cpuBackupBuffer + offset;
      cudaError_t err = cudaMemcpy(backup, entry->ptr, entry->size, cudaMemcpyDeviceToHost);
      if (err != cudaSuccess) {
        WARN("MemManager: Failed to copy to CPU backup: %s", cudaGetErrorString(err));
        ret = ncclUnhandledCudaError;
        goto fail;
      }

      entry->cpuBackup = backup;
      offset += entry->size;
      manager->cpuBackupUsage += entry->size;
      releasedOffload += entry->size;
    } else {
      releasedScratch += entry->size;
    }

    // Close the shareable FD if valid (for POSIX handles)
    if (entry->desc.local.shareableHandleValid && entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
        entry->desc.local.shareableHandle.fd >= 0) {
      close(entry->desc.local.shareableHandle.fd);
      entry->desc.local.shareableHandle.fd = -1;
      entry->desc.local.shareableHandleValid = false;
    }

    // Unmap physical memory but keep virtual address reservation
    CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));

    // Release physical memory handle
    CUCHECKIGNORE(cuMemRelease(entry->handle));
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

  return ncclSuccess;

fail:
  freeUnusedBackup(manager);
  return ret;
}

/*
 * Internal: Resume previously suspended dynamic memory with P2P coordination
 *
 * Order of operations:
 * 1. First pass: Resume local memory (re-allocate, re-map, restore offloaded data)
 * 2. Exchange: AllGather new handle info for P2P buffers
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

  ncclResult_t ret = ncclSuccess;
  int restoredLocalCount = 0;
  size_t restoredLocalBytes = 0;
  ImportStats importStats;
  bool pipelineUsed = false;

  int localBroadcastCount = 0;
  int* allCounts = nullptr;
  int totalInfoCount = 0;
  ncclDynMemP2pHandleInfo* localInfos = nullptr;
  ncclDynMemP2pHandleInfo* allInfos = nullptr;

  // Step 1: Restore all local memory
  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr) {
    // Skip peer-imported entries
    if (entry->isImportedFromPeer) {
      entry = entry->next;
      continue;
    }

    // Skip entries that weren't released
    if (entry->state != ncclDynMemStateReleased) {
      entry = entry->next;
      continue;
    }

    // Re-create physical allocation
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = entry->cudaDev;
    prop.requestedHandleTypes = entry->handleType;

    CUmemGenericAllocationHandle newHandle;
    CUCHECKGOTO(cuMemCreate(&newHandle, entry->size, &prop, 0), ret, fail);

    // Re-map to the same virtual address and set access permissions for local device
    ret = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, entry->cudaDev);
    if (ret != ncclSuccess) {
      CUCHECKIGNORE(cuMemRelease(newHandle));
      entry->handle = 0;  // Clear to avoid dangling handle
      goto fail;
    }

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
          CUCHECKIGNORE(cuMemSetAccess((CUdeviceptr)entry->ptr, entry->size, &peerAccessDesc, 1));
          TRACE(NCCL_ALLOC, "MemManager: Restored peer access for ptr=%p to rank %d dev %d", entry->ptr, peerRank,
                peerDev);
        }
      }
    }

    // Update handle
    entry->handle = newHandle;

    // For OFFLOAD type: restore data from CPU backup
    if (entry->memType == ncclMemOffload && entry->cpuBackup != NULL) {
      cudaError_t err = cudaMemcpy(entry->ptr, entry->cpuBackup, entry->size, cudaMemcpyHostToDevice);
      // Pageable H2D may return before DMA completes; wait before committing the entry.
      if (err == cudaSuccess) err = cudaStreamSynchronize(0);
      if (err != cudaSuccess) {
        WARN("MemManager: Failed to restore or synchronize CPU backup: %s (backup preserved)", cudaGetErrorString(err));
        ret = ncclUnhandledCudaError;
        goto fail;
      }
    }

    entry->desc.local.shareableHandleValid = false;
    if (entry->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
      CUresult exportRet = CUPFN(cuMemExportToShareableHandle(&entry->desc.local.shareableHandle.fabricHandle,
                                                              newHandle, CU_MEM_HANDLE_TYPE_FABRIC, 0));
      if (exportRet != CUDA_SUCCESS) {
        WARN("MemManager: cuMemExportToShareableHandle (FABRIC) failed for ptr=%p", entry->ptr);
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));
        CUCHECKIGNORE(cuMemRelease(newHandle));
        entry->handle = 0;
        ret = ncclUnhandledCudaError;
        goto fail;
      }
      entry->desc.local.shareableHandleValid = true;
    }

    if (entry->cpuBackup != nullptr) {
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
  freeUnusedBackup(manager);

  // Step 2: Barrier to ensure all ranks have resumed their local memory
  if (comm->bootstrap != nullptr) {
    INFO(NCCL_ALLOC, "MemManager: rank %d resumed %d local entries, waiting at barrier", comm->rank,
         restoredLocalCount);
    ret = bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF);
    if (ret != ncclSuccess) {
      WARN("MemManager: Barrier failed during resume");
      return ret;
    }
  }

  /*
   * Step 3: Exchange new handle info for P2P coordination
   *
   * Each rank broadcasts info about its local buffers that have peers.
   * We use a simple approach: each rank sends to all peers that imported its buffers.
   */

  // Count local buffers that have peers (need to broadcast new handle info)
  localBroadcastCount = 0;
  entry = manager->entries;
  while (entry != nullptr) {
    if (!entry->isImportedFromPeer && entry->desc.local.numExportedPeers > 0 && entry->state == ncclDynMemStateActive) {
      localBroadcastCount++;
    }
    entry = entry->next;
  }

  // Gather counts from all ranks using AllGather
  if (comm->bootstrap != nullptr && comm->nRanks > 1) {
    // Allocate buffer for all counts
    allCounts = (int*)malloc(comm->nRanks * sizeof(int));
    if (allCounts == nullptr) {
      WARN("MemManager: Failed to allocate allCounts");
      return ncclSystemError;
    }
    memset(allCounts, 0, comm->nRanks * sizeof(int));
    allCounts[comm->rank] = localBroadcastCount;

    // AllGather counts: each rank contributes sizeof(int) at its position
    ret = bootstrapAllGather(comm->bootstrap, allCounts, sizeof(int));
    if (ret != ncclSuccess) {
      free(allCounts);
      WARN("MemManager: AllGather counts failed");
      return ret;
    }

    // Calculate total and offsets
    int* offsets = (int*)malloc(comm->nRanks * sizeof(int));
    if (offsets == nullptr) {
      free(allCounts);
      return ncclSystemError;
    }

    totalInfoCount = 0;
    for (int r = 0; r < comm->nRanks; r++) {
      offsets[r] = totalInfoCount;
      totalInfoCount += allCounts[r];
    }

    if (totalInfoCount > 0) {
      // Prepare local info to send
      int localAllocCount = localBroadcastCount > 0 ? localBroadcastCount : 1;
      localInfos = (ncclDynMemP2pHandleInfo*)malloc(localAllocCount * sizeof(ncclDynMemP2pHandleInfo));
      if (localInfos == nullptr) {
        free(allCounts);
        free(offsets);
        return ncclSystemError;
      }

      int idx = 0;
      entry = manager->entries;
      while (entry != nullptr && idx < localBroadcastCount) {
        if (!entry->isImportedFromPeer && entry->desc.local.numExportedPeers > 0 &&
            entry->state == ncclDynMemStateActive) {
          localInfos[idx].ptr = entry->ptr;
          localInfos[idx].ownerRank = comm->rank;
          localInfos[idx].ownerDev = entry->cudaDev;
          localInfos[idx].size = entry->size;
          localInfos[idx].handleType = entry->handleType;

          if (entry->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
            // For FABRIC: copy the exported fabric handle (can be shared directly)
            if (entry->desc.local.shareableHandleValid) {
              memcpy(&localInfos[idx].fabricHandle, &entry->desc.local.shareableHandle.fabricHandle,
                     sizeof(CUmemFabricHandle));
            } else {
              ATTN("MemManager: FABRIC handle not valid for entry ptr=%p", entry->ptr);
            }
          } else {
            // For POSIX FD: store the cuMem handle (for FD conversion via proxy)
            memcpy(&localInfos[idx].handleData, &entry->handle, sizeof(CUmemGenericAllocationHandle));
          }

          idx++;
        }
        entry = entry->next;
      }

      // Allocate buffer for all infos
      allInfos = (ncclDynMemP2pHandleInfo*)malloc(totalInfoCount * sizeof(ncclDynMemP2pHandleInfo));
      if (allInfos == nullptr) {
        free(allCounts);
        free(offsets);
        free(localInfos);
        return ncclSystemError;
      }

      // Copy local data to correct position
      if (localBroadcastCount > 0) {
        memcpy(allInfos + offsets[comm->rank], localInfos, localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
      }

      // Exchange using Send/Recv (send first, then receive to avoid deadlock)
      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && localBroadcastCount > 0) {
          ret = bootstrapSend(comm->bootstrap, r, 0xFEED, localInfos,
                              localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) {
            WARN("MemManager: Send to rank %d failed - handle exchange incomplete", r);
            free(offsets);
            free(allCounts);
            free(localInfos);
            free(allInfos);
            return ret;
          }
        }
      }

      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && allCounts[r] > 0) {
          ret = bootstrapRecv(comm->bootstrap, r, 0xFEED, allInfos + offsets[r],
                              allCounts[r] * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) {
            WARN("MemManager: Recv from rank %d failed - handle exchange incomplete", r);
            free(offsets);
            free(allCounts);
            free(localInfos);
            free(allInfos);
            return ret;
          }
        }
      }
    }

    free(offsets);
  }

  /*
   * Step 4: Re-import peer buffers using exchanged handle info
   */

  // Snapshot the expected peer restore counts and bytes before changing entry states.
  for (auto* current = manager->entries; current; current = current->next) {
    if (!current->isImportedFromPeer || current->state != ncclDynMemStateReleased) continue;
    ++importStats.expected;
    importStats.expectedBytes += current->size;
  }

  NCCLCHECKGOTO(reimportPeers(comm, allInfos, totalInfoCount, &pipelineUsed, &importStats), ret, peer_done);
  entry = pipelineUsed ? nullptr : manager->entries;
  // Use the serial path only if the pipeline did not take over.
  while (entry != nullptr) {
    if (entry->isImportedFromPeer && entry->state == ncclDynMemStateReleased) {
      // Find matching info from AllGather results
      ncclDynMemP2pHandleInfo* matchedInfo = findPeerInfo(entry, allInfos, totalInfoCount);

      if (matchedInfo == nullptr) {
        ++importStats.failed;
        importStats.failedBytes += entry->size;
        ATTN("MemManager: Could not find matching handle info for ptr=%p from rank %d", entry->ptr,
             entry->desc.imported.ownerRank);
        entry = entry->next;
        continue;
      }

      TRACE(NCCL_ALLOC, "MemManager: Re-importing peer buffer ptr=%p from rank %d (owner ptr=%p)", entry->ptr,
            entry->desc.imported.ownerRank, matchedInfo->ptr);

      CUmemGenericAllocationHandle newHandle;
      CUresult curet;

      if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        // POSIX FD handles only work within the same node - check hostHash
        if (comm->peerInfo && comm->peerInfoValid &&
            comm->peerInfo[entry->desc.imported.ownerRank].hostHash != comm->peerInfo[comm->rank].hostHash) {
          ++importStats.failed;
          importStats.failedBytes += entry->size;
          ATTN("MemManager: Cannot re-import peer buffer from rank %d (different node) using POSIX FD - skipping",
               entry->desc.imported.ownerRank);
          entry = entry->next;
          continue;
        }

        // For POSIX FD: We need to get the FD from the owner
        // Use proxy to convert cuMem handle to FD
        ncclIpcFd fd = NCCL_INVALID_IPC_FD;

        // The handleData contains the cuMem handle - request FD conversion
        ret = ncclProxyClientGetFdBlocking(comm, entry->desc.imported.ownerRank, &matchedInfo->handleData, &fd);
        if (ret != ncclSuccess || fd == NCCL_INVALID_IPC_FD) {
          ++importStats.failed;
          importStats.failedBytes += entry->size;
          ATTN("MemManager: Failed to get FD from rank %d for ptr=%p", entry->desc.imported.ownerRank, entry->ptr);
          if (ret == ncclSuccess) ret = ncclSystemError;
          entry = entry->next;
          continue;
        }

        curet = CUPFN(cuMemImportFromShareableHandle(&newHandle, (void*)(uintptr_t)fd,
                                                     CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        ncclIpcFdClose(fd);
      } else if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
        // For FABRIC: Import directly using the fabric handle
        curet =
          CUPFN(cuMemImportFromShareableHandle(&newHandle, &matchedInfo->fabricHandle, CU_MEM_HANDLE_TYPE_FABRIC));
      } else {
        ++importStats.failed;
        importStats.failedBytes += entry->size;
        ATTN("MemManager: Unknown handle type %d for peer import", matchedInfo->handleType);
        entry = entry->next;
        continue;
      }

      if (curet != CUDA_SUCCESS) {
        ++importStats.failed;
        importStats.failedBytes += entry->size;
        ATTN("MemManager: cuMemImportFromShareableHandle failed for ptr=%p (curet=%d)", entry->ptr, curet);
        entry = entry->next;
        continue;
      }

      // Re-map to the same virtual address and set access permissions
      ncclResult_t mapResult = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, comm->cudaDev);
      if (mapResult != ncclSuccess) {
        ++importStats.failed;
        importStats.failedBytes += entry->size;
        CUCHECKIGNORE(cuMemRelease(newHandle));
        entry->handle = 0;
        ATTN("MemManager: ncclCuMemMapAndSetAccess failed for re-imported ptr=%p", entry->ptr);
        entry = entry->next;
        continue;
      }

      entry->handle = newHandle;
      entry->state = ncclDynMemStateActive;
      importStats.restored++;
      importStats.restoredBytes += entry->size;

      TRACE(NCCL_ALLOC, "MemManager: Successfully re-imported peer buffer ptr=%p from rank %d", entry->ptr,
            entry->desc.imported.ownerRank);
    }
    entry = entry->next;
  }

peer_done:
  if (ret == ncclSuccess && importStats.restored != importStats.expected) ret = ncclInternalError;
  if (ret != ncclSuccess) {
    WARN("MemManager: Peer restore summary comm=%p rank=%d result=%d "
         "expected=%d restored=%d failed=%d unprocessed=%d "
         "bytes_expected=%zu bytes_restored=%zu bytes_failed=%zu bytes_unprocessed=%zu",
         (void*)comm, comm->rank, (int)ret,
         importStats.expected, importStats.restored, importStats.failed,
         importStats.expected - importStats.restored - importStats.failed,
         importStats.expectedBytes, importStats.restoredBytes, importStats.failedBytes,
         importStats.expectedBytes - importStats.restoredBytes - importStats.failedBytes);
  }
  // Reuse the count buffer to agree on restore results before committing the resumed state.
  if (comm->bootstrap != nullptr && comm->nRanks > 1) {
    allCounts[comm->rank] = (int)ret;
    NCCLCHECKGOTO(bootstrapAllGather(comm->bootstrap, allCounts, sizeof(int)), ret, fail);
    for (int r = 0; r < comm->nRanks; ++r) {
      if (allCounts[r] != ncclSuccess) {
        ret = (ncclResult_t)allCounts[r];
        WARN("MemManager: Peer restore failed on rank %d (result=%d)", r, (int)ret);
        goto fail;
      }
    }
  }
  if (ret != ncclSuccess) goto fail;
  manager->released = 0;
  INFO(NCCL_ALLOC, "MemManager: rank %d resumed %d local + %d peer entries (%zu + %zu bytes)", comm->rank,
       restoredLocalCount, importStats.restored, restoredLocalBytes, importStats.restoredBytes);

  // Cleanup
  free(allCounts);
  free(localInfos);
  free(allInfos);

  return ncclSuccess;

fail:
  freeUnusedBackup(manager);
  free(allCounts);
  free(localInfos);
  free(allInfos);
  return ret;
}

/*
 * Public Communicator Suspend/Resume APIs
 */

struct ncclMemManagerSuspendAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

static void ncclMemManagerSuspendAsyncJobFree(void* _job) {
  delete (struct ncclMemManagerSuspendAsyncJob*)_job;
}

static ncclResult_t ncclCommMemSuspendJob(struct ncclAsyncJob* job_) {
  struct ncclMemManagerSuspendAsyncJob* job = (struct ncclMemManagerSuspendAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;

  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclCommMemSuspend(job->comm), ret, fail);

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

  NCCLCHECK(CommCheck(comm, "ncclCommSuspend", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  struct ncclMemManagerSuspendAsyncJob* suspendJob = nullptr;
  struct ncclMemManagerTask* task = nullptr;
  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  if (flags & NCCL_SUSPEND_MEM) {
    if (ncclParamMemManagerDisable()) {
      WARN("MemManager: Suspend not supported, memory manager is disabled");
      ret = ncclInvalidUsage;
      goto fail;
    }
    // Check if manager is shared
    if (comm->memManager && comm->memManager->refCount > 1) {
      WARN("Memory suspend not supported with split_share communicators (refCount=%d)", comm->memManager->refCount);
      ret = ncclInvalidUsage;
      goto fail;
    }
    INFO(NCCL_INIT, "ncclCommSuspend: rank %d suspending memory", comm->rank);
    if (ncclParamEnqueueRearchEnable()) {
      NEW_NOTHROW_GOTO(suspendJob, ncclMemManagerSuspendAsyncJob, ret, fail);
      suspendJob->comm = comm;
      NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)suspendJob, ncclCommMemSuspendJob,
                                        ncclMemManagerSuspendAsyncJobFree, comm),
                    ret, fail);
    } else {
      NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
      task->comm = comm;
      ncclIntruQueueEnqueue(&comm->suspendTaskQueue, task);
      ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister); // Reuse to avoid creating a new task type
    }
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (comm && !comm->config.blocking) NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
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
  if (ncclParamEnqueueRearchEnable()) {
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
  NCCLCHECK(ncclGroupEndInternal());
  if (comm && !comm->config.blocking) NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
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
