/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "checks.h"
#include "comm.h"
#include "graph.h"
#include "utils.h"
#include "shmutils.h"
#include "p2p.h"
#include "transport.h"
#include "mem_manager.h"
#include "shm.h"
#include "register_inline.h"

enum p2pType {
  P2P_DIRECT,
  P2P_INTERMEDIATE,
  P2P_IPC,
  P2P_CUMEM
};

struct ncclP2pBuff {
  void* directPtr;
  size_t size;
  ncclIpcDesc ipcDesc;
};

struct ncclP2pRequest {
  size_t size;
  int refcount;
  int peerRank;
  bool directMap;
  CUmemAllocationHandleType cuMemHandleType;
};

struct p2pConnectInfo {
  int rank;
  int read;
  int noLL128;
  struct ncclP2pBuff p2pBuff;
  // Used by CE memcpy
  ncclShmIpcDesc_t desc;
};
static_assert(sizeof(struct p2pConnectInfo) <= CONNECT_SIZE, "p2pConnectInfo is too large");

struct p2pIpcExpInfo {
  ncclIpcDesc ipcDesc;
  bool legacyIpcCap;
  ncclIpcFd impFd;
  size_t size;
  uintptr_t offset;
  // Re-export each physical segment from its current owner VA on GPU resume.
  int ownerRank;
  int ownerDev;
  void* ownerPtr;
};

struct p2pShm {
  struct ncclSendMem sendMem;
  struct ncclRecvMem recvMem;
};
struct p2pShmProxyInfo {
  // Shared memory between proxy and receiving GPU
  struct p2pShm* shm;
  struct p2pShm* devShm;
  ncclShmIpcDesc_t desc;

  // Intermediate step for sender
  struct ncclRecvMem* ceRecvMem;
  char* ceDevBuff;

  // Receiver buffer
  char* recvFifo;

  // Used by CE memcpy progress only
  uint64_t step;
  cudaStream_t stream;
  cudaEvent_t events[NCCL_STEPS];
};
static_assert(sizeof(p2pConnectInfo) <= CONNECT_SIZE, "P2P Connect info is too large");

struct p2pResources {
  enum p2pType type;
  union {
    struct ncclSendMem* sendDevMem;
    struct ncclRecvMem* recvDevMem;
  };
  void* sendMemIpc;
  int sendMemSameProc;
  void* recvMemIpc;
  int recvMemSameProc;
  // CE memcpy support
  struct p2pShmProxyInfo proxyInfo;
  struct p2pShm* shm;
  struct p2pShm* devShm;
  ncclShmIpcDesc_t desc;
};

// cuMem API support
struct p2pCuMemProxyInfo {
  struct ncclP2pBuff p2pBuff;
};

#include <sys/types.h>

NCCL_PARAM(LegacyCudaRegister, "LEGACY_CUDA_REGISTER", 0);
#define NCCL_P2P_MAX_PHYSICAL_SEGMENTS 8192

/* Convert a PCI busId string into a local cudaDev device index (cf. CUDA_VISIBLE_DEVICES) */
static int busIdToCudaDev(int64_t busId) {
  int ndev;
  if (!CUDASUCCESS(cudaGetDeviceCount(&ndev))) return -1;
  for (int i = 0; i < ndev; i++) {
    char devBusIdStr[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    if (!CUDASUCCESS(cudaDeviceGetPCIBusId(devBusIdStr, NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE, i))) return -1;
    int64_t devBusId;
    NCCLCHECK(busIdToInt64(devBusIdStr, &devBusId));
    if (busId == devBusId) return i;
  }
  // BusId was not found in our locally visible CUDA devices
  return -1;
}

// CE memcpy support
NCCL_PARAM(P2pUseCudaMemcpy, "P2P_USE_CUDA_MEMCPY", 0);
static int useMemcpy = 0;
static void initCeOperation();

/* Determine if two peers can communicate through p2p */
ncclResult_t p2pCanConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* info1,
                           struct ncclPeerInfo* info2) {
  initCeOperation();

  // Check topology / p2p level.
  int intermediateRank;
  int isCrossClique;
  NCCLCHECK(ncclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, ret, NULL, &intermediateRank, NULL,
                             &isCrossClique));
  if (*ret == 0) return ncclSuccess;
  if (intermediateRank != -1) {
    if (useMemcpy) *ret = 0;
    return ncclSuccess;
  }

  // Cross-clique MNNVL is preferred because its peer is absent from this rank's topology.
  if (!isCrossClique) {
    int useNet = 0;
    NCCLCHECK(ncclTopoCheckNet(comm->topo, info1->rank, info2->rank, &useNet));
    if (useNet) {
      *ret = 0;
      return ncclSuccess;
    }
  }

  if (info1->hostHash != comm->peerInfo[comm->rank].hostHash || info1->hostHash != info2->hostHash) {
    // If either peer is non-local then we are done.
    return ncclSuccess;
  }

  // Convert the peer's busId into a local cudaDev index (cf. CUDA_VISIBLE_DEVICES)
  int cudaDev1 = busIdToCudaDev(info1->busId);
  int cudaDev2 = busIdToCudaDev(info2->busId);
  if (cudaDev1 == -1 || cudaDev2 == -1) {
#if CUDART_VERSION >= 10010
    // CUDA 10.1 and later can use P2P with invisible devices.
    return ncclSuccess;
#else
    // Peer's CUDA device is not visible in this process : we can't communicate with it.
    *ret = 0;
    return ncclSuccess;
#endif
  }

  // Check that CUDA can do P2P
  int p2p;
  if (cudaDev1 == cudaDev2) {
    // This is useful for multi-rank GPUs. cudaDeviceCanAccessPeer would indicate that it is not allowed.
    p2p = 1;
  } else if (!CUDASUCCESS(cudaDeviceCanAccessPeer(&p2p, cudaDev1, cudaDev2))) {
    INFO(NCCL_INIT | NCCL_P2P, "peer query failed between dev %d(=%lx) and dev %d(=%lx)", cudaDev1, info1->busId,
         cudaDev2, info2->busId);
    *ret = 0;
    return ncclSuccess;
  }

  // This will always fail when using NCCL_CUMEM_ENABLE=1
  if (p2p != 0 && !ncclCuMemEnable()) {
    // Cached result of the legacyIPC detection
    static int legacyIPC = -1;
    if (legacyIPC >= 0) {
      *ret = legacyIPC;
      return ncclSuccess;
    }
    // Check that legacy IPC support is available (WSL WAR)
    char* dummy;
    cudaIpcMemHandle_t ipc;
    NCCLCHECK(ncclCudaMalloc(&dummy, CUDA_IPC_MIN, comm->memManager, ncclMemOffload, ncclMemNoFlags));
    if (!CUDASUCCESS(cudaIpcGetMemHandle(&ipc, dummy))) {
      INFO(NCCL_INIT | NCCL_P2P, "Legacy IPC not supported");
      *ret = 0;
    }
    NCCLCHECK(ncclCudaFree(dummy, comm->memManager));
    legacyIPC = *ret;
    return ncclSuccess;
  }

  if (p2p == 0) {
    INFO(NCCL_INIT | NCCL_P2P, "Could not enable P2P between dev %d(=%lx) and dev %d(=%lx)", cudaDev1, info1->busId,
         cudaDev2, info2->busId);
    *ret = 0;
    return ncclSuccess;
  }
  return ncclSuccess;
}

#define TRACE_DUMP_IPC(DEVIPC) \
  do { \
    unsigned long* devIpc = (unsigned long*)(DEVIPC); \
    TRACE(P2P, "IPC: %016lx %016lx %016lx %016lx", devIpc[0], devIpc[1], devIpc[2], devIpc[3]); \
    TRACE(P2P, "IPC: %016lx %016lx %016lx %016lx", devIpc[4], devIpc[5], devIpc[6], devIpc[7]); \
  } while (0)

// cuMem API support
ncclResult_t ncclP2pAllocateShareableBuffer(size_t size, CUmemAllocationHandleType cuMemHandleType, int refcount,
                                            ncclIpcDesc* ipcDesc, void** ptr, int peerRank,
                                            struct ncclMemManager* manager, ncclMemType_t memtype, unsigned flags,
                                            bool skipLegacyIpcExport) {
  void* buffer = nullptr;
  if (ncclCuMemEnable()) {
#if CUDART_VERSION >= 11030
    ncclResult_t ret = ncclSuccess;
    ncclIpcDesc desc = {};
    desc.cuMemHandleType = cuMemHandleType;
    CUmemGenericAllocationHandle handle;
    int retained = 0;
    NCCLCHECK(ncclCuMemAlloc(&buffer, &handle, cuMemHandleType, size, manager, memtype, flags));
    if (manager != nullptr && peerRank >= 0) {
      NCCLCHECKGOTO(ncclDynMemMarkExportToPeer(manager, buffer, peerRank), ret, fail);
    }
    if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // Return the native cuMem handle for later Export/Import via UDS
      memcpy(&desc.cuDesc.data, &handle, sizeof(handle));
    } else {
      CUCHECKGOTO(cuMemExportToShareableHandle(&desc.cuDesc, handle, cuMemHandleType, 0), ret, fail);
    }
    if (refcount) {
      memcpy(&desc.memHandle, &handle, sizeof(handle));
      for (; retained < refcount; ++retained) {
        CUmemGenericAllocationHandle retainedHandle;
        CUCHECKGOTO(cuMemRetainAllocationHandle(&retainedHandle, buffer), ret, fail);
      }
    }
    *ipcDesc = desc;
    goto exit;
  fail:
    for (int i = 0; i < retained; ++i) CUCHECKIGNORE(cuMemRelease(handle));
    NCCLCHECKIGNORE(ncclCuMemFree(buffer, manager), ret);
    return ret;
#else
    return ncclInternalError;
#endif
  } else {
    // Allocate a CUDA buffer and generate an IPC handle for it
    NCCLCHECK(ncclCudaCalloc((char**)&buffer, size, manager));
    // Intra-process P2P/direct mappings consume directPtr and do not need a
    // legacy IPC handle. Exporting one invalidates peer access on Windows MCDM.
    if (!skipLegacyIpcExport) {
      cudaError_t res = cudaIpcGetMemHandle(&ipcDesc->devIpc, buffer);
      if (res != cudaSuccess) {
        WARN("cudaIpcGetMemHandle failed : %s", cudaGetErrorString(res));
        ncclCudaFree(buffer, manager);
        CUDACHECK(res);
      }
    }
  }
#if CUDART_VERSION >= 11030
exit:
#endif
  *ptr = buffer;
  INFO_LOC(NCCL_P2P | NCCL_ALLOC, "Allocated shareable buffer %p size %zu ipcDesc %p", *ptr, size, ipcDesc);

  return ncclSuccess;
}

ncclResult_t ncclP2pFreeShareableBuffer(ncclIpcDesc* ipcDesc) {
  return ncclSuccess;
}

ncclResult_t ncclP2pImportShareableBuffer(struct ncclComm* comm, int peer, size_t size, ncclIpcDesc* ipcDesc,
                                          void** devMemPtr, void* ownerPtr, unsigned flags) {
  if (ncclCuMemEnable()) {
#if CUDART_VERSION >= 11030
    ncclResult_t ret = ncclSuccess;
    ncclIpcFd fd = NCCL_INVALID_IPC_FD;
    CUmemGenericAllocationHandle handle = 0;
    CUdeviceptr dptr = 0;
    bool mapped = false;
    CUmemAllocationHandleType cuMemHandleType = ipcDesc->cuMemHandleType;
    ncclCuDesc* cuDesc = &ipcDesc->cuDesc;
    CUmemAllocationProp prop = {};
    CUmemAccessDesc accessDesc = {};
    size_t granularity = 0;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = cuMemHandleType;
    prop.location.id = comm->cudaDev;
    CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    ALIGN_SIZE(size, granularity);

    // Import and map the remote memory descriptor to the local GPU
    if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // Send cuMem handle to remote for conversion to an fd
      NCCLCHECKGOTO(ncclProxyClientGetFdBlocking(comm, peer, &cuDesc->data, &fd), ret, fail);
      INFO(NCCL_P2P, "UDS converted handle 0x%lx to fd %lld on remote peer %d", *(uint64_t*)&cuDesc->data,
           (long long)fd, peer);
      CUCHECKGOTO(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)fd, cuMemHandleType), ret, fail);
    } else {
      CUCHECKGOTO(cuMemImportFromShareableHandle(&handle, cuDesc, cuMemHandleType), ret, fail);
    }
    CUCHECKGOTO(cuMemAddressReserve(&dptr, size, /* alignment */ 0, /* addr */ 0, /* flags */ 0), ret, fail);
    CUCHECKGOTO(cuMemMap(dptr, size, /* offset */ 0, handle, /* flags */ 0), ret, fail);
    mapped = true;

    TRACE(NCCL_P2P, "Imported shareable buffer size %zu handle 0x%llx dptr %p", size, handle, (void*)dptr);

    // Allow access by the local GPU
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = comm->cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUCHECKGOTO(cuMemSetAccess(dptr, size, &accessDesc, 1), ret, fail);
    TRACE(NCCL_P2P, "Set Access for %p size %zu on dev %d", (void*)dptr, size, accessDesc.location.id);
    goto cleanup;

  fail:
    if (mapped) CUCHECKIGNORE(cuMemUnmap(dptr, size));
    if (dptr) CUCHECKIGNORE(cuMemAddressFree(dptr, size));
    if (handle) CUCHECKIGNORE(cuMemRelease(handle));
  cleanup:
    // Do not retry close: the descriptor may already be released on error.
    if (fd != NCCL_INVALID_IPC_FD) {
      int closeResult = ncclIpcFdClose(fd);
      fd = NCCL_INVALID_IPC_FD;
      if (closeResult == -1 && ret == ncclSuccess) {
        WARN("Call to close failed: %s", strerror(errno));
        ret = ncclSystemError;
        goto fail;
      }
    }
    if (ret != ncclSuccess) return ret;

    // Imported views carry a MEM retention hint independently of the owner's type.
    NCCLCHECKGOTO(ncclMemTrackImportFromPeer(comm->memManager, (void*)dptr, size, handle, cuMemHandleType, flags, peer,
                                             comm->peerInfo[peer].cudaDev, ownerPtr),
                  ret, fail);
    *devMemPtr = (void*)dptr;
    goto exit;
#else
    return ncclInternalError;
#endif
  } else {
    // Legacy CUDA IPC
    CUDACHECK(cudaIpcOpenMemHandle(devMemPtr, ipcDesc->devIpc, cudaIpcMemLazyEnablePeerAccess));
  }

#if CUDART_VERSION >= 11030
exit:
#endif
  INFO_LOC(NCCL_P2P, "Imported shareable buffer device %d size %zu ptr %p", comm->cudaDev, size, *devMemPtr);

  return ncclSuccess;
}

// Setting this to non zero causes P2P to use Reads rather than Writes
NCCL_PARAM(P2pReadEnable, "P2P_READ_ENABLE", -2);
NCCL_PARAM(P2pDirectDisable, "P2P_DIRECT_DISABLE", 0);

#define P2P_SAME_PID(MYINFO, PEERINFO) \
  ((MYINFO->hostHash == PEERINFO->hostHash) && (MYINFO->pidHash == PEERINFO->pidHash))

// Legacy allocations already share their address within the process; only peer access is missing.
static ncclResult_t p2pEnableLegacyPeerAccess(struct ncclComm* comm, int peerRank) {
  int peerDev = comm->peerInfo[peerRank].cudaDev;
  // MLOPart siblings also share physical GPU memory without enabling peer access.
  if (peerDev == comm->cudaDev || comm->peerInfo[peerRank].busId == comm->busId) {
    return ncclSuccess;
  }
  int savedDev;
  CUDACHECK(cudaGetDevice(&savedDev));
  CUDACHECK(cudaSetDevice(peerDev));
  cudaError_t peerAccessErr = cudaDeviceEnablePeerAccess(comm->cudaDev, 0);
  if (peerAccessErr == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    peerAccessErr = cudaSuccess;
  }
  CUDACHECK(cudaSetDevice(savedDev));
  CUDACHECK(peerAccessErr);
  return ncclSuccess;
}

static ncclResult_t p2pEnableVmmPeerAccess(void* userbuff, size_t size, int peerDev) {
  CUmemGenericAllocationHandle handle;
  CUresult status = CUPFN(cuMemRetainAllocationHandle(&handle, userbuff));
  if (status != CUDA_SUCCESS) {
    WARN("Failed to query VMM allocation for buffer %p: CUDA error %d", userbuff, status);
    return ncclUnhandledCudaError;
  }
  CUCHECK(cuMemRelease(handle));

  CUmemAccessDesc accessDesc = {};
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = peerDev;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  const CUdeviceptr userPtr = (CUdeviceptr)userbuff;
  const CUdeviceptr userEnd = userPtr + size;
  CUdeviceptr base = 0;
  CUdeviceptr segment = userPtr;
  bool needsAccess = CUPFN(cuMemGetAccess) == nullptr;
  while (segment < userEnd) {
    CUdeviceptr segmentBase;
    size_t segmentSize;
    CUCHECK(cuMemGetAddressRange(&segmentBase, &segmentSize, segment));
    // Some drivers report a zero base for CPU-backed mappings. The first
    // pointer can be inside a mapping, so recover its base from known boundaries.
    if (segmentBase == 0) {
      segmentBase = segment;
      if (segment == userPtr) {
        CUdeviceptr cursor;
        CUCHECK(cuPointerGetAttribute(&cursor, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, segment));
        if (cursor == 0 || cursor > segment) return ncclInvalidArgument;
        // A reservation can contain multiple mappings. Walk them rather than
        // treating the entire reservation as a single mapped allocation.
        do {
          segmentBase = cursor;
          CUCHECK(cuMemGetAddressRange(nullptr, &segmentSize, cursor));
          if (segmentSize == 0 || segmentSize > UINTPTR_MAX - cursor) return ncclInvalidArgument;
          cursor += segmentSize;
        } while (cursor <= segment);
      }
    }
    if (segmentBase > segment || segmentSize > UINTPTR_MAX - segmentBase || segmentBase + segmentSize <= segment ||
        (segment != userPtr && segmentBase != segment))
      return ncclInvalidArgument;
    if (segment == userPtr) base = segmentBase;
    if (!needsAccess) {
      unsigned long long flags;
      // If the access query fails, let the grant determine whether the peer can use this range.
      needsAccess =
        CUPFN(cuMemGetAccess(&flags, &accessDesc.location, segment)) != CUDA_SUCCESS || flags != accessDesc.flags;
    }
    segment = segmentBase + segmentSize;
  }
  if (needsAccess) {
    status = CUPFN(cuMemSetAccess(base, segment - base, &accessDesc, 1));
    if (status != CUDA_SUCCESS) {
      const char* errorString = "unknown CUDA error";
      (void)CUPFN(cuGetErrorString(status, &errorString));
      WARN("Failed to grant VMM access to device %d for buffer %p (mapping %p size %zu): CUDA error %d '%s'", peerDev,
           userbuff, (void*)base, (size_t)(segment - base), status, errorString);
      printCudaDriverErrorHint(status);
      return ncclUnhandledCudaError;
    }
  }
  return ncclSuccess;
}

// Prepare the receiver's original mapping before publishing it to a same-process sender.
ncclResult_t ncclP2pEnableDirectWrite(struct ncclComm* comm, void* userbuff, size_t size, int peerRank) {
  if (userbuff == nullptr || size == 0) return ncclInvalidArgument;
  if (peerRank < 0 || peerRank >= comm->nRanks) return ncclInvalidArgument;
  if (!P2P_SAME_PID((&comm->peerInfo[comm->rank]), (&comm->peerInfo[peerRank])) || ncclParamP2pDirectDisable() ||
      useMemcpy)
    return ncclInvalidUsage;
  CUdeviceptr userPtr = (CUdeviceptr)userbuff;
  if (size > UINTPTR_MAX - userPtr) return ncclInvalidArgument;
  // Ranks on the same CUDA device already share access, including managed and pool allocations.
  if (comm->peerInfo[peerRank].cudaDev == comm->cudaDev) {
    return ncclSuccess;
  }
  cudaPointerAttributes attr;
  CUDACHECK(cudaPointerGetAttributes(&attr, userbuff));
  // Reject missing local device pointers even when NCCL_CHECK_POINTERS is off.
  // VMM access flags alone do not establish a usable direct-write pointer.
  if (attr.devicePointer == nullptr) {
    WARN("Same-process P2P buffer %p has no device pointer on receiver device %d", userbuff, comm->cudaDev);
    return ncclInvalidArgument;
  }
  if (attr.type == cudaMemoryTypeHost) {
    // Host-backed VMM allocations need explicit access for the sender GPU.
    CUmemGenericAllocationHandle handle;
    CUresult status = CUPFN(cuMemRetainAllocationHandle(&handle, userbuff));
    if (status == CUDA_SUCCESS) {
      CUCHECK(cuMemRelease(handle));
      return p2pEnableVmmPeerAccess(userbuff, size, comm->peerInfo[peerRank].cudaDev);
    }
    if (status != CUDA_ERROR_INVALID_VALUE && status != CUDA_ERROR_NOT_SUPPORTED) {
      WARN("Failed to query host buffer %p: CUDA error %d", userbuff, status);
      return ncclUnhandledCudaError;
    }
    // Legacy mapped pinned memory needs no peer grant, but its pointer must be usable by the sender.
    int savedDev;
    CUDACHECK(cudaGetDevice(&savedDev));
    CUDACHECK(cudaSetDevice(comm->peerInfo[peerRank].cudaDev));
    cudaPointerAttributes peerAttr;
    cudaError_t attrErr = cudaPointerGetAttributes(&peerAttr, userbuff);
    CUDACHECK(cudaSetDevice(savedDev));
    CUDACHECK(attrErr);
    if (peerAttr.devicePointer != userbuff) {
      WARN("Same-process P2P pinned buffer %p has no matching device pointer on device %d", userbuff,
           comm->peerInfo[peerRank].cudaDev);
      return ncclInvalidArgument;
    }
    return ncclSuccess;
  }
  if (attr.type != cudaMemoryTypeDevice) {
    WARN("Same-process P2P direct access requires device or mapped pinned memory for buffer %p", userbuff);
    return ncclInvalidArgument;
  }
  int legacyIpcCap = 0;
  CUCHECK(cuPointerGetAttribute(&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, userPtr));
  if (legacyIpcCap) {
    // Enabling access to the local rank's device only covers allocations owned by that device.
    if (attr.device != comm->cudaDev) {
      WARN("Same-process P2P buffer %p belongs to device %d instead of device %d", userbuff, attr.device,
           comm->cudaDev);
      return ncclInvalidArgument;
    }
    NCCLCHECK(p2pEnableLegacyPeerAccess(comm, peerRank));
  } else {
    NCCLCHECK(p2pEnableVmmPeerAccess(userbuff, size, comm->peerInfo[peerRank].cudaDev));
  }
  return ncclSuccess;
}

static ncclResult_t p2pGetInfo(struct ncclComm* comm, struct ncclPeerInfo* info1, struct ncclPeerInfo* info2, int* read,
                               int* intermediateRank) {
  int p2p;
  // Queries the topology to see if the GPUs are Ampere and
  // connected via NVLink, if so we enable P2P Read by default
  NCCLCHECK(ncclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, &p2p, read, intermediateRank, NULL));

  int readEnable = ncclParamP2pReadEnable();
  if (readEnable != -2) *read = readEnable;
  return ncclSuccess;
}

static ncclResult_t p2pMap(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, struct ncclPeerInfo* myInfo,
                           struct ncclPeerInfo* peerInfo, struct ncclP2pBuff* p2pBuff, void** devMem, void** ipcPtr) {
  if (P2P_SAME_PID(myInfo, peerInfo)) {
    if (peerInfo->cudaDev != myInfo->cudaDev) {
      // Same PID different GPUs, enable P2P access
      if (!ncclCuMemEnable()) {
        // Legacy CUDA IPC
        cudaError_t err = cudaDeviceEnablePeerAccess(peerInfo->cudaDev, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
        } else if (err != cudaSuccess) {
          WARN("failed to peer with device %d(=%lx): %d %s", peerInfo->cudaDev, peerInfo->busId, err,
               cudaGetErrorString(err));
          return ncclInternalError;
        }
        *devMem = p2pBuff->directPtr;
        *ipcPtr = NULL;
      } else {
        // CUMEM -- cuMemSetAccess will be invoked by ncclCuMemAllocAddr
        // for intra-process ranks, we should map memHandle of the peers to increase refcount.
        // Otherwise, if peers abort and free the buffer, the rank can suffer invalid access.
        NCCLCHECK(ncclCuMemAllocAddr(devMem, &p2pBuff->ipcDesc.memHandle, p2pBuff->size));
        CUCHECK(cuMemRelease(p2pBuff->ipcDesc.memHandle));
        *ipcPtr = *devMem;

        // Track as imported peer memory for dynamic memory management.
        // Pass handle=0 since we already released the reference above; suspend shouldn't release again.
        NCCLCHECK(ncclMemTrackImportFromPeer(comm->memManager, *devMem, p2pBuff->size, 0,
                                             p2pBuff->ipcDesc.cuMemHandleType, ncclMemNoFlags, peerInfo->rank,
                                             peerInfo->cudaDev, p2pBuff->directPtr));
      }
    } else {
      *devMem = p2pBuff->directPtr;
      *ipcPtr = NULL;
    }
  } else {
    // Different PID
    // Pass p2pBuff->directPtr as ownerPtr for P2P handle exchange during restore
    NCCLCHECK(ncclP2pImportShareableBuffer(comm, peerInfo->rank, p2pBuff->size, &p2pBuff->ipcDesc, devMem,
                                           p2pBuff->directPtr, ncclMemNoFlags));
    *ipcPtr = *devMem;
  }
  return ncclSuccess;
}

static ncclResult_t p2pCheckCrossHostMemcpy(const struct ncclComm* comm, const struct ncclPeerInfo* myInfo,
                                            const struct ncclPeerInfo* peerInfo) {
  if (useMemcpy && myInfo->hostHash != peerInfo->hostHash &&
      (!myInfo->cuMemHostFabricSupport || !peerInfo->cuMemHostFabricSupport ||
       !comm->sharedRes->proxyState->cuMemHostEnabled)) {
    WARN("Cross-host P2P copy-engine connection between ranks %d and %d requires FABRIC-capable host CUMEM on both "
         "ranks. Set NCCL_P2P_USE_CUDA_MEMCPY=0 to use regular P2P.",
         myInfo->rank, peerInfo->rank);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

/* Send: Create and return connect structures for this peer to connect to me */
ncclResult_t p2pSendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                          struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* send,
                          int channelId, int connIndex) {
  NCCLCHECK(p2pCheckCrossHostMemcpy(comm, myInfo, peerInfo));
  struct p2pResources* resources;
  struct ncclP2pRequest req;
  NCCLCHECK(ncclCalloc(&resources, 1));
  send->transportResources = resources;
  int useRead, intermediateRank;
  NCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));
  if (useMemcpy) useRead = 0;

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct ncclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;
  // Send/recv connection (no graph, conn 1): nothing on conn 1 runs LL128 (send/recv: LL, SIMPLE; CollNet: SIMPLE)
  info->noLL128 = (graph == NULL && connIndex == 1);
  const char* useReadStr = info->read ? "/read" : "";

  int sendSize = sizeof(struct ncclSendMem);
  // For P2P Read the SIMPLE buffer is tagged on the end of the ncclSendMem structure
  if (info->read) sendSize += comm->buffSizes[NCCL_PROTO_SIMPLE];
  ALIGN_SIZE(sendSize, CUDA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && ncclParamP2pDirectDisable() == 0 && useMemcpy == 0) {
      resources->type = P2P_DIRECT;
      send->conn.flags |= NCCL_P2P_DIRECT;
      INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/direct pointer%s", channelId, connIndex,
           myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, useReadStr);
    } else {
      // cuMem API support
      if (ncclCuMemEnable()) {
        resources->type = P2P_CUMEM;
        const char* MNNVL = comm->MNNVL ? "MNNVL" : "CUMEM";
        INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/%s%s%s", channelId, connIndex,
             myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, MNNVL, useReadStr,
             useMemcpy ? "/CE" : "");
      } else {
        // Legacy CUDA IPC
        resources->type = P2P_IPC;
        INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/IPC%s%s", channelId, connIndex,
             myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, useReadStr, useMemcpy ? "/CE" : "");
      }
    }
    send->conn.flags |= info->read ? NCCL_P2P_READ : NCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
    INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/indirect/%d[%d]%s", channelId, connIndex,
         myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, intermediateRank,
         comm->peerInfo[intermediateRank].nvmlDev, useReadStr);
  }

  memset(&req, '\0', sizeof(req));
  req.size = sendSize;
  req.directMap = resources->type == P2P_DIRECT;
  req.refcount = 0;
  req.peerRank = peerInfo->rank;  // Track which peer will import this buffer
  req.cuMemHandleType = comm->cuMemHandleType;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) &&
      (comm->peerInfo[info->rank].cudaDev != peerInfo->cudaDev)) {
    req.refcount++;
  }
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].cudaDev != myInfo->cudaDev)) {
    req.refcount++;
  }
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_P2P, 1, info->rank, &send->proxyConn));
  if (useMemcpy) {
    CUmemAllocationHandleType type =
      myInfo->hostHash == peerInfo->hostHash ? CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR : CU_MEM_HANDLE_TYPE_FABRIC;
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &type, sizeof(type),
                                    &resources->proxyInfo, sizeof(struct p2pShmProxyInfo)));
    memcpy(&info->desc, &resources->proxyInfo.desc, sizeof(ncclShmIpcDesc_t));
  } else {
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                    &info->p2pBuff, sizeof(struct ncclP2pBuff)));
    NCCLCHECK(p2pMap(comm, &send->proxyConn, myInfo, comm->peerInfo + info->rank, &info->p2pBuff,
                     (void**)&resources->sendDevMem, &resources->sendMemIpc));
    resources->sendMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  }

  return ncclSuccess;
}

/* Create and return connect structures for this peer to connect to me */
ncclResult_t p2pRecvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                          struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* recv,
                          int channelId, int connIndex) {
  NCCLCHECK(p2pCheckCrossHostMemcpy(comm, myInfo, peerInfo));
  struct p2pResources* resources;
  struct ncclP2pRequest req;
  NCCLCHECK(ncclCalloc(&resources, 1));
  recv->transportResources = resources;
  int useRead, intermediateRank;
  NCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct ncclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;
  // Send/recv connection (no graph, conn 1): nothing on conn 1 runs LL128 (send/recv: LL, SIMPLE; CollNet: SIMPLE).
  // Other connections follow the decision of the resource family (initLL128Buffers).
  info->noLL128 = (graph == NULL && connIndex == 1) || comm->sharedRes->ll128IntraBuffers == 0;

  int recvSize = sizeof(struct ncclRecvMem);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    // For P2P Read the SIMPLE buffer is tagged on the end of the ncclSendMem structure
    if (info->read && p == NCCL_PROTO_SIMPLE) continue;
    if (info->noLL128 && p == NCCL_PROTO_LL128) continue;
    recvSize += comm->buffSizes[p];
  }
  ALIGN_SIZE(recvSize, CUDA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && ncclParamP2pDirectDisable() == 0 && useMemcpy == 0) {
      resources->type = P2P_DIRECT;
      recv->conn.flags |= NCCL_P2P_DIRECT;
    } else {
      if (ncclCuMemEnable()) {
        // cuMem API support
        resources->type = P2P_CUMEM;
        TRACE(NCCL_INIT | NCCL_P2P, "Ring %02d : %d[%d] <- %d[%d] via P2P/CUMEM", channelId, myInfo->rank,
              myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev);
      } else {
        // Legacy CUDA IPC
        resources->type = P2P_IPC;
      }
    }
    recv->conn.flags |= info->read ? NCCL_P2P_READ : NCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
  }

  memset(&req, '\0', sizeof(req));
  req.size = recvSize;
  req.directMap = resources->type == P2P_DIRECT;
  req.refcount = 0;
  req.peerRank = peerInfo->rank;  // Track which peer will import this buffer
  req.cuMemHandleType = comm->cuMemHandleType;
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) &&
      (comm->peerInfo[info->rank].cudaDev != peerInfo->cudaDev)) {
    req.refcount++;
  }
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].cudaDev != myInfo->cudaDev)) {
    req.refcount++;
  }
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_P2P, 0, info->rank, &recv->proxyConn));
  NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                  &info->p2pBuff, sizeof(struct ncclP2pBuff)));

  NCCLCHECK(p2pMap(comm, &recv->proxyConn, myInfo, comm->peerInfo + info->rank, &info->p2pBuff,
                   (void**)&resources->recvDevMem, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  return ncclSuccess;
}

/* Connect/Send to this peer */
static ncclResult_t p2pSendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                   struct ncclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  struct ncclRecvMem* remDevMem = NULL;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  NCCLCHECK(p2pMap(comm, &send->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->p2pBuff,
                   (void**)&remDevMem, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));

  char* buff = (char*)(remDevMem + 1);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == NCCL_PROTO_SIMPLE) {
      /* For P2P Read the SIMPLE buffer is local (ncclSendMem) */
      if (resources->sendDevMem == NULL) return ncclInternalError; // We should not use read + memcpy
      send->conn.buffs[p] = (char*)(resources->sendDevMem + 1);
    } else if (info->noLL128 && p == NCCL_PROTO_LL128) {
      send->conn.buffs[p] = NULL; // no LL128 buffer in this block
    } else {
      send->conn.buffs[p] = buff;
      buff += comm->buffSizes[p];
    }
  }
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;

  if (useMemcpy) {
    send->conn.tail = &resources->proxyInfo.ceRecvMem->tail;
    send->conn.connFifo = resources->proxyInfo.ceRecvMem->connFifo;
    send->conn.head = &resources->proxyInfo.devShm->sendMem.head;
    // Send SIMPLE buff to proxy, and replace it by local buffer
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgConnect, &send->conn.buffs[NCCL_PROTO_SIMPLE],
                                    sizeof(void*), NULL, 0));
    send->conn.buffs[NCCL_PROTO_SIMPLE] = resources->proxyInfo.ceDevBuff;
  } else {
    send->conn.tail = &remDevMem->tail;
    send->conn.head = &resources->sendDevMem->head;
    send->conn.ptrExchange = &resources->sendDevMem->ptrExchange;
    send->conn.redOpArgExchange = resources->sendDevMem->redOpArgExchange;
  }
  // We must assign the proxyConn's proxyProgress property for proper checking at enqueue-time
  send->proxyConn.proxyProgress = p2pTransport.send.proxyProgress;
  return ncclSuccess;
}

/* Connect/Recv from this peer */
ncclResult_t p2pRecvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                            struct ncclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  struct ncclSendMem* remDevMem = NULL;

  if (useMemcpy) {
    // Attach to peer's SHM segment
    NCCLCHECK(ncclShmImportShareableBuffer(comm, info->rank, &info->desc, (void**)&resources->shm,
                                           (void**)&resources->devShm, &resources->desc));

    recv->conn.tail = &resources->devShm->recvMem.tail;
    recv->conn.head = &resources->devShm->sendMem.head;
  } else {
    NCCLCHECK(p2pMap(comm, &recv->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->p2pBuff,
                     (void**)&remDevMem, &resources->sendMemIpc));
    resources->sendMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));

    struct ncclRecvMem* devMem = resources->recvDevMem;
    recv->conn.tail = &devMem->tail;
    recv->conn.head = &remDevMem->head;
    recv->conn.ptrExchange = &remDevMem->ptrExchange;
    recv->conn.redOpArgExchange = remDevMem->redOpArgExchange;
  }
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;

  // This rank allocated the block: use its own decision (the sender's bit marks a send/recv connection)
  int noLL128 = info->noLL128 || comm->sharedRes->ll128IntraBuffers == 0;
  char* buff = (char*)(resources->recvDevMem + 1);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if (info->read && p == NCCL_PROTO_SIMPLE) {
      if (remDevMem == NULL) return ncclInternalError; // We should not use read + memcpy
      /* For P2P Read the SIMPLE buffer is remote (ncclSendMem) */
      recv->conn.buffs[p] = (char*)(remDevMem + 1);
    } else if (noLL128 && p == NCCL_PROTO_LL128) {
      recv->conn.buffs[p] = NULL; // no LL128 buffer in this block
    } else {
      recv->conn.buffs[p] = buff;
      buff += comm->buffSizes[p];
    }
  }
  return ncclSuccess;
}

ncclResult_t p2pSendFree(struct ncclComm* comm, struct ncclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  if (resources) {
    if (ncclCuMemEnable()) {
      // cuMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->sendMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->sendMemIpc, comm->memManager));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->recvMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->recvMemIpc, comm->memManager));
        }
      }
    } else {
      if (resources->sendMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->recvMemIpc));
    }
    free(resources);
  }
  return ncclSuccess;
}

ncclResult_t p2pRecvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  if (resources) {
    if (ncclCuMemEnable()) {
      // cuMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->sendMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->sendMemIpc, comm->memManager));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->recvMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->recvMemIpc, comm->memManager));
        }
      }
    } else {
      if (resources->sendMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->recvMemIpc));
    }
    if (useMemcpy) {
      NCCLCHECK(ncclShmIpcClose(&resources->desc));
    }
    free(resources);
  }
  return ncclSuccess;
}

static ncclResult_t p2pSendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (useMemcpy) {
    // CE memcpy support
    struct p2pShmProxyInfo* proxyInfo;
    size_t shmSize;

    if (reqSize != sizeof(CUmemAllocationHandleType) || respSize != sizeof(struct p2pShmProxyInfo))
      return ncclInternalError;
    CUmemAllocationHandleType type = *static_cast<CUmemAllocationHandleType*>(reqBuff);
    NCCLCHECK(ncclCalloc(&proxyInfo, 1));
    connection->transportResources = proxyInfo;

    NCCLCHECK(ncclCudaCalloc(&proxyInfo->ceDevBuff, proxyState->buffSizes[NCCL_PROTO_SIMPLE], proxyState->memManager));

    // Create a SHM segment for the peer to attach to
    shmSize = sizeof(struct ncclSendMem) + sizeof(struct ncclRecvMem);
    NCCLCHECK(ncclShmAllocateShareableBuffer(shmSize, !proxyState->cuMemHostEnabled, &proxyInfo->desc,
                                             (void**)&proxyInfo->shm, (void**)&proxyInfo->devShm, type));

    NCCLCHECK(ncclCudaHostCalloc(&proxyInfo->ceRecvMem, 1));
    memcpy(respBuff, proxyInfo, sizeof(struct p2pShmProxyInfo));
  } else {
    struct ncclP2pRequest* req = (struct ncclP2pRequest*)reqBuff;
    if (reqSize != sizeof(struct ncclP2pRequest)) return ncclInternalError;
    int size = req->size;
    if (respSize != sizeof(struct ncclP2pBuff)) return ncclInternalError;
    struct ncclP2pBuff* p2pBuff = (struct ncclP2pBuff*)respBuff;
    NCCLCHECK(ncclP2pAllocateShareableBuffer(size, req->cuMemHandleType, req->refcount, &p2pBuff->ipcDesc,
                                             &p2pBuff->directPtr, req->peerRank, proxyState->memManager, ncclMemOffload,
                                             ncclMemNoFlags, req->directMap));
    p2pBuff->size = size;
    if (ncclCuMemEnable()) {
      // cuMem API support
      struct p2pCuMemProxyInfo* proxyInfo;
      NCCLCHECK(ncclCalloc(&proxyInfo, 1));
      memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
      connection->transportResources = proxyInfo;
    } else {
      connection->transportResources = p2pBuff->directPtr;
    }
  }
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t p2pRecvProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct ncclP2pRequest* req = (struct ncclP2pRequest*)reqBuff;
  if (reqSize != sizeof(struct ncclP2pRequest)) return ncclInternalError;
  int size = req->size;
  if (respSize != sizeof(struct ncclP2pBuff)) return ncclInternalError;
  struct ncclP2pBuff* p2pBuff = (struct ncclP2pBuff*)respBuff;
  NCCLCHECK(ncclP2pAllocateShareableBuffer(size, req->cuMemHandleType, req->refcount, &p2pBuff->ipcDesc,
                                           &p2pBuff->directPtr, req->peerRank, proxyState->memManager, ncclMemOffload,
                                           ncclMemNoFlags, req->directMap));
  p2pBuff->size = size;
  if (ncclCuMemEnable()) {
    // cuMem API support
    struct p2pCuMemProxyInfo* proxyInfo;
    NCCLCHECK(ncclCalloc(&proxyInfo, 1));
    memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
    connection->transportResources = proxyInfo;
  } else {
    connection->transportResources = p2pBuff->directPtr;
  }
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t p2pSendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                        void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;

  if (reqSize != sizeof(void*)) return ncclInternalError;
  proxyInfo->recvFifo = *((char**)reqBuff);

  CUDACHECK(cudaStreamCreateWithFlags(&proxyInfo->stream, cudaStreamNonBlocking));
  for (int i = 0; i < NCCL_STEPS; i++) {
    CUDACHECK(cudaEventCreate(proxyInfo->events + i));
  }
  connection->proxyAppendPtr = &connection->proxyAppend;
  return ncclSuccess;
}

static ncclResult_t p2pDeregisterMemHandle(struct ncclProxyState* proxyState, struct ncclIpcImpInfo* ipcInfo) {
  if (ipcInfo->legacyIpcCap) {
    CUDACHECK(cudaIpcCloseMemHandle((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset)));
  } else {
    void* base = (void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset);
    size_t totalSize = 0;
    // Each segment is a separate imported entry, but they share one VA reservation.
    // Use tracked sizes even while suspended, when CUDA can no longer query them.
    for (int segment = 0; segment < ipcInfo->numSegments; segment++) {
      void* ptr = (char*)base + totalSize;
      ncclMemUntrackInfo info = {};
      NCCLCHECK(ncclMemUntrackDynamic(proxyState->memManager, ptr, &info));
      if (!info.found) {
        // Tracking can be disabled. Every cuMem registration owns its handle reference.
        if (segment != 0) return ncclInternalError;
        return ncclCudaFree(base, nullptr, ipcInfo->numSegments);
      }
      if (info.dynMemState == ncclDynMemStateActive) {
        CUmemGenericAllocationHandle handle;
        CUCHECK(cuMemRetainAllocationHandle(&handle, ptr));
        CUCHECK(cuMemRelease(handle));
        CUCHECK(cuMemUnmap((CUdeviceptr)ptr, info.dynMemSize));
        CUCHECK(cuMemRelease(handle));
      }
      totalSize += info.dynMemSize;
    }
    CUCHECK(cuMemAddressFree((CUdeviceptr)base, totalSize));
  }
  return ncclSuccess;
}

static ncclResult_t p2pSendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
    struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
    p2pDeregisterMemHandle(proxyState, (struct ncclIpcImpInfo*)memHandle->handle);
    free(memHandle->handle);
    free(memHandle);
  }

  // CE memcpy support
  if (useMemcpy) {
    struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      NCCLCHECK(ncclShmIpcClose(&proxyInfo->desc));
      NCCLCHECK(ncclCudaHostFree(proxyInfo->ceRecvMem));
      NCCLCHECK(ncclCudaFree(proxyInfo->ceDevBuff, proxyState->memManager));
      CUDACHECK(cudaStreamDestroy(proxyInfo->stream));
      for (int i = 0; i < NCCL_STEPS; i++) {
        CUDACHECK(cudaEventDestroy(proxyInfo->events[i]));
      }
      free(proxyInfo);
    }
  } else {
    if (ncclCuMemEnable()) {
      // cuMem API support
      struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
      if (proxyInfo) {
        struct ncclP2pBuff* p2pBuff = &proxyInfo->p2pBuff;
        ncclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
        ncclCudaFree(p2pBuff->directPtr, proxyState->memManager);
        free(proxyInfo);
      }
    } else {
      // Do not check return code as CUDA may have already shut down
      ncclCudaFree(connection->transportResources, proxyState->memManager);
    }
  }
  return ncclSuccess;
}

static ncclResult_t p2pRecvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
    struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
    p2pDeregisterMemHandle(proxyState, (struct ncclIpcImpInfo*)memHandle->handle);
    free(memHandle->handle);
    free(memHandle);
  }

  if (ncclCuMemEnable()) {
    struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      struct ncclP2pBuff* p2pBuff = &proxyInfo->p2pBuff;
      ncclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
      ncclCudaFree(p2pBuff->directPtr, proxyState->memManager);
      free(proxyInfo);
    }
  } else {
    // Do not check return code as CUDA may have already shut down
    ncclCudaFree(connection->transportResources, proxyState->memManager);
  }
  return ncclSuccess;
}

// CE memcpy support
static ncclResult_t p2pSendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*)(sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int stepSize = proxyState->buffSizes[p] / NCCL_STEPS;
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*)(sub->connection->transportResources);
      if (p != NCCL_PROTO_SIMPLE) {
        // Only Simple uses cudaMemcpy
        resources->step = sub->base + sub->nsteps;
        args->done++;
        continue;
      }
      if (sub->transmitted < sub->done + NCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
        volatile struct ncclConnFifo* connFifo = resources->ceRecvMem->connFifo;
        volatile uint64_t* recvTail = &resources->ceRecvMem->tail;
        // Check GPU has sent everything
        if ((*recvTail > sub->base + sub->transmitted)) {
          int size = connFifo[buffSlot].size;
          CUDACHECK(cudaMemcpyAsync(resources->recvFifo + buffSlot * stepSize,
                                    resources->ceDevBuff + buffSlot * stepSize, size, cudaMemcpyDeviceToDevice,
                                    resources->stream));
          CUDACHECK(cudaEventRecord(resources->events[buffSlot], resources->stream));
          sub->transmitted += args->sliceSteps;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        cudaError_t res = CUDACLEARERROR(cudaEventQuery(resources->events[buffSlot]));
        if (res != cudaErrorNotReady) CUDACHECK(res);
        if (res == cudaSuccess) {
          sub->done += args->sliceSteps;
          // Notify SHM
          resources->shm->recvMem.tail = sub->base + sub->done;
        }
        if (sub->done == sub->nsteps) {
          resources->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = ncclProxyOpNone;
    }
  }
  return ncclSuccess;
}

ncclResult_t ipcHandleMultiSegmentRegistration(CUdeviceptr userBuff, size_t userBuffSize, ncclComm* comm,
                                               struct ncclProxyConnector* proxyConn,
                                               CUmemAllocationHandleType cuMemHandleType, size_t* totalMappedBufferSize,
                                               int* numSegments, struct p2pIpcExpInfo** ipcInfos) {
  ncclResult_t ret = ncclSuccess;
  *totalMappedBufferSize = 0;
  *numSegments = 0;
  CUdeviceptr userBuffStart = userBuff;
  CUdeviceptr userBuffEnd = userBuffStart + userBuffSize;
  CUdeviceptr mappedPtrEnd = userBuffStart;
  CUdeviceptr tmpBase;
  size_t tmpBaseSize;
  CUmemGenericAllocationHandle* segmentHandles = nullptr;
  ncclIpcFd* expFds = nullptr;
  ncclIpcFd* impFds = nullptr;
  int capacity = 2;
  *ipcInfos = nullptr;
  // Minimum of two segments in this codepath
  NCCLCHECK(ncclCalloc(ipcInfos, capacity));
  if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    NCCLCHECKGOTO(ncclCalloc(&expFds, capacity), ret, fail);
    for (int idx = 0; idx < capacity; idx++) {
      expFds[idx] = NCCL_INVALID_IPC_FD;
    }
  }
  NCCLCHECKGOTO(ncclCalloc(&segmentHandles, capacity), ret, fail);

  while (mappedPtrEnd < userBuffEnd) {
    int segment = *numSegments;
    if (segment == capacity) {
      capacity = capacity * 2;
      NCCLCHECKGOTO(ncclRealloc(ipcInfos, segment, capacity), ret, fail);
      if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        NCCLCHECKGOTO(ncclRealloc(&expFds, segment, capacity), ret, fail);
        for (int idx = segment; idx < capacity; idx++) {
          expFds[idx] = NCCL_INVALID_IPC_FD;
        }
      }
      NCCLCHECKGOTO(ncclRealloc(&segmentHandles, segment, capacity), ret, fail);
    }
    struct p2pIpcExpInfo* ipcInfo = *ipcInfos + segment;
    ipcInfo->ipcDesc.cuMemHandleType = cuMemHandleType;
    CUCHECKGOTO(cuMemGetAddressRange(&tmpBase, &tmpBaseSize, mappedPtrEnd), ret, fail);
    ipcInfo->size = tmpBaseSize;
    ipcInfo->ownerRank = comm->rank;
    ipcInfo->ownerDev = comm->cudaDev;
    ipcInfo->ownerPtr = (void*)tmpBase;
    CUCHECKGOTO(cuMemRetainAllocationHandle(&segmentHandles[segment], (void*)tmpBase), ret, fail);
    // Increment numSegments here so that retained handles are released if exporting a segment fails
    *numSegments = *numSegments + 1;
    if (*numSegments > NCCL_P2P_MAX_PHYSICAL_SEGMENTS) {
      INFO(NCCL_REG,
           "Number of segments exceeded maximum number of supported physical segments for p2p (%d). Skipping "
           "multi-segment registration.",
           NCCL_P2P_MAX_PHYSICAL_SEGMENTS);
      ret = ncclInternalError;
      goto fail;
    }
    if (proxyConn->sameProcess) {
      memcpy(&ipcInfo->ipcDesc.memHandle, &segmentHandles[segment], sizeof(CUmemGenericAllocationHandle));
    } else {
      if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        CUCHECKGOTO(cuMemExportToShareableHandle(&expFds[segment], segmentHandles[segment], cuMemHandleType, 0), ret,
                    fail);
      } else {
        CUCHECKGOTO(cuMemExportToShareableHandle(&ipcInfo->ipcDesc.cuDesc.handle, segmentHandles[segment],
                                                 cuMemHandleType, 0),
                    ret, fail);
      }
    }

    *totalMappedBufferSize += tmpBaseSize;
    mappedPtrEnd = tmpBase + tmpBaseSize;
  }

  if (!proxyConn->sameProcess && cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    NCCLCHECKGOTO(ncclCalloc(&impFds, *numSegments), ret, fail);
    NCCLCHECKGOTO(ncclProxyClientBatchQueryFdBlocking(comm, proxyConn, expFds, impFds, *numSegments), ret, fail);
  }
  for (int segment = 0; segment < *numSegments; segment++) {
    struct p2pIpcExpInfo* ipcInfo = *ipcInfos + segment;
    if (!proxyConn->sameProcess) {
      if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        ipcInfo->impFd = impFds[segment];
        ncclIpcFdClose(expFds[segment]);
        expFds[segment] = NCCL_INVALID_IPC_FD;
      }
    }
    CUCHECKGOTO(cuMemRelease(segmentHandles[segment]), ret, fail);
  }

  TRACE(NCCL_REG, "Populated multi-segment IPC infos. totalMappedBufferSize : %zu, Num segments : %d",
        *totalMappedBufferSize, *numSegments);

exit:
  free(expFds);
  free(impFds);
  free(segmentHandles);
  return ret;
fail:
  if (ipcInfos && *ipcInfos) {
    free(*ipcInfos);
    *ipcInfos = nullptr;
  }
  for (int segment = 0; segment < *numSegments; segment++) {
    if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      if (expFds[segment] != NCCL_INVALID_IPC_FD) {
        ncclIpcFdClose(expFds[segment]);
        expFds[segment] = NCCL_INVALID_IPC_FD;
      }
    }
    CUCHECKIGNORE(cuMemRelease(segmentHandles[segment]));
  }
  goto exit;
}

static ncclResult_t ipcRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers,
                                      ncclIpcRegType type, struct ncclReg* regRecord, int* regBufFlag,
                                      uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut, bool* isLegacyIpc) {
  ncclResult_t ret = ncclSuccess;
  struct p2pIpcExpInfo* ipcInfo = nullptr;
  struct ncclIpcRegInfo* newInfo = NULL;
  uintptr_t* peerRmtAddrs = NULL;
  int legacyIpcCap = 0;
  size_t baseSize = 0;
  size_t totalMappedSize = 0;
  void* baseAddr = NULL;
  bool needUpdate = false;
  CUmemAllocationHandleType cuMemHandleType = comm->cuMemHandleType;
  // For cross-clique P2P, use peerRank as index and nRanks for array size
  int ipcIndexSize = comm->p2pCrossClique ? comm->nRanks : comm->localRanks;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (isLegacyIpc) *isLegacyIpc = false;
  if (regRecord && type != NCCL_IPC_COLLECTIVE && nPeers != 1) {
    WARN("P2P IPC registration expected 1 peer, got %d", nPeers);
    ret = ncclInternalError;
    goto fail;
  }
  if (regRecord) {
    // buffer was registered by users, we need to start to register or reuse it
    int peerIndex = -1;

    // Allocate or resize ipcInfos array if needed
    if (regRecord->ipcInfos == NULL || regRecord->ipcInfosSize < ipcIndexSize) {
      NCCLCHECKGOTO(ncclRealloc(&regRecord->ipcInfos, regRecord->ipcInfosSize, ipcIndexSize), ret, fail);
      regRecord->ipcInfosSize = ipcIndexSize;
    }

    for (int p = 0; p < nPeers; p++) {
      int peerRank = peerRanks[p];
      if (peerRank < 0 || peerRank >= comm->nRanks) {
        WARN("rank %d invalid IPC peerRank %d nRanks %d", comm->rank, peerRank, comm->nRanks);
        ret = ncclInternalError;
        goto fail;
      }
      // For cross-clique P2P, use peerRank directly to avoid localRank conflicts between cliques
      peerIndex = comm->p2pCrossClique ? peerRank : comm->rankToLocalRank[peerRank];
      if (peerIndex < 0 || peerIndex >= ipcIndexSize) {
        WARN("rank %d invalid IPC peerIndex %d for peerRank %d ipcIndexSize %d ipcInfosSize %d p2pCrossClique %d",
             comm->rank, peerIndex, peerRank, ipcIndexSize, regRecord->ipcInfosSize, comm->p2pCrossClique);
        ret = ncclInternalError;
        goto fail;
      }
      if (regRecord->ipcInfos[peerIndex]) {
        // We already have IPC info for this peer, no need to register it, we can reuse it
        *regBufFlag = 1;
        if (isLegacyIpc) *isLegacyIpc = regRecord->ipcInfos[peerIndex]->impInfo.legacyIpcCap;
        INFO(NCCL_REG,
             "rank %d - IPC reuse buffer %p size %zu (baseAddr %p size %zu numSegments %d) to peer %d regAddr %p",
             comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr,
             regRecord->ipcInfos[peerIndex]->impInfo.numSegments, peerRank,
             regRecord->ipcInfos[peerIndex]->impInfo.rmtRegAddr);
      } else {
        // Register buffer with peerLocalRank
        struct ncclProxyConnector* proxyConn = NULL;
        int numSegments = 1;
        bool multiSegment = false;

        // Register the whole record, not just the segment under userbuff, so a
        // later reuse of this import for a different segment stays in bounds.
        void* regBeg = (void*)regRecord->begAddr;
        size_t regSize = (size_t)(regRecord->endAddr - regRecord->begAddr);

        if (baseAddr == NULL) {
          CUCHECKGOTO(cuMemGetAddressRange((CUdeviceptr*)&baseAddr, &baseSize, (CUdeviceptr)regBeg), ret, fail);
          CUCHECKGOTO(cuPointerGetAttribute((void*)&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                                            (CUdeviceptr)baseAddr),
                      ret, fail);
        }

        if ((uint64_t)baseAddr + baseSize < (uint64_t)regBeg + regSize) multiSegment = true;
        if (multiSegment && (!ncclCuMemEnable() || !ncclParamMultiSegmentRegister())) goto exit;

        if (!multiSegment) {
          NCCLCHECKGOTO(ncclCalloc(&ipcInfo, 1), ret, fail);
          totalMappedSize = baseSize;
        }

        if (comm->gproxyConn[peerRank].initialized == false) {
          NCCLCHECKGOTO(ncclProxyConnect(comm, TRANSPORT_P2P, 1, peerRank, &comm->gproxyConn[peerRank]), ret, fail);
        }
        proxyConn = &comm->gproxyConn[peerRank];

        // Get the mem handle for that buffer. It may have been allocated through cudaMalloc in which case we'll
        // get the CUDA legacy mem handle, or through cuMem*.
        if (ncclCuMemEnable()) {
          if (multiSegment) {
            NCCLCHECKGOTO(ipcHandleMultiSegmentRegistration((CUdeviceptr)regBeg, regSize, comm, proxyConn,
                                                            cuMemHandleType, &totalMappedSize, &numSegments, &ipcInfo),
                          ret, fail);
          } else {
            CUmemGenericAllocationHandle handle;
            if (CUPFN(cuMemRetainAllocationHandle(&handle, baseAddr)) != CUDA_SUCCESS) {
              // if cuMem* export fails, retry legacy export
              if (comm->directMode || !ncclParamLegacyCudaRegister()) goto fail;
              CUDACHECKGOTO(cudaIpcGetMemHandle(&ipcInfo->ipcDesc.devIpc, baseAddr), ret, fail);
              ipcInfo->legacyIpcCap = true;
              if (isLegacyIpc) *isLegacyIpc = true;
            } else {
              ipcInfo->legacyIpcCap = false;
              ipcInfo->ipcDesc.cuMemHandleType = cuMemHandleType;
              if (isLegacyIpc) *isLegacyIpc = false;
              // cuMem* export to file descriptor or fabric handle
              if (proxyConn->sameProcess) {
                memcpy(&ipcInfo->ipcDesc.memHandle, &handle, sizeof(CUmemGenericAllocationHandle));
              } else {
                if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
                  ncclIpcFd expFd = NCCL_INVALID_IPC_FD;
                  CUCHECKGOTO(cuMemExportToShareableHandle(&expFd, handle, cuMemHandleType, 0), ret, fail);
                  NCCLCHECKGOTO(ncclProxyClientQueryFdBlocking(comm, proxyConn, expFd, &ipcInfo->impFd), ret, fail);
                  SYSCHECKGOTO(ncclIpcFdClose(expFd), "close", ret, fail);
                } else {
                  // Allow this to silently fail for cases where the user buff cannot be registered
                  if (CUPFN(cuMemExportToShareableHandle(&ipcInfo->ipcDesc.cuDesc.handle, handle, cuMemHandleType,
                                                         0)) != CUDA_SUCCESS) {
                    CUCHECKGOTO(cuMemRelease(handle), ret, fail);
                    goto fail;
                  }
                }
              }
              CUCHECKGOTO(cuMemRelease(handle), ret, fail);
            }
          }
        } else if (legacyIpcCap) {
          // legacy export
          if (comm->directMode || !ncclParamLegacyCudaRegister()) goto fail;
          CUDACHECKGOTO(cudaIpcGetMemHandle(&ipcInfo->ipcDesc.devIpc, baseAddr), ret, fail);
          ipcInfo->legacyIpcCap = true;
          if (isLegacyIpc) *isLegacyIpc = true;
        } else {
          // nothing works, just return
          goto fail;
        }

        void* rmtRegAddr = NULL;
        if (!multiSegment) {
          ipcInfo->size = totalMappedSize;
          ipcInfo->ownerRank = comm->rank;
          ipcInfo->ownerDev = comm->cudaDev;
          ipcInfo->ownerPtr = baseAddr;
        }
        ipcInfo->offset = regRecord->begAddr - (uintptr_t)baseAddr;
        // Now ipcInfo contains all necessary registration info. Start to register buffer on proxy side
        // and get the remote register address back.
        if (proxyConn) {
          INFO(NCCL_REG,
               "rank %d - IPC registering buffer %p size %zu (baseAddr %p totalSize %zu numSegments %d) to peer %d",
               comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, totalMappedSize, numSegments, peerRank);
          NCCLCHECKGOTO(ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgRegister, ipcInfo,
                                              sizeof(p2pIpcExpInfo) * numSegments, &rmtRegAddr, sizeof(void*)),
                        ret, fail);
        }
        if (rmtRegAddr) {
          if (regRecord->ipcInfos[peerIndex] != NULL) {
            WARN("IPC registration already exists for peerRank %d peerIndex %d", peerRank, peerIndex);
            ret = ncclInternalError;
            goto fail;
          }
          if (regRecord->regIpcAddrs.hostPeerRmtAddrs == NULL) {
            NCCLCHECKGOTO(ncclCalloc(&regRecord->regIpcAddrs.hostPeerRmtAddrs, ipcIndexSize), ret, fail);
          }
          NCCLCHECKGOTO(ncclCalloc(&newInfo, 1), ret, fail);
          regRecord->state |= IPC_REG_COMPLETE;
          newInfo->peerRank = peerRank;
          newInfo->baseAddr = baseAddr;
          newInfo->impInfo.rmtRegAddr = rmtRegAddr;
          newInfo->impInfo.offset = ipcInfo->offset;
          newInfo->impInfo.legacyIpcCap = ipcInfo->legacyIpcCap;
          newInfo->impInfo.numSegments = numSegments;
          newInfo->ipcProxyconn = proxyConn;
          regRecord->ipcInfos[peerIndex] = newInfo;
          newInfo = NULL;
          regRecord->regIpcAddrs.hostPeerRmtAddrs[peerIndex] = (uintptr_t)rmtRegAddr;
          needUpdate = true;
          *regBufFlag = 1;
          INFO(NCCL_REG,
               "rank %d - IPC register buffer %p size %zu (baseAddr %p totalSize %zu numSegments %d) to peer %d "
               "regAddr %p offsetOut %ld",
               comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, totalMappedSize, numSegments, peerRank,
               rmtRegAddr, (uintptr_t)userbuff - regRecord->begAddr);
        }
      }
    }

    if (*regBufFlag) {
      if (needUpdate) {
        cudaStream_t hostStream, deviceStream;
        NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->hostStream, /*concurrent=*/false, &hostStream),
                      ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->deviceStream, /*concurrent=*/false, &deviceStream),
                      ret, fail);
        if (regRecord->regIpcAddrs.devPeerRmtAddrs == NULL) {
          NCCLCHECKGOTO(ncclCudaCallocAsync(&regRecord->regIpcAddrs.devPeerRmtAddrs, ipcIndexSize, hostStream,
                                            comm->memManager),
                        ret, fail);
        }
        NCCLCHECKGOTO(ncclCudaMemcpyAsync(regRecord->regIpcAddrs.devPeerRmtAddrs,
                                          regRecord->regIpcAddrs.hostPeerRmtAddrs, ipcIndexSize, hostStream),
                      ret, fail);
        NCCLCHECKGOTO(ncclStreamWaitStream(deviceStream, hostStream, comm->sharedRes->scratchEvent), ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->hostStream, /*concurrent=*/false),
                      ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->sharedRes->deviceStream, /*concurrent=*/false),
                      ret, fail);
      }
      if (type == NCCL_IPC_COLLECTIVE) {
        // for collective, registered remote buffers are copied to dev memory for future reference
        peerRmtAddrs = regRecord->regIpcAddrs.devPeerRmtAddrs;
      } else {
        // p2p always returns remote addr here since remote buffer addr is passed in ncclDevWorkP2p struct
        peerRmtAddrs = (uintptr_t*)regRecord->regIpcAddrs.hostPeerRmtAddrs[peerIndex];
      }
      *offsetOut = (uintptr_t)userbuff - regRecord->begAddr;
      *peerRmtAddrsOut = peerRmtAddrs;
    }
  }
exit:
  free(ipcInfo);
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  free(newInfo);
  INFO(NCCL_REG, "rank %d failed to IPC register userbuff %p buffSize %ld nPeers %d isLegacyIpc %d type %s", comm->rank,
       userbuff, buffSize, nPeers, isLegacyIpc ? *isLegacyIpc : -1,
       cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR ? "POSIX_FD" : "FABRIC");
  goto exit;
}

ncclResult_t ncclIpcLocalRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks,
                                        int nPeers, ncclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut,
                                        uintptr_t** peerRmtAddrsOut) {
  ncclResult_t ret = ncclSuccess;
  struct ncclReg* regRecord = NULL;
  bool isValid = false;
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    NCCLCHECKGOTO(ncclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      NCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag,
                                      offsetOut, peerRmtAddrsOut, NULL),
                    ret, fail);
    }
  }

exit:
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

struct ncclIpcCleanupCallback {
  struct ncclCommCallback base;
  struct ncclComm* comm;
  struct ncclReg* reg;
};

static ncclResult_t cleanupIpc(struct ncclComm* comm, struct ncclCommCallback* cb) {
  struct ncclIpcCleanupCallback* obj = (struct ncclIpcCleanupCallback*)cb;
  NCCLCHECK(ncclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return ncclSuccess;
}

ncclResult_t ncclIpcGraphRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks,
                                        int nPeers, ncclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut,
                                        uintptr_t** peerRmtAddrsOut, void* cleanupQueuePtr, int* nCleanupQueueElts) {
  ncclResult_t ret = ncclSuccess;
  void* baseAddr;
  size_t baseSize;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue =
    reinterpret_cast<struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>*>(cleanupQueuePtr);
  bool isLegacyIpc = false;
  struct ncclReg* regRecord = NULL;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&baseAddr, &baseSize, NULL),
                  ret, fail);
    NCCLCHECKGOTO(ncclCommGraphRegister(comm, baseAddr, baseSize, (void**)&regRecord), ret, fail);
    NCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag, offsetOut,
                                    peerRmtAddrsOut, &isLegacyIpc),
                  ret, fail);
    if (*regBufFlag) {
      struct ncclIpcCleanupCallback* record;
      NCCLCHECKGOTO(ncclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupIpc;
      record->comm = comm;
      record->reg = regRecord;
      if (isLegacyIpc) {
        ncclIntruQueueEnqueue(&comm->legacyRegCleanupQueue, (struct ncclCommCallback*)record);
      } else {
        ncclIntruQueueEnqueue(cleanupQueue, (struct ncclCommCallback*)record);
        if (nCleanupQueueElts) *nCleanupQueueElts += 1;
      }
    } else {
      NCCLCHECKGOTO(ncclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }

exit:
  // coverity[leaked_storage:FALSE] => normally, addrsRecord is added to the cleanupQueue
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

ncclResult_t ncclIpcDeregBuffer(struct ncclComm* comm, struct ncclIpcRegInfo* regInfo) {
  NCCLCHECK(ncclProxyCallBlocking(comm, regInfo->ipcProxyconn, ncclProxyMsgDeregister, &regInfo->impInfo,
                                  sizeof(struct ncclIpcImpInfo), NULL, 0));
  INFO(NCCL_REG, "rank %d - IPC deregistered buffer %p peer %d ipc remote buffer %p", comm->rank, regInfo->baseAddr,
       regInfo->peerRank, regInfo->impInfo.rmtRegAddr);
  return ncclSuccess;
}

static ncclResult_t p2pProxyRegister(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pIpcExpInfo* ipcExpInfo = (struct p2pIpcExpInfo*)reqBuff;
  void* regAddr = NULL;
  ncclResult_t ret = ncclSuccess;
  if (reqSize == 0 || reqSize % sizeof(struct p2pIpcExpInfo) != 0) {
    WARN("Invalid P2P IPC register request size %d, expected multiple of %zu", reqSize, sizeof(struct p2pIpcExpInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid P2P IPC register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  int numSegments = reqSize / sizeof(struct p2pIpcExpInfo);
  bool* mapped = nullptr;
  bool* imported = nullptr;
  CUmemGenericAllocationHandle* segmentHandles = nullptr;
  struct proxyMemHandle* memHandle = nullptr;
  struct ncclIpcImpInfo* ipcInfo = nullptr;
  size_t totalSize = 0;
  int tracked = 0;
  NCCLCHECKGOTO(ncclCalloc(&segmentHandles, numSegments), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&mapped, numSegments), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&imported, numSegments), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&memHandle, 1), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&ipcInfo, 1), ret, fail);
  for (int segment = 0; segment < numSegments; segment++) {
    totalSize += ipcExpInfo[segment].size;
  }

  INFO(NCCL_REG,
       "Proxy rank %d register reqBuff %p size %zu offset %ld legacyIpcCap %d sameProcess %d, totalSize : %zu",
       proxyState->tpRank, reqBuff, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap,
       connection->sameProcess, totalSize);

  // request peer passes all necessary buffer info to import. The proxy thread would register
  // the buffer locally and return register addr back
  if (ipcExpInfo->legacyIpcCap) {
    // legacy import
    CUDACHECKGOTO(cudaIpcOpenMemHandle(&regAddr, ipcExpInfo->ipcDesc.devIpc, cudaIpcMemLazyEnablePeerAccess), ret,
                  fail);
    regAddr = (void*)((uintptr_t)regAddr + ipcExpInfo->offset);
  } else {
    CUCHECKGOTO(cuMemAddressReserve((CUdeviceptr*)&regAddr, totalSize, /* alignment */ 0, /* addr */ 0, /* flags */ 0),
                ret, fail);
    size_t offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      // cuMem import
      if (connection->sameProcess) {
        // Own a separate reference, just as for cross-process imports. Suspension
        // and deregistration must never release the allocation owner's reference.
        CUCHECKGOTO(cuMemRetainAllocationHandle(&segmentHandles[segment], ipcExpInfo[segment].ownerPtr), ret, fail);
      } else {
        CUmemAllocationHandleType cuMemHandleType = ipcExpInfo[segment].ipcDesc.cuMemHandleType;
        if (cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
          CUCHECKGOTO(cuMemImportFromShareableHandle(&segmentHandles[segment],
                                                     (void*)(uintptr_t)ipcExpInfo[segment].impFd, cuMemHandleType),
                      ret, fail);
          imported[segment] = true;
          SYSCHECKGOTO(ncclIpcFdClose(ipcExpInfo[segment].impFd), "close", ret, fail);
          ipcExpInfo[segment].impFd = NCCL_INVALID_IPC_FD;
        } else {
          CUCHECKGOTO(cuMemImportFromShareableHandle(
                        &segmentHandles[segment], (void*)&ipcExpInfo[segment].ipcDesc.cuDesc.handle, cuMemHandleType),
                      ret, fail);
        }
      }
      imported[segment] = true;
      CUCHECKGOTO(cuMemMap((CUdeviceptr)regAddr + offset, ipcExpInfo[segment].size, /* offset */ 0,
                           segmentHandles[segment], /* flags */ 0),
                  ret, fail);
      offset += ipcExpInfo[segment].size;
      mapped[segment] = true;
    }
    // Allow access by the local GPU
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = proxyState->cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)regAddr, totalSize, &accessDesc, 1), ret, fail);
    offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      NCCLCHECKGOTO(ncclMemTrackImportFromPeer(
                      proxyState->memManager, (char*)regAddr + offset, ipcExpInfo[segment].size,
                      segmentHandles[segment], ipcExpInfo[segment].ipcDesc.cuMemHandleType, ncclMemPersistHint,
                      ipcExpInfo[segment].ownerRank, ipcExpInfo[segment].ownerDev, ipcExpInfo[segment].ownerPtr),
                    ret, fail);
      tracked++;
      offset += ipcExpInfo[segment].size;
    }
    regAddr = (void*)((uintptr_t)regAddr + ipcExpInfo[0].offset);
  }
  INFO(NCCL_REG, "Proxy rank %d register success regAddr %p size %ld offset %ld legacyIpcCap %d sameProcess %d",
       proxyState->tpRank, regAddr, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap,
       connection->sameProcess);

exit:
  if (regAddr) {
    ipcInfo->rmtRegAddr = regAddr;
    ipcInfo->offset = ipcExpInfo[0].offset;
    ipcInfo->legacyIpcCap = ipcExpInfo->legacyIpcCap;
    ipcInfo->numSegments = numSegments;
    memHandle->handle = (void*)ipcInfo;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  } else {
    free(ipcInfo);
    free(memHandle);
  }
  memcpy(respBuff, (void*)&regAddr, sizeof(void*));
  *done = 1;
  free(mapped);
  free(imported);
  free(segmentHandles);
  return ret;
fail:
  if (!ipcExpInfo->legacyIpcCap) {
    size_t offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      if (segment < tracked) {
        ncclMemUntrackInfo info = {};
        (void)ncclMemUntrackDynamic(proxyState->memManager, (char*)regAddr + offset, &info);
      }
      if (mapped && mapped[segment]) {
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)regAddr + offset, ipcExpInfo[segment].size));
      }
      if (imported && imported[segment]) {
        CUCHECKIGNORE(cuMemRelease(segmentHandles[segment]));
      }
      if (!connection->sameProcess &&
          ipcExpInfo[segment].ipcDesc.cuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
          ipcExpInfo[segment].impFd != NCCL_INVALID_IPC_FD) {
        (void)ncclIpcFdClose(ipcExpInfo[segment].impFd);
        ipcExpInfo[segment].impFd = NCCL_INVALID_IPC_FD;
      }
      offset += ipcExpInfo[segment].size;
    }
    if (regAddr) CUCHECKIGNORE(cuMemAddressFree((CUdeviceptr)regAddr, totalSize));
  }
  regAddr = NULL;
  goto exit;
}

static bool p2pHandleCmp(struct proxyMemHandle* a, struct proxyMemHandle* b) {
  struct ncclIpcImpInfo* ipcInfoA = (struct ncclIpcImpInfo*)a->handle;
  struct ncclIpcImpInfo* ipcInfoB = (struct ncclIpcImpInfo*)b->handle;
  return ipcInfoA->rmtRegAddr == ipcInfoB->rmtRegAddr && ipcInfoA->offset == ipcInfoB->offset &&
         ipcInfoA->legacyIpcCap == ipcInfoB->legacyIpcCap && ipcInfoA->numSegments == ipcInfoB->numSegments;
}

static ncclResult_t p2pProxyDeregister(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, int* done) {
  ncclResult_t ret = ncclSuccess;
  struct ncclIpcImpInfo* ipcInfo = (struct ncclIpcImpInfo*)reqBuff;
  if (reqSize != sizeof(struct ncclIpcImpInfo)) {
    WARN("Invalid P2P IPC deregister request size %d, expected %zu", reqSize, sizeof(struct ncclIpcImpInfo));
    return ncclInternalError;
  }

  struct proxyMemHandle memHandle = {};
  struct proxyMemHandle* deletedHandle;
  memHandle.handle = (void*)ipcInfo;
  deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, p2pHandleCmp);
  free(deletedHandle->handle);
  free(deletedHandle);

  NCCLCHECKGOTO(p2pDeregisterMemHandle(proxyState, ipcInfo), ret, fail);

exit:
  *done = 1;
  return ret;
fail:
  goto exit;
}

struct ncclTransport p2pTransport = {"P2P",
                                     p2pCanConnect,
                                     {p2pSendSetup, p2pSendConnect, p2pSendFree, NULL, p2pSendProxySetup, NULL,
                                      p2pSendProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister},
                                     {p2pRecvSetup, p2pRecvConnect, p2pRecvFree, NULL, p2pRecvProxySetup, NULL,
                                      p2pRecvProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister}};

static void initCeOperation() {
  static int init = 0;
  if (!init) {
    useMemcpy = ncclParamP2pUseCudaMemcpy();
    if (useMemcpy) {
      p2pTransport.send.proxyConnect = p2pSendProxyConnect;
      p2pTransport.send.proxyProgress = p2pSendProxyProgress;
    }
    init = 1;
  }
}

// Function to check if P2P is using memcpy (for registration optimization)
bool ncclP2pUsesMemcpy() {
  initCeOperation(); // Ensure initialization
  return useMemcpy != 0;
}
