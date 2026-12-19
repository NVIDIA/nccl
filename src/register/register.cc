/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "nccl.h"
#include "comm.h"
#include "net.h"
#include "register.h"
#include "transport.h"
#include "group.h"

NCCL_PARAM(LocalRegister, "LOCAL_REGISTER", 1);

static bool ncclCommLocalIsMloPart(const struct ncclComm* comm) {
  return comm->peerInfo[comm->rank].mloPart != -1;
}

// The location of the first allocation determines the buffer's locality.
// A VA range mixing localized and non-localized allocations is not supported.
// Localization support begins with CUDA 13.4.
ncclResult_t ncclRegBufferIsLocalized(struct ncclComm* comm, const void* ptr, size_t size, bool* isLocalized) {
  *isLocalized = false;
#if CUDART_VERSION < 13040
  // Without a locality-domain allocation type, only an MLOPart rank can report localized memory.
  if (!comm->hasMloPart) return ncclSuccess;
#endif
  CUmemGenericAllocationHandle handle;
  CUmemAllocationProp prop = {};
  CUmemorytype memType;

  // Non-device memory cannot be localized. Pointer-query failure defaults to non-localized.
  if (CUPFN(cuPointerGetAttribute(&memType, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)ptr)) != CUDA_SUCCESS ||
      memType != CU_MEMORYTYPE_DEVICE) {
    return ncclSuccess;
  }

  if (CUPFN(cuMemRetainAllocationHandle(&handle, const_cast<void*>(ptr))) != CUDA_SUCCESS) {
    // Legacy device allocations (e.g. cudaMalloc) are localized under MLOPart.
    *isLocalized = ncclCommLocalIsMloPart(comm);
    return ncclSuccess;
  }

  CUresult propResult = CUPFN(cuMemGetAllocationPropertiesFromHandle(&prop, handle));
  CUCHECK(cuMemRelease(handle));
  if (propResult != CUDA_SUCCESS) {
    WARN("cuMemGetAllocationPropertiesFromHandle failed: %d", static_cast<int>(propResult));
    return ncclUnhandledCudaError;
  }

  if (ncclCommLocalIsMloPart(comm)) {
    // Under MLOPart mode, gpuDirectRDMACapable implies non-localized buffer.
    *isLocalized = !prop.allocFlags.gpuDirectRDMACapable;
  } else {
#if CUDART_VERSION >= 13040
    // Detecting localized buffers requires CUDA 13.4+.
    if (prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
      *isLocalized = true;
    }
#endif
  }

  return ncclSuccess;
}

ncclResult_t ncclRegLocalIsValid(struct ncclReg* reg, bool* isValid) {
  if (reg && isValid) {
    if (reg->localRefs) *isValid = true;
    else *isValid = false;
  }
  return ncclSuccess;
}

ncclResult_t ncclRegister(struct ncclComm* comm, void* data, size_t size, bool isGraph, void** handle) {
  NCCLCHECK(CommCheck(comm, "ncclCommRegister", "comm"));
  if (data == nullptr || size == 0 || handle == nullptr) {
    WARN("invalid internal registration: data %p size %zu handle %p", data, size, handle);
    return ncclInternalError;
  }

  *handle = NULL;

  struct ncclRegCache* cache = &comm->regCache;
  uintptr_t pageSize = cache->pageSize;
  uintptr_t begAddr = (uintptr_t)data & -pageSize;
  uintptr_t endAddr = ((uintptr_t)data + size + pageSize - 1) & -pageSize;

  if (comm->checkMode != ncclCheckModeDefault) NCCLCHECK(CudaPtrCheck(data, comm, "buff", "ncclCommRegister"));

  bool isLocalized = false;
  NCCLCHECK(ncclRegBufferIsLocalized(comm, data, size, &isLocalized));
  if (isLocalized) {
    *handle = NULL;
    INFO(NCCL_REG, "Skipping registration for localized buffer %p size %zi", data, size);
    return ncclSuccess;
  }

  bool hasSysmemSegment = false;
  if (ncclCuMemEnable()) {
    CUdeviceptr base;
    size_t baseSize;
    int numSegments;
    int legacyIpcCap;
    CUCHECK(cuMemGetAddressRange(&base, &baseSize, (CUdeviceptr)data));
    CUmemorytype memType;
    CUCHECK(cuPointerGetAttribute(&memType, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)data));
    if (memType == CU_MEMORYTYPE_HOST) {
      hasSysmemSegment = true;
    } else {
      // Check for a Sysmem segment is only valid with cuMem based allocators, so a IS_LEGACY_CUDA_IPC check is
      // required to ensure that we're calling ncclCuMemGetAddressRange only when necessary.
      CUCHECK(cuPointerGetAttribute((void*)&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                                    (CUdeviceptr)base));
      if (!legacyIpcCap) {
        NCCLCHECK(ncclCuMemGetAddressRange((CUdeviceptr)data, size, (CUdeviceptr*)&base, &baseSize, &numSegments,
                                           &hasSysmemSegment));
      }
    }
  }
  if (hasSysmemSegment) {
    INFO(NCCL_REG, "Skipping registration for buffer %p size %zi since it contains segments backed by CPU memory", data,
         size);
    return ncclSuccess;
  } else {
    INFO(NCCL_REG, "register comm %p buffer %p size %zi", comm, data, size);
  }

  for (int slot = 0; /*true*/; slot++) {
    if ((slot == cache->population) || (begAddr < cache->slots[slot]->begAddr)) {
      if (cache->population == cache->capacity) {
        // must grow cache
        cache->capacity = cache->capacity < 32 ? 32 : 2 * cache->capacity;
        NCCLCHECK(ncclRealloc(&cache->slots, cache->population, cache->capacity));
      }
      memmove(cache->slots + slot + 1, cache->slots + slot, (cache->population - slot) * sizeof(struct ncclReg*));
      NCCLCHECK(ncclCalloc(cache->slots + slot, 1));
      struct ncclReg* regSlot = cache->slots[slot];
      regSlot->begAddr = begAddr;
      regSlot->endAddr = endAddr;
      if (isGraph) regSlot->graphRefs = 1;
      else regSlot->localRefs = 1;
      cache->population += 1;
      *handle = regSlot;
      goto exit;
    } else if ((cache->slots[slot]->begAddr <= begAddr) && (cache->slots[slot]->endAddr >= endAddr)) {
      if (isGraph) cache->slots[slot]->graphRefs++;
      else cache->slots[slot]->localRefs++;
      *handle = cache->slots[slot];
      goto exit;
    }
  }

exit:
  return ncclSuccess;
}

// Release backend resources without invalidating outstanding registration handles.
static ncclResult_t regCleanup(struct ncclComm* comm, struct ncclReg* reg) {
  if (reg->state & NET_REG_COMPLETE) {
    struct ncclRegNetHandles* netHandle = reg->netHandleHead;
    struct ncclRegNetHandles* netHandlePrev;
    while (netHandle) {
      if (ncclNetDeregBuffer(comm, netHandle->proxyConn, netHandle->handle) != ncclSuccess) {
        ATTN("rank %d deregister NET buffer handle %p proxy rank %d failed", comm->rank, netHandle->handle,
             netHandle->proxyConn->rank);
      }
      netHandlePrev = netHandle;
      netHandle = netHandle->next;
      free(netHandlePrev);
    }
    reg->netHandleHead = nullptr;
    reg->state &= ~NET_REG_COMPLETE;
  }
  if (reg->state & NVLS_REG_COMPLETE) {
    NCCLCHECK(ncclNvlsUbDeregister(comm, reg));
  }
  if (reg->state & COLLNET_REG_COMPLETE) {
    if (ncclCollnetDeregBuffer(comm, reg->collnetProxyconn, reg->collnetHandle) != ncclSuccess) {
      ATTN("rank %d deregister COLLNET buffer handle %p proxy rank %d failed", comm->rank, reg->collnetHandle,
           reg->collnetProxyconn->rank);
    }
    reg->collnetHandle = nullptr;
    reg->collnetProxyconn = nullptr;
    reg->state &= ~COLLNET_REG_COMPLETE;
  }
  if (reg->state & IPC_REG_COMPLETE) {
    if (reg->ipcInfos) {
      for (int i = 0; i < reg->ipcInfosSize; ++i)
        if (reg->ipcInfos[i]) {
          if (ncclIpcDeregBuffer(comm, reg->ipcInfos[i]) != ncclSuccess) {
            ATTN("rank %d deregister IPC buffer %p peerRank %d failed", comm->rank, reg->ipcInfos[i]->baseAddr,
                 reg->ipcInfos[i]->peerRank);
          }
          free(reg->ipcInfos[i]);
        }
      free(reg->ipcInfos);
    }
    reg->ipcInfos = nullptr;
    reg->ipcInfosSize = 0;
    if (reg->regIpcAddrs.hostPeerRmtAddrs) free(reg->regIpcAddrs.hostPeerRmtAddrs);
    reg->regIpcAddrs.hostPeerRmtAddrs = nullptr;
    if (reg->regIpcAddrs.devPeerRmtAddrs) NCCLCHECK(ncclCudaFree(reg->regIpcAddrs.devPeerRmtAddrs, comm->memManager));
    reg->regIpcAddrs.devPeerRmtAddrs = nullptr;
    reg->state &= ~IPC_REG_COMPLETE;
  }
  return ncclSuccess;
}

ncclResult_t ncclRegFinalize(struct ncclComm* comm) {
  struct ncclRegCache* cache = &comm->regCache;
  for (int i = 0; i < cache->population; i++) {
    NCCLCHECK(regCleanup(comm, cache->slots[i]));
  }
  return ncclSuccess;
}

ncclResult_t ncclRegCleanup(struct ncclComm* comm) {
  struct ncclRegCache* cache = &comm->regCache;
  for (int i = 0; i < cache->population; i++) {
    struct ncclReg* reg = cache->slots[i];
    INFO(NCCL_DESTROY, "Cleanup buffer %p pages %lx", (void*)reg->begAddr,
         (reg->endAddr - reg->begAddr) / cache->pageSize);
    NCCLCHECK(regCleanup(comm, reg));
    free(reg);
  }
  free(cache->slots);
  cache->slots = nullptr;
  cache->population = 0;
  cache->capacity = 0;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommRegister, const ncclComm_t comm, void* buff, size_t size, void** handle);
ncclResult_t ncclCommRegister(const ncclComm_t comm, void* buff, size_t size, void** handle) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(buff, __func__, "buff"));
  NCCLCHECK(PtrCheck(handle, __func__, "handle"));
  if (size == 0) {
    WARN("%s : size argument is zero", __func__);
    return ncclInvalidArgument;
  }
  if (!ncclParamLocalRegister() || ncclP2pUsesMemcpy()) {
    *handle = NULL;
    INFO(NCCL_REG, "Skipping registration for buffer %p size %zi (LocalRegister=%ld, P2pUsesMemcpy=%d)", buff, size,
         ncclParamLocalRegister(), ncclP2pUsesMemcpy());
  } else {
    NCCLCHECK(ncclRegister(comm, buff, size, false, handle));
  }
  return ncclSuccess;
}

ncclResult_t ncclCommGraphRegister(const ncclComm_t comm, void* buff, size_t size, void** handle) {
  NCCLCHECK(PtrCheck(handle, "ncclCommGraphRegister", "handle"));

  if (ncclP2pUsesMemcpy()) {
    *handle = NULL;
    INFO(NCCL_REG, "Skipping graph registration for buffer %p size %zi (P2pUsesMemcpy=%d)", buff, size,
         ncclP2pUsesMemcpy());
  } else {
    NCCLCHECK(ncclRegister(comm, buff, size, true, handle));
  }
  return ncclSuccess;
}

static ncclResult_t commDeregister(struct ncclComm* comm, bool isGraph, struct ncclReg* reg) {
  NCCLCHECK(CommCheck(comm, "ncclCommRegister", "comm"));
  struct ncclRegCache* cache = &comm->regCache;
  int slot;
  int saveDev;
  if (reg == NULL) goto exit;
  CUDACHECK(cudaGetDevice(&saveDev));
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  for (slot = 0; slot < cache->population && cache->slots[slot] != reg; slot++);
  if (slot == cache->population) {
    WARN("Deregister: Could not find handle");
    return ncclInvalidUsage;
  }
  if (isGraph) --reg->graphRefs;
  else --reg->localRefs;
  if (reg->localRefs || reg->graphRefs) return ncclSuccess;
  NCCLCHECK(regCleanup(comm, reg));
  free(reg);
  memmove(cache->slots + slot, cache->slots + slot + 1, (cache->population - slot - 1) * sizeof(struct ncclReg*));
  cache->population -= 1;
  CUDACHECK(cudaSetDevice(saveDev));
exit:
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommDeregister, const ncclComm_t comm, void* handle);
ncclResult_t ncclCommDeregister(const ncclComm_t comm, void* handle) {
  NCCLCHECK(commDeregister(comm, false, (struct ncclReg*)handle));
  return ncclSuccess;
}

ncclResult_t ncclCommGraphDeregister(const ncclComm_t comm, struct ncclReg* handle) {
  NCCLCHECK(commDeregister(comm, true, handle));
  return ncclSuccess;
}
