/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "alloc.h"
#include "nccl.h"
#include "debug.h"
#include "param.h"
#include "cudawrap.h"
#include "device.h"
#include "nvmlwrap.h"
#include <cstdio>
#include <mutex>
#include <atomic>

// This env var (NCCL_CUMEM_ENABLE) toggles cuMem API usage
NCCL_PARAM(CuMemEnable, "CUMEM_ENABLE", -2);
NCCL_PARAM(CuMemHostEnable, "CUMEM_HOST_ENABLE", -1);

static int ncclCuMemSupported = 0;
// Both caches are indexed by CUDA device ordinal, not by NCCL local rank.
static constexpr int ncclCuMemProbeCacheSize = 144;

static ncclResult_t ncclCuMemFabricProbeImpl(CUdevice dev, bool host, bool* supported) {
  *supported = false;
#if CUDART_VERSION >= 11030 && !defined(NCCL_OS_WINDOWS)
  ncclResult_t ret = ncclSuccess;
  int flag = 0;
  CUmemAllocationProp prop = {};
  CUmemGenericAllocationHandle handle = 0;
  CUmemGenericAllocationHandle importHandle = 0;
  CUmemFabricHandle fabricHandle = {};
  size_t granularity = 0;
  size_t size = 1;

  if (CUPFN(cuMemExportToShareableHandle) == NULL || CUPFN(cuMemImportFromShareableHandle) == NULL) {
    INFO(NCCL_INIT, "CUDA FABRIC handle APIs are unavailable");
    return ncclSuccess;
  }

  CUCHECKGOTO(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev), ret, exit);
  if (!flag) {
    INFO(NCCL_INIT, "CUDA FABRIC handles are not supported on this device");
    return ncclSuccess;
  }

  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
#if CUDART_VERSION >= 12020
  *supported = true;
  if (host) {
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    CUCHECKGOTO(cuDeviceGetAttribute(&prop.location.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev), ret, exit);
    if (prop.location.id < 0) prop.location.id = 0;
  }
#else
  if (host) return ncclSuccess;
  *supported = true;
#endif
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
  CUCHECKGOTO(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), ret, exit);
  ALIGN_SIZE(size, granularity);
  CUCHECKGOTO(cuMemCreate(&handle, size, &prop, 0), ret, exit);
  CUCHECKGOTO(cuMemExportToShareableHandle(&fabricHandle, handle, CU_MEM_HANDLE_TYPE_FABRIC, 0), ret, exit);
  CUCHECKGOTO(cuMemImportFromShareableHandle(&importHandle, &fabricHandle, CU_MEM_HANDLE_TYPE_FABRIC), ret, exit);
exit:
  if (importHandle) CUCHECKIGNORE(cuMemRelease(importHandle));
  if (handle) CUCHECKIGNORE(cuMemRelease(handle));
  return ret;
#else
  (void)dev;
  (void)host;
  return ncclSuccess;
#endif
}

static ncclCuMemFabricStatus ncclCuMemFabricProbeCached(CUdevice dev, bool host, bool allocation) {
  if (dev < 0) return ncclCuMemFabricUnsupported;
  struct ProbeEntry {
    std::mutex mutex;
    std::atomic<ncclCuMemFabricStatus> status{ncclCuMemFabricProbeFailed};
    std::atomic<uint64_t> failures{0};
  };
  static ProbeEntry probeResults[2][ncclCuMemProbeCacheSize];
  ProbeEntry* entry = dev < ncclCuMemProbeCacheSize ? &probeResults[host][dev] : nullptr;
  std::unique_lock<std::mutex> lock;
  if (entry) {
    auto status = entry->status.load(std::memory_order_relaxed);
    if (status != ncclCuMemFabricProbeFailed) return status;
    const auto before = entry->failures.load(std::memory_order_relaxed);
    lock = std::unique_lock<std::mutex>(entry->mutex);
    status = entry->status.load(std::memory_order_relaxed);
    if (status != ncclCuMemFabricProbeFailed) return status;
    // Only requests that overlapped a failed probe can share its result.
    if (allocation && entry->failures.load(std::memory_order_relaxed) != before) return ncclCuMemFabricProbeFailed;
  }

  bool supported;
  ncclResult_t ret = ncclCuMemFabricProbeImpl(dev, host, &supported);
  ncclCuMemFabricStatus status =
    !supported ? ncclCuMemFabricUnsupported : (ret == ncclSuccess ? ncclCuMemFabricUsable : ncclCuMemFabricProbeFailed);
  if (entry) {
    if (ret == ncclSuccess) entry->status.store(status, std::memory_order_relaxed);
    else if (supported) entry->failures.fetch_add(1, std::memory_order_relaxed);
  }
  return status;
}

ncclCuMemFabricStatus ncclCuMemFabricProbe(CUdevice dev, bool host) {
  return ncclCuMemFabricProbeCached(dev, host, false);
}

ncclCuMemFabricStatus ncclCuMemFabricProbeForAlloc(CUdevice dev) {
  return ncclCuMemFabricProbeCached(dev, false, true);
}

// Determine whether CUMEM & VMM RDMA is supported on this platform
int ncclIsCuMemSupported() {
#if CUDART_VERSION < 11030 || defined(NCCL_OS_WINDOWS)
  return 0;
#else
  CUdevice currentDev;
  int cudaDev;
  int cudaDriverVersion;
  int flag = 0;
  ncclResult_t ret = ncclSuccess;
  CUDACHECKGOTO(cudaDriverGetVersion(&cudaDriverVersion), ret, error);
  if (cudaDriverVersion < 12000) return 0;  // Need CUDA_VISIBLE_DEVICES support
  CUDACHECKGOTO(cudaGetDevice(&cudaDev), ret, error);
  if (CUPFN(cuMemCreate) == NULL) return 0;
  CUCHECKGOTO(cuDeviceGet(&currentDev, cudaDev), ret, error);
  // Query device to see if CUMEM VMM support is available
  CUCHECKGOTO(cuDeviceGetAttribute(&flag, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, currentDev), ret,
              error);
  if (!flag) return 0;
error:
  return (ret == ncclSuccess);
#endif
}

int ncclCuMemEnable() {
  // NCCL_CUMEM_ENABLE=-2 means auto-detect CUMEM support
  int param = ncclParamCuMemEnable();
  return param >= 0 ? param : (param == -2 && ncclCuMemSupported);
}

ncclResult_t ncclCuMemGdrSupport(int cudaDev, bool* support) {
  *support = false;
  if (ncclCuMemEnable()) {
    CUdevice cuDev;
    CUCHECK(cuDeviceGet(&cuDev, cudaDev));
    int cuMemGdrSupport;
    CUCHECK(cuDeviceGetAttribute(&cuMemGdrSupport, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, cuDev));
    *support = (cuMemGdrSupport == 1);
  }
  return ncclSuccess;
}

#if CUDART_VERSION >= 12020
enum ncclCuMemHostState {
  ncclCuMemHostUninitialized = 0,
  ncclCuMemHostDisabled = 1,
  ncclCuMemHostEnabled = 2
};
static int ncclCuMemHostProbeCache[ncclCuMemProbeCacheSize] = {};
#endif

// Return whether the CUDA version and NCCL_CUMEM_HOST_ENABLE policy allow
// attempting cuMem host allocations. This does not probe the current device.
static bool ncclCuMemHostAllowed(int cudaApiVersion) {
#if CUDART_VERSION < 12020
  (void)cudaApiVersion;
  return false;
#else
  if (cudaApiVersion < 12020) return false;
  int paramValue = ncclParamCuMemHostEnable();
  if (paramValue != -1) return paramValue;

  char version[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE];
  int major;
  return ncclNvmlSystemGetDriverVersion(version, sizeof(version)) == ncclSuccess &&
         sscanf(version, "%d", &major) == 1 && major >= 570;
#endif
}

bool ncclCuMemHostEnable() {
#if CUDART_VERSION < 12020
  return false;
#else
  int cudaDev;
  if (!CUDASUCCESS(cudaGetDevice(&cudaDev))) return false;
  if (cudaDev < 0 || cudaDev >= ncclCuMemProbeCacheSize) return false;
  int state = COMPILER_ATOMIC_LOAD(&ncclCuMemHostProbeCache[cudaDev], std::memory_order_relaxed);
  if (state != ncclCuMemHostUninitialized) return state == ncclCuMemHostEnabled;
  // ret is only used by CHECKGOTO and is not returned.
  ncclResult_t ret = ncclSuccess;
  int cudaApiVersion;
  bool ncclCumemHostEnable = false;
  NCCLCHECKGOTO(ncclCudaDriverVersion(&cudaApiVersion), ret, error);
  ncclCumemHostEnable = ncclCuMemHostAllowed(cudaApiVersion);
  if (ncclCumemHostEnable) {
    // Verify that host allocations actually work.  Docker in particular is known to disable "get_mempolicy",
    // causing such allocations to fail (this can be fixed by invoking Docker with "--cap-add SYS_NICE").
    CUdevice currentDev;
    int cpuNumaNodeId = -1;
    CUmemAllocationProp prop = {};
    size_t granularity = 0;
    size_t size;
    CUmemGenericAllocationHandle handle;
    CUCHECKGOTO(cuDeviceGet(&currentDev, cudaDev), ret, error);
    CUCHECKGOTO(cuDeviceGetAttribute(&cpuNumaNodeId, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, currentDev), ret, error);
    if (cpuNumaNodeId < 0) cpuNumaNodeId = 0;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    prop.location.id = cpuNumaNodeId;
    CUCHECKGOTO(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), ret, error);
    size = 1;
    ALIGN_SIZE(size, granularity);
    if (CUPFN(cuMemCreate(&handle, size, &prop, 0)) != CUDA_SUCCESS) {
      ATTN("cuMem host allocations do not appear to be working; falling back to a /dev/shm/ based "
           "implementation. This could be due to the container runtime disabling NUMA support. "
           "To disable this notice, set NCCL_CUMEM_HOST_ENABLE=0");
      ncclCumemHostEnable = 0;
    } else {
      CUCHECKGOTO(cuMemRelease(handle), ret, error);
    }
  }
exit:
  COMPILER_ATOMIC_STORE(&ncclCuMemHostProbeCache[cudaDev],
                        static_cast<int>(ncclCumemHostEnable ? ncclCuMemHostEnabled : ncclCuMemHostDisabled),
                        std::memory_order_relaxed);
  return ncclCumemHostEnable;
error:
  ncclCumemHostEnable = false;
  goto exit;
#endif
}

#define DECLARE_CUDA_PFN(symbol, version) PFN_##symbol##_v##version pfn_##symbol = nullptr

#if CUDART_VERSION >= 11030
/* CUDA Driver functions loaded with cuGetProcAddress for versioning */
DECLARE_CUDA_PFN(cuInit, 2000);
DECLARE_CUDA_PFN(cuDeviceGet, 2000);
DECLARE_CUDA_PFN(cuDeviceGetCount, 2000);
DECLARE_CUDA_PFN(cuDeviceGetAttribute, 2000);
DECLARE_CUDA_PFN(cuDeviceGetUuid, 11040);
DECLARE_CUDA_PFN(cuGetErrorString, 6000);
DECLARE_CUDA_PFN(cuGetErrorName, 6000);
/* enqueue.cc */
DECLARE_CUDA_PFN(cuMemGetAddressRange, 3020);
DECLARE_CUDA_PFN(cuLaunchKernel, 4000);
#if CUDA_VERSION >= 11080
DECLARE_CUDA_PFN(cuLaunchKernelEx, 11060);
#endif
/* proxy.cc */
DECLARE_CUDA_PFN(cuCtxCreate, 11040);
DECLARE_CUDA_PFN(cuCtxDestroy, 4000);
DECLARE_CUDA_PFN(cuCtxGetCurrent, 4000);
DECLARE_CUDA_PFN(cuCtxSetCurrent, 4000);
DECLARE_CUDA_PFN(cuCtxGetDevice, 2000);
DECLARE_CUDA_PFN(cuDevicePrimaryCtxRetain, 7000);
DECLARE_CUDA_PFN(cuDevicePrimaryCtxRelease, 11000);
/* cuMem API support */
DECLARE_CUDA_PFN(cuMemAddressReserve, 10020);
DECLARE_CUDA_PFN(cuMemAddressFree, 10020);
DECLARE_CUDA_PFN(cuMemCreate, 10020);
DECLARE_CUDA_PFN(cuMemGetAllocationGranularity, 10020);
DECLARE_CUDA_PFN(cuMemExportToShareableHandle, 10020);
DECLARE_CUDA_PFN(cuMemImportFromShareableHandle, 10020);
DECLARE_CUDA_PFN(cuMemMap, 10020);
DECLARE_CUDA_PFN(cuMemRelease, 10020);
DECLARE_CUDA_PFN(cuMemRetainAllocationHandle, 11000);
DECLARE_CUDA_PFN(cuMemGetAccess, 10020);
DECLARE_CUDA_PFN(cuMemSetAccess, 10020);
DECLARE_CUDA_PFN(cuMemUnmap, 10020);
DECLARE_CUDA_PFN(cuMemGetAllocationPropertiesFromHandle, 10020);
/* ncclMemAlloc/Free */
DECLARE_CUDA_PFN(cuPointerGetAttribute, 4000);
DECLARE_CUDA_PFN(cuPointerSetAttribute, 6000);
#if CUDA_VERSION >= 11070
/* transport/collNet.cc/net.cc*/
DECLARE_CUDA_PFN(cuMemGetHandleForAddressRange, 11070); // DMA-BUF support
#endif
#if CUDA_VERSION >= 13030
/* Logical endpoint support */
DECLARE_CUDA_PFN(cuLogicalEndpointIdReserve, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointIdRelease, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointCreate, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointDestroy, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointAddDevice, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointQuery, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointGetLimits, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointExport, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointImport, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointBindAddr, 13030);
DECLARE_CUDA_PFN(cuLogicalEndpointUnbind, 13030);
#endif
#if CUDA_VERSION >= 13040
/* Typed clique discovery */
DECLARE_CUDA_PFN(cuDeviceGetCliqueCount, 13040);
DECLARE_CUDA_PFN(cuDeviceGetCliqueInfo, 13040);
#endif
#if CUDA_VERSION >= 12010
/* NVSwitch Multicast support */
DECLARE_CUDA_PFN(cuMulticastAddDevice, 12010);
DECLARE_CUDA_PFN(cuMulticastBindMem, 12010);
DECLARE_CUDA_PFN(cuMulticastBindAddr, 12010);
DECLARE_CUDA_PFN(cuMulticastCreate, 12010);
DECLARE_CUDA_PFN(cuMulticastGetGranularity, 12010);
DECLARE_CUDA_PFN(cuMulticastUnbind, 12010);
#endif
/* Stream MemOp support */
DECLARE_CUDA_PFN(cuStreamBatchMemOp, 11070);
DECLARE_CUDA_PFN(cuStreamWaitValue32, 11070);
DECLARE_CUDA_PFN(cuStreamWaitValue64, 11070);
DECLARE_CUDA_PFN(cuStreamWriteValue32, 11070);
DECLARE_CUDA_PFN(cuStreamWriteValue64, 11070);
#endif

#define CUDA_DRIVER_MIN_VERSION 11030

int ncclCudaDriverVersionCache = -1;
bool ncclCudaLaunchBlocking = false;

#if CUDART_VERSION >= 11030

#if CUDART_VERSION >= 13000
#define LOAD_SYM(symbol, version, ignore) \
  do { \
    cudaDriverEntryPointQueryResult driverStatus = cudaDriverEntryPointSymbolNotFound; \
    res = CUDACLEARERROR(cudaGetDriverEntryPointByVersion(#symbol, (void**)(&pfn_##symbol), version, \
                                                          cudaEnableDefault, &driverStatus)); \
    if (res != cudaSuccess || driverStatus != cudaDriverEntryPointSuccess) { \
      if (!ignore) { \
        WARN("Retrieve %s version %d failed with %d status %d", #symbol, version, res, driverStatus); \
        return ncclSystemError; \
      } \
    } \
  } while (0)
#elif CUDART_VERSION >= 12000
#define LOAD_SYM(symbol, version, ignore) \
  do { \
    cudaDriverEntryPointQueryResult driverStatus = cudaDriverEntryPointSymbolNotFound; \
    res = CUDACLEARERROR(cudaGetDriverEntryPoint(#symbol, (void**)(&pfn_##symbol), cudaEnableDefault, &driverStatus)); \
    if (res != cudaSuccess || driverStatus != cudaDriverEntryPointSuccess) { \
      if (!ignore) { \
        WARN("Retrieve %s failed with %d status %d", #symbol, res, driverStatus); \
        return ncclSystemError; \
      } \
    } \
  } while (0)
#else
#define LOAD_SYM(symbol, version, ignore) \
  do { \
    res = CUDACLEARERROR(cudaGetDriverEntryPoint(#symbol, (void**)(&pfn_##symbol), cudaEnableDefault)); \
    if (res != cudaSuccess) { \
      if (!ignore) { \
        WARN("Retrieve %s failed with %d", #symbol, res); \
        return ncclSystemError; \
      } \
    } \
  } while (0)
#endif

/*
  Load the CUDA symbols
 */
static ncclResult_t cudaPfnFuncLoader(void) {
  cudaError_t res;

  LOAD_SYM(cuGetErrorString, 6000, 0);
  LOAD_SYM(cuGetErrorName, 6000, 0);
  LOAD_SYM(cuInit, 2000, 1);
  LOAD_SYM(cuDeviceGet, 2000, 0);
  LOAD_SYM(cuDeviceGetCount, 2000, 1);
  LOAD_SYM(cuDeviceGetAttribute, 2000, 0);
  LOAD_SYM(cuDeviceGetUuid, 11040, 0);
  LOAD_SYM(cuMemGetAddressRange, 3020, 1);
  LOAD_SYM(cuCtxCreate, 11040, 1);
  LOAD_SYM(cuCtxDestroy, 4000, 1);
  LOAD_SYM(cuCtxGetCurrent, 4000, 1);
  LOAD_SYM(cuCtxSetCurrent, 4000, 1);
  LOAD_SYM(cuCtxGetDevice, 2000, 1);
  LOAD_SYM(cuDevicePrimaryCtxRetain, 7000, 1);
  LOAD_SYM(cuDevicePrimaryCtxRelease, 11000, 1);
  LOAD_SYM(cuLaunchKernel, 4000, 1);
#if CUDA_VERSION >= 11080
  LOAD_SYM(cuLaunchKernelEx, 11060, 1);
#endif
/* cuMem API support */
  LOAD_SYM(cuMemAddressReserve, 10020, 1);
  LOAD_SYM(cuMemAddressFree, 10020, 1);
  LOAD_SYM(cuMemCreate, 10020, 1);
  LOAD_SYM(cuMemGetAllocationGranularity, 10020, 1);
  LOAD_SYM(cuMemExportToShareableHandle, 10020, 1);
  LOAD_SYM(cuMemImportFromShareableHandle, 10020, 1);
  LOAD_SYM(cuMemMap, 10020, 1);
  LOAD_SYM(cuMemRelease, 10020, 1);
  LOAD_SYM(cuMemRetainAllocationHandle, 11000, 1);
  LOAD_SYM(cuMemGetAccess, 10020, 1);
  LOAD_SYM(cuMemSetAccess, 10020, 1);
  LOAD_SYM(cuMemUnmap, 10020, 1);
  LOAD_SYM(cuMemGetAllocationPropertiesFromHandle, 10020, 1);
/* ncclMemAlloc/Free */
  LOAD_SYM(cuPointerGetAttribute, 4000, 1);
  LOAD_SYM(cuPointerSetAttribute, 6000, 1);
#if CUDA_VERSION >= 11070
  LOAD_SYM(cuMemGetHandleForAddressRange, 11070, 1); // DMA-BUF support
#endif
#if CUDA_VERSION >= 13030
/* Logical endpoint support */
  LOAD_SYM(cuLogicalEndpointIdReserve, 13030, 1);
  LOAD_SYM(cuLogicalEndpointIdRelease, 13030, 1);
  LOAD_SYM(cuLogicalEndpointCreate, 13030, 1);
  LOAD_SYM(cuLogicalEndpointDestroy, 13030, 1);
  LOAD_SYM(cuLogicalEndpointAddDevice, 13030, 1);
  LOAD_SYM(cuLogicalEndpointQuery, 13030, 1);
  LOAD_SYM(cuLogicalEndpointGetLimits, 13030, 1);
  LOAD_SYM(cuLogicalEndpointExport, 13030, 1);
  LOAD_SYM(cuLogicalEndpointImport, 13030, 1);
  LOAD_SYM(cuLogicalEndpointBindAddr, 13030, 1);
  LOAD_SYM(cuLogicalEndpointUnbind, 13030, 1);
#endif
#if CUDA_VERSION >= 13040
/* Typed clique discovery */
  LOAD_SYM(cuDeviceGetCliqueCount, 13040, 1);
  LOAD_SYM(cuDeviceGetCliqueInfo, 13040, 1);
#endif
#if CUDA_VERSION >= 12010
/* NVSwitch Multicast support */
  LOAD_SYM(cuMulticastAddDevice, 12010, 1);
  LOAD_SYM(cuMulticastBindMem, 12010, 1);
  LOAD_SYM(cuMulticastBindAddr, 12010, 1);
  LOAD_SYM(cuMulticastCreate, 12010, 1);
  LOAD_SYM(cuMulticastGetGranularity, 12010, 1);
  LOAD_SYM(cuMulticastUnbind, 12010, 1);
#endif
/* Stream MemOp support */
  LOAD_SYM(cuStreamBatchMemOp, 11070, 1);
  LOAD_SYM(cuStreamWaitValue32, 11070, 1);
  LOAD_SYM(cuStreamWaitValue64, 11070, 1);
  LOAD_SYM(cuStreamWriteValue32, 11070, 1);
  LOAD_SYM(cuStreamWriteValue64, 11070, 1);
  return ncclSuccess;
}
#endif

static std::once_flag initOnceFlag;
static ncclResult_t initResult;

static void initOnceFunc() {
  do {
    const char* val = ncclGetEnv("CUDA_LAUNCH_BLOCKING");
    ncclCudaLaunchBlocking = val != nullptr && val[0] != 0 && !(val[0] == '0' && val[1] == 0);
  } while (0);

  ncclResult_t ret = ncclSuccess;
  int cudaDev;
  int driverVersion;
  CUDACHECKGOTO(cudaGetDevice(&cudaDev), ret, error); // Initialize the driver

  CUDACHECKGOTO(cudaDriverGetVersion(&driverVersion), ret, error);
  INFO(NCCL_INIT, "cudaDriverVersion %d", driverVersion);

  if (driverVersion < CUDA_DRIVER_MIN_VERSION) {
    // WARN("CUDA Driver version found is %d. Minimum requirement is %d", driverVersion, CUDA_DRIVER_MIN_VERSION);
    // Silently ignore version check mismatch for backwards compatibility
    goto error;
  }

#if CUDART_VERSION >= 11030
  if (cudaPfnFuncLoader()) {
    WARN("CUDA some PFN functions not found in the library");
    goto error;
  }
#endif

  // Determine whether we support the cuMem APIs or not
  ncclCuMemSupported = ncclIsCuMemSupported();

  /* To use cuMem* for host memory allocation, we need to create context on each visible device.
   * This is a workaround needed in CUDA 12.2 and CUDA 12.3 which is fixed in 12.4. */
  if (ncclCuMemSupported && ncclCuMemEnable() && 12020 <= driverVersion && driverVersion <= 12030 &&
      ncclCuMemHostAllowed(driverVersion)) {
    int deviceCnt, saveDevice;
    cudaGetDevice(&saveDevice);
    cudaGetDeviceCount(&deviceCnt);
    for (int i = 0; i < deviceCnt; ++i) {
      cudaSetDevice(i);
      cudaFree(NULL);
    }
    cudaSetDevice(saveDevice);
  }
  initResult = ret;
  return;
error:
  initResult = ncclSystemError;
  return;
}

ncclResult_t ncclCudaLibraryInit() {
  std::call_once(initOnceFlag, initOnceFunc);
  return initResult;
}

// Wrapper for cuStreamBatchMemOp that handles the 255 operations per call limit
ncclResult_t ncclCuStreamBatchMemOp(cudaStream_t stream, unsigned int numOps, CUstreamBatchMemOpParams* batchParams) {
  ncclResult_t ret = ncclSuccess;
  const unsigned int maxOpsPerBatch = 255;

  for (unsigned int offset = 0; offset < numOps; offset += maxOpsPerBatch) {
    unsigned int opsInThisChunk = (numOps - offset < maxOpsPerBatch) ? (numOps - offset) : maxOpsPerBatch;
    CUCHECKGOTO(cuStreamBatchMemOp(stream, opsInThisChunk, &batchParams[offset], 0), ret, fail);
  }

exit:
  return ret;
fail:
  goto exit;
}
