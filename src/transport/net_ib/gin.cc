/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "common.h"

#include "gin/gin_host.h"
#include "gin.h"
#include "utils.h"

const int NCCL_GIN_IB_ALLGATHER_TAG = 0xa0;
const int NCCL_GIN_IB_ALLTOALL_TAG = 0xa1;

// Check GDR support for GIN. This is run at init, so we don't know yet whether the GPU will support DMA-BUF.
static ncclResult_t ncclGinIbGdrSupport(bool* gdrSupport, bool gdaki) {
  *gdrSupport = true;
  bool peerMemSupport = gdaki ? ncclIbPeerMemSupport() == ncclSuccess : // GDAKI does not support nv_peer_mem.
                                ncclIbGdrSupport() == ncclSuccess;
  if (peerMemSupport) return ncclSuccess;

  if (ncclIbDmaBufSupport(0) == ncclSuccess) return ncclSuccess;

  *gdrSupport = false;
  INFO(NCCL_NET, "Unable to use GIN: Peermem is not supported, nor DMA-BUF.");
  return ncclSuccess;
}

// Check the current GPU supports GDR for GIN. This is run during connect().
static ncclResult_t ncclGinIbGdrGpuSupport(bool gdaki) {
  bool peerMemSupport = gdaki ? ncclIbPeerMemSupport() == ncclSuccess : // GDAKI does not support nv_peer_mem.
                                ncclIbGdrSupport() == ncclSuccess;
  if (peerMemSupport) return ncclSuccess;

  int cudaDev;
  CUDACHECK(cudaGetDevice(&cudaDev));
  int dmaBufSupportOnDevice = 1;
  CUCHECK(cuDeviceGetAttribute(&dmaBufSupportOnDevice, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, cudaDev));
  if (dmaBufSupportOnDevice == 1) return ncclSuccess;

  WARN("Unable to use GIN: Peermem is not supported, and device %d does not support DMA-BUF.", cudaDev);
  return ncclInvalidUsage;
}

NCCL_PARAM(GinType, "GIN_TYPE", -1);
NCCL_PARAM(GinIbTc, "GIN_IB_TC", -1);
NCCL_PARAM(GinIbOooAll, "GIN_IB_OOO_OPT", -1);
USE_NCCL_PARAM(ncclParamIbTc, int32_t);

static std::mutex ncclGinIbGdakiLockMutex;
static int ncclGinIbGdakiNDevs = -1;
int ncclGinIbGdakiDevIndexes[MAX_IB_DEVS];

ncclResult_t ncclGinIbGdakiInitOnce() {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  if (ncclGinIbGdakiNDevs == -1) {
    int ndevs = 0;
    int64_t ginType = ncclParamGinType();
    if (ginType != -1 && ginType != NCCL_GIN_TYPE_GDAKI) {
      ncclGinIbGdakiNDevs = 0;
      return ncclSuccess;
    }
    for (int i = 0; i < ncclNIbDevs; i++) {
      if (ncclIbDevs[i].ibProvider == IB_PROVIDER_MLX5) {
        ncclGinIbGdakiDevIndexes[ndevs] = i;
        ++ndevs;
      }
    }
    ncclGinIbGdakiNDevs = ndevs;
  }
  return ncclSuccess;
}

// True iff device `dev`'s NICs are all MLX5. Returns false for any non-MLX5 or out-of-range device.
// net_ib-internal: the only caller is the IB RMA proxy's getRmaProperties below.
static bool ncclNetIbDevIsMlx5(int dev) {
  if (dev < 0 || dev >= ncclNMergedIbDevs) return false;
  struct ncclIbMergedDev* mDev = &ncclIbMergedDevs[dev];
  if (mDev->vProps.ndevs <= 0) return false;
  for (int i = 0; i < mDev->vProps.ndevs; i++) {
    int phys = mDev->vProps.devs[i];
    if (phys < 0 || phys >= ncclNIbDevs) return false;
    if (ncclIbDevs[phys].ibProvider != IB_PROVIDER_MLX5) return false;
  }
  return true;
}

// Initlialize GDAKI or PROXY backend. ginType can force a particular backend.
// If provided, overwrite ginIb with the backend (generic ginIb case).
ncclResult_t ncclGinIbInitType(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction, int type) {
  NCCLCHECK(ncclIbInitDevices(logFunction, nullptr));
  if (ncclNIbDevs == 0) return ncclInternalError; // Caught in plugin init code, not propagated to user.

  if (type == NCCL_GIN_TYPE_GDAKI) {
    NCCLCHECK(ncclGinIbGdakiInitOnce());
    if (ncclGinIbGdakiNDevs == 0) return ncclInternalError;
  }

  bool gdrSupport;
  NCCLCHECK(ncclGinIbGdrSupport(&gdrSupport, type == NCCL_GIN_TYPE_GDAKI));
  if (!gdrSupport) return ncclInternalError;

  ncclNetCommConfig_t* netCommConfig = nullptr;
  NCCLCHECK(ncclCalloc(&netCommConfig, 1));
  netCommConfig->trafficClass = NCCL_NET_TRAFFIC_CLASS_UNDEF;
  *ctx = netCommConfig;
  return ncclSuccess;
}

ncclResult_t ncclGinIbFinalize(void* ctx) {
  free(ctx);
  return ncclIbFinalizeDevices();
}

static inline bool ncclGinIbAborted(volatile uint32_t* abortFlag) {
  return abortFlag && COMPILER_ATOMIC_LOAD(abortFlag, std::memory_order_acquire) != 0;
}

static ncclResult_t ncclGinIbAllGather(struct ncclGinIbCollComm* cComm, void* srcBuf, void* recvBuf, size_t len) {
  ncclResult_t status = ncclSuccess;
  void *rMhandle = NULL, *sMhandle = NULL;
  void *srequest = NULL, *rrequest = NULL;
  int sendDone, recvDone;
  int speer;
  int rpeer;
  int step = 0;
  bool aborted = false;
  void* rbuf;
  int tag;

  NCCLCHECKGOTO(ncclNetIb.regMr(cComm->recvComm, recvBuf, cComm->nranks * len, NCCL_PTR_HOST, &rMhandle), status, out);
  NCCLCHECKGOTO(ncclNetIb.regMr(cComm->sendComm, recvBuf, cComm->nranks * len, NCCL_PTR_HOST, &sMhandle), status, out);

  speer = cComm->rank;
  memcpy((void*)((uintptr_t)recvBuf + speer * len), srcBuf, len);
  for (step = 0; step < cComm->nranks - 1; step++) {
    rpeer = (speer - 1 + cComm->nranks) % cComm->nranks;
    rbuf = (void*)((uintptr_t)recvBuf + rpeer * len);
    tag = NCCL_GIN_IB_ALLGATHER_TAG;
    sendDone = recvDone = 0;

    // post and complete both directions in a single while loop until both send and recv are done
    while (!sendDone || !recvDone) {
      // 1. post send & recv
      if (!srequest && !sendDone) {
        NCCLCHECKGOTO(ncclNetIb.isend(cComm->sendComm, (void*)((uintptr_t)recvBuf + speer * len), len, tag, sMhandle,
                                      NULL, &srequest),
                      status, out);
      }
      if (!rrequest && !recvDone) {
        NCCLCHECKGOTO(ncclNetIb.irecv(cComm->recvComm, 1, &rbuf, &len, &tag, &rMhandle, NULL, &rrequest), status, out);
      }

      // 2. poll completion
      if (rrequest) {
        recvDone = 0;
        NCCLCHECKGOTO(ncclNetIb.test(rrequest, &recvDone, NULL), status, out);
        if (recvDone) {
          rrequest = NULL;
        }
      }
      if (srequest) {
        sendDone = 0;
        NCCLCHECKGOTO(ncclNetIb.test(srequest, &sendDone, NULL), status, out);
        if (sendDone) {
          srequest = NULL;
        }
      }
      if (ncclGinIbAborted(cComm->abortFlag)) {
        aborted = true;
        status = ncclInternalError;
        goto out;
      }
    }
    speer = rpeer;
  }

out:
  if (aborted) {
    INFO(NCCL_NET, "NET/IB/GIN: allgather aborted on rank %d/%d at step %d/%d", cComm->rank, cComm->nranks, step,
         cComm->nranks - 1);
  } else if (status != ncclSuccess) {
    WARN("NET/IB/GIN: allgather failed (res=%d) on rank %d/%d at step %d/%d", status, cComm->rank, cComm->nranks, step,
         cComm->nranks - 1);
  }

  if (rMhandle) ncclNetIb.deregMr(cComm->recvComm, rMhandle);

  if (sMhandle) ncclNetIb.deregMr(cComm->sendComm, sMhandle);

  return status;
}

static ncclResult_t ncclGinIbAllToAll(struct ncclGinIbCollComm* cComm, void* src_buf, void* recv_buf, size_t len) {
  ncclResult_t status = ncclSuccess;

  void* tmp_buf = nullptr;
  NCCLCHECK(ncclIbMalloc((void**)&tmp_buf, cComm->nranks * cComm->nranks * len));
  NCCLCHECKGOTO(cComm->allGather(cComm, src_buf, tmp_buf, cComm->nranks * len), status, out);

  for (int i = 0; i < cComm->nranks; i++) {
    memcpy((void*)((uintptr_t)recv_buf + i * len),
           (void*)((uintptr_t)tmp_buf + i * cComm->nranks * len + cComm->rank * len), len);
  }

out:
  free(tmp_buf);

  return status;
}

ncclResult_t ncclGinIbP2PBarrier(struct ncclGinIbCollComm* cComm) {
  // TODO: move allocation to init or use zero-byte allgather
  int* dummy;
  NCCLCHECK(ncclIbMalloc((void**)&dummy, cComm->nranks * sizeof(int)));
  NCCLCHECK(ncclGinIbAllGather(cComm, dummy + cComm->rank, dummy, sizeof(int)));
  free(dummy);
  return ncclSuccess;
}

ncclResult_t ncclGinIbConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                              volatile uint32_t* abortFlag) {
  struct ncclIbListenComm* lComm = (struct ncclIbListenComm*)listenComm;
  struct ncclGinIbCollComm* cCommArray = nullptr;
  ncclResult_t ret = ncclSuccess;
  int next;

  *collComm = NULL;
  NCCLCHECK(ncclIbMalloc((void**)&cCommArray, sizeof(*cCommArray)));

  struct ncclGinIbCollComm* cComm = cCommArray;
  cComm->ctx = ctx;
  cComm->nranks = nranks;
  cComm->rank = rank;
  cComm->abortFlag = abortFlag;

  next = (cComm->rank + 1) % nranks;
  do {
    if (cComm->sendComm == NULL) {
      NCCLCHECKGOTO(ncclIbConnectImpl(ctx, lComm->dev, handles[next], &cComm->sendComm, NULL, /*nQpsPerDev*/ 1,
                                      ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO ? ncclParamGinIbTc() : ncclParamIbTc()),
                    ret, fail);
    }
    if (cComm->recvComm == NULL) {
      NCCLCHECKGOTO(ncclIbAcceptImpl(lComm, &cComm->recvComm, NULL, /*nQpsPerDev*/ 1), ret, fail);
    }
    if (ncclGinIbAborted(abortFlag)) {
      INFO(NCCL_NET, "NET/IB/GIN: connect aborted on rank %d/%d", rank, nranks);
      ret = ncclInternalError;
      goto fail;
    }
  } while (cComm->sendComm == NULL || cComm->recvComm == NULL);

  cComm->getProperties = (ncclResult_t (*)(int dev, void* props))ncclIbGetProperties;
  cComm->allGather = ncclGinIbAllGather;
  cComm->allToAll = ncclGinIbAllToAll;
  cComm->getGidIndex = ncclIbGetGidIndex;
  cComm->dev = lComm->dev;

  cComm->ib.context = ncclIbDevs[cComm->dev].context;
  cComm->ib.pd = ncclIbDevs[cComm->dev].pd;

  *collComm = cCommArray;
  return ncclSuccess;

fail:
  if (cComm->recvComm) ncclNetIb.closeRecv(cComm->recvComm);
  if (cComm->sendComm) ncclNetIb.closeSend(cComm->sendComm);
  free(cCommArray);
  return ret;
}

ncclResult_t ncclGinIbCloseColl(void* collComm) {
  struct ncclGinIbCollComm* cCommArray = (struct ncclGinIbCollComm*)collComm;
  if (!cCommArray) return ncclSuccess;

  struct ncclGinIbCollComm* cComm = cCommArray;
  if (cComm->recvComm) {
    NCCLCHECK(ncclNetIb.closeRecv(cComm->recvComm));
    cComm->recvComm = NULL;
  }

  if (cComm->sendComm) {
    NCCLCHECK(ncclNetIb.closeSend(cComm->sendComm));
    cComm->sendComm = NULL;
  }

  memset(cComm, 0, sizeof(*cComm));

  free(cCommArray);
  return ncclSuccess;
}

#include "gdaki/gin_host_gdaki.h"

ncclResult_t ncclGinIbGdakiInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  return ncclGinIbInitType(ctx, commId, logFunction, NCCL_GIN_TYPE_GDAKI);
}

ncclResult_t ncclGinIbGdakiDevices(int* ndev) {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  *ndev = ncclGinIbGdakiNDevs;
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiGetGinProperties(ncclGinProperties_t* ginProps) {
  ginProps->supportsStrongSignals = true;
  ginProps->supportsVASignals = true;
  ginProps->barrierOptions = NCCL_GIN_BARRIER_DEFAULT;
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiGetProperties(int dev, ncclNetProperties_t* props) {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  if (dev >= ncclGinIbGdakiNDevs) {
    WARN("NET/IB : Requested properties for GIN GDAKI NIC %d, only %d GIN GDAKI NICs have been created", dev,
         ncclGinIbGdakiNDevs);
    return ncclInvalidUsage;
  }
  NCCLCHECK(ncclIbGetPhysProperties(ncclGinIbGdakiDevIndexes[dev], props));
  props->netDeviceType = NCCL_NET_DEVICE_GIN_GDAKI;
  props->vProps.ndevs = 1;
  props->vProps.devs[0] = dev;
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiListen(void* ctx, int dev, void* opaqueHandle, void** listenComm) {
  std::lock_guard<std::mutex> lock(ncclGinIbGdakiLockMutex);
  return ncclNetIb.listen(ctx, ncclGinIbGdakiDevIndexes[dev], opaqueHandle, listenComm);
}

static ncclResult_t ncclGinIbGdakiValidateDeviceSupport(struct ncclGinIbCollComm* cComm) {
  ncclResult_t status = ncclSuccess;
  struct {
    int gdakiSupported;
    int ddpSupported;
    int64_t ddpMode;
    int writeImmSupported;
  } localSupported = {1, 1, ncclParamGinIbOooAll(), 1};
  decltype(localSupported)* rankSupported = nullptr;
  int allSupported = 1;
  int ddpAllSupported = 1;
  int writeImmAllSupported = 1;
  int ddpMode = -1; // -2: invalid/conflicting, -1: auto, 0: off, 1: on.

  if (ncclGinIbGdrGpuSupport(true) != ncclSuccess) localSupported.gdakiSupported = 0;
  if (ncclGinGdakiCheckDeviceSupport(cComm) != ncclSuccess) localSupported.gdakiSupported = 0;
  if (ncclGinGdakiDdpCheckDeviceSupport(cComm) != ncclSuccess) localSupported.ddpSupported = 0;
  if (ncclGinGdakiWriteImmCheckSupport() != ncclSuccess) localSupported.writeImmSupported = 0;

  NCCLCHECKGOTO(ncclIbMalloc((void**)&rankSupported, cComm->nranks * sizeof(*rankSupported)), status, out);
  NCCLCHECKGOTO(cComm->allGather(cComm, &localSupported, rankSupported, sizeof(localSupported)), status, out);

  for (int r = 0; r < cComm->nranks; r++) {
    allSupported &= rankSupported[r].gdakiSupported;

    // DDP can be enabled only if every rank reports support.
    ddpAllSupported &= rankSupported[r].ddpSupported;
    // A sender may use Write with Immediate only if every receiver can deliver it.
    writeImmAllSupported &= rankSupported[r].writeImmSupported;

    // Reduce DDP mode across ranks:
    //   Auto (-1) adopts any valid setting; off/on accepts only auto or the same setting.
    //   Invalid or conflicting settings transition to error (-2), which remains unchanged.
    switch (ddpMode) {
    case 1:
    case 0:
      ddpMode = (rankSupported[r].ddpMode != -1 && rankSupported[r].ddpMode != ddpMode) ? -2 : ddpMode;
      break;
    case -1:
      ddpMode = (rankSupported[r].ddpMode >= -1 && rankSupported[r].ddpMode <= 1) ? rankSupported[r].ddpMode : -2;
      break;
    case -2:
      break;
    }
  }

  if (!allSupported) {
    cComm->gdakiUnsupported = true;
    goto out;
  }
  cComm->writeImmSupported = writeImmAllSupported;

  if (ddpMode == -2) {
    WARN("[%d] GIN/GDAKI: NCCL_GIN_IB_OOO_OPT must be -1, 0 or 1; 0 and 1 cannot coexist across ranks", cComm->rank);
    status = ncclInvalidArgument;
  } else if (ddpMode == 1 && !ddpAllSupported) {
    WARN("[%d] GIN/GDAKI: NCCL_GIN_IB_OOO_OPT=1 requires DDP support on every rank", cComm->rank);
    status = ncclInvalidUsage;
  } else if (ddpMode == -1 && !ddpAllSupported) {
    cComm->ddpEnabled = false;
  } else if (ddpMode != 0 && ddpAllSupported) {
    cComm->ddpEnabled = true;
  }

  if (status == ncclSuccess) {
    INFO(NCCL_NET, "[%d] GIN/GDAKI: DDP %s, using %s ordering (device %s, mode %d, all ranks supported %d)",
         cComm->rank, cComm->ddpEnabled ? "enabled" : "disabled", cComm->ddpEnabled ? "OOO_ALL" : "IBTA",
         ncclIbDevs[cComm->dev].devName, ddpMode, ddpAllSupported);
  }

out:
  if (rankSupported) free(rankSupported);
  return status;
}

ncclResult_t ncclGinIbGdakiConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                                   volatile uint32_t* abortFlag) {
  NCCLCHECK(ncclGinIbConnect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag));

  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)*collComm;
  cComm->getProperties = (ncclResult_t (*)(int dev, void* props))ncclGinIbGdakiGetProperties;
  NCCLCHECK(ncclGinIbGdakiValidateDeviceSupport(cComm));
  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiCreateContext(void* collComm, ncclGinConfig_t* config, void** ginCtx,
                                         ncclNetDeviceHandle_t** devHandle) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;

  if (cComm->gdakiUnsupported) return ncclInvalidUsage;

  if (ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO) config->trafficClass = ncclParamGinIbTc();
  else if (ncclParamIbTc() != NCCL_PARAM_VAL_AUTO) config->trafficClass = ncclParamIbTc();

  NCCLCHECK(ncclGinGdakiCreateContext(cComm, config, ginCtx, devHandle));

  return ncclSuccess;
}

ncclResult_t ncclGinIbGdakiRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags,
                                    void** mhandle, void** ginHandle) {
  return ncclGinGdakiRegMrSym((struct ncclGinIbCollComm*)collComm, data, size, type, mr_flags, mhandle, ginHandle);
}

ncclResult_t ncclGinIbGdakiDeregMrSym(void* collComm, void* mhandle) {
  return ncclGinGdakiDeregMrSym((struct ncclGinIbCollComm*)collComm, mhandle);
}

ncclResult_t ncclGinIbGdakiDestroyContext(void* ginCtx) {
  return ncclGinGdakiDestroyContext(ginCtx);
}

ncclResult_t ncclGinIbGdakiProgress(void* collComm) {
  return ncclGinGdakiProgress(collComm);
}

ncclResult_t ncclGinIbGdakiQueryLastError(void* ginCtx, bool* hasError) {
  return ncclGinGdakiQueryLastError(ginCtx, hasError);
}

ncclGin_t ncclGinIbGdaki = {"GIN_IB_GDAKI",
                            ncclGinIbGdakiInit,
                            ncclGinIbGdakiDevices,
                            ncclGinIbGdakiGetGinProperties,
                            ncclGinIbGdakiGetProperties,
                            ncclGinIbGdakiListen,
                            ncclGinIbGdakiConnect,
                            ncclGinIbGdakiCreateContext,
                            ncclGinIbGdakiRegMrSym,
                            NULL, // regMrSymDmaBuf
                            ncclGinIbGdakiDeregMrSym,
                            ncclGinIbGdakiDestroyContext,
                            ncclGinIbCloseColl,
                            ncclIbCloseListen,
                            ncclGinIbGdakiProgress,
                            ncclGinIbGdakiQueryLastError,
                            ncclGinIbFinalize};

struct ncclRmaIbProxyMrHandle {
  struct ncclIbMrHandle* mrHandle;
  uintptr_t* base_vas;
  uint32_t* rkeys;
};

struct ncclRmaIbProxyMrExch {
  uintptr_t base_va;
  uint32_t rkey;
};

ncclResult_t ncclRmaIbProxyInit(void** ctx, uint64_t commId, ncclDebugLogger_t logFunction) {
  return ncclGinIbInitType(ctx, commId, logFunction, NCCL_GIN_TYPE_PROXY);
}

ncclResult_t ncclRmaIbProxyGetRmaProperties(void* collComm, ncclRmaProperties_t* rmaProps) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  rmaProps->flushesAllPutsOnAnySignal = ncclNetIbDevIsMlx5(cComm->dev);
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyGetProperties(int dev, ncclNetProperties_t* props) {
  NCCLCHECK(ncclNetIb.getProperties(dev, props));
  props->netDeviceType = NCCL_NET_DEVICE_GIN_PROXY;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyConnect(void* ctx, void* handles[], int nranks, int rank, void* listenComm, void** collComm,
                                   volatile uint32_t* abortFlag) {
  // Check the current GPU supports GDR
  NCCLCHECK(ncclGinIbGdrGpuSupport(/*gdaki*/ false));

  // Connect.
  NCCLCHECK(ncclGinIbConnect(ctx, handles, nranks, rank, listenComm, collComm, abortFlag));

  return ncclSuccess;
}

#define NCCL_RMA_MAX_IB_WRS_PER_OP 2  // put+Signal (2 wrs)
#define NCCL_RMA_IB_WR_BATCHSIZE 64
NCCL_PARAM(RmaIbWrBatchsize, "RMA_IB_WR_BATCHSIZE", NCCL_RMA_IB_WR_BATCHSIZE);
// Number of QPs a single GIN PROXY context creates per peer (per direction).
// With a dual-plane bond, setting this to 2 makes one context use both bond
// ports: the QPs are created back-to-back, so the driver's QPN-parity LAG
// selection puts them on different slaves. Requests alternate between them.
NCCL_PARAM(GinQpsPerContext, "GIN_QPS_PER_CONTEXT", 1);

struct ncclRmaIbProxyWrBatch {
  struct ibv_qp* qp;
  int nWrs;
  struct ibv_send_wr wrs[NCCL_RMA_IB_WR_BATCHSIZE];
  struct ibv_sge sges[NCCL_RMA_IB_WR_BATCHSIZE];
};

struct ncclRmaIbProxyCtx {
  void** fullRecvComm;
  void** fullSendComm;
  int rank, nranks;
  int nContexts;
  int wrBatchsize;
  int nqps;      // data QPs per peer (per direction) for this context
  struct ncclRmaIbProxyWrBatch* batches; // nqps entries
};

// Ring the doorbell for the pending chain of one QP, if any.
static ncclResult_t ncclRmaIbProxyPostBatch(struct ncclRmaIbProxyCtx* ctx, int qpIdx) {
  struct ncclRmaIbProxyWrBatch* batch = &ctx->batches[qpIdx];
  if (batch->nWrs == 0) return ncclSuccess;  // no wrs to post

  // make sure the last wr is signaled and NULL-terminated
  batch->wrs[batch->nWrs - 1].send_flags |= IBV_SEND_SIGNALED;
  batch->wrs[batch->nWrs - 1].next = NULL;

  struct ibv_send_wr* bad_wr;
  NCCLCHECK(wrap_ibv_post_send(batch->qp, &batch->wrs[0], &bad_wr));

  // reset the batch
  batch->nWrs = 0;
  batch->qp = NULL;
  return ncclSuccess;
}

static ncclResult_t ncclRmaIbProxyPostAllBatches(struct ncclRmaIbProxyCtx* ctx) {
  // batches may be NULL when DestroyContext runs on a partially created context.
  if (ctx->batches == NULL) return ncclSuccess;
  for (int q = 0; q < ctx->nqps; q++) NCCLCHECK(ncclRmaIbProxyPostBatch(ctx, q));
  return ncclSuccess;
}

// allocate a slot (memset to 0)
static ncclResult_t ncclRmaIbProxyReserveWrs(struct ncclRmaIbProxyCtx* ctx, struct ibv_qp* qp, int qpIdx, int nWrs,
                                             struct ibv_send_wr** wrs, struct ibv_sge** sges) {
  struct ncclRmaIbProxyWrBatch* batch = &ctx->batches[qpIdx];
  if (batch->nWrs && (batch->qp != qp || batch->nWrs + nWrs > ctx->wrBatchsize)) {
    NCCLCHECK(ncclRmaIbProxyPostBatch(ctx, qpIdx));
  }
  batch->qp = qp;
  *wrs = batch->wrs + batch->nWrs;
  *sges = batch->sges + batch->nWrs;
  memset(*wrs, 0, nWrs * sizeof(struct ibv_send_wr));
  memset(*sges, 0, nWrs * sizeof(struct ibv_sge));
  return ncclSuccess;
}

// fill the slot (link the wrs)
static ncclResult_t ncclRmaIbProxyCommitWrs(struct ncclRmaIbProxyCtx* ctx, int qpIdx, int nWrs, bool aggregate) {
  struct ncclRmaIbProxyWrBatch* batch = &ctx->batches[qpIdx];
  for (int i = 0; i < nWrs; i++) {
    batch->wrs[batch->nWrs + i].next = batch->wrs + batch->nWrs + i + 1;
  }
  batch->nWrs += nWrs;

  if (!aggregate) {
    // Upper layer ended the current batch; flush all per-QP batches so no
    // aggregated WRs linger on sibling QPs.
    NCCLCHECK(ncclRmaIbProxyPostAllBatches(ctx));
  } else if (batch->nWrs + NCCL_RMA_MAX_IB_WRS_PER_OP > ctx->wrBatchsize) {
    // Only ring doorbell for the full QP batch.
    NCCLCHECK(ncclRmaIbProxyPostBatch(ctx, qpIdx));
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyDestroyContext(void* rmaCtx);

ncclResult_t ncclRmaIbProxyCreateContext(void* collComm, ncclRmaConfig_t* config, void** rmaCtx) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  // Make sure all QP we create use the provided traffic class.
  ncclIbSetTrafficClass(cComm->ctx, config->trafficClass);

  int nranks;
  struct ncclRmaIbProxyCtx* rmaProxyCtx = NULL;
  *rmaCtx = NULL;
  int nQpsPerPeer = (int)ncclParamGinQpsPerContext();
  if (nQpsPerPeer < 1) nQpsPerPeer = 1;
  if (nQpsPerPeer > NCCL_IB_MAX_QPS) nQpsPerPeer = NCCL_IB_MAX_QPS;
  NCCLCHECK(ncclCalloc(&rmaProxyCtx, config->nContexts));
  rmaProxyCtx[0].nContexts = config->nContexts;
  rmaProxyCtx[0].nqps = nQpsPerPeer;
  rmaProxyCtx[0].nranks = nranks = cComm->nranks;
  INFO(NCCL_NET, "GIN: backend RMA_IB_PROXY using %d QP(s) per context per peer (NCCL_GIN_QPS_PER_CONTEXT=%d)",
       nQpsPerPeer, nQpsPerPeer);

  int64_t wrBatchsize = ncclParamRmaIbWrBatchsize();
  if (wrBatchsize < NCCL_RMA_MAX_IB_WRS_PER_OP) {
    wrBatchsize = NCCL_RMA_MAX_IB_WRS_PER_OP;
    INFO(NCCL_INIT, "RMA: NCCL_RMA_IB_WR_BATCHSIZE is less than (%d), setting to %ld", NCCL_RMA_MAX_IB_WRS_PER_OP,
         wrBatchsize);
  }
  if (wrBatchsize > NCCL_RMA_IB_WR_BATCHSIZE) {
    wrBatchsize = NCCL_RMA_IB_WR_BATCHSIZE;
    INFO(NCCL_INIT, "RMA: NCCL_RMA_IB_WR_BATCHSIZE is greater than (%d), setting to %ld", NCCL_RMA_IB_WR_BATCHSIZE,
         wrBatchsize);
  }

  void* lComm = NULL;
  char *handle = NULL, *handles = NULL;
  NCCLCHECKGOTO(ncclIbMalloc((void**)&handles, NCCL_NET_HANDLE_MAXSIZE * cComm->nranks), ret, end);
  handle = handles + NCCL_NET_HANDLE_MAXSIZE * cComm->rank;

  NCCLCHECKGOTO(ncclNetIb.listen(cComm->ctx, cComm->dev, handle, &lComm), ret, end);
  NCCLCHECKGOTO(cComm->allGather(cComm, handle, handles, NCCL_NET_HANDLE_MAXSIZE), ret, end);

  for (int c = 0; c < config->nContexts; c++) {
    struct ncclRmaIbProxyCtx* gc = rmaProxyCtx + c;
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->fullSendComm, sizeof(void*) * nranks), ret, end);
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->fullRecvComm, sizeof(void*) * nranks), ret, end);
    gc->rank = cComm->rank;
    gc->wrBatchsize = (int)wrBatchsize;
    gc->nqps = nQpsPerPeer;
    NCCLCHECKGOTO(ncclIbMalloc((void**)&gc->batches, sizeof(struct ncclRmaIbProxyWrBatch) * gc->nqps), ret, end);

    // iterate through all ranks and barrier on each round to handle non-uniform peer counts across ranks.
    for (int i = 0; i < nranks; i++) {
      int connectPeer = (cComm->rank + i) % nranks;
      int acceptPeer = (cComm->rank - i + nranks) % nranks;

      // Always connect to self. The self-QP in self-recvComm is used in iFlush.
      bool wantConnect = (connectPeer == cComm->rank);
      bool wantAccept = (acceptPeer == cComm->rank);

      if (config->peerArrayCount > 0) {
        wantConnect |= (bool)bsearch(&connectPeer, config->peerArray, config->peerArrayCount, sizeof(int), compareInts);
        wantAccept |= (bool)bsearch(&acceptPeer, config->peerArray, config->peerArrayCount, sizeof(int), compareInts);
      }

      do {
        if (wantConnect && gc->fullSendComm[connectPeer] == NULL) {
          NCCLCHECKGOTO(ncclIbConnectImpl(cComm->ctx, cComm->dev, handles + NCCL_NET_HANDLE_MAXSIZE * connectPeer,
                                          &gc->fullSendComm[connectPeer], NULL, /*nQpsPerDev*/ gc->nqps,
                                          ncclParamGinIbTc() != NCCL_PARAM_VAL_AUTO ? ncclParamGinIbTc() :
                                                                                      ncclParamIbTc()),
                        ret, end);
        }
        if (wantAccept && gc->fullRecvComm[acceptPeer] == NULL) {
          NCCLCHECKGOTO(ncclIbAcceptImpl(lComm, &gc->fullRecvComm[acceptPeer], NULL, /*nQpsPerDev*/ gc->nqps), ret,
                        end);
        }
        if (ncclGinIbAborted(cComm->abortFlag)) {
          INFO(NCCL_NET, "NET/IB/GIN: proxy context connect aborted on rank %d/%d (peers %d/%d)", cComm->rank, nranks,
               connectPeer, acceptPeer);
          ret = ncclInternalError;
          goto end;
        }
      } while ((wantConnect && gc->fullSendComm[connectPeer] == NULL) ||
               (wantAccept && gc->fullRecvComm[acceptPeer] == NULL));
      NCCLCHECKGOTO(ncclGinIbP2PBarrier(cComm), ret, end);
    }
  }

end:
  free(handles);
  if (lComm) ncclNetIb.closeListen(lComm);
  if (ret != ncclSuccess) ncclRmaIbProxyDestroyContext(rmaProxyCtx);
  else *rmaCtx = rmaProxyCtx;
  return ret;
}

ncclResult_t ncclRmaIbProxyDestroyContext(void* rmaCtx) {
  struct ncclRmaIbProxyCtx* gc = (struct ncclRmaIbProxyCtx*)rmaCtx;
  int nContexts = gc[0].nContexts;
  int nranks = gc[0].nranks;
  for (int c = 0; c < nContexts; c++) {
    NCCLCHECK(ncclRmaIbProxyPostAllBatches(&gc[c]));
    if (gc[c].batches) {
      free(gc[c].batches);
      gc[c].batches = NULL;
    }
    if (gc[c].fullRecvComm) {
      for (int i = 0; i < nranks; i++) {
        NCCLCHECK(ncclNetIb.closeRecv(gc[c].fullRecvComm[i]));
      }
      free(gc[c].fullRecvComm);
      gc[c].fullRecvComm = NULL;
    }

    if (gc[c].fullSendComm) {
      for (int i = 0; i < nranks; i++) {
        NCCLCHECK(ncclNetIb.closeSend(gc[c].fullSendComm[i]));
      }
      free(gc[c].fullSendComm);
      gc[c].fullSendComm = NULL;
    }
  }
  free(gc);
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type, uint64_t offset, int fd,
                                          uint64_t mr_flags, void** mhandle) {
  ncclResult_t ret = ncclSuccess;
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  struct ncclRmaIbProxyMrHandle* rmaMrHandle = NULL;
  struct ncclRmaIbProxyMrExch local, *all = NULL;
  NCCLCHECKGOTO(ncclCalloc(&rmaMrHandle, 1), ret, fail);

  NCCLCHECKGOTONOWARN(ncclIbRegMrDmaBufInternal(cComm->recvComm, data, size, type, offset, fd, mr_flags,
                                                (void**)&rmaMrHandle->mrHandle),
                      ret, fail, NCCL_NET);

  NCCLCHECKGOTO(ncclCalloc(&rmaMrHandle->base_vas, cComm->nranks), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&rmaMrHandle->rkeys, cComm->nranks), ret, fail);

  // Exchange the base address and the rkey with a single AllGather.
  memset(&local, 0, sizeof(local));
  local.base_va = (uintptr_t)data;
  local.rkey = rmaMrHandle->mrHandle->mrs[0]->rkey;
  NCCLCHECKGOTO(ncclIbMalloc((void**)&all, cComm->nranks * sizeof(local)), ret, fail);
  NCCLCHECKGOTO(cComm->allGather(cComm, &local, all, sizeof(local)), ret, fail);
  for (int r = 0; r < cComm->nranks; r++) {
    rmaMrHandle->base_vas[r] = all[r].base_va;
    rmaMrHandle->rkeys[r] = all[r].rkey;
  }
  free(all);

  *mhandle = rmaMrHandle;

  return ncclSuccess;
fail:
  free(all);
  if (rmaMrHandle) {
    if (rmaMrHandle->mrHandle) ncclNetIb.deregMr(cComm->recvComm, rmaMrHandle->mrHandle);
    free(rmaMrHandle->base_vas);
    free(rmaMrHandle->rkeys);
    free(rmaMrHandle);
  }
  return ret;
}

ncclResult_t ncclRmaIbProxyRegMrSym(void* collComm, void* data, size_t size, int type, uint64_t mr_flags,
                                    void** mhandle) {
  return ncclRmaIbProxyRegMrSymDmaBuf(collComm, data, size, type, 0, -1, mr_flags, mhandle);
}

ncclResult_t ncclRmaIbProxyDeregMrSym(void* collComm, void* mhandle) {
  struct ncclGinIbCollComm* cComm = (struct ncclGinIbCollComm*)collComm;
  struct ncclRmaIbProxyMrHandle* rmaMrHandle = (struct ncclRmaIbProxyMrHandle*)mhandle;

  NCCLCHECK(ncclNetIb.deregMr(cComm->recvComm, rmaMrHandle->mrHandle));
  free(rmaMrHandle->base_vas);
  free(rmaMrHandle->rkeys);
  free(rmaMrHandle);
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyCloseColl(void* collComm) {
  free(collComm);
  return ncclSuccess;
}

static ncclResult_t ncclRmaIbProxyGetSendComm(struct ncclRmaIbProxyCtx* rmaProxyCtx, int rank,
                                              struct ncclIbSendComm** commPtr) {
  *commPtr = (struct ncclIbSendComm*)rmaProxyCtx->fullSendComm[rank];
  if (*commPtr == NULL) {
    WARN("RMA: trying to send to non-connected peer %d", rank);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}
static ncclResult_t ncclRmaIbProxyGetRecvComm(struct ncclRmaIbProxyCtx* rmaProxyCtx, int rank,
                                              struct ncclIbRecvComm** commPtr) {
  *commPtr = (struct ncclIbRecvComm*)rmaProxyCtx->fullRecvComm[rank];
  if (*commPtr == NULL) {
    WARN("RMA: trying to send to non-connected peer %d", rank);
    return ncclInvalidUsage;
  }
  return ncclSuccess;
}

static ncclResult_t ncclRmaIbProxyPollCq(ncclIbNetCommBase* commBase, ncclIbNetCommDevBase* devBase, bool isFlush,
                                         uint64_t* completedSeq, uint64_t* completedPerQp) {
  int wrDone = 0;
  struct ibv_wc wc[16];
  NCCLCHECK(wrap_ibv_poll_cq(devBase->cq, 16, wc, &wrDone));
  for (int i = 0; i < wrDone; i++) {
    if (wc[i].status != IBV_WC_SUCCESS) {
      struct ncclIbRequest* wcReq = commBase->reqs + wc[i].wr_id;
      union ncclSocketAddress addr;
      ncclSocketGetAddr(&commBase->sock, &addr);
      char localGidString[INET6_ADDRSTRLEN] = "";
      char remoteGidString[INET6_ADDRSTRLEN] = "";
      const char *localGidStr = NULL, *remoteGidStr = NULL;
      if (devBase->gidInfo.link_layer == IBV_LINK_LAYER_ETHERNET) {
        localGidStr = ibvGetGidStr(&devBase->gidInfo.localGid, localGidString, sizeof(localGidString));
        remoteGidStr = ibvGetGidStr(&commBase->remDevs[0].remoteGid, remoteGidString, sizeof(remoteGidString));
      }

      char line[SOCKET_NAME_MAXLEN + 1];
      char* hcaName = devBase->pd->context->device->name;
      WARN("NET/IB/GIN: Got completion from peer %s with status=%d opcode=%d len=%u vendor err %u (%s)%s%s%s%s hca %s",
           ncclSocketToString(&addr, line), wc[i].status, wc[i].opcode, wc[i].byte_len, wc[i].vendor_err,
           ncclIbReqTypeStr[wcReq->type], localGidStr ? " localGid " : "", localGidString,
           remoteGidStr ? " remoteGids" : "", remoteGidString, hcaName);
      printIbWcStatusHint(wc[i].status);
      return ncclRemoteError;
    }

    struct ncclIbRequest* wcReq = commBase->reqs + wc[i].wr_id;
    // Update the watermark of the QP the completed request was posted on.
    uint64_t* wcSeq = isFlush ? completedSeq : &completedPerQp[wcReq->ginQpIdx];
    if (wcReq->id > *wcSeq) *wcSeq = wcReq->id;
  }
  return ncclSuccess;
}

static inline int ncclRmaIbProxySelectQp(struct ncclIbSendComm* comm) {
  int nqps = comm->base.nqps;
  return (nqps > 1) ? (int)(comm->ginSeq.qpSeq++ % (uint32_t)nqps) : 0;
}

// Ensure all prior unsignaled RDMA WRITEs (iput) on sibling QPs have completed
// before posting an ordering-sensitive operation (standalone signal, strong
// signal, or read) on qpIdx. No-op when no sibling QP has an in-flight iput.
static ncclResult_t ncclRmaIbProxyDrainUnsignaledPuts(struct ncclRmaIbProxyCtx* rmaProxyCtx,
                                                      struct ncclIbSendComm* comm, int qpIdx) {
  int nqps = comm->base.nqps;
  if (nqps <= 1) return ncclSuccess;

  bool needDrain = false;
  for (int q = 0; q < nqps; q++) {
    if (q != qpIdx && comm->ginSeq.lastUnsignaledPutPerQp[q] > comm->ginSeq.completedPerQp[q]) {
      needDrain = true;
      NCCLCHECK(ncclRmaIbProxyPostBatch(rmaProxyCtx, q));
    }
  }
  if (!needDrain) return ncclSuccess;

  while (true) {
    NCCLCHECK(ncclRmaIbProxyPollCq(&comm->base, &comm->devs[0].base, /*isFlush*/ false, NULL,
                                   comm->ginSeq.completedPerQp));
    bool pending = false;
    for (int q = 0; q < nqps; q++) {
      if (q != qpIdx && comm->ginSeq.lastUnsignaledPutPerQp[q] > comm->ginSeq.completedPerQp[q]) {
        pending = true;
        break;
      }
    }
    if (!pending) break;
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIPut(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                uint64_t dstOff, void* dstMhandle, uint32_t rank, uint32_t optFlags, void** request) {
  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];

  struct ncclRmaIbProxyMrHandle* srcMrHandle = (struct ncclRmaIbProxyMrHandle*)srcMhandle;
  struct ncclRmaIbProxyMrHandle* dstMrHandle = (struct ncclRmaIbProxyMrHandle*)dstMhandle;

  void* srcPtr = (void*)(srcMrHandle->base_vas[rmaProxyCtx->rank] + srcOff);
  void* dstPtr = (void*)(dstMrHandle->base_vas[rank] + dstOff);
  uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
  uint32_t rkey = dstMrHandle->rkeys[rank];

  struct ncclIbSendComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetSendComm(rmaProxyCtx, rank, &comm));
  int qpIdx = ncclRmaIbProxySelectQp(comm);
  struct ncclIbQp* qp = &comm->base.qps[qpIdx];

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = rmaProxyCtx;
  req->ginQpIdx = qpIdx;
  req->type = NCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->id = ++comm->ginSeq.posted;
  comm->ginSeq.lastUnsignaledPutPerQp[qpIdx] = req->id;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr* wr;
  struct ibv_sge* sge;

  // reserve empty wr and sge
  NCCLCHECK(ncclRmaIbProxyReserveWrs(rmaProxyCtx, qp->qp, qpIdx, 1, &wr, &sge));

  wr->opcode = IBV_WR_RDMA_WRITE;
  wr->wr_id = req - comm->base.reqs;
  wr->next = NULL;
  wr->wr.rdma.remote_addr = (uint64_t)dstPtr;
  wr->wr.rdma.rkey = rkey;
  wr->sg_list = sge;
  wr->num_sge = 1;

  sge->addr = (uintptr_t)srcPtr;  // Local buffer address
  sge->length = size;  // Size of the transfer
  sge->lkey = lkey;  // Local key

  NCCLCHECK(ncclRmaIbProxyCommitWrs(rmaProxyCtx, qpIdx, 1, optFlags & ncclRmaOptFlagsAggregateRequests));
  ncclIbAddEvent(req, qp->devIndex);

  *request = req;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIGet(void* rmaCtx, int context, uint64_t remoteOffset, void* remoteMhandle, size_t size,
                                uint64_t localOffset, void* localMhandle, uint32_t rank, uint32_t optFlags,
                                void** request) {
  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];

  struct ncclRmaIbProxyMrHandle* remoteMrHandle = (struct ncclRmaIbProxyMrHandle*)remoteMhandle;
  struct ncclRmaIbProxyMrHandle* localMrHandle = (struct ncclRmaIbProxyMrHandle*)localMhandle;

  struct ncclIbSendComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetSendComm(rmaProxyCtx, rank, &comm));
  int qpIdx = ncclRmaIbProxySelectQp(comm);
  NCCLCHECK(ncclRmaIbProxyDrainUnsignaledPuts(rmaProxyCtx, comm, qpIdx));
  struct ncclIbQp* qp = &comm->base.qps[qpIdx];

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = rmaProxyCtx;
  req->ginQpIdx = qpIdx;
  req->type = NCCL_NET_IB_REQ_GIN_IGET;
  req->sock = &comm->base.sock;
  req->iget.rank = rank;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  void* remotePtr = (void*)(remoteMrHandle->base_vas[rank] + remoteOffset);
  void* localPtr = (void*)(localMrHandle->base_vas[rmaProxyCtx->rank] + localOffset);
  uint32_t rkey = remoteMrHandle->rkeys[rank];
  uint32_t lkey = localMrHandle->mrHandle->mrs[0]->lkey;

  struct ibv_send_wr* wr;
  struct ibv_sge* sge;
  NCCLCHECK(ncclRmaIbProxyReserveWrs(rmaProxyCtx, qp->qp, qpIdx, 1, &wr, &sge));

  wr->opcode = IBV_WR_RDMA_READ;
  wr->wr_id = req - comm->base.reqs;
  wr->next = NULL;
  wr->wr.rdma.remote_addr = (uint64_t)remotePtr;
  wr->wr.rdma.rkey = rkey;
  wr->sg_list = sge;
  wr->num_sge = 1;

  sge->addr = (uintptr_t)localPtr;
  sge->length = size;
  sge->lkey = lkey;

  NCCLCHECK(ncclRmaIbProxyCommitWrs(rmaProxyCtx, qpIdx, 1, optFlags & ncclRmaOptFlagsAggregateRequests));

  *request = req;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIPutSignal(void* rmaCtx, int context, uint64_t srcOff, void* srcMhandle, size_t size,
                                      uint64_t dstOff, void* dstMhandle, uint32_t rank, uint64_t signalOff,
                                      void* signalMhandle, uint64_t signalValue, uint32_t signalOp, bool isStrongSignal,
                                      uint32_t optFlags, void** request) {
  if (signalOp != NCCL_NET_SIGNAL_OP_INC && signalOp != NCCL_NET_SIGNAL_OP_ADD) {
    WARN("ncclRmaIbProxyIPutSignal: Unsupported signalOp %u", signalOp);
    return ncclInvalidArgument;
  }

  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];

  struct ncclRmaIbProxyMrHandle* srcMrHandle = (struct ncclRmaIbProxyMrHandle*)srcMhandle;
  struct ncclRmaIbProxyMrHandle* dstMrHandle = (struct ncclRmaIbProxyMrHandle*)dstMhandle;
  struct ncclRmaIbProxyMrHandle* signalMrHandle = (struct ncclRmaIbProxyMrHandle*)signalMhandle;

  struct ncclIbSendComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetSendComm(rmaProxyCtx, rank, &comm));

  // If size is 0, we only need to send the signal. srcMrHandle must be non-NULL
  bool hasPut = size > 0 && dstMrHandle;
  int qpIdx;
  int nqps = comm->base.nqps;
  if (!hasPut && nqps > 1) {
    // Standalone signal (e.g. VA signal): if exactly one QP has an in-flight
    // unsignaled iput, reuse that QP so RC hardware orders them with zero wait.
    int pendingCount = 0;
    int onlyPendingQp = -1;
    for (int q = 0; q < nqps; q++) {
      if (comm->ginSeq.lastUnsignaledPutPerQp[q] > comm->ginSeq.completedPerQp[q]) {
        pendingCount++;
        onlyPendingQp = q;
      }
    }
    if (pendingCount == 1) {
      qpIdx = onlyPendingQp;
    } else {
      qpIdx = ncclRmaIbProxySelectQp(comm);
      if (pendingCount > 1) {
        NCCLCHECK(ncclRmaIbProxyDrainUnsignaledPuts(rmaProxyCtx, comm, qpIdx));
      }
    }
  } else {
    qpIdx = ncclRmaIbProxySelectQp(comm);
    if (isStrongSignal) {
      NCCLCHECK(ncclRmaIbProxyDrainUnsignaledPuts(rmaProxyCtx, comm, qpIdx));
    }
  }

  struct ncclIbQp* qp = &comm->base.qps[qpIdx];
  int devIndex = qp->devIndex;

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->rmaProxyCtx = rmaProxyCtx;
  req->ginQpIdx = qpIdx;
  req->type = NCCL_NET_IB_REQ_GIN_IPUT;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  int nWrs = hasPut ? 2 : 1;
  struct ibv_send_wr* wr;
  struct ibv_sge* sge;
  NCCLCHECK(ncclRmaIbProxyReserveWrs(rmaProxyCtx, qp->qp, qpIdx, nWrs, &wr, &sge));
  // The signal is the last work request, whether or not a put precedes it.
  struct ibv_send_wr* signalWr = wr + nWrs - 1;
  struct ibv_sge* signalSge = sge + nWrs - 1;

  if (hasPut) {
    void* srcPtr = (void*)(srcMrHandle->base_vas[rmaProxyCtx->rank] + srcOff);
    void* dstPtr = (void*)(dstMrHandle->base_vas[rank] + dstOff);
    uint32_t lkey = srcMrHandle->mrHandle->mrs[0]->lkey;
    uint32_t rkey = dstMrHandle->rkeys[rank];

    // PUT
    wr[0].opcode = IBV_WR_RDMA_WRITE;
    wr[0].send_flags = 0; // We only need the CQE from the signal
    wr[0].wr_id = req - comm->base.reqs;
    wr[0].next = signalWr;
    wr[0].wr.rdma.remote_addr = (uint64_t)dstPtr;
    wr[0].wr.rdma.rkey = rkey;
    wr[0].sg_list = &sge[0];
    wr[0].num_sge = 1;

    sge[0].addr = (uintptr_t)srcPtr;  // Local buffer address
    sge[0].length = size;  // Size of the transfer
    sge[0].lkey = lkey;  // Local key
  }

  void* signalPtr = (void*)(signalMrHandle->base_vas[rank] + signalOff);
  uint32_t signalRkey = signalMrHandle->rkeys[rank];

  // SIGNAL
  signalWr->opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
  signalWr->wr_id = req - comm->base.reqs;  // used for matching completions with request
  signalWr->next = NULL;
  signalWr->wr.atomic.remote_addr = (uint64_t)signalPtr;
  signalWr->wr.atomic.compare_add = signalOp == NCCL_NET_SIGNAL_OP_INC ? 1 : signalValue;
  signalWr->wr.atomic.rkey = signalRkey;
  signalWr->sg_list = signalSge;
  signalWr->num_sge = 1;

  signalSge->addr = (uintptr_t)&comm->putSignalScratchpad;
  signalSge->length = sizeof(comm->putSignalScratchpad);
  signalSge->lkey = comm->devs[devIndex].putSignalScratchpadMr->lkey;

  // Send the put and the signal in one go
  NCCLCHECK(ncclRmaIbProxyCommitWrs(rmaProxyCtx, qpIdx, nWrs, optFlags & ncclRmaOptFlagsAggregateRequests));
  *request = req;
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyTest(void* collComm, void* request, int* done) {
  struct ncclIbRequest* req = (struct ncclIbRequest*)request;
  struct ncclRmaIbProxyCtx* rmaProxyCtx = (struct ncclRmaIbProxyCtx*)req->rmaProxyCtx;
  int rank = req->iput.rank;
  bool isFlush = req->type == NCCL_NET_IB_REQ_FLUSH;
  *done = 0;

  ncclIbNetCommBase* commBase;
  ncclIbNetCommDevBase* devBase;

  // Requests may be spread over several QPs. Completions are only ordered
  // within one QP, so track a watermark per QP for data operations. Flushes
  // use a dedicated QP and keep the single comm-wide watermark.
  uint64_t* completedSeq = NULL;
  uint64_t* completedPerQp = NULL;
  if (isFlush) {
    struct ncclIbRecvComm* comm = (struct ncclIbRecvComm*)rmaProxyCtx->fullRecvComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
    completedSeq = &comm->ginSeq.completed;
  } else {
    struct ncclIbSendComm* comm = (struct ncclIbSendComm*)rmaProxyCtx->fullSendComm[rank];
    commBase = &comm->base;
    devBase = &comm->devs[0].base;
    completedPerQp = comm->ginSeq.completedPerQp;
  }

  if (req->id <= (isFlush ? *completedSeq : completedPerQp[req->ginQpIdx])) {
    *done = 1;
    NCCLCHECK(ncclIbFreeRequest(req));
    return ncclSuccess;
  }

  // The caller is waiting on this op, so make sure its deferred doorbell is
  // rung without prematurely flushing unrelated QPs.
  if (isFlush) {
    NCCLCHECK(ncclRmaIbProxyPostAllBatches(rmaProxyCtx));
  } else {
    NCCLCHECK(ncclRmaIbProxyPostBatch(rmaProxyCtx, req->ginQpIdx));
  }

  NCCLCHECK(ncclRmaIbProxyPollCq(commBase, devBase, isFlush, completedSeq, completedPerQp));

  // quick check if we get completion during this poll
  if (req->id <= (isFlush ? *completedSeq : completedPerQp[req->ginQpIdx])) {
    *done = 1;
    NCCLCHECK(ncclIbFreeRequest(req));
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaIbProxyIFlush(void* rmaCtx, int context, void* mhandle, uint32_t rank, void** request) {
  struct ncclRmaIbProxyCtx* rmaProxyCtx = &((struct ncclRmaIbProxyCtx*)rmaCtx)[context];
  struct ncclRmaIbProxyMrHandle* rmaMrHandle = (struct ncclRmaIbProxyMrHandle*)mhandle;
  struct ncclIbRecvComm* comm;
  NCCLCHECK(ncclRmaIbProxyGetRecvComm(rmaProxyCtx, rank, &comm));
  if (comm->flushEnabled == 0) {
    *request = NULL;
    return ncclSuccess;
  }

  // drain all per-QP batches before posting the flush
  NCCLCHECK(ncclRmaIbProxyPostAllBatches(rmaProxyCtx));
  NCCLCHECK(ncclIbCreateFlushQp(comm));
  struct ncclIbQp* qp = &comm->devs[0].gpuFlush.qp;

  struct ncclIbRequest* req;
  NCCLCHECK(ncclIbGetRequest(&comm->base, &req));
  req->type = NCCL_NET_IB_REQ_FLUSH;
  req->sock = &comm->base.sock;
  req->iput.rank = rank;
  req->rmaProxyCtx = rmaProxyCtx;
  req->id = ++comm->ginSeq.posted;
  for (int i = 0; i < comm->base.vProps.ndevs; i++) {
    req->devBases[i] = &comm->devs[i].base;
  }

  struct ibv_send_wr wr;
  memset(&wr, 0, sizeof(wr));
  wr.wr_id = req - comm->base.reqs;

  void* flushPtr = (void*)(rmaMrHandle->base_vas[rank]);
  wr.wr.rdma.remote_addr = (uint64_t)flushPtr;
  wr.wr.rdma.rkey = rmaMrHandle->rkeys[rank];
  wr.sg_list = &comm->devs[qp->devIndex].gpuFlush.sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;

  TRACE(NCCL_NET, "NET/IB: %s: Posting a flush request (req=%p, comm=%p, wr_id=%ld)", __func__, req, req->base,
        wr.wr_id);
  TIME_START(4);
  struct ibv_send_wr* bad_wr;
  NCCLCHECK(wrap_ibv_post_send(qp->qp, &wr, &bad_wr));
  TIME_STOP(4);

  TRACE(NCCL_NET, "NET/IB: %s: Flush request posted (req=%p, comm=%p, wr_id=%ld)", __func__, req, req->base, wr.wr_id);

  *request = req;
  return ncclSuccess;
}

// No support for NCCL_IB_SPLIT_DATA_ON_QPS or NCCL_IB_MERGE_NICS
ncclRma_t ncclRmaIbProxy = {"RMA_IB_PROXY",
                            ncclRmaIbProxyInit,
                            ncclIbDevices,
                            ncclRmaIbProxyGetRmaProperties,
                            ncclRmaIbProxyGetProperties,
                            ncclIbListen,
                            ncclRmaIbProxyConnect,
                            ncclRmaIbProxyCreateContext,
                            ncclRmaIbProxyRegMrSym,
                            ncclRmaIbProxyRegMrSymDmaBuf,
                            ncclRmaIbProxyDeregMrSym,
                            ncclRmaIbProxyDestroyContext,
                            ncclGinIbCloseColl,
                            ncclIbCloseListen,
                            ncclRmaIbProxyIPut,
                            ncclRmaIbProxyIPutSignal,
                            ncclRmaIbProxyIGet,
                            ncclRmaIbProxyIFlush,
                            ncclRmaIbProxyTest,
                            NULL,
                            NULL,
                            ncclGinIbFinalize};
