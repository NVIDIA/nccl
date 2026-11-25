/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "nccl.h"
#include "alloc.h"
#include "argcheck.h"
#include "checks.h"
#include "comm.h"
#include "dev_runtime.h"
#include "rma/rma.h"

// Host-side owner of the device-visible RMA state. The communicator holds one
// of these for its whole lifetime; ncclCommGetRmaDevHandle hands out stateDev,
// which is allocated before RMA is initialized and never moves afterwards.
struct ncclRmaDevStateHost {
  struct ncclRmaDevState* stateDev;
  struct ncclRmaDevCtxState* contextsDev; // numRmaCtx entries
  uint64_t* netSignalShadowsDev;          // numRmaCtx * numRmaSig * nRanks entries, network peers only
  uint64_t* nvlSignalShadowsDev;          // numRmaCtx * numRmaSig * lsaSize entries
  bool published;
};

ncclResult_t ncclRmaDevStateCreate(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaDevStateHost* devState = nullptr;

  if (!comm->hostRmaSupport || comm->rmaState.rmaDevState != nullptr) return ncclSuccess;

  NCCLCHECKGOTO(ncclCalloc(&devState, 1), ret, fail);
  // Zeroed until ncclRmaDevStatePublish runs: a kernel that reads it too early
  // sees magic 0 rather than stale pointers.
  NCCLCHECKGOTO(ncclCudaCalloc(&devState->stateDev, 1, comm->memManager), ret, fail);
  comm->rmaState.rmaDevState = devState;
  return ncclSuccess;

fail:
  free(devState);
  return ret;
}

ncclResult_t ncclRmaDevStatePublish(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaDevStateHost* devState = comm->rmaState.rmaDevState;
  struct ncclRmaDevCtxState* contextsHost = nullptr;
  struct ncclRmaDevState stateHost = {};
  int nRanks = comm->nRanks;
  int nCtx = comm->config.numRmaCtx;
  int nSig = comm->config.numRmaSig;
  int lsaSize = comm->devrState.lsaTeamSize;
  bool netEnabled = ncclRmaProxyEnabled(comm);

  if (devState == nullptr || devState->published) return ncclSuccess;
  // CE init and proxy connect happen independently and in either order; the
  // caller that completes the second one publishes.
  if (!ncclRmaInitialized(comm)) return ncclSuccess;

  // Shadow counters are only read for peers reached over the network.
  if (netEnabled) {
    NCCLCHECKGOTO(ncclCudaCalloc(&devState->netSignalShadowsDev, (size_t)nCtx * nSig * nRanks, comm->memManager), ret,
                  fail);
  }
  NCCLCHECKGOTO(ncclCudaCalloc(&devState->nvlSignalShadowsDev, (size_t)nCtx * nSig * lsaSize, comm->memManager), ret,
                fail);

  // The signal tables belong to the transports; the device state only borrows
  // them. Only the user-visible contexts are published; the internal ones the
  // CE collectives use stay invisible.
  NCCLCHECKGOTO(ncclCalloc(&contextsHost, nCtx), ret, fail);
  for (int c = 0; c < nCtx; c++) {
    struct ncclRmaCeCtx* ceCtx = (struct ncclRmaCeCtx*)comm->rmaState.rmaCeState.rmaCeCtxs[c];
    contextsHost[c].nvlSignals = ceCtx->kernelSignalsDev;
    contextsHost[c].nvlAckWindow = ceCtx->signalsWin->vidmem;
    contextsHost[c].nvlAckOffset = ceCtx->kernelGraphAckOffset;
    contextsHost[c].nvlGraphSignals = ceCtx->kernelGraphSignalsDev;
    contextsHost[c].nvlSignalShadows = devState->nvlSignalShadowsDev + (size_t)c * nSig * lsaSize;
    if (netEnabled) {
      struct ncclRmaProxyCtx* proxyCtx = (struct ncclRmaProxyCtx*)comm->rmaState.rmaProxyState.rmaProxyCtxs[c];
      contextsHost[c].netSignals = proxyCtx->kernelSignalsDev;
      contextsHost[c].netSignalShadows = devState->netSignalShadowsDev + (size_t)c * nSig * nRanks;
    }
  }
  NCCLCHECKGOTO(ncclCudaCalloc(&devState->contextsDev, nCtx, comm->memManager), ret, fail);
  NCCLCHECKGOTO(ncclCudaMemcpy(devState->contextsDev, contextsHost, nCtx), ret, fail);

  stateHost.magic = NCCL_API_MAGIC;
  stateHost.version = NCCL_RMA_DEV_STATE_VERSION;
  stateHost.size = sizeof(struct ncclRmaDevState);
  stateHost.ctxStateSize = sizeof(struct ncclRmaDevCtxState);
  stateHost.rank = comm->rank;
  stateHost.nRanks = nRanks;
  stateHost.lsaRank = comm->devrState.lsaTeamSelf;
  stateHost.lsaSize = comm->devrState.lsaTeamSize;
  stateHost.rmaCtxCount = nCtx;
  stateHost.rmaSignalCount = nSig;
  stateHost.contexts = devState->contextsDev;
  stateHost.abortFlag = comm->abortFlagDev;
  NCCLCHECKGOTO(ncclCudaMemcpy(devState->stateDev, &stateHost, 1), ret, fail);

  devState->published = true;
  INFO(NCCL_INIT, "Rank %d: published RMA device state %p, numRmaCtx %d numRmaSig %d", comm->rank, devState->stateDev,
       nCtx, nSig);

exit:
  free(contextsHost);
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclRmaDevStateDestroy(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  struct ncclRmaDevStateHost* devState = comm->rmaState.rmaDevState;

  if (devState == nullptr) return ncclSuccess;
  comm->rmaState.rmaDevState = nullptr;

  if (devState->contextsDev) NCCLCHECKGOTO(ncclCudaFree(devState->contextsDev, comm->memManager), ret, fail);
  if (devState->netSignalShadowsDev) {
    NCCLCHECKGOTO(ncclCudaFree(devState->netSignalShadowsDev, comm->memManager), ret, fail);
  }
  if (devState->nvlSignalShadowsDev) {
    NCCLCHECKGOTO(ncclCudaFree(devState->nvlSignalShadowsDev, comm->memManager), ret, fail);
  }
  if (devState->stateDev) NCCLCHECKGOTO(ncclCudaFree(devState->stateDev, comm->memManager), ret, fail);

exit:
  free(devState);
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommGetRmaDevHandle, ncclComm_t, ncclRmaDevHandle_t*);
ncclResult_t ncclCommGetRmaDevHandle(ncclComm_t comm, ncclRmaDevHandle_t* outHandle) {
  NCCLCHECK(CommCheck(comm, __func__, "comm"));
  NCCLCHECK(PtrCheck(outHandle, __func__, "outHandle"));
  *outHandle = nullptr;

  NCCLCHECK(ncclCommEnsureReady(comm));

  if (comm->rmaState.rmaDevState == nullptr) {
    WARN("ncclCommGetRmaDevHandle: host RMA is not supported in this communicator");
    return ncclInvalidUsage;
  }

  *outHandle = comm->rmaState.rmaDevState->stateDev;
  return ncclSuccess;
}
