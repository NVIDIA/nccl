/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "mnnvl.h"
#include "transport.h"
#include "cudawrap.h"

extern int64_t ncclParamMNNVLEnable();

// Determine if MNNVL support is available
ncclResult_t ncclMnnvlCheck(struct ncclComm* comm, bool sharedMemManager) {
  int probeFailedRank = -1;
  for (int i = 0; i < comm->nRanks; i++) {
    const ncclPeerInfo& info = comm->peerInfo[i];
    if (info.cuMemFabricSupport == ncclCuMemFabricUnsupported) return ncclSuccess;
    if (info.cuMemFabricSupport == ncclCuMemFabricProbeFailed && probeFailedRank == -1) probeFailedRank = i;
  }

  // Determine our MNNVL domain/clique and NVL domain size
  NCCLCHECK(ncclCalloc(&comm->clique.ranks, comm->nRanks));
  comm->clique.id = comm->peerInfo[comm->rank].fabricInfo.cliqueId;
  comm->nvlDomainSize = 0;
  for (int i = 0; i < comm->nRanks; i++) {
    nvmlGpuFabricInfoV_t* fabricInfo1 = &comm->peerInfo[comm->rank].fabricInfo;
    nvmlGpuFabricInfoV_t* fabricInfo2 = &comm->peerInfo[i].fabricInfo;
    // Check if same NVL domain (clusterUuid match)
    if (memcmp(fabricInfo1->clusterUuid, fabricInfo2->clusterUuid, NVML_GPU_FABRIC_UUID_LEN) == 0) {
      comm->nvlDomainSize++;
      // Also check if same clique (cliqueId match)
      if (fabricInfo1->cliqueId == fabricInfo2->cliqueId) {
        if (i == comm->rank) {
          comm->cliqueRank = comm->clique.size;
        }
        comm->clique.ranks[comm->clique.size++] = i;
      }
    }
  }

  // ncclCommSplit: clique.size may be 1 while nvlDomainSize > 1; still enable MNNVL.
  if (comm->clique.size <= 1 && comm->nvlDomainSize <= 1) return ncclSuccess;

  if (probeFailedRank != -1) {
    if (ncclParamMNNVLEnable() == 1) {
      WARN("MNNVL is available but the CUDA FABRIC probe failed on rank %d. Check the IMEX configuration "
           "(nvidia-imex-ctl -N). Set NCCL_MNNVL_ENABLE=0 to ignore this issue.",
           probeFailedRank);
      return ncclSystemError;
    }
    comm->clique.size = 0;
    comm->nvlDomainSize = 0;
    if (comm->rank == 0) {
      ATTN(
        "MNNVL disabled: the CUDA FABRIC probe failed on rank %d. Check the IMEX configuration (nvidia-imex-ctl -N).",
        probeFailedRank);
    }
    return ncclSuccess;
  }

  if (sharedMemManager && comm->memManager->cuMemHandleType != CU_MEM_HANDLE_TYPE_FABRIC) {
    if (ncclParamMNNVLEnable() == 2) {
      comm->clique.size = 0;
      comm->nvlDomainSize = 0;
      if (comm->rank == 0) ATTN("MNNVL disabled: shared resources use POSIX handles");
      return ncclSuccess;
    }
    WARN("MNNVL cannot use shared resources allocated with POSIX handles");
    return ncclInvalidUsage;
  }

  comm->cuMemHandleType = CU_MEM_HANDLE_TYPE_FABRIC;
  if (comm->memManager && !sharedMemManager) comm->memManager->cuMemHandleType = comm->cuMemHandleType;
  comm->MNNVL = 1;
  INFO(NCCL_INIT, "MNNVL %d cliqueId %x cliqueSize %d cliqueRank %d nvlDomainSize %d", comm->MNNVL, comm->clique.id,
       comm->clique.size, comm->cliqueRank, comm->nvlDomainSize);
  return ncclSuccess;
}
