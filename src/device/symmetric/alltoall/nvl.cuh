/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_SYMMETRIC_ALLTOALL_NVL_H_
#define NCCL_DEVICE_SYMMETRIC_ALLTOALL_NVL_H_

#include "common.cuh"

// NVLink route (the CFT team is the communicator): every rank pushes its blocks to its peers with NvlTransport::push, no GIN.
// Peers write into our receive window, so the release barrier releases it.
template <typename NvlTransport, bool EnableProfiler>
static NCCL_DEVICE_INLINE void ncclSymkA2ARunNvl(ncclSymkDevWorkArgs const* args, ncclSymkArgsHandler& handler) {
  using T = uint8_t;
  ncclCoopCta cta;
  ncclDevComm const& comm = handler.comm;
  ncclSymkA2AOrdering const ordering{ncclTeamWorld(comm), NvlTransport::nvlDomainTeam(comm), ncclTeamLsa(comm)};
  NvlTransport const transport{BoolTag</*Hier=*/false>(), handler};
  typename NvlTransport::NvlBarrier nvlDomainBar{cta, handler};

  nvlDomainBar.acquire(cta);
  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_AFTER_OPEN);

  handler.template forEachWorkNoFusion<T>([&] __device__(ncclSymkDevWork const&, size_t nElts, size_t nAllElts,
                                                         ncclSymPtr<T> input, ncclSymPtr<T> output) {
    if (nElts == 0) return;
    transport.push(comm, ordering, input, output, /*blockBytes=*/nAllElts, /*sliceBytes=*/nElts);
  });

  if NCCL_IF_CONSTEXPR (EnableProfiler) ncclSymkProfilerPhase(args, NCCL_KERNEL_PHASE_BEFORE_CLOSE);

  // Every peer's writes into our receive buffer for this CTA's slices have completed once the release returns.
  nvlDomainBar.release(cta, /*push=*/true);
}

#endif // NCCL_DEVICE_SYMMETRIC_ALLTOALL_NVL_H_
