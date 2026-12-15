/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_BARRIER_H_
#define _NCCL_DEVICE_BARRIER_H_
#include "impl/core__types.h"
#include "impl/lsa_barrier__types.h"
#include "impl/gin_barrier__types.h"

#ifdef __CUDACC__
template <typename Coop, unsigned backendMask>
struct ncclBarrierSession_internal;

template <typename Coop, unsigned backendMask>
struct ncclBarrierSession_BackendMask : ncclBarrierSession_internal<Coop, backendMask> {
  using GinBarrierSession = typename ncclBarrierSession_internal<Coop, backendMask>::GinBarrierSession;

  // Full featured constructor:
  NCCL_DEVICE_INLINE ncclBarrierSession_BackendMask(
    Coop, ncclTeam innerTeam, ncclTeam outerTeam, ncclGin_BackendMask<backendMask>, ncclLsaBarrierHandle innerBarHandle,
    ncclGinBarrierHandle outerBarHandle, uint32_t index, bool multimem = false, ncclMultimemHandle innerMmHandle = {});
  // Convenience constructors for baked in teams:
  NCCL_DEVICE_INLINE ncclBarrierSession_BackendMask(Coop, ncclTeamTagWorld, ncclGin_BackendMask<backendMask>,
                                                    uint32_t index, bool multimem = false);
  NCCL_DEVICE_INLINE ncclBarrierSession_BackendMask(Coop, ncclTeamTagLsa, ncclDevComm const&, uint32_t index,
                                                    bool multimem = false);
  NCCL_DEVICE_INLINE ncclBarrierSession_BackendMask(Coop, ncclTeamTagRail, ncclGin_BackendMask<backendMask>,
                                                    uint32_t index);

  ncclBarrierSession_BackendMask(ncclBarrierSession_BackendMask const&) = delete; // Sessions are not copyable

  NCCL_DEVICE_INLINE ncclLsaBarrierSession<Coop>& lsaBarrier();
  NCCL_DEVICE_INLINE GinBarrierSession& ginBarrier();

  NCCL_DEVICE_INLINE void sync(Coop, cuda::memory_order,
                               ncclGinFenceLevel = ncclGinFenceLevel::Put | ncclGinFenceLevel::Get);
  NCCL_DEVICE_INLINE ncclResult_t sync(Coop, cuda::memory_order, ncclGinFenceLevel, uint64_t timeoutCycles);

private:
  // needsProducerFlush is set when this rank takes the auto-flush path and must flush its own puts
  // before the barrier so peers can observe them.
  NCCL_DEVICE_INLINE void selectBarrierAlgo(ncclGinFenceLevel fence, bool* needsLsaBarrier, bool* needsRailGinBarrier,
                                            bool* needsDenseGinBarrier, bool* needsProducerFlush) const;
};

template <typename Coop>
struct ncclBarrierSession : ncclBarrierSession_BackendMask<Coop, NCCL_GIN_BACKEND_MASK_ALL> {
  NCCL_DEVICE_INLINE ncclBarrierSession(Coop, ncclTeam innerTeam, ncclTeam outerTeam, ncclGin,
                                        ncclLsaBarrierHandle innerHandle, ncclGinBarrierHandle outerHandle,
                                        uint32_t index, bool multimem = false, ncclMultimemHandle innerMmHandle = {});
  NCCL_DEVICE_INLINE ncclBarrierSession(Coop, ncclTeamTagWorld, ncclGin, uint32_t index, bool multimem = false);
  NCCL_DEVICE_INLINE ncclBarrierSession(Coop, ncclTeamTagLsa, ncclDevComm const&, uint32_t index,
                                        bool multimem = false);
  NCCL_DEVICE_INLINE ncclBarrierSession(Coop, ncclTeamTagRail, ncclGin, uint32_t index);

  ncclBarrierSession(ncclBarrierSession const&) = delete; // Sessions are not copyable
};

// Free-function hybrid barrier. Wraps session construct + sync + destruct.

template <typename Coop>
NCCL_DEVICE_INLINE void ncclBarrier(Coop, ncclTeamTagWorld, ncclGin, uint32_t index,
                                    cuda::memory_order = cuda::memory_order_acq_rel,
                                    ncclGinFenceLevel = ncclGinFenceLevel::Put | ncclGinFenceLevel::Get,
                                    bool multimem = false);
template <typename Coop>
NCCL_DEVICE_INLINE void ncclBarrier(Coop, ncclTeamTagRail, ncclGin, uint32_t index,
                                    cuda::memory_order = cuda::memory_order_acq_rel,
                                    ncclGinFenceLevel = ncclGinFenceLevel::Put | ncclGinFenceLevel::Get);
#endif

#endif // _NCCL_DEVICE_BARRIER_H_
