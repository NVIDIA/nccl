/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_BARRIER__TYPES_H_
#define _NCCL_DEVICE_BARRIER__TYPES_H_
#include "../barrier.h"
#include "../utility.h"

#ifdef __CUDACC__
#include <type_traits>

template <typename Coop, unsigned backendMask>
struct ncclBarrierSession_internal {
  using GinBarrierSession = std::conditional_t<backendMask == NCCL_GIN_BACKEND_MASK_ALL, ncclGinBarrierSession<Coop>,
                                               ncclGinBarrierSession_BackendMask<Coop, backendMask>>;

  Coop coop;
  nccl::utility::Optional<ncclGin_BackendMask<backendMask>> gin;
  nccl::utility::Optional<ncclLsaBarrierSession<Coop>> innerLsaBar;
  nccl::utility::Optional<GinBarrierSession> outerRailGinBar;
  nccl::utility::Optional<GinBarrierSession> outerDenseGinBar;

private:
  friend struct ncclBarrierSession_BackendMask<Coop, backendMask>;

  template <typename GinInit, typename InnerInit, typename OuterInit, typename OuterWorldInit>
  NCCL_DEVICE_INLINE ncclBarrierSession_internal(Coop coop, GinInit ginInit, InnerInit innerInit, OuterInit outerInit,
                                                 OuterWorldInit outerDenseInit)
    : coop(coop), gin{ginInit}, innerLsaBar{innerInit}, outerRailGinBar{outerInit}, outerDenseGinBar{outerDenseInit} {}
};
#endif

#endif // _NCCL_DEVICE_BARRIER__TYPES_H_
