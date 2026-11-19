/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "../kernel.cuh"
#include "../symk.cuh"
#include "../data_ops.cuh"
#include "order.cuh"
#include "common.cuh"
#include "transport_cft.cuh"
#include "nvl.cuh"
#include "hier_nvl_gin.cuh"

// AlltoAll_Generic: ordering (order.cuh), route (nvl.cuh, hier_nvl_gin.cuh) and the NVLink transport (transport_cft.cuh). Each
// route is a generated kernel, picked by the host.
//
// The NVLink transport (NvlTransport) is a struct with these members:
//   nvlDomainTeam(comm), ginRailTeam(comm)  (static)          the NVLink domain, and for hier_nvl_gin its rail
//   NvlTransport{BoolTag<Hier>, handler}                      declares its own shared memory
//   NvlBarrier{cta, handler}: acquire(cta), release(cta, push) barriers
//   push(comm, ordering, input, output, blockBytes, sliceBytes)
//                                                             nvl: my slices into the receive windows of the domain
//   pull(role, stage, comm, src, nGroups, nPeers, ordering, nBytes, dstStride, groupAt)
//                                                             hier_nvl_gin: slices of the domain's send windows into local memory
template <bool EnableProfiler, typename NvlTransport, bool Hierarchical>
NCCL_DEVICE_INLINE void ncclSymkRun_AlltoAll_Generic(ncclSymkDevWorkArgs const* args) {
  ncclSymkArgsHandler handler{args};
  if NCCL_IF_CONSTEXPR (Hierarchical) {
    ncclSymkA2ARunHierNvlGin<NvlTransport, EnableProfiler>(args, handler);
  } else {
    ncclSymkA2ARunNvl<NvlTransport, EnableProfiler>(args, handler);
  }
}
