# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""NCCL Device API for CuTeDSL: Enabling GPU Communication in CuTeDSL Kernels

This package lets kernels written in CuTeDSL communicate from the GPU through
the NCCL device API. A kernel can access peer memory directly (LSA) or through
multicast (multimem), issue GPU-initiated network transfers and signals (GIN),
synchronize ranks with barrier sessions, and reduce or copy data across ranks
(ReduceCopy).

The host sets up the NCCL resources: it creates the communicator, registers
memory windows, and creates a device communicator with
:py:meth:`nccl.core.Communicator.create_dev_comm`. It then passes those
resources to a ``@cute.jit`` function, where they become device-side views
such as :py:class:`DevComm` and :py:class:`Window` (see :ref:`cute_jit_args`).
Kernels use those views to perform communication.
"""

try:
    import cutlass.cute  # noqa: F401
except ModuleNotFoundError as e:
    if e.name not in ("cutlass", "cutlass.cute"):
        raise
    raise ImportError(
        "nccl.core.device.cute requires the nvidia-cutlass-dsl package. "
        "Install it via the matching extra:\n"
        "    pip install 'nccl4py[cu12]'   # for CUDA 12\n"
        "    pip install 'nccl4py[cu13]'   # for CUDA 13"
    ) from e

from . import runtime
from ._barrier import GinBarrierSession, GinFenceLevel, HybridBarrierSession, LsaBarrierSession
from ._comm import CftTeamMode, DevComm
from ._coop import Coop
from ._gin import (
    Gin,
    GinAllContexts,
    GinBackendMask,
    GinCounterInc,
    GinDescriptorSmem,
    GinOptFlag,
    GinRequest,
    GinResourceSharingMode,
    GinSegmentType,
    GinSignalAdd,
    GinSignalFollowResult,
    GinSignalInc,
    ThreadScope,
)
from ._handles import GinBarrierHandle, LsaBarrierHandle, MultimemHandle
from ._reduce_copy import (
    local_reduce_sum_copy,
    lsa_copy,
    lsa_copy_tma,
    lsa_reduce_sum,
    lsa_reduce_sum_copy,
    multimem_copy,
    multimem_reduce_sum,
    multimem_reduce_sum_copy,
)
from ._team import Team
from ._types import CftLeInfo, MemoryOrder
from ._window import SymmetricPointer, Window

__all__ = [
    "CftLeInfo",
    "CftTeamMode",
    "Coop",
    "DevComm",
    "Gin",
    "GinAllContexts",
    "GinBackendMask",
    "GinBarrierHandle",
    "GinBarrierSession",
    "GinCounterInc",
    "GinDescriptorSmem",
    "GinFenceLevel",
    "GinOptFlag",
    "GinRequest",
    "GinResourceSharingMode",
    "GinSegmentType",
    "GinSignalAdd",
    "GinSignalFollowResult",
    "GinSignalInc",
    "HybridBarrierSession",
    "LsaBarrierHandle",
    "LsaBarrierSession",
    "MemoryOrder",
    "MultimemHandle",
    "SymmetricPointer",
    "Team",
    "ThreadScope",
    "Window",
    "local_reduce_sum_copy",
    "lsa_copy",
    "lsa_copy_tma",
    "lsa_reduce_sum",
    "lsa_reduce_sum_copy",
    "multimem_copy",
    "multimem_reduce_sum",
    "multimem_reduce_sum_copy",
    "runtime",
]
