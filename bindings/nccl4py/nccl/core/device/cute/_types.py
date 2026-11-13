# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Shared public types used across the NCCL device API.

- :class:`CftLeInfo` -- logical endpoint address returned by CFT queries.
- :class:`MemoryOrder` -- memory ordering for GIN and barrier operations.
"""

from enum import IntEnum
from typing import NamedTuple

import cutlass

from . import _nccl_device_ir as _ir

__all__ = [
    "CftLeInfo",
    "MemoryOrder",
]


class CftLeInfo(NamedTuple):
    """A CFT logical endpoint: an endpoint ID plus a byte offset within it.

    Returned by the ``Window.*_le_info`` and
    ``DevComm.resource_buffer_*_le_info`` queries.

    See Also:
        :c:type:`ncclCftLeId_t`, :ref:`device_api_cft_resource_leinfo`
    """

    le_id: cutlass.Uint32
    """Logical endpoint ID (``ncclCftLeId``) addressing the target rank or
    multicast group."""

    le_offset: cutlass.Uint64
    """Byte offset (``size_t``) within the logical endpoint, including the
    queried offset."""


class MemoryOrder(IntEnum):
    """CUDA memory ordering for NCCL GIN and barrier operations.

    Members carry the integer values of ``cuda::memory_order``. Not
    interchangeable with ``cutlass.cute.nvgpu.MemoryOrder``, which is for CuTe
    operations.
    """

    RELAXED = _ir._CUDA_MEMORY_ORDER_RELAXED
    """No ordering constraint."""
    CONSUME = _ir._CUDA_MEMORY_ORDER_CONSUME
    """Consume ordering."""
    ACQUIRE = _ir._CUDA_MEMORY_ORDER_ACQUIRE
    """Acquire ordering."""
    RELEASE = _ir._CUDA_MEMORY_ORDER_RELEASE
    """Release ordering."""
    ACQ_REL = _ir._CUDA_MEMORY_ORDER_ACQ_REL
    """Acquire and release ordering."""
    SEQ_CST = _ir._CUDA_MEMORY_ORDER_SEQ_CST
    """Sequentially consistent ordering."""
