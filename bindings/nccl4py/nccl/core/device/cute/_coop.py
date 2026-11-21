# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Device-side cooperative groups for NCCL operations."""

from typing import Self

import cutlass
from cutlass.cutlass_dsl import ir

from . import _nccl_device_ir as _ir

__all__ = ["Coop"]


class Coop:
    """A cooperative group of device threads that together execute an NCCL
    operation.

    Create a group with one of the factories :py:meth:`thread`,
    :py:meth:`warp`, :py:meth:`lanes`, :py:meth:`warp_span`, or :py:meth:`cta`;
    the constructor cannot be called.
    The group's lifetime is limited to the device function that creates it.

    Any operation that takes a Coop is collective over its group: every thread
    of the group must make the same call, and no thread outside the group may
    join it. This covers :py:meth:`sync`, the :py:class:`Gin` methods that take
    one, the barrier session methods, and the ReduceCopy functions.

    Range checks apply only to Python integers. CuTeDSL integer arguments must
    satisfy the same constraints.

    See Also:
        :ref:`devapi_coops`
    """

    def __init__(self) -> None:
        raise TypeError("Use Coop.thread(), warp(), lanes(), warp_span(), or cta()")

    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [self._ptr]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> Self:
        return type(self)._from_ptr(values[0])

    @classmethod
    def _from_ptr(cls, ptr: ir.Value) -> Self:
        obj = object.__new__(cls)
        obj._ptr = ptr
        return obj

    def _to_ptr(self) -> ir.Value:
        return self._ptr

    @classmethod
    def thread(cls) -> Self:
        """Create a group containing only the calling thread.

        Returns:
            A group of one thread; every call is trivially collective.
        """
        ptr = _ir._NcclIrCoop._allocate()
        _ir._nccl_ir_coop_init_thread(ptr)
        return cls._from_ptr(ptr)

    @classmethod
    def warp(cls) -> Self:
        """Create a group spanning the calling warp.

        All 32 lanes of the warp must make each collective call.

        Returns:
            A group of 32 threads.
        """
        ptr = _ir._NcclIrCoop._allocate()
        _ir._nccl_ir_coop_init_warp(ptr)
        return cls._from_ptr(ptr)

    @classmethod
    def lanes(cls, lane_mask: int | cutlass.Integer) -> Self:
        """Create a group of selected lanes within the calling warp.

        Collective operations require every selected lane to participate with
        the same mask, with each caller's own bit set. Thread ranks follow lane
        order among the selected lanes.

        Args:
            lane_mask: Nonzero 32-bit mask; bit ``i`` selects lane ``i`` of the
                calling warp.

        Returns:
            A group of ``popcount(lane_mask)`` threads.

        Raises:
            ValueError: If ``lane_mask`` is a Python integer that is zero or
                does not fit in 32 bits.
        """
        if isinstance(lane_mask, int) and not 0 < lane_mask <= 0xFFFFFFFF:
            raise ValueError("lane_mask must be a nonzero 32-bit mask")

        ptr = _ir._NcclIrCoop._allocate()
        _ir._nccl_ir_coop_init_lanes(ptr, cutlass.Uint32(lane_mask))
        return cls._from_ptr(ptr)

    @classmethod
    def warp_span(
        cls,
        warp0: int | cutlass.Integer,
        n_warps: int | cutlass.Integer,
        id: int | cutlass.Integer,
    ) -> Self:
        """Create a nonempty span of consecutive warps within a 1D CTA.

        Every thread of the span's warps must make each collective call. The
        span must fit within the CTA. Spans that are in a collective
        concurrently in the same CTA must use distinct ``id`` values.

        Args:
            warp0: Index of the first warp of the span within the CTA, in [0,
                255].
            n_warps: Number of consecutive warps in the span, in [1, 255].
            id: Identifier of the span, in [0, 14]. It selects the CTA named
                barrier used by :py:meth:`sync`.

        Returns:
            A group of ``32 * n_warps`` threads.

        Raises:
            ValueError: If a Python-integer argument is outside its range.
        """
        if isinstance(warp0, int) and not 0 <= warp0 <= 255:
            raise ValueError("warp0 must be in [0, 255]")
        if isinstance(n_warps, int) and not 1 <= n_warps <= 255:
            raise ValueError("n_warps must be in [1, 255]")
        if isinstance(id, int) and not 0 <= id <= 14:
            raise ValueError("id must be in [0, 14]")

        ptr = _ir._NcclIrCoop._allocate()
        _ir._nccl_ir_coop_init_warp_span(
            ptr, cutlass.Int32(warp0), cutlass.Int32(n_warps), cutlass.Int32(id)
        )
        return cls._from_ptr(ptr)

    @classmethod
    def cta(cls) -> Self:
        """Create a group spanning a one-dimensional CTA.

        Every thread of the CTA must make each collective call.

        Returns:
            A group of ``blockDim.x`` threads.
        """
        ptr = _ir._NcclIrCoop._allocate()
        _ir._nccl_ir_coop_init_cta(ptr)
        return cls._from_ptr(ptr)

    @property
    def thread_rank(self) -> cutlass.Int32:
        """The calling thread's rank within the group, in
        ``[0, num_threads)``."""
        return cutlass.Int32(_ir._nccl_ir_coop_thread_rank(self._ptr))

    @property
    def num_threads(self) -> cutlass.Int32:
        """The number of threads in the group."""
        return cutlass.Int32(_ir._nccl_ir_coop_num_threads(self._ptr))

    def sync(self) -> None:
        """Synchronize all threads of the group (collective).

        Every thread of the group must call it.
        """
        _ir._nccl_ir_coop_sync(self._ptr)
