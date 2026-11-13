# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""LSA, GIN, and hybrid barrier sessions bound to the Coop that constructs them.

Use a session only within the device function that created it. Call close()
exactly once after final use, uniformly across the original Coop. Closing
writes back the epoch of any LSA stage for slot reuse; it does not free storage
or host resources. Omitting close() from an LSA or hybrid session leaves a
stale epoch for that slot: later sessions on it can return without waiting for
peers, or hang if only some ranks omitted close().

Independent concurrent sessions need distinct barrier slots. Indices must
identify corresponding logical slots across ranks and be uniform within each
Coop. Passing a session through a helper or control flow preserves its state;
it does not create an independent copy.
"""

from __future__ import annotations

from enum import IntFlag

import cutlass
from cutlass.cutlass_dsl import ir

from . import _nccl_device_ir as _ir
from ._comm import DevComm
from ._coop import Coop
from ._gin import Gin, GinAllContexts
from ._handles import GinBarrierHandle, LsaBarrierHandle, MultimemHandle
from ._team import Team
from ._types import MemoryOrder

__all__ = [
    "GinBarrierSession",
    "GinFenceLevel",
    "HybridBarrierSession",
    "LsaBarrierSession",
]


class GinFenceLevel(IntFlag):
    """GIN completion guarantees that a barrier ``sync()`` establishes.

    Members are bit flags; combine them with ``|``. The ``fence`` argument of
    :py:meth:`GinBarrierSession.sync` and :py:meth:`HybridBarrierSession.sync`
    defaults to ``PUT | GET``.

    See Also:
        ``ncclGinFenceLevel`` (:ref:`device_api_gin`)
    """

    NONE = _ir._NCCL_GIN_FENCE_LEVEL_NONE
    """Pure synchronization with no GIN completion guarantee."""

    PUT = _ir._NCCL_GIN_FENCE_LEVEL_PUT
    """After the barrier, puts that team members (including this rank) issued
    to this rank on the session's GIN context(s) before the barrier are visible
    in this rank's memory, provided the issuing ranks also requested
    ``PUT``."""

    GET = _ir._NCCL_GIN_FENCE_LEVEL_GET
    """After the barrier, gets that this rank issued on the session's GIN
    context(s) before the barrier have landed in this rank's local memory."""


class _BarrierSession:
    """Shared reconstruction of session storage and its original Coop."""

    _ptr: ir.Value
    _coop: Coop

    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [self._ptr, *self._coop.__extract_mlir_values__()]

    def __new_from_mlir_values__(self, values: list[ir.Value]):
        obj = object.__new__(type(self))
        obj._ptr = values[0]
        obj._coop = self._coop.__new_from_mlir_values__(values[1:])
        return obj


class LsaBarrierSession(_BarrierSession):
    """A barrier among the ranks of an LSA-accessible team, backed by a
    provisioned handle.

    Create one with :py:meth:`lsa` (the communicator's provisioned LSA
    resources) or with the constructor (explicit team and
    handles). The session is bound to the :py:class:`Coop` that constructs it:
    every thread of that Coop calls the session's methods and calls ``close()``
    exactly once after its last use. Pair ``arrive()`` with ``wait()``, or call
    ``sync()`` for a complete round. Omitting ``close()`` leaves a stale epoch
    for that slot: later sessions on it can return without waiting for peers,
    or hang if only some ranks omitted ``close()``.

    Args:
        coop: Group that uses the session; all of its threads must construct it.
        dev_comm: Device communicator.
        team: LSA-accessible team whose ranks synchronize.
        handle: LSA barrier handle provisioned for ``team`` (an
            :py:class:`~nccl.core.LsaBarrierRequirement` for the same team).
        index: Barrier slot, uniform within ``coop``. It must identify the same
            logical slot on every rank, and concurrent independent sessions need
            distinct slots. Must be less than the ``n_barriers`` that ``handle``
            was provisioned with.
        multimem: Whether to use multimem for the barrier. A statically false
            value (``False`` or ``cutlass.Boolean(False)``) does not need
            ``mm_handle``.
        mm_handle: Multimem handle matching ``team``. Required unless
            ``multimem`` is statically false.

    Raises:
        ValueError: If ``multimem`` is not statically false and ``mm_handle`` is
            ``None``.

    See Also:
        :cpp:class:`ncclLsaBarrierSession`
    """

    def __init__(
        self,
        coop: Coop,
        dev_comm: DevComm,
        team: Team,
        handle: LsaBarrierHandle,
        *,
        index: int | cutlass.Integer,
        multimem: bool | cutlass.Boolean = False,
        mm_handle: MultimemHandle | None = None,
    ) -> None:
        multimem = cutlass.Boolean(multimem)
        if isinstance(multimem.value, int) and multimem.value == 0:
            mm_handle_ptr = cutlass.inttoptr(0, cutlass.AddressSpace.generic, cutlass.Int8)
        elif mm_handle is None:
            raise ValueError("mm_handle is required unless multimem is statically false")
        else:
            mm_handle_ptr = mm_handle._to_ptr()
        ptr = _ir._NcclIrLsaBarrierSession._allocate()
        _ir._nccl_ir_lsa_barrier_session_init(
            ptr,
            coop._to_ptr(),
            dev_comm._to_ptr(),
            team._to_ptr(),
            handle._to_ptr(),
            cutlass.Uint32(index),
            multimem,
            mm_handle_ptr,
        )
        self._ptr = ptr
        self._coop = coop

    @classmethod
    def lsa(
        cls,
        coop: Coop,
        dev_comm: DevComm,
        *,
        index: int | cutlass.Integer,
        multimem: bool | cutlass.Boolean = False,
    ) -> LsaBarrierSession:
        """Create a session on the communicator's provisioned LSA team and
        barrier.

        Args:
            coop: Group that uses the session; all of its threads must construct
                it.
            dev_comm: Device communicator that provides the LSA team, barrier,
                and multimem handle.
            index: Barrier slot, uniform within ``coop`` and identifying the
                same logical slot on every rank. Must be less than
                ``lsa_barrier_count`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.
            multimem: Whether to use multimem for the barrier. Requires a device
                communicator created with ``lsa_multimem=True`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.

        Returns:
            A new session bound to ``coop``.
        """
        ptr = _ir._NcclIrLsaBarrierSession._allocate()
        _ir._nccl_ir_lsa_barrier_session_init_lsa(
            ptr,
            coop._to_ptr(),
            dev_comm._to_ptr(),
            cutlass.Uint32(index),
            cutlass.Boolean(multimem),
        )
        obj = object.__new__(cls)
        obj._ptr = ptr
        obj._coop = coop
        return obj

    def arrive(self, order: MemoryOrder = MemoryOrder.RELEASE) -> None:
        """Publish this rank's arrival (collective over the session's Coop).

        Pair it with :py:meth:`wait` before starting another round.

        Args:
            order: Memory order of the arrival.
        """
        _ir._nccl_ir_lsa_barrier_session_arrive(
            self._ptr, self._coop._to_ptr(), _ir._CudaMemoryOrder(order)
        )

    def wait(self, order: MemoryOrder = MemoryOrder.ACQUIRE) -> None:
        """Wait for all team ranks to arrive in the current round (collective
        over the session's Coop).

        Args:
            order: Memory order of the wait.
        """
        _ir._nccl_ir_lsa_barrier_session_wait(
            self._ptr, self._coop._to_ptr(), _ir._CudaMemoryOrder(order)
        )

    def sync(self, order: MemoryOrder = MemoryOrder.ACQ_REL) -> None:
        """Perform one arrive/wait round (collective over the session's Coop).

        Args:
            order: Memory order of the round.
        """
        _ir._nccl_ir_lsa_barrier_session_sync(
            self._ptr, self._coop._to_ptr(), _ir._CudaMemoryOrder(order)
        )

    def close(self) -> None:
        """Write back the session epoch for slot reuse and end the session.

        Every thread of the session's Coop calls it exactly once after the last
        use. It does not free storage or host resources.
        """
        _ir._nccl_ir_lsa_barrier_session_destroy(self._ptr)


class GinBarrierSession(_BarrierSession):
    """A GIN barrier among the ranks of a team, backed by a provisioned handle.

    Create one with :py:meth:`world` or :py:meth:`rail` (the communicator's
    provisioned barriers) or with the constructor (explicit
    team and handle). The session is bound to the :py:class:`Coop` that
    constructs it: every thread of that Coop calls ``sync()`` and calls
    ``close()`` exactly once after its last use. A :py:class:`Gin` selects one
    GIN context; a :py:class:`GinAllContexts` selects every provisioned context
    of its communicator. Both use the same team and the requested fence level.

    Args:
        coop: Group that uses the session; all of its threads must construct it.
        gin: GIN context, or all contexts, to synchronize over.
        team: Team whose ranks synchronize; it must be the team ``handle`` was
            provisioned for.
        handle: GIN barrier handle provisioned for ``team`` (a
            :py:class:`~nccl.core.GinBarrierRequirement` for the same team).
        index: Barrier slot, uniform within ``coop``. It must identify the same
            logical slot on every rank, and concurrent independent sessions need
            distinct slots. Must be less than the ``n_barriers`` that ``handle``
            was provisioned with.

    See Also:
        :cpp:class:`ncclGinBarrierSession`
    """

    def __init__(
        self,
        coop: Coop,
        gin: Gin | GinAllContexts,
        team: Team,
        handle: GinBarrierHandle,
        *,
        index: int | cutlass.Integer,
    ) -> None:
        ptr = _ir._NcclIrGinBarrierSession._allocate()
        if isinstance(gin, GinAllContexts):
            _ir._nccl_ir_gin_barrier_session_init_all_contexts(
                ptr,
                coop._to_ptr(),
                gin._dev_comm._to_ptr(),
                team._to_ptr(),
                handle._to_ptr(),
                cutlass.Uint32(index),
            )
        else:
            _ir._nccl_ir_gin_barrier_session_init(
                ptr,
                coop._to_ptr(),
                gin._to_ptr(),
                team._to_ptr(),
                handle._to_ptr(),
                cutlass.Uint32(index),
            )
        self._ptr = ptr
        self._coop = coop

    @classmethod
    def world(
        cls,
        coop: Coop,
        gin: Gin | GinAllContexts,
        *,
        index: int | cutlass.Integer,
    ) -> GinBarrierSession:
        """Create a session on the communicator's provisioned world-team
        barrier.

        Args:
            coop: Group that uses the session; all of its threads must construct
                it.
            gin: GIN context, or all contexts, to synchronize over.
            index: Barrier slot, uniform within ``coop`` and identifying the
                same logical slot on every rank. Must be less than
                ``world_gin_barrier_count`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.

        Returns:
            A new session bound to ``coop``.
        """
        ptr = _ir._NcclIrGinBarrierSession._allocate()
        if isinstance(gin, GinAllContexts):
            _ir._nccl_ir_gin_barrier_session_init_all_contexts_world(
                ptr,
                coop._to_ptr(),
                gin._dev_comm._to_ptr(),
                cutlass.Uint32(index),
            )
        else:
            _ir._nccl_ir_gin_barrier_session_init_world(
                ptr, coop._to_ptr(), gin._to_ptr(), cutlass.Uint32(index)
            )
        obj = object.__new__(cls)
        obj._ptr = ptr
        obj._coop = coop
        return obj

    @classmethod
    def rail(
        cls,
        coop: Coop,
        gin: Gin | GinAllContexts,
        *,
        index: int | cutlass.Integer,
    ) -> GinBarrierSession:
        """Create a session on the communicator's provisioned rail-team barrier.

        Args:
            coop: Group that uses the session; all of its threads must construct
                it.
            gin: GIN context, or all contexts, to synchronize over.
            index: Barrier slot, uniform within ``coop`` and identifying the
                same logical slot on every rank. Must be less than
                ``rail_gin_barrier_count`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.

        Returns:
            A new session bound to ``coop``.
        """
        ptr = _ir._NcclIrGinBarrierSession._allocate()
        if isinstance(gin, GinAllContexts):
            _ir._nccl_ir_gin_barrier_session_init_all_contexts_rail(
                ptr,
                coop._to_ptr(),
                gin._dev_comm._to_ptr(),
                cutlass.Uint32(index),
            )
        else:
            _ir._nccl_ir_gin_barrier_session_init_rail(
                ptr, coop._to_ptr(), gin._to_ptr(), cutlass.Uint32(index)
            )
        obj = object.__new__(cls)
        obj._ptr = ptr
        obj._coop = coop
        return obj

    def sync(
        self,
        order: MemoryOrder = MemoryOrder.ACQ_REL,
        fence: GinFenceLevel = GinFenceLevel.PUT | GinFenceLevel.GET,
    ) -> None:
        """Synchronize the team and establish the selected GIN completion
        guarantees.

        Collective over the session's Coop.

        Args:
            order: Memory order of the barrier.
            fence: GIN completion guarantees to establish; see
                :py:class:`GinFenceLevel`.
        """
        _ir._nccl_ir_gin_barrier_session_sync(
            self._ptr,
            self._coop._to_ptr(),
            _ir._CudaMemoryOrder(order),
            _ir._NcclGinFenceLevel(fence),
        )

    def close(self) -> None:
        """End the session.

        Every thread of the session's Coop calls it exactly once after the last
        use. It does not free storage or host resources.
        """
        _ir._nccl_ir_gin_barrier_session_destroy(self._ptr)


class HybridBarrierSession(_BarrierSession):
    """A hybrid barrier that combines an inner LSA stage with an outer GIN
    stage.

    Create one with :py:meth:`world` (LSA and GIN stages;
    NCCL picks the algorithm at run time from the fence level and the GIN
    connectivity), :py:meth:`lsa` (LSA stage only), :py:meth:`rail` (GIN stage
    only), or the constructor (explicit teams and handles). The session is bound
    to the :py:class:`Coop` that constructs it: every thread of that Coop calls
    ``sync()`` and calls ``close()`` exactly once after its last use, which
    finalizes the nested LSA and GIN sessions.

    PUT fencing with the explicit constructor requires GIN connections no denser
    than the rail team. Use :py:meth:`world` to select the appropriate algorithm
    for a communicator-wide barrier, including denser connections.

    Args:
        coop: Group that uses the session; all of its threads must construct it.
        inner_team: LSA-accessible team of the inner stage.
        outer_team: Team of the outer GIN stage.
        gin: GIN context for the outer stage.
        inner_handle: LSA barrier handle for the inner stage.
        outer_handle: GIN barrier handle for the outer stage.
        index: Barrier slot, uniform within ``coop``. It must identify the same
            logical slot on every rank, and concurrent independent sessions need
            distinct slots. Must be less than the ``n_barriers`` that both
            handles were provisioned with.
        multimem: Whether the inner LSA stage uses multimem. A statically false
            value (``False`` or ``cutlass.Boolean(False)``) does not need
            ``inner_mm_handle``.
        inner_mm_handle: Multimem handle matching ``inner_team``. Required
            unless ``multimem`` is statically false.

    Raises:
        ValueError: If ``multimem`` is not statically false and
            ``inner_mm_handle`` is ``None``.

    See Also:
        :cpp:class:`ncclBarrierSession`
    """

    def __init__(
        self,
        coop: Coop,
        inner_team: Team,
        outer_team: Team,
        gin: Gin,
        inner_handle: LsaBarrierHandle,
        outer_handle: GinBarrierHandle,
        *,
        index: int | cutlass.Integer,
        multimem: bool | cutlass.Boolean = False,
        inner_mm_handle: MultimemHandle | None = None,
    ) -> None:
        multimem = cutlass.Boolean(multimem)
        if isinstance(multimem.value, int) and multimem.value == 0:
            inner_mm_handle_ptr = cutlass.inttoptr(0, cutlass.AddressSpace.generic, cutlass.Int8)
        elif inner_mm_handle is None:
            raise ValueError("inner_mm_handle is required unless multimem is statically false")
        else:
            inner_mm_handle_ptr = inner_mm_handle._to_ptr()
        ptr = _ir._NcclIrBarrierSession._allocate()
        _ir._nccl_ir_barrier_session_init(
            ptr,
            coop._to_ptr(),
            inner_team._to_ptr(),
            outer_team._to_ptr(),
            gin._to_ptr(),
            inner_handle._to_ptr(),
            outer_handle._to_ptr(),
            cutlass.Uint32(index),
            multimem,
            inner_mm_handle_ptr,
        )
        self._ptr = ptr
        self._coop = coop

    @classmethod
    def world(
        cls,
        coop: Coop,
        gin: Gin,
        *,
        index: int | cutlass.Integer,
        multimem: bool | cutlass.Boolean = False,
    ) -> HybridBarrierSession:
        """Create a session on the communicator's provisioned hybrid
        world-barrier resources.

        Args:
            coop: Group that uses the session; all of its threads must construct
                it.
            gin: GIN context for the outer stage.
            index: Barrier slot, uniform within ``coop`` and identifying the
                same logical slot on every rank. Must be less than
                ``barrier_count`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.
            multimem: Whether the LSA stage uses multimem. Requires a device
                communicator created with ``lsa_multimem=True`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.

        Returns:
            A new session bound to ``coop``.
        """
        ptr = _ir._NcclIrBarrierSession._allocate()
        _ir._nccl_ir_barrier_session_init_world(
            ptr, coop._to_ptr(), gin._to_ptr(), cutlass.Uint32(index), cutlass.Boolean(multimem)
        )
        obj = object.__new__(cls)
        obj._ptr = ptr
        obj._coop = coop
        return obj

    @classmethod
    def lsa(
        cls,
        coop: Coop,
        dev_comm: DevComm,
        *,
        index: int | cutlass.Integer,
        multimem: bool | cutlass.Boolean = False,
    ) -> HybridBarrierSession:
        """Create a session that uses only the LSA stage of the hybrid barrier
        resources.

        Args:
            coop: Group that uses the session; all of its threads must construct
                it.
            dev_comm: Device communicator that provides the LSA team and
                barrier.
            index: Barrier slot, uniform within ``coop`` and identifying the
                same logical slot on every rank. Must be less than
                ``barrier_count`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.
            multimem: Whether the LSA stage uses multimem. Requires a device
                communicator created with ``lsa_multimem=True`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.

        Returns:
            A new session bound to ``coop``.
        """
        ptr = _ir._NcclIrBarrierSession._allocate()
        _ir._nccl_ir_barrier_session_init_lsa(
            ptr,
            coop._to_ptr(),
            dev_comm._to_ptr(),
            cutlass.Uint32(index),
            cutlass.Boolean(multimem),
        )
        obj = object.__new__(cls)
        obj._ptr = ptr
        obj._coop = coop
        return obj

    @classmethod
    def rail(
        cls,
        coop: Coop,
        gin: Gin,
        *,
        index: int | cutlass.Integer,
    ) -> HybridBarrierSession:
        """Create a session that uses only the GIN stage of the hybrid rail
        barrier resources.

        Args:
            coop: Group that uses the session; all of its threads must construct
                it.
            gin: GIN context for the GIN stage.
            index: Barrier slot, uniform within ``coop`` and identifying the
                same logical slot on every rank. Must be less than
                ``barrier_count`` in
                :py:class:`~nccl.core.NCCLDevCommRequirements`.

        Returns:
            A new session bound to ``coop``.
        """
        ptr = _ir._NcclIrBarrierSession._allocate()
        _ir._nccl_ir_barrier_session_init_rail(
            ptr, coop._to_ptr(), gin._to_ptr(), cutlass.Uint32(index)
        )
        obj = object.__new__(cls)
        obj._ptr = ptr
        obj._coop = coop
        return obj

    def sync(
        self,
        order: MemoryOrder = MemoryOrder.ACQ_REL,
        fence: GinFenceLevel = GinFenceLevel.PUT | GinFenceLevel.GET,
    ) -> None:
        """Synchronize the participating teams and establish the selected GIN
        guarantees.

        Collective over the session's Coop.

        Args:
            order: Memory order of the barrier.
            fence: GIN completion guarantees to establish; see
                :py:class:`GinFenceLevel`.
        """
        _ir._nccl_ir_barrier_session_sync(
            self._ptr,
            self._coop._to_ptr(),
            _ir._CudaMemoryOrder(order),
            _ir._NcclGinFenceLevel(fence),
        )

    def close(self) -> None:
        """End the session and its nested LSA and GIN sessions.

        Every thread of the session's Coop calls it exactly once after the last
        use. It does not free storage or host resources.
        """
        _ir._nccl_ir_barrier_session_destroy(self._ptr)
