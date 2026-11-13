# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""GIN transfers, signal actions, and completion operations for CuTeDSL."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from typing import TYPE_CHECKING, NamedTuple, overload

import cutlass
from cutlass import cute
from cutlass.cutlass_dsl import ir

from nccl.core.typing import NcclGinType

from . import _nccl_device_ir as _ir
from ._coop import Coop
from ._team import Team
from ._types import MemoryOrder
from ._window import SymmetricPointer

if TYPE_CHECKING:
    from ._comm import DevComm

__all__ = [
    "Gin",
    "GinAllContexts",
    "GinBackendMask",
    "GinCounterInc",
    "GinDescriptorSmem",
    "GinOptFlag",
    "GinRequest",
    "GinResourceSharingMode",
    "GinSegmentType",
    "GinSignalAdd",
    "GinSignalFollowResult",
    "GinSignalInc",
    "ThreadScope",
]


class ThreadScope(IntEnum):
    """CUDA thread scope for the ``given_release`` and ``required_release``
    arguments.

    Narrower scopes have larger enumerator values. ``given_release`` states how
    far the caller has already released its prior writes; ``required_release``
    states how far they must be visible before GIN reads the source data. The
    backend may add a release fence to bridge the two; the exact rule is
    backend-specific. Release scopes do not replace producer synchronization.
    Mirrors ``cuda::thread_scope``.
    """

    SYSTEM = _ir._CUDA_THREAD_SCOPE_SYSTEM
    """Visible to all threads in the system."""
    DEVICE = _ir._CUDA_THREAD_SCOPE_DEVICE
    """Visible to all threads on the device."""
    BLOCK = _ir._CUDA_THREAD_SCOPE_BLOCK
    """Visible to all threads in the thread block."""
    THREAD = _ir._CUDA_THREAD_SCOPE_THREAD
    """Visible only to the calling thread."""


class GinBackendMask(IntFlag):
    """Compile-time GIN backend selection; currently only ``ALL`` is supported.

    Bit ``1 << NcclGinType.X`` selects the backend of
    :py:class:`~nccl.core.NcclGinType` ``X``.

    See Also:
        :c:type:`ncclGinType_t`, :ref:`deviceapi_gin_multi_backend`
    """

    PROXY = 1 << NcclGinType.PROXY
    """CPU-proxy backend."""
    GDAKI = 1 << NcclGinType.GDAKI
    """GPUDirect Async Kernel-Initiated backend."""
    GPI = 1 << NcclGinType.GPI
    """GPU-Push Interface backend."""
    EFA_GDA = 1 << NcclGinType.EFA_GDA
    """EFA GPUDirect Async backend."""
    ALL = PROXY | GDAKI | GPI | EFA_GDA
    """All backends, dispatching to the one configured during host setup. The
    only value :py:class:`Gin` accepts."""


class GinResourceSharingMode(IntEnum):
    """The scope at which GIN network resources are shared.

    The mode promises a concurrency limit; it does not create separate resource
    partitions. Mirrors the ``ncclGinResourceSharingMode`` argument of the
    :cpp:class:`ncclGin` constructor.
    """

    GPU = _ir._NCCL_GIN_RESOURCE_SHARING_GPU
    """Any thread on the GPU may use the context's resources concurrently."""
    CTA = _ir._NCCL_GIN_RESOURCE_SHARING_CTA
    """Only threads of one CTA use the context's resources concurrently."""
    THREAD = _ir._NCCL_GIN_RESOURCE_SHARING_THREAD
    """Only one thread uses the context's resources."""


class GinOptFlag(IntFlag):
    """Per-operation GIN optimization flags, combined with ``|``.

    Mirrors ``ncclGinOptFlags``.
    """

    DEFAULT = _ir._NCCL_GIN_OPT_FLAGS_DEFAULT
    """No optimizations."""

    MAY_SKIP_CREDIT_CHECK = _ir._NCCL_GIN_OPT_FLAGS_MAY_SKIP_CREDIT_CHECK
    """Allow the backend to skip request-queue credit checks.

    Safety requirements are backend-specific; enable only when they are met.
    """

    AGGREGATE_REQUESTS = _ir._NCCL_GIN_OPT_FLAGS_AGGREGATE_REQUESTS
    """Hint that more requests are expected, allowing deferred submission.

    Publish pending requests with an ordered, non-aggregated submission to
    each affected queue before waiting or leaving the kernel. Flush and wait
    do not substitute for publishing deferred submissions.
    """


class GinSegmentType(IntEnum):
    """Physical backing of both transfer ranges, including any host memory.

    Pass it as ``segment_type`` to :py:meth:`Gin.put` and :py:meth:`Gin.get`. It
    describes the source and destination ranges together. Mirrors the
    ``ncclGin_Segment*`` tags; see :ref:`devapi_segment_types`.
    """

    DEVICE = _ir._NCCL_GIN_SEGMENT_TYPE_DEVICE
    """All segments of both ranges are device memory."""
    MIXED = _ir._NCCL_GIN_SEGMENT_TYPE_MIXED
    """The ranges mix host-NUMA and device-backed segments."""
    HOST_NUMA = _ir._NCCL_GIN_SEGMENT_TYPE_HOST_NUMA
    """All segments of both ranges are host-NUMA (CPU-backed) memory."""


@dataclass(frozen=True, eq=False)
class GinSignalInc:
    """Remote action that increments a signal on the target rank by one.

    Pass it as ``remote_action`` to :py:meth:`Gin.put`,
    :py:meth:`Gin.put_value`, or :py:meth:`Gin.signal`. The signal is updated on
    the target rank once the attached operation has completed there. The target
    observes it with :py:meth:`Gin.read_signal` or :py:meth:`Gin.wait_signal`
    through a :py:class:`Gin` view of the same context.

    A strong signal also guarantees that all preceding puts from this context to
    the same peer have settled once the signal is visible; a weak signal
    guarantees only the attached put. Strong signals require host setup with
    ``gin_strong_signals_required=True``. Do not mix increment and add
    operations on a signal without an intervening :py:meth:`Gin.reset_signal`.

    Corresponds to ``ncclGin_StrongSignalInc`` and ``ncclGin_WeakSignalInc``;
    see :ref:`devapi_signals`.
    """

    signal_id: int | cutlass.Integer
    """Index of the signal, in the range configured on the device communicator."""

    strong: bool | cutlass.Boolean = field(kw_only=True)
    """Whether the signal is strong. Keyword-only."""


@dataclass(frozen=True, eq=False)
class GinSignalAdd:
    """Remote action that adds an unsigned value to a signal on the target rank.

    Pass it as ``remote_action`` to :py:meth:`Gin.put`,
    :py:meth:`Gin.put_value`, or :py:meth:`Gin.signal`. See
    :py:class:`GinSignalInc` for strong ordering, host setup, and signal reuse
    requirements.

    Corresponds to ``ncclGin_StrongSignalAdd`` and ``ncclGin_WeakSignalAdd``;
    see :ref:`devapi_signals`.
    """

    signal_id: int | cutlass.Integer
    """Index of the signal, in the range configured on the device communicator."""

    value: int | cutlass.Integer
    """Unsigned 64-bit amount added to the signal."""

    strong: bool | cutlass.Boolean = field(kw_only=True)
    """Whether the signal is strong. Keyword-only."""


@dataclass(frozen=True, eq=False)
class GinCounterInc:
    """Local completion action that increments a counter on this rank by one.

    Pass it as ``local_action`` to :py:meth:`Gin.put`. The counter is
    incremented when the put has consumed its source buffer, so the source may
    then be reused. Wait on it with :py:meth:`Gin.wait_counter`. It does not
    complete other puts or establish remote settlement.

    Corresponds to ``ncclGin_WeakCounterInc``; see :ref:`devapi_signals`.
    """

    counter_id: int | cutlass.Integer
    """Index of the counter, in the range configured on the device
    communicator."""


class GinSignalFollowResult(NamedTuple):
    """Result of :py:meth:`Gin.wait_signal_follow_shadow`.

    Both values are masked to the ``bits`` width passed to that call.
    """

    before: cutlass.Uint64
    """The signal's shadow value before the call advanced it."""

    delta: cutlass.Uint64
    """The progress observed by the call: the new shadow minus ``before``."""


class GinDescriptorSmem:
    """CTA-shared descriptor storage for GIN submissions.

    ``GinDescriptorSmem()`` allocates the storage in the CTA's shared memory,
    and the storage belongs to the device function that constructs it. Pass it as ``descriptor`` to GIN
    operations issued by threads of that CTA.

    Reuse it after all participants finish the submitting call; network
    completion is not required. Overlapping calls need separate descriptor
    storage.
    """

    def __init__(self) -> None:
        self._ptr = _ir._NcclGinDescriptorSmem._allocate(memory_space=cutlass.AddressSpace.smem)

    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [self._ptr]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> GinDescriptorSmem:
        obj = object.__new__(type(self))
        obj._ptr = values[0]
        return obj

    def _to_ptr(self) -> ir.Value:
        return self._ptr


class GinRequest:
    """Opaque handle for an asynchronous flush of one peer.

    Obtain it from :py:meth:`Gin.flush_async`; it cannot be constructed
    directly. Complete it with :py:meth:`Gin.wait`, using the same
    :py:class:`Gin` and :py:class:`Coop` that created it. Keep its storage alive
    until then. A timeout does not cancel the request or allow buffers to be
    reused. Requests cannot be carried into another kernel invocation.
    """

    def __init__(self) -> None:
        raise TypeError("Use Gin.flush_async() to create a request")

    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [self._ptr]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> GinRequest:
        return type(self)._from_ptr(values[0])

    @classmethod
    def _from_ptr(cls, ptr: ir.Value) -> GinRequest:
        obj = object.__new__(cls)
        obj._ptr = ptr
        return obj

    def _to_ptr(self) -> ir.Value:
        return self._ptr


class GinAllContexts:
    """Selector for all GIN contexts of a communicator, used in place of a
    :py:class:`Gin`.

    Pass it as the ``gin`` argument of a :py:class:`GinBarrierSession`
    (constructor, ``world``, or ``rail``) so that the barrier's fence covers
    every context of the communicator, for example when transfers were spread
    across several contexts. Obtain it with :py:meth:`DevComm.gin_all_contexts`
    or construct it directly. It holds no state beyond the device communicator
    it wraps.

    Args:
        dev_comm: The device communicator whose GIN contexts are selected.

    See Also:
        ``ncclGinAllContexts`` (:ref:`device_api_gin`)
    """

    def __init__(self, dev_comm: DevComm) -> None:
        self._dev_comm = dev_comm

    def __extract_mlir_values__(self) -> list[ir.Value] | None:
        return self._dev_comm.__extract_mlir_values__()

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> GinAllContexts:
        return type(self)(self._dev_comm.__new_from_mlir_values__(values))


def _remote_action_to_ir_args(
    action: GinSignalInc | GinSignalAdd | None,
) -> tuple[
    _ir._NcclGinSignalType,
    ir.Value,
    _ir._SizeT,
    _ir._NcclGinSignalT,
    cutlass.Boolean,
    _ir._NcclGinSignalOpT,
    cutlass.Uint64,
]:
    if action is None:
        signal_type, signal_id, strong, op, value = _ir._NCCL_GIN_SIGNAL_TYPE_NONE, 0, False, 0, 0
    elif isinstance(action, GinSignalInc):
        signal_type, signal_id, strong = (
            _ir._NCCL_GIN_SIGNAL_TYPE_INDEXED,
            action.signal_id,
            action.strong,
        )
        op, value = _ir._NCCL_GIN_SIGNAL_INC, 1
    elif isinstance(action, GinSignalAdd):
        signal_type, signal_id, strong = (
            _ir._NCCL_GIN_SIGNAL_TYPE_INDEXED,
            action.signal_id,
            action.strong,
        )
        op, value = _ir._NCCL_GIN_SIGNAL_ADD, action.value
    else:
        raise TypeError("remote_action must be GinSignalInc, GinSignalAdd, or None")
    return (
        _ir._NcclGinSignalType(signal_type),
        cutlass.inttoptr(0, cutlass.AddressSpace.generic, cutlass.Int8),
        _ir._SizeT(0),
        _ir._NcclGinSignalT(signal_id),
        cutlass.Boolean(strong),
        _ir._NcclGinSignalOpT(op),
        cutlass.Uint64(value),
    )


def _local_action_to_ir_args(
    action: GinCounterInc | None,
) -> tuple[cutlass.Boolean, _ir._NcclGinCounterT]:
    if action is None:
        is_counter, counter_id = False, 0
    elif isinstance(action, GinCounterInc):
        is_counter, counter_id = True, action.counter_id
    else:
        raise TypeError("local_action must be GinCounterInc or None")
    return cutlass.Boolean(is_counter), _ir._NcclGinCounterT(counter_id)


def _descriptor_to_ir_args(
    descriptor: GinDescriptorSmem | None,
) -> tuple[cutlass.Boolean, ir.Value]:
    if descriptor is None:
        return cutlass.Boolean(False), cutlass.inttoptr(
            0, cutlass.AddressSpace.generic, cutlass.Int8
        )
    if not isinstance(descriptor, GinDescriptorSmem):
        raise TypeError("descriptor must be GinDescriptorSmem or None")
    return cutlass.Boolean(True), descriptor._to_ptr()


def _validate_bit_width(bits: int | cutlass.Integer, maximum: int) -> None:
    if not isinstance(bits, (int, cutlass.Integer)):
        raise TypeError("bits must be an int or cutlass.Integer")
    static_bits = bits.value if isinstance(bits, cutlass.Integer) else bits
    if isinstance(static_bits, int) and not 1 <= static_bits <= maximum:
        raise ValueError(f"bits must be in [1, {maximum}]")


def _transfer_bytes(
    first: SymmetricPointer,
    second: SymmetricPointer,
    count: int | cutlass.Integer,
) -> cutlass.Uint64:
    if first.dtype is not second.dtype:
        raise TypeError("transfer endpoints must have matching dtypes")
    if not isinstance(count, (int, cutlass.Integer)):
        raise TypeError("count must be an int or cutlass.Integer")
    static_count = count.value if isinstance(count, cutlass.Integer) else count
    if isinstance(static_count, int) and static_count < 0:
        raise ValueError("count must be nonnegative")
    count_value = cutlass.Uint64(count).ir_value()
    element_size_value = cutlass.Uint64(first.element_size).ir_value()
    return cutlass.Uint64(count_value * element_size_value)


class Gin:
    """A view of one pre-created GIN context.

    Obtain one with :py:meth:`DevComm.gin` or ``Gin(dev_comm, ...)``. Each
    context is an independent network communication channel;
    spreading traffic over several contexts can reduce contention. The number of
    contexts is :py:attr:`DevComm.gin_context_count`.

    Transfers use contiguous registered endpoints and element counts. Callers
    ensure bounds, alignment, and valid signal/counter IDs from host setup, and
    that each ``peer`` is connected to this rank under the device communicator's
    ``gin_connection_type`` (for example, in this rank's rail team for
    ``RAIL``). All Coop participants call collective operations uniformly.

    Signals, counters, and signal shadows are per context: a remote action
    issued through one context updates that signal ID in the same context on
    the peer, so read, wait on, or reset it through a :py:class:`Gin` view of
    that context.

    Signal and counter waits compare modulo ``2**bits``. Keep the distance
    between the expected and actual values below half that range.

    Storage belongs to the creating device function. Completion on an aborted
    communicator does not establish data readiness. Timed calls return an NCCL
    status, which may differ across Coop participants. Timeouts do not cancel
    work; resources must remain valid until completion or coordinated abort
    recovery.

    Args:
        dev_comm: The :py:class:`DevComm` view of a device communicator
            created on the host with
            :py:meth:`~nccl.core.Communicator.create_dev_comm`.
        context_id: Context index in ``[0, gin_context_count)``. The caller must
            ensure it is in range, including for DSL integer values.
        backend_mask: Compile-time backend mask. Only
            :py:attr:`GinBackendMask.ALL` is supported.
        resource_sharing_mode: Scope at which GIN network resources are shared.
            Views of the same context share its resources and are all bound by
            the most restrictive mode in use.

    Raises:
        NotImplementedError: If ``backend_mask`` is not
            :py:attr:`GinBackendMask.ALL`.

    See Also:
        :cpp:class:`ncclGin`, :ref:`devapi_signals`
    """

    def __init__(
        self,
        dev_comm: DevComm,
        context_id: int | cutlass.Integer = 0,
        *,
        backend_mask: GinBackendMask = GinBackendMask.ALL,
        resource_sharing_mode: GinResourceSharingMode = GinResourceSharingMode.GPU,
    ) -> None:
        if GinBackendMask(backend_mask) != GinBackendMask.ALL:
            raise NotImplementedError("Only GinBackendMask.ALL is currently supported")
        self._ptr = _ir._NcclIrGin._allocate()
        _ir._nccl_ir_gin_init(
            self._ptr,
            dev_comm._to_ptr(),
            cutlass.Int32(context_id),
            _ir._NcclGinResourceSharingMode(resource_sharing_mode),
        )

    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [self._ptr]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> Gin:
        return type(self)._from_ptr(values[0])

    @classmethod
    def _from_ptr(cls, ptr: ir.Value) -> Gin:
        obj = object.__new__(cls)
        obj._ptr = ptr
        return obj

    def _to_ptr(self) -> ir.Value:
        return self._ptr

    def put(
        self,
        coop: Coop,
        team: Team,
        peer: int | cutlass.Integer,
        dst: SymmetricPointer,
        src: SymmetricPointer,
        count: int | cutlass.Integer,
        *,
        remote_action: GinSignalInc | GinSignalAdd | None = None,
        local_action: GinCounterInc | None = None,
        descriptor: GinDescriptorSmem | None = None,
        given_release: ThreadScope = ThreadScope.THREAD,
        required_release: ThreadScope = ThreadScope.DEVICE,
        optimization_flags: GinOptFlag = GinOptFlag.DEFAULT,
        segment_type: GinSegmentType = GinSegmentType.DEVICE,
    ) -> None:
        """Put ``count`` elements to ``peer`` and optionally signal completion.

        Schedules a one-sided transfer from a local registered buffer into a
        registered buffer on ``peer``; it returns once the transfer is
        submitted, not when it completes. Both endpoints must have the same
        dtype. The segment type describes both ranges. Release scopes do not
        replace producer synchronization.

        This is collective over ``coop``: every thread of ``coop`` calls it with
        the same arguments. The Coop synchronizes before and after, and a single
        thread submits the transfer.

        Completion: when the data has settled at ``peer``, ``remote_action``
        takes effect there; its visibility implies the visibility of the put
        data (and, for strong signals, of all preceding puts to the same peer on
        this context). When the source has been consumed, ``local_action`` takes
        effect here. :py:meth:`flush` or a ``local_action`` wait make the source
        safe to reuse; neither establishes that the data has settled at
        ``peer``, which is observed only through ``remote_action`` on the
        target.

        Args:
            coop: The cooperative group that issues the call.
            team: The team in which ``peer`` is a rank.
            peer: Rank within ``team`` that receives the data; may be the local
                rank (loopback).
            dst: Destination. ``dst.window`` and ``dst.byte_offset`` locate the
                buffer in the memory of ``peer``; the byte offset is relative to
                the window start.
            src: Source in this rank's own memory, with the same dtype as
                ``dst``.
            count: Number of elements to transfer (not bytes); the byte size is
                ``count * element_size``. Must be nonnegative.
            remote_action: Optional :py:class:`GinSignalInc` or
                :py:class:`GinSignalAdd` applied to a signal on ``peer`` when
                the put has completed there. ``None`` means no signal.
            local_action: Optional :py:class:`GinCounterInc` applied to a
                counter on this rank when the source has been consumed. ``None``
                means no counter.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            given_release: Scope to which the caller's prior writes to ``src``
                have already been released. Defaults to
                :py:attr:`ThreadScope.THREAD`.
            required_release: Scope to which those writes must be released
                before the source is read; the backend may add a release fence
                (see :py:class:`ThreadScope`). Defaults to
                :py:attr:`ThreadScope.DEVICE`.
            optimization_flags: Combination of :py:class:`GinOptFlag`.
            segment_type: Physical backing of both ranges; see
                :py:class:`GinSegmentType`.

        Raises:
            TypeError: If ``dst`` and ``src`` have different dtypes, ``count``
                is not an integer, or an action or descriptor has the wrong
                type.
            ValueError: If ``count`` is a negative Python integer.
        """
        size = _transfer_bytes(dst, src, count)
        remote_args = _remote_action_to_ir_args(remote_action)
        local_args = _local_action_to_ir_args(local_action)
        descriptor_args = _descriptor_to_ir_args(descriptor)
        _ir._nccl_ir_gin_put(
            self._ptr,
            team._to_ptr(),
            cutlass.Int32(peer),
            dst.window._to_ptr(),
            _ir._SizeT(dst.byte_offset),
            src.window._to_ptr(),
            _ir._SizeT(src.byte_offset),
            size,
            *remote_args,
            *local_args,
            coop._to_ptr(),
            *descriptor_args,
            _ir._CudaThreadScope(given_release),
            _ir._CudaThreadScope(required_release),
            cutlass.Uint32(optimization_flags),
            _ir._NcclGinSegmentTypeT(segment_type),
        )

    def put_value(
        self,
        coop: Coop,
        team: Team,
        peer: int | cutlass.Integer,
        dst: SymmetricPointer,
        value: int | cutlass.Integer,
        *,
        remote_action: GinSignalInc | GinSignalAdd | None = None,
        descriptor: GinDescriptorSmem | None = None,
        given_release: ThreadScope = ThreadScope.THREAD,
        required_release: ThreadScope = ThreadScope.DEVICE,
        optimization_flags: GinOptFlag = GinOptFlag.DEFAULT,
    ) -> None:
        """Write one Uint8, Uint16, Uint32, or Uint64 scalar to ``peer``.

        Python integers must fit ``dst.dtype``. DSL scalars must have the same
        dtype as the destination; convert explicitly when needed.

        The value is passed by value, so there is no source buffer or local
        completion to wait for. This is collective over ``coop`` (same arguments
        on every thread; a single thread submits). It returns once the write is
        submitted; ``remote_action`` takes effect on ``peer`` after the value
        has settled there, as for :py:meth:`put`.

        Args:
            coop: The cooperative group that issues the call.
            team: The team in which ``peer`` is a rank.
            peer: Rank within ``team`` that receives the value; may be the local
                rank.
            dst: Destination in the memory of ``peer``. Its dtype selects the
                width written, one of ``cutlass.Uint8``, ``Uint16``, ``Uint32``,
                or ``Uint64``; ``dst.byte_offset`` is in bytes from the window
                start.
            value: The scalar to write: a Python integer in ``[0, 2**width)`` or
                a DSL integer of the same dtype as ``dst``.
            remote_action: Optional :py:class:`GinSignalInc` or
                :py:class:`GinSignalAdd` applied to a signal on ``peer`` once
                the value has been written. ``None`` means no signal.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            given_release: Scope to which the caller's prior writes have already
                been released. Defaults to :py:attr:`ThreadScope.THREAD`.
            required_release: Scope to which they must be released before the
                transfer; the backend may add a release fence (see
                :py:class:`ThreadScope`). Defaults to
                :py:attr:`ThreadScope.DEVICE`.
            optimization_flags: Combination of :py:class:`GinOptFlag`.

        Raises:
            TypeError: If ``dst.dtype`` is not an unsigned 8/16/32/64-bit
                integer, ``value`` is neither a Python integer nor a DSL integer
                of the dtype of ``dst``, or an action or descriptor has the
                wrong type.
            OverflowError: If a Python integer ``value`` does not fit
                ``dst.dtype``.
        """
        if dst.dtype not in (cutlass.Uint8, cutlass.Uint16, cutlass.Uint32, cutlass.Uint64):
            raise TypeError("put_value requires a Uint8, Uint16, Uint32, or Uint64 destination")
        if isinstance(value, cutlass.Integer):
            if type(value) is not dst.dtype:
                raise TypeError(
                    "DSL scalar dtype must match the destination; convert it explicitly"
                )
        elif isinstance(value, int):
            if not 0 <= value < (1 << dst.dtype.width):
                raise OverflowError(f"value is out of range for {dst.dtype.__name__}")
        else:
            raise TypeError("value must be a Python int or a matching unsigned DSL scalar")
        remote_args = _remote_action_to_ir_args(remote_action)
        descriptor_args = _descriptor_to_ir_args(descriptor)
        _ir._nccl_ir_gin_put_value(
            self._ptr,
            team._to_ptr(),
            cutlass.Int32(peer),
            dst.window._to_ptr(),
            _ir._SizeT(dst.byte_offset),
            dst.dtype(value),
            *remote_args,
            coop._to_ptr(),
            *descriptor_args,
            _ir._CudaThreadScope(given_release),
            _ir._CudaThreadScope(required_release),
            cutlass.Uint32(optimization_flags),
            dst.dtype,
        )

    def get(
        self,
        coop: Coop,
        team: Team,
        peer: int | cutlass.Integer,
        remote: SymmetricPointer,
        local: SymmetricPointer,
        count: int | cutlass.Integer,
        *,
        descriptor: GinDescriptorSmem | None = None,
        optimization_flags: GinOptFlag = GinOptFlag.DEFAULT,
        segment_type: GinSegmentType = GinSegmentType.DEVICE,
    ) -> None:
        """Get ``count`` elements from ``peer`` into a registered local
        endpoint.

        Schedules a one-sided read of a registered buffer on ``peer`` into a
        local registered buffer; it returns once the transfer is submitted, not
        when the data has arrived. Both endpoints must have the same dtype.
        Flush or wait for completion before consuming the destination:
        :py:meth:`flush` (or, on backends that implement requests,
        :py:meth:`flush_async` followed by :py:meth:`wait`) guarantees that the
        fetched data is visible to this rank.

        This is collective over ``coop``: every thread of ``coop`` calls it with
        the same arguments.

        Args:
            coop: The cooperative group that issues the call.
            team: The team in which ``peer`` is a rank.
            peer: Rank within ``team`` whose memory is read; may be the local
                rank.
            remote: Source in the memory of ``peer``; ``remote.byte_offset`` is
                in bytes from the window start.
            local: Destination in this rank's own memory, with the same dtype as
                ``remote``.
            count: Number of elements to read (not bytes); the byte size is
                ``count * element_size``. Must be nonnegative.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            optimization_flags: Combination of :py:class:`GinOptFlag`.
            segment_type: Physical backing of both ranges; see
                :py:class:`GinSegmentType`.

        Raises:
            TypeError: If ``remote`` and ``local`` have different dtypes,
                ``count`` is not an integer, or ``descriptor`` has the wrong
                type.
            ValueError: If ``count`` is a negative Python integer.
        """
        size = _transfer_bytes(remote, local, count)
        descriptor_args = _descriptor_to_ir_args(descriptor)
        _ir._nccl_ir_gin_get(
            self._ptr,
            team._to_ptr(),
            cutlass.Int32(peer),
            remote.window._to_ptr(),
            _ir._SizeT(remote.byte_offset),
            local.window._to_ptr(),
            _ir._SizeT(local.byte_offset),
            size,
            coop._to_ptr(),
            *descriptor_args,
            cutlass.Uint32(optimization_flags),
            _ir._NcclGinSegmentTypeT(segment_type),
        )

    def signal(
        self,
        coop: Coop,
        team: Team,
        peer: int | cutlass.Integer,
        remote_action: GinSignalInc | GinSignalAdd,
        *,
        descriptor: GinDescriptorSmem | None = None,
        given_release: ThreadScope = ThreadScope.THREAD,
        required_release: ThreadScope = ThreadScope.DEVICE,
        optimization_flags: GinOptFlag = GinOptFlag.DEFAULT,
    ) -> None:
        """Submit a remote signal action without a data transfer.

        Updates a signal on ``peer`` as :py:meth:`put` would, but with no
        payload. It returns once the action is submitted; the signal takes
        effect on ``peer`` later. A strong signal orders preceding puts to the
        same peer on this context before it. This is collective over ``coop``
        (same arguments on every thread; a single thread submits).

        Args:
            coop: The cooperative group that issues the call.
            team: The team in which ``peer`` is a rank.
            peer: Rank within ``team`` whose signal is updated; may be the local
                rank.
            remote_action: The :py:class:`GinSignalInc` or
                :py:class:`GinSignalAdd` to apply. Must not be ``None``.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            given_release: Scope to which the caller's prior writes have already
                been released. Defaults to :py:attr:`ThreadScope.THREAD`.
            required_release: Scope to which they must be released before the
                signal is visible; the backend may add a release fence (see
                :py:class:`ThreadScope`). Defaults to
                :py:attr:`ThreadScope.DEVICE`.
            optimization_flags: Combination of :py:class:`GinOptFlag`.

        Raises:
            TypeError: If ``remote_action`` is ``None`` or not a
                :py:class:`GinSignalInc` or :py:class:`GinSignalAdd`, or
                ``descriptor`` has the wrong type.
        """
        if remote_action is None:
            raise TypeError("signal requires a remote action")
        remote_args = _remote_action_to_ir_args(remote_action)
        descriptor_args = _descriptor_to_ir_args(descriptor)
        _ir._nccl_ir_gin_signal(
            self._ptr,
            team._to_ptr(),
            cutlass.Int32(peer),
            *remote_args,
            coop._to_ptr(),
            *descriptor_args,
            _ir._CudaThreadScope(given_release),
            _ir._CudaThreadScope(required_release),
            cutlass.Uint32(optimization_flags),
        )

    def read_signal(
        self,
        signal_id: int | cutlass.Integer,
        *,
        bits: int | cutlass.Integer = 64,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
    ) -> cutlass.Uint64:
        """Read the current value of a local signal, masked to ``bits`` in [1,
        64].

        Args:
            signal_id: Index of the signal in this view's context on this rank.
            bits: Width in bits of the returned value, in ``[1, 64]``.
            order: Memory order of the load.

        Returns:
            The low ``bits`` bits of the signal, as ``cutlass.Uint64``.

        Raises:
            TypeError: If ``bits`` is not an integer.
            ValueError: If ``bits`` is a Python integer outside ``[1, 64]``.
        """
        _validate_bit_width(bits, 64)
        return cutlass.Uint64(
            _ir._nccl_ir_gin_read_signal(
                self._ptr,
                _ir._NcclGinSignalT(signal_id),
                cutlass.Int32(bits),
                _ir._CudaMemoryOrder(order),
            )
        )

    @overload
    def wait_signal(
        self,
        coop: Coop,
        signal_id: int | cutlass.Integer,
        *,
        least: int | cutlass.Integer,
        bits: int | cutlass.Integer = 64,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        timeout_cycles: None = None,
    ) -> None: ...

    @overload
    def wait_signal(
        self,
        coop: Coop,
        signal_id: int | cutlass.Integer,
        *,
        least: int | cutlass.Integer,
        bits: int | cutlass.Integer = 64,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        timeout_cycles: int | cutlass.Integer,
    ) -> cutlass.Int32: ...
    def wait_signal(
        self,
        coop: Coop,
        signal_id: int | cutlass.Integer,
        *,
        least: int | cutlass.Integer,
        bits: int | cutlass.Integer = 64,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        timeout_cycles: int | cutlass.Integer | None = None,
    ) -> cutlass.Int32 | None:
        """Wait until a local signal reaches ``least``; optionally bound the
        wait with a timeout.

        Blocks until the low ``bits`` bits of the signal are at or beyond
        ``least`` in rolling (modulo ``2**bits``) comparison. This is collective
        over ``coop``: every thread calls it, and a single thread polls while
        the others wait. All threads return after the condition holds. On an
        aborted communicator the wait ends early without the condition holding.

        Without ``timeout_cycles`` the call waits indefinitely (until the
        condition or an abort) and returns ``None``. With ``timeout_cycles`` the
        wait gives up after that many GPU clock cycles and returns an NCCL
        status instead.

        Args:
            coop: The cooperative group that waits.
            signal_id: Index of the signal in this view's context on this rank.
            least: Value the signal must reach (compared modulo ``2**bits``);
                keep the distance to the actual value below ``2**(bits-1)``.
            bits: Comparison width in bits, in ``[1, 64]``.
            order: Memory order of the polling loads. The default acquire order
                makes data delivered before the signal visible to the caller.
            timeout_cycles: If given, maximum wait in GPU clock cycles
                (``clock64``). If omitted, wait without a timeout.

        Returns:
            ``None`` without ``timeout_cycles``. With ``timeout_cycles``, a
            ``cutlass.Int32`` holding an ``ncclResult_t``: ``0``
            (``ncclSuccess``) if the condition was met (or the communicator was
            aborted), or ``8`` (``ncclTimeout``) if the time expired. Only the
            Coop thread with ``thread_rank`` 0 receives the real status; all
            other threads of the Coop receive ``0``. Compare with an integer,
            e.g. ``status != 0``. A timeout does not cancel anything.

        Raises:
            TypeError: If ``bits`` is not an integer.
            ValueError: If ``bits`` is a Python integer outside ``[1, 64]``.
        """
        _validate_bit_width(bits, 64)
        args = (
            self._ptr,
            coop._to_ptr(),
            _ir._NcclGinSignalT(signal_id),
            cutlass.Uint64(least),
            cutlass.Int32(bits),
            _ir._CudaMemoryOrder(order),
        )
        if timeout_cycles is None:
            _ir._nccl_ir_gin_wait_signal(*args)
            return None
        return cutlass.Int32(
            _ir._nccl_ir_gin_wait_signal_timeout(*args, cutlass.Uint64(timeout_cycles))
        )

    def increase_signal_shadow(
        self,
        signal_id: int | cutlass.Integer,
        delta: int | cutlass.Integer,
    ) -> None:
        """Increase the signal's shadow with a relaxed CTA-scope atomic add.

        Each signal has a shadow: a 64-bit value in device memory, one per
        context and signal, that NCCL never advances on its own; it typically
        tracks how much of the signal has been consumed. Among :py:class:`Gin`
        methods, only this one, :py:meth:`wait_signal_follow_shadow`, and
        :py:meth:`reset_signal` change it; :py:meth:`signal_shadow_pointer`
        gives direct access. The signal itself is unaffected.

        Args:
            signal_id: Index of the signal in this view's context on this rank.
            delta: Unsigned amount added to the shadow.
        """
        _ir._nccl_ir_gin_increase_signal_shadow(
            self._ptr, _ir._NcclGinSignalT(signal_id), cutlass.Uint64(delta)
        )

    def wait_signal_meet_shadow(
        self,
        coop: Coop,
        signal_id: int | cutlass.Integer,
        *,
        bits: int | cutlass.Integer = 64,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
    ) -> None:
        """Wait for the signal to reach its shadow without changing the shadow.

        Collective over ``coop``: a single thread polls until the low ``bits``
        bits of the signal are at or beyond the shadow (rolling comparison),
        then all threads return. On an aborted communicator the wait ends early.
        There is no timeout form.

        Args:
            coop: The cooperative group that waits.
            signal_id: Index of the signal in this view's context on this rank.
            bits: Comparison width in bits, in ``[1, 64]``.
            order: Memory order of the polling loads.

        Raises:
            TypeError: If ``bits`` is not an integer.
            ValueError: If ``bits`` is a Python integer outside ``[1, 64]``.
        """
        _validate_bit_width(bits, 64)
        _ir._nccl_ir_gin_wait_signal_meet_shadow(
            self._ptr,
            coop._to_ptr(),
            _ir._NcclGinSignalT(signal_id),
            cutlass.Int32(bits),
            _ir._CudaMemoryOrder(order),
        )

    def wait_signal_follow_shadow(
        self,
        coop: Coop,
        signal_id: int | cutlass.Integer,
        *,
        least_delta: int | cutlass.Integer = 1,
        bits: int | cutlass.Integer = 64,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
    ) -> GinSignalFollowResult:
        """Wait for progress and advance the shadow; return its old value and
        delta.

        Collective over ``coop``: a single thread waits until the signal exceeds
        the shadow by at least ``least_delta`` (rolling comparison on ``bits``
        bits), stores the observed value as the new shadow, and broadcasts the
        result to every thread of the Coop. On an aborted communicator the wait
        ends early. There is no timeout form.

        Args:
            coop: The cooperative group that waits.
            signal_id: Index of the signal in this view's context on this rank.
            least_delta: Minimum progress beyond the shadow to wait for.
            bits: Comparison width in bits, in ``[1, 64]``.
            order: Memory order of the polling loads.

        Returns:
            A :py:class:`GinSignalFollowResult` with the shadow value before the
            call (``before``) and the observed progress (``delta``), both masked
            to ``bits``. Every thread of the Coop receives the same values.

        Raises:
            TypeError: If ``bits`` is not an integer.
            ValueError: If ``bits`` is a Python integer outside ``[1, 64]``.
        """
        _validate_bit_width(bits, 64)
        before = cutlass.Array(cutlass.Uint64, 1)
        delta = cutlass.Array(cutlass.Uint64, 1)
        _ir._nccl_ir_gin_wait_signal_follow_shadow(
            self._ptr,
            coop._to_ptr(),
            _ir._NcclGinSignalT(signal_id),
            cutlass.Uint64(least_delta),
            before.data_ptr(),
            delta.data_ptr(),
            cutlass.Int32(bits),
            _ir._CudaMemoryOrder(order),
        )
        return GinSignalFollowResult(before[0], delta[0])

    def signal_shadow_pointer(self, signal_id: int | cutlass.Integer) -> cute.Pointer:
        """Return a Uint64 pointer to the user-managed signal shadow.

        Args:
            signal_id: Index of the signal in this view's context on this rank.

        Returns:
            A ``cute.Pointer`` to the signal's ``cutlass.Uint64`` shadow. Writes
            through it change the shadow directly.
        """
        ptr = _ir._nccl_ir_gin_get_signal_shadow_ptr(self._ptr, _ir._NcclGinSignalT(signal_id))
        return cute.make_ptr(cutlass.Uint64, ptr)

    def reset_signal(self, signal_id: int | cutlass.Integer) -> None:
        """Clear the signal and shadow; no outstanding operation may update
        either.

        Sets the signal and its shadow to zero. It must not race with concurrent
        updates to the signal, including remote actions in flight. Resetting
        also allows switching a signal between increment and add operations.

        Args:
            signal_id: Index of the signal in this view's context on this rank.
        """
        _ir._nccl_ir_gin_reset_signal(self._ptr, _ir._NcclGinSignalT(signal_id))

    def read_counter(
        self,
        counter_id: int | cutlass.Integer,
        *,
        bits: int | cutlass.Integer = 56,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
    ) -> cutlass.Uint64:
        """Read a local completion counter masked to ``bits`` in [1, 56].

        Args:
            counter_id: Index of the counter in this view's context on this
                rank.
            bits: Width in bits of the returned value, in ``[1, 56]``.
            order: Memory order of the load.

        Returns:
            The low ``bits`` bits of the counter, as ``cutlass.Uint64``.

        Raises:
            TypeError: If ``bits`` is not an integer.
            ValueError: If ``bits`` is a Python integer outside ``[1, 56]``.
        """
        _validate_bit_width(bits, 56)
        return cutlass.Uint64(
            _ir._nccl_ir_gin_read_counter(
                self._ptr,
                _ir._NcclGinCounterT(counter_id),
                cutlass.Int32(bits),
                _ir._CudaMemoryOrder(order),
            )
        )

    @overload
    def wait_counter(
        self,
        coop: Coop,
        counter_id: int | cutlass.Integer,
        *,
        least: int | cutlass.Integer,
        bits: int | cutlass.Integer = 56,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        timeout_cycles: None = None,
    ) -> None: ...

    @overload
    def wait_counter(
        self,
        coop: Coop,
        counter_id: int | cutlass.Integer,
        *,
        least: int | cutlass.Integer,
        bits: int | cutlass.Integer = 56,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        timeout_cycles: int | cutlass.Integer,
    ) -> cutlass.Int32: ...
    def wait_counter(
        self,
        coop: Coop,
        counter_id: int | cutlass.Integer,
        *,
        least: int | cutlass.Integer,
        bits: int | cutlass.Integer = 56,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        timeout_cycles: int | cutlass.Integer | None = None,
    ) -> cutlass.Int32 | None:
        """Wait until a local counter reaches ``least``; optionally bound the
        wait with a timeout.

        Counters are incremented by :py:class:`GinCounterInc` when a put has
        consumed its source, so reaching the expected value means those sources
        may be reused. This is collective over ``coop``: every thread calls it,
        a single thread polls, and all threads return after the condition holds.
        On an aborted communicator the wait ends early without the condition
        holding.

        Without ``timeout_cycles`` the call waits indefinitely (until the
        condition or an abort) and returns ``None``. With ``timeout_cycles`` the
        wait gives up after that many GPU clock cycles and returns an NCCL
        status instead.

        Args:
            coop: The cooperative group that waits.
            counter_id: Index of the counter in this view's context on this
                rank.
            least: Value the counter must reach (compared modulo ``2**bits``);
                keep the distance to the actual value below ``2**(bits-1)``.
            bits: Comparison width in bits, in ``[1, 56]``.
            order: Memory order of the polling loads.
            timeout_cycles: If given, maximum wait in GPU clock cycles
                (``clock64``). If omitted, wait without a timeout.

        Returns:
            ``None`` without ``timeout_cycles``. With ``timeout_cycles``, a
            ``cutlass.Int32`` holding an ``ncclResult_t``: ``0``
            (``ncclSuccess``) if the condition was met (or the communicator was
            aborted), or ``8`` (``ncclTimeout``) if the time expired. Only the
            Coop thread with ``thread_rank`` 0 receives the real status; all
            other threads of the Coop receive ``0``. Compare with an integer,
            e.g. ``status != 0``. A timeout does not cancel anything.

        Raises:
            TypeError: If ``bits`` is not an integer.
            ValueError: If ``bits`` is a Python integer outside ``[1, 56]``.
        """
        _validate_bit_width(bits, 56)
        args = (
            self._ptr,
            coop._to_ptr(),
            _ir._NcclGinCounterT(counter_id),
            cutlass.Uint64(least),
            cutlass.Int32(bits),
            _ir._CudaMemoryOrder(order),
        )
        if timeout_cycles is None:
            _ir._nccl_ir_gin_wait_counter(*args)
            return None
        return cutlass.Int32(
            _ir._nccl_ir_gin_wait_counter_timeout(*args, cutlass.Uint64(timeout_cycles))
        )

    def reset_counter(self, counter_id: int | cutlass.Integer) -> None:
        """Clear a counter when no outstanding operation can update it.

        Sets the counter to zero. It must not race with concurrent updates to
        the counter.

        Args:
            counter_id: Index of the counter in this view's context on this
                rank.
        """
        _ir._nccl_ir_gin_reset_counter(self._ptr, _ir._NcclGinCounterT(counter_id))

    @overload
    def flush(
        self,
        coop: Coop,
        *,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        descriptor: GinDescriptorSmem | None = None,
        timeout_cycles: None = None,
    ) -> None: ...

    @overload
    def flush(
        self,
        coop: Coop,
        *,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        descriptor: GinDescriptorSmem | None = None,
        timeout_cycles: int | cutlass.Integer,
    ) -> cutlass.Int32: ...
    def flush(
        self,
        coop: Coop,
        *,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        descriptor: GinDescriptorSmem | None = None,
        timeout_cycles: int | cutlass.Integer | None = None,
    ) -> cutlass.Int32 | None:
        """Complete the Coop's prior work on this context, with an optional
        timeout.

        Completion allows source reuse for puts and local consumption of gets.
        It does not establish remote settlement of puts or fence other contexts.

        Blocks until all transfers previously submitted on this context by
        threads of ``coop`` are locally complete: source buffers of puts are
        safe to reuse, and data fetched by gets is visible to this rank. To
        learn that put data has settled on the target, use a signal
        (``remote_action``) observed there. This is collective over ``coop``:
        every thread calls it. On an aborted communicator the call returns
        without the work having completed.

        Without ``timeout_cycles`` the call waits indefinitely (until completion
        or an abort) and returns ``None``. With ``timeout_cycles`` it gives up
        after that many GPU clock cycles and returns an NCCL status instead.

        Args:
            coop: The cooperative group whose submitted work is flushed.
            order: Memory order applied on completion.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            timeout_cycles: If given, maximum wait in GPU clock cycles
                (``clock64``). If omitted, wait without a timeout.

        Returns:
            ``None`` without ``timeout_cycles``. With ``timeout_cycles``, a
            ``cutlass.Int32`` holding an ``ncclResult_t``: ``0``
            (``ncclSuccess``) on completion (or abort), or ``8``
            (``ncclTimeout``) if the time expired. Unlike the signal and counter
            waits, a flush status is not guaranteed to be confined to
            ``thread_rank`` 0: on some backends the peers are divided among the
            Coop's threads and each thread returns its own status, so threads
            may disagree. Treat a nonzero status on any thread as a timeout and
            coordinate across the Coop (for example with a vote) before acting
            on it. Compare with an integer, e.g. ``status != 0``. A timeout does
            not cancel anything.

        Raises:
            TypeError: If ``descriptor`` is not a :py:class:`GinDescriptorSmem`
                or ``None``.
        """
        descriptor_args = _descriptor_to_ir_args(descriptor)
        args = (self._ptr, coop._to_ptr(), _ir._CudaMemoryOrder(order), *descriptor_args)
        if timeout_cycles is None:
            _ir._nccl_ir_gin_flush(*args)
            return None
        return cutlass.Int32(_ir._nccl_ir_gin_flush_timeout(*args, cutlass.Uint64(timeout_cycles)))

    def flush_async(
        self,
        coop: Coop,
        team: Team,
        peer: int | cutlass.Integer,
        *,
        descriptor: GinDescriptorSmem | None = None,
        optimization_flags: GinOptFlag = GinOptFlag.DEFAULT,
    ) -> GinRequest:
        """Capture prior work to a peer; wait before reusing resources.

        Requires backend request support. The current EFA_GDA backend does not
        implement requests; use blocking flush on that backend.

        Starts a non-blocking flush of the work submitted to one peer and
        returns immediately with a request. Pass the request to :py:meth:`wait`,
        with this :py:class:`Gin` and the same ``coop``, to learn when the flush
        has completed; only then are the source buffers covered by the flush
        safe to reuse. This is collective over ``coop``.

        Args:
            coop: The cooperative group that issues the call.
            team: The team in which ``peer`` is a rank.
            peer: Rank within ``team`` whose outstanding work is captured.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            optimization_flags: Combination of :py:class:`GinOptFlag`.

        Returns:
            A :py:class:`GinRequest` to pass to :py:meth:`wait`.

        Raises:
            TypeError: If ``descriptor`` is not a :py:class:`GinDescriptorSmem`
                or ``None``.
        """
        request_ptr = _ir._NcclGinRequestT._allocate()
        descriptor_args = _descriptor_to_ir_args(descriptor)
        _ir._nccl_ir_gin_flush_async(
            self._ptr,
            team._to_ptr(),
            cutlass.Uint32(peer),
            request_ptr,
            coop._to_ptr(),
            cutlass.Uint32(optimization_flags),
            *descriptor_args,
        )
        return GinRequest._from_ptr(request_ptr)

    @overload
    def wait(
        self,
        coop: Coop,
        request: GinRequest,
        *,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        descriptor: GinDescriptorSmem | None = None,
        timeout_cycles: None = None,
    ) -> None: ...

    @overload
    def wait(
        self,
        coop: Coop,
        request: GinRequest,
        *,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        descriptor: GinDescriptorSmem | None = None,
        timeout_cycles: int | cutlass.Integer,
    ) -> cutlass.Int32: ...
    def wait(
        self,
        coop: Coop,
        request: GinRequest,
        *,
        order: MemoryOrder = MemoryOrder.ACQUIRE,
        descriptor: GinDescriptorSmem | None = None,
        timeout_cycles: int | cutlass.Integer | None = None,
    ) -> cutlass.Int32 | None:
        """Complete a request using its original Gin and Coop.

        A timeout does not cancel the request. See :py:meth:`flush_async` for
        backend support.

        Blocks until the flush captured by ``request`` has completed, with the
        same guarantees as :py:meth:`flush` for the covered work. This is
        collective over ``coop``: every thread calls it and a single thread
        waits. On an aborted communicator the call returns early.

        Without ``timeout_cycles`` the call waits indefinitely (until completion
        or an abort) and returns ``None``. With ``timeout_cycles`` it gives up
        after that many GPU clock cycles and returns an NCCL status instead.

        Args:
            coop: The Coop that created ``request`` with :py:meth:`flush_async`.
            request: The request returned by :py:meth:`flush_async` on this
                :py:class:`Gin`.
            order: Memory order applied on completion.
            descriptor: Optional shared-memory descriptor storage; see
                :py:class:`GinDescriptorSmem`.
            timeout_cycles: If given, maximum wait in GPU clock cycles
                (``clock64``). If omitted, wait without a timeout.

        Returns:
            ``None`` without ``timeout_cycles``. With ``timeout_cycles``, a
            ``cutlass.Int32`` holding an ``ncclResult_t``: ``0``
            (``ncclSuccess``) on completion (or abort), or ``8``
            (``ncclTimeout``) if the time expired. Only the Coop thread with
            ``thread_rank`` 0 receives the real status; all other threads of the
            Coop receive ``0``. Compare with an integer, e.g. ``status != 0``. A
            timeout does not cancel the request.

        Raises:
            TypeError: If ``request`` is not a :py:class:`GinRequest` or
                ``descriptor`` has the wrong type.
        """
        if not isinstance(request, GinRequest):
            raise TypeError("request must be a GinRequest")
        descriptor_args = _descriptor_to_ir_args(descriptor)
        args = (
            self._ptr,
            request._to_ptr(),
            coop._to_ptr(),
            *descriptor_args,
            _ir._CudaMemoryOrder(order),
        )
        if timeout_cycles is None:
            _ir._nccl_ir_gin_wait(*args)
            return None
        return cutlass.Int32(_ir._nccl_ir_gin_wait_timeout(*args, cutlass.Uint64(timeout_cycles)))
