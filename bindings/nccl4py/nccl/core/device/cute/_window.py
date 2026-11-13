# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Opaque CuTeDSL view over NCCL registered windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cutlass
from cutlass import cute
from cutlass.cutlass_dsl import ir

from nccl.core.resources import RegisteredWindowHandle

from . import _nccl_device_ir as _ir
from ._handles import MultimemHandle
from ._team import Team
from ._types import CftLeInfo

if TYPE_CHECKING:
    from ._comm import DevComm

__all__ = ["SymmetricPointer", "Window"]


class Window:
    """CuTeDSL view over an NCCL :c:type:`ncclWindow_t` handle.

    It views a :py:class:`~nccl.core.RegisteredWindowHandle`, which the host
    creates with :py:meth:`nccl.core.Communicator.register_window`, and
    translates offsets in the window into local, peer, and multimem addresses.
    The view does not own the registration.

    Address-query offsets are in bytes. Callers ensure dtype alignment and
    that accesses remain within the registered range. The registration and
    underlying allocation must remain valid until GPU work completes.

    Args:
        resource: Registered window resource.

    Raises:
        TypeError: If ``resource`` is not a
            :py:class:`~nccl.core.RegisteredWindowHandle`.

    See Also:
        :ref:`device_api_memory`
    """

    def __init__(self, resource: RegisteredWindowHandle) -> None:
        if not isinstance(resource, RegisteredWindowHandle):
            raise TypeError(
                f"Window expects an nccl.core.RegisteredWindowHandle, got {type(resource).__name__}"
            )
        self._resource = resource
        self._value = None

    def __c_pointers__(self) -> list[int]:
        if self._resource is None:
            raise cutlass.DSLRuntimeError(
                "Window.__c_pointers__ is only available on a host-mode Window"
            )
        if not self._resource.is_valid:
            raise RuntimeError("RegisteredWindowHandle does not reference an active NCCL window")
        return [self._resource._window.handle_ptr]

    @staticmethod
    def __get_mlir_types__() -> list[ir.Type]:
        return [_ir._NcclWindowT.mlir_type()]

    def __extract_mlir_values__(self) -> list[ir.Value] | None:
        if self._value is None:
            return None
        return [self._value]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> Window:
        obj = object.__new__(type(self))
        obj._resource = None
        obj._value = values[0]
        return obj

    def _to_ptr(self) -> ir.Value:
        if self._value is None:
            raise cutlass.DSLRuntimeError("Window device handle is only available inside JIT")
        return self._value

    def local_pointer(
        self,
        dtype: type[cutlass.Numeric],
        byte_offset: int | cutlass.Integer = 0,
    ) -> cute.Pointer:
        """Return a typed pointer into the calling rank's registered buffer.

        Args:
            dtype: Element type of the returned pointer.
            byte_offset: Offset from the start of the registered buffer, in
                bytes.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at ``byte_offset``.
        """
        ptr = _ir._nccl_ir_get_local_pointer(self._to_ptr(), _ir._SizeT(byte_offset))
        return cute.make_ptr(dtype, ptr)

    def lsa_pointer(
        self,
        dtype: type[cutlass.Numeric],
        peer: int | cutlass.Integer,
        byte_offset: int | cutlass.Integer = 0,
    ) -> cute.Pointer:
        """Return a typed pointer into an LSA-team peer's registered buffer.

        Args:
            dtype: Element type of the returned pointer.
            peer: Rank of the peer within the local LSA team, in
                ``[0, lsa_size)``. The range is not checked.
            byte_offset: Offset from the start of the registered buffer, in
                bytes.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at ``byte_offset`` in
            ``peer``'s buffer.
        """
        ptr = _ir._nccl_ir_get_lsa_pointer(
            self._to_ptr(), _ir._SizeT(byte_offset), cutlass.Int32(peer)
        )
        return cute.make_ptr(dtype, ptr)

    def peer_pointer(
        self,
        dtype: type[cutlass.Numeric],
        peer: int | cutlass.Integer,
        byte_offset: int | cutlass.Integer = 0,
        *,
        team: Team | None = None,
    ) -> cute.Pointer:
        """Return a typed pointer into a peer's registered buffer, by world rank
        or team rank.

        The peer must belong to the window's accessible LSA domain. An
        unsupported peer can produce an invalid, non-null address.

        Args:
            dtype: Element type of the returned pointer.
            peer: World rank if ``team`` is ``None``; otherwise a rank within
                ``team``.
            byte_offset: Offset from the start of the registered buffer, in
                bytes.
            team: Team that ``peer`` is expressed in; it must contain the
                calling rank. If ``None``, ``peer`` is a world rank.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at ``byte_offset`` in the
            peer's buffer.
        """
        if team is None:
            ptr = _ir._nccl_ir_get_peer_pointer(
                self._to_ptr(), _ir._SizeT(byte_offset), cutlass.Int32(peer)
            )
        else:
            ptr = _ir._nccl_ir_get_peer_pointer_team(
                self._to_ptr(),
                _ir._SizeT(byte_offset),
                team._to_ptr(),
                cutlass.Int32(peer),
            )
        return cute.make_ptr(dtype, ptr)

    def multimem_pointer(
        self,
        dtype: type[cutlass.Numeric],
        mm_handle: MultimemHandle,
        byte_offset: int | cutlass.Integer = 0,
    ) -> cute.Pointer:
        """Return a typed multicast pointer using the supplied mapping.

        The mapping must cover this window. Multimem requires supported
        topology and memory; it is not a fallback for peer addressing.

        Args:
            dtype: Element type of the returned pointer.
            mm_handle: Multimem handle covering this window, from
                :py:meth:`nccl.core.DevCommResource.multimem_handle`. For the
                communicator's built-in LSA mapping, use
                :py:meth:`lsa_multimem_pointer` instead.
            byte_offset: Offset from the start of the registered buffer, in
                bytes.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the multicast address of
            ``byte_offset``.
        """
        ptr = _ir._nccl_ir_get_multimem_pointer(
            self._to_ptr(), _ir._SizeT(byte_offset), mm_handle._to_ptr()
        )
        return cute.make_ptr(dtype, ptr)

    def lsa_multimem_pointer(
        self,
        dtype: type[cutlass.Numeric],
        dev_comm: DevComm,
        byte_offset: int | cutlass.Integer = 0,
    ) -> cute.Pointer:
        """Return a typed multicast pointer using the communicator's LSA
        multimem mapping.

        Args:
            dtype: Element type of the returned pointer.
            dev_comm: Device communicator whose LSA multimem mapping is used.
            byte_offset: Offset from the start of the registered buffer, in
                bytes.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the multicast address of
            ``byte_offset``.
        """
        ptr = _ir._nccl_ir_get_lsa_multimem_pointer(
            self._to_ptr(), _ir._SizeT(byte_offset), dev_comm._to_ptr(at_entry=True)
        )
        return cute.make_ptr(dtype, ptr)

    def cft_le_info(
        self,
        byte_offset: int | cutlass.Integer,
        peer_cft: int | cutlass.Integer,
        cft_team: Team,
        dev_comm: DevComm,
    ) -> CftLeInfo:
        """Resolve a byte offset and a rank within ``cft_team`` to a CFT logical
        endpoint.

        Requires a device communicator created with ``cft_caps`` including
        :py:attr:`~nccl.core.NcclCftCap.CFT`.

        Args:
            byte_offset: Offset from the start of the window, in bytes.
            peer_cft: Rank of the peer within ``cft_team``.
            cft_team: CFT team that ``peer_cft`` is expressed in, such as
                :py:meth:`DevComm.team_cft`.
            dev_comm: The device communicator.

        Returns:
            The logical endpoint as a :py:class:`CftLeInfo`; its ``le_offset``
            is in bytes.
        """
        le_id = cutlass.Array(_ir._NcclCftLeId, 1)
        le_offset = cutlass.Array(_ir._SizeT, 1)
        _ir._nccl_ir_get_cft_le_info(
            self._to_ptr(),
            _ir._SizeT(byte_offset),
            cutlass.Int32(peer_cft),
            cft_team._to_ptr(),
            dev_comm._to_ptr(at_entry=True),
            le_id.data_ptr(),
            le_offset.data_ptr(),
        )
        return CftLeInfo(le_id[0], le_offset[0])

    def peer_le_info(
        self,
        byte_offset: int | cutlass.Integer,
        peer: int | cutlass.Integer,
        dev_comm: DevComm,
    ) -> CftLeInfo:
        """Resolve a byte offset and a world rank to a CFT logical endpoint.

        Requires a device communicator created with ``cft_caps`` including
        :py:attr:`~nccl.core.NcclCftCap.CFT`.

        ``peer`` must belong to the flat CFT team. Membership is not checked; a
        peer outside the team yields an invalid logical endpoint.

        Args:
            byte_offset: Offset from the start of the window, in bytes.
            peer: World rank of the peer.
            dev_comm: The device communicator.

        Returns:
            The logical endpoint as a :py:class:`CftLeInfo`; its ``le_offset``
            is in bytes.
        """
        le_id = cutlass.Array(_ir._NcclCftLeId, 1)
        le_offset = cutlass.Array(_ir._SizeT, 1)
        _ir._nccl_ir_get_peer_le_info(
            self._to_ptr(),
            _ir._SizeT(byte_offset),
            cutlass.Int32(peer),
            dev_comm._to_ptr(at_entry=True),
            le_id.data_ptr(),
            le_offset.data_ptr(),
        )
        return CftLeInfo(le_id[0], le_offset[0])

    def multimem_le_info(
        self,
        byte_offset: int | cutlass.Integer,
        dev_comm: DevComm,
    ) -> CftLeInfo:
        """Resolve a byte offset to its multicast CFT logical endpoint.

        Requires a device communicator created with ``cft_caps`` including
        :py:attr:`~nccl.core.NcclCftCap.MULTIMEM`.

        Args:
            byte_offset: Offset from the start of the window, in bytes.
            dev_comm: The device communicator.

        Returns:
            The logical endpoint as a :py:class:`CftLeInfo`; its ``le_offset``
            is in bytes.
        """
        le_id = cutlass.Array(_ir._NcclCftLeId, 1)
        le_offset = cutlass.Array(_ir._SizeT, 1)
        _ir._nccl_ir_get_multimem_le_info(
            self._to_ptr(),
            _ir._SizeT(byte_offset),
            dev_comm._to_ptr(at_entry=True),
            le_id.data_ptr(),
            le_offset.data_ptr(),
        )
        return CftLeInfo(le_id[0], le_offset[0])

    def tensor(
        self,
        dtype: type[cutlass.Numeric],
        layout: cute.Layout | cute.ComposedLayout,
        byte_offset: int | cutlass.Integer = 0,
    ) -> cute.Tensor:
        """Create a local, non-owning tensor view without copying data.

        The caller ensures the layout's accesses are aligned and within the
        registered range. The layout defines tensor indexing; it does not make
        the underlying memory contiguous. Operations that take a pointer and
        element count access a contiguous range and do not apply this tensor's
        layout.

        Args:
            dtype: Element type of the tensor.
            layout: Layout of the view, in elements of ``dtype``.
            byte_offset: Offset of the tensor's first element from the start of
                the registered buffer, in bytes.

        Returns:
            A ``cute.Tensor`` over the calling rank's registered buffer.
        """
        return cute.make_tensor(self.local_pointer(dtype, byte_offset), layout)


@dataclass(frozen=True, eq=False)
class SymmetricPointer:
    """A typed pointer into a registered window, given as a byte offset that
    is the same on every rank.

    Construction takes ``byte_offset`` in bytes; ``+`` and ``-`` take element
    counts and return new values. Accessors select the
    team or peer without changing this descriptor or owning the underlying
    registration. Element arithmetic on sub-byte data requires a packed dtype
    with whole-byte storage. The dtype must remain unchanged when a value
    crosses dynamic control flow.

    See Also:
        :cpp:class:`ncclSymPtr`, :ref:`device_api_memory`
    """

    window: Window
    """Registered window addressed by this pointer."""

    dtype: cutlass.Constexpr[type[cutlass.Numeric]]
    """Element type; a compile-time constant."""

    byte_offset: int | cutlass.Integer = 0
    """Byte offset from the start of the registered buffer. Defaults to ``0``."""

    # CuTeDSL's dataclass path mistakes Numeric dtype classes for dynamic values.
    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [self.window._to_ptr(), cutlass.Uint64(self.byte_offset).ir_value()]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> SymmetricPointer:
        return type(self)(
            self.window.__new_from_mlir_values__(values[:1]), self.dtype, cutlass.Uint64(values[1])
        )

    @property
    def element_size(self) -> int:
        """The number of bytes occupied by one dtype element.

        Raises:
            ValueError: If ``dtype`` is a sub-byte type without whole-byte
                storage.
        """
        if self.dtype is not cutlass.Boolean and self.dtype.width % 8:
            raise ValueError("Sub-byte elements have no whole-byte size; use a packed dtype")
        return self.dtype.bytes

    def __add__(self, count: int | cutlass.Integer) -> SymmetricPointer:
        """Advance by ``count`` elements.

        Args:
            count: Number of elements (not bytes) to advance; may be negative.

        Returns:
            A new :py:class:`SymmetricPointer` whose ``byte_offset`` grew by
            ``count * element_size``.
        """
        # Widen signed counts before applying size_t wraparound in IR.
        delta = cutlass.Int64(count).ir_value() * self.element_size
        byte_offset = cutlass.Uint64(self.byte_offset).ir_value() + delta
        return type(self)(self.window, self.dtype, cutlass.Uint64(byte_offset))

    def __sub__(self, count: int | cutlass.Integer) -> SymmetricPointer:
        """Move back by ``count`` elements.

        Args:
            count: Number of elements (not bytes) to move back; may be negative.

        Returns:
            A new :py:class:`SymmetricPointer` whose ``byte_offset`` shrank by
            ``count * element_size``.
        """
        delta = cutlass.Int64(count).ir_value() * self.element_size
        byte_offset = cutlass.Uint64(self.byte_offset).ir_value() - delta
        return type(self)(self.window, self.dtype, cutlass.Uint64(byte_offset))

    def local_pointer(self) -> cute.Pointer:
        """Return the typed pointer into the calling rank's registered buffer.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at ``byte_offset``; see
            :py:meth:`Window.local_pointer`.
        """
        return self.window.local_pointer(self.dtype, self.byte_offset)

    def lsa_pointer(self, peer: int | cutlass.Integer) -> cute.Pointer:
        """Return the typed pointer into an LSA-team peer's registered buffer.

        Args:
            peer: Rank of the peer within the local LSA team.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at ``byte_offset``; see
            :py:meth:`Window.lsa_pointer`.
        """
        return self.window.lsa_pointer(self.dtype, peer, self.byte_offset)

    def peer_pointer(
        self,
        peer: int | cutlass.Integer,
        *,
        team: Team | None = None,
    ) -> cute.Pointer:
        """Return the typed pointer into a peer's registered buffer, by world
        rank or team rank.

        Args:
            peer: World rank if ``team`` is ``None``; otherwise a rank within
                ``team``.
            team: Team that ``peer`` is expressed in; it must contain the
                calling rank. If ``None``, ``peer`` is a world rank.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at ``byte_offset``; see
            :py:meth:`Window.peer_pointer`.
        """
        return self.window.peer_pointer(self.dtype, peer, self.byte_offset, team=team)

    def multimem_pointer(self, mm_handle: MultimemHandle) -> cute.Pointer:
        """Return the typed multicast pointer using the supplied mapping.

        Args:
            mm_handle: Multimem handle covering the window.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements; see
            :py:meth:`Window.multimem_pointer`.
        """
        return self.window.multimem_pointer(self.dtype, mm_handle, self.byte_offset)

    def lsa_multimem_pointer(self, dev_comm: DevComm) -> cute.Pointer:
        """Return the typed multicast pointer using the communicator's LSA
        multimem mapping.

        Args:
            dev_comm: Device communicator whose LSA multimem mapping is used.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements; see
            :py:meth:`Window.lsa_multimem_pointer`.
        """
        return self.window.lsa_multimem_pointer(self.dtype, dev_comm, self.byte_offset)

    def tensor(self, layout: cute.Layout | cute.ComposedLayout) -> cute.Tensor:
        """Create a non-owning tensor view of the calling rank's buffer at
        ``byte_offset``.

        Args:
            layout: Layout of the view, in elements of ``dtype``.

        Returns:
            A ``cute.Tensor``; see :py:meth:`Window.tensor`.
        """
        return self.window.tensor(self.dtype, layout, self.byte_offset)
