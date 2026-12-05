# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Opaque CuTeDSL view over a host-initialized device communicator."""

from enum import IntEnum
from typing import Self

import cutlass
from cutlass import cute
from cutlass.cutlass_dsl import ir

from nccl.core.resources import DevCommResource

from . import _nccl_device_ir as _ir
from ._gin import Gin, GinAllContexts, GinBackendMask, GinResourceSharingMode
from ._handles import MultimemHandle
from ._team import Team
from ._types import CftLeInfo

__all__ = [
    "CftTeamMode",
    "DevComm",
]


class CftTeamMode(IntEnum):
    """Team layout selected by :py:meth:`DevComm.team_cft`.

    Mirrors :c:type:`ncclCftTeamMode_t`.

    See Also:
        :cpp:func:`ncclTeamCft`
    """

    FLAT = _ir._NCCL_CFT_TEAM_FLAT
    """Every rank in the CFT unicast group, with stride 1."""
    HIER_MULTIMEM = _ir._NCCL_CFT_TEAM_HIER_MULTIMEM
    """Same index across multicast CFT groups; stride is the multimem group
    size."""
    HIER_LSA = _ir._NCCL_CFT_TEAM_HIER_LSA
    """Same index across LSA groups; stride is the LSA team size."""


class DevComm:
    """CuTeDSL view over a host-owned device communicator.

    It views a :py:class:`~nccl.core.DevCommResource`, which the host creates
    with :py:meth:`nccl.core.Communicator.create_dev_comm`, and gives kernels
    the communicator's ranks, teams, GIN contexts, and resource buffers.
    The view does not own the communicator: keep the resource open until all
    device work using it has completed. Its queries and the objects it creates
    (teams, GIN views, pointers) are only valid inside the device function that
    creates them.

    Args:
        resource: The host :py:class:`~nccl.core.DevCommResource` to view.

    Raises:
        TypeError: If ``resource`` is not a
            :py:class:`~nccl.core.DevCommResource`.

    See Also:
        :c:type:`ncclDevComm`, :ref:`devapi_teams`,
        :ref:`device_api_resource_buffer`, :ref:`device_api_gin`
    """

    def __init__(self, resource: DevCommResource) -> None:
        if not isinstance(resource, DevCommResource):
            raise TypeError(
                f"DevComm expects an nccl.core.DevCommResource, got {type(resource).__name__}"
            )
        self._resource = resource
        self._value = None

    def __c_pointers__(self) -> list[int]:
        if self._resource is None:
            raise cutlass.DSLRuntimeError(
                "DevComm.__c_pointers__ is only available on a host-mode DevComm"
            )
        return [self._resource.ptr]

    @staticmethod
    def __get_mlir_types__() -> list[ir.Type]:
        return _ir._NcclIrDevComm.__get_mlir_types__()

    def __extract_mlir_values__(self) -> list[ir.Value] | None:
        if self._value is None:
            return None
        return self._value.__extract_mlir_values__()

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> Self:
        obj = object.__new__(type(self))
        obj._resource = None
        obj._value = _ir._NcclIrDevComm(values[0])
        return obj

    def _to_ptr(self, *, at_entry: bool = False) -> ir.Value:
        """Materialize storage, optionally at entry for calls that do not retain
        it."""
        if self._value is None:
            raise cutlass.DSLRuntimeError("DevComm device storage is only available inside JIT")
        ptr = _ir._NcclIrDevComm._allocate(at_entry=at_entry)
        self._value._store(ptr)
        return ptr

    @property
    def rank(self) -> cutlass.Int32:
        """The calling rank's index in the world team."""
        return cutlass.Int32(_ir._nccl_ir_dev_comm_rank(self._to_ptr(at_entry=True)))

    @property
    def n_ranks(self) -> cutlass.Int32:
        """The number of ranks in the communicator."""
        return cutlass.Int32(_ir._nccl_ir_dev_comm_n_ranks(self._to_ptr(at_entry=True)))

    @property
    def lsa_rank(self) -> cutlass.Int32:
        """The calling rank's index within its local LSA team."""
        return cutlass.Int32(_ir._nccl_ir_dev_comm_lsa_rank(self._to_ptr(at_entry=True)))

    @property
    def lsa_size(self) -> cutlass.Int32:
        """The number of ranks in the local LSA team."""
        return cutlass.Int32(_ir._nccl_ir_dev_comm_lsa_size(self._to_ptr(at_entry=True)))

    @property
    def gin_context_count(self) -> cutlass.Uint32:
        """The number of GIN contexts created during host setup."""
        return cutlass.Uint32(_ir._nccl_ir_dev_comm_gin_context_count(self._to_ptr(at_entry=True)))

    @property
    def team_world(self) -> Team:
        """The team containing every rank in the communicator."""
        out_team_ptr = _ir._NcclTeam._allocate(at_entry=True)
        _ir._nccl_ir_team_world(self._to_ptr(at_entry=True), out_team_ptr)
        return Team._from_ptr(out_team_ptr)

    @property
    def team_lsa(self) -> Team:
        """The local load/store-accessible team."""
        out_team_ptr = _ir._NcclTeam._allocate(at_entry=True)
        _ir._nccl_ir_team_lsa(self._to_ptr(at_entry=True), out_team_ptr)
        return Team._from_ptr(out_team_ptr)

    @property
    def team_rail(self) -> Team:
        """The team of corresponding ranks across LSA teams."""
        out_team_ptr = _ir._NcclTeam._allocate(at_entry=True)
        _ir._nccl_ir_team_rail(self._to_ptr(at_entry=True), out_team_ptr)
        return Team._from_ptr(out_team_ptr)

    def team_cft(
        self,
        mode: CftTeamMode = CftTeamMode.FLAT,
    ) -> Team:
        """Return the CFT team of the calling rank, in the requested layout.

        Args:
            mode: Team layout. Defaults to :py:attr:`CftTeamMode.FLAT`.

        Returns:
            The :py:class:`Team` for ``mode``. A value of ``mode`` outside
            :py:class:`CftTeamMode` yields an empty team (all fields zero).
        """
        out_team_ptr = _ir._NcclTeam._allocate(at_entry=True)
        _ir._nccl_ir_team_cft(
            self._to_ptr(at_entry=True), out_team_ptr, _ir._NcclCftTeamModeT(mode)
        )
        return Team._from_ptr(out_team_ptr)

    @property
    def team_cft_multimem(self) -> Team:
        """The CFT multimem team, containing every rank in the calling rank's
        CFT multicast group."""
        out_team_ptr = _ir._NcclTeam._allocate(at_entry=True)
        _ir._nccl_ir_team_cft_multimem(self._to_ptr(at_entry=True), out_team_ptr)
        return Team._from_ptr(out_team_ptr)

    def team_rank_to_world(
        self,
        team: Team,
        rank: int | cutlass.Integer,
    ) -> cutlass.Int32:
        """Translate ``rank`` within ``team`` to its world rank.

        ``team`` must be a team that contains the calling rank; the result is
        computed from the calling rank's position in ``team`` and ``team``'s
        stride.

        Args:
            team: Team the rank is expressed in.
            rank: Rank within ``team``.

        Returns:
            The corresponding rank in the world team.
        """
        return cutlass.Int32(
            _ir._nccl_ir_team_rank_to_world(
                self._to_ptr(at_entry=True), team._to_ptr(), cutlass.Int32(rank)
            )
        )

    def team_rank_to_lsa(
        self,
        team: Team,
        rank: int | cutlass.Integer,
    ) -> cutlass.Int32:
        """Translate ``rank`` within ``team`` to its LSA rank.

        ``rank`` must identify a member of this communicator's local LSA team.
        Membership is not checked; a rank outside the local LSA team produces
        an out-of-range result.

        Args:
            team: Team the rank is expressed in; it must contain the calling
                rank.
            rank: Rank within ``team``.

        Returns:
            The corresponding rank in the local LSA team.
        """
        return cutlass.Int32(
            _ir._nccl_ir_team_rank_to_lsa(
                self._to_ptr(at_entry=True), team._to_ptr(), cutlass.Int32(rank)
            )
        )

    # === Resource buffer pointers ===
    def resource_buffer_local_pointer(
        self,
        dtype: type[cutlass.Numeric],
        handle: int | cutlass.Integer,
    ) -> cute.Pointer:
        """Return a typed pointer to the calling rank's copy of a resource
        buffer.

        Args:
            dtype: Element type of the returned pointer.
            handle: Resource-buffer handle (``ncclDevResourceHandle``), such as
                the ``buf_handle`` of a host resource handle from
                :py:attr:`~nccl.core.DevCommResource.resource_handles`. It is
                the offset, in 128-byte units, of an allocation in the device
                communicator's resource buffer.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the start of the
            allocation.

        Note:
            Barrier and other resources keep live state in this buffer; do not
            write through the pointer unless you own the resource.
        """
        ptr = _ir._nccl_ir_get_resource_buffer_local_pointer(
            self._to_ptr(at_entry=True), _ir._NcclDevResourceHandle(handle)
        )
        return cute.make_ptr(dtype, ptr)

    def resource_buffer_lsa_pointer(
        self,
        dtype: type[cutlass.Numeric],
        handle: int | cutlass.Integer,
        peer: int | cutlass.Integer,
    ) -> cute.Pointer:
        """Return a typed pointer to a resource buffer on an LSA-team peer.

        Args:
            dtype: Element type of the returned pointer.
            handle: Resource-buffer handle (``ncclDevResourceHandle``); see
                :py:meth:`resource_buffer_local_pointer`.
            peer: Rank of the peer within the local LSA team, in
                ``[0, lsa_size)``. The range is not checked.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the start of ``peer``'s
            copy of the allocation.
        """
        ptr = _ir._nccl_ir_get_resource_buffer_lsa_pointer(
            self._to_ptr(at_entry=True),
            _ir._NcclDevResourceHandle(handle),
            cutlass.Int32(peer),
        )
        return cute.make_ptr(dtype, ptr)

    def resource_buffer_peer_pointer(
        self,
        dtype: type[cutlass.Numeric],
        handle: int | cutlass.Integer,
        team: Team,
        peer: int | cutlass.Integer,
    ) -> cute.Pointer:
        """Return a typed pointer to a peer's resource buffer, addressed by a
        team rank.

        The peer must be accessible through the resource window's LSA mapping.
        An unsupported peer can produce an invalid, non-null address.

        Args:
            dtype: Element type of the returned pointer.
            handle: Resource-buffer handle (``ncclDevResourceHandle``); see
                :py:meth:`resource_buffer_local_pointer`.
            team: Team that ``peer`` is expressed in; it must contain the
                calling rank.
            peer: Rank within ``team``.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the start of the peer's
            copy of the allocation.
        """
        ptr = _ir._nccl_ir_get_resource_buffer_peer_pointer(
            self._to_ptr(at_entry=True),
            _ir._NcclDevResourceHandle(handle),
            team._to_ptr(),
            cutlass.Int32(peer),
        )
        return cute.make_ptr(dtype, ptr)

    def resource_buffer_multimem_pointer(
        self,
        dtype: type[cutlass.Numeric],
        handle: int | cutlass.Integer,
        mm_handle: MultimemHandle,
    ) -> cute.Pointer:
        """Return a typed multicast pointer to a resource buffer.

        Args:
            dtype: Element type of the returned pointer.
            handle: Resource-buffer handle (``ncclDevResourceHandle``); see
                :py:meth:`resource_buffer_local_pointer`.
            mm_handle: Multimem handle covering the resource window, from
                :py:meth:`nccl.core.DevCommResource.multimem_handle`. For the
                built-in LSA mapping, use
                :py:meth:`resource_buffer_lsa_multimem_pointer` instead.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the multicast address of
            the allocation.
        """
        ptr = _ir._nccl_ir_get_resource_buffer_multimem_pointer(
            self._to_ptr(at_entry=True),
            _ir._NcclDevResourceHandle(handle),
            mm_handle._to_ptr(),
        )
        return cute.make_ptr(dtype, ptr)

    def resource_buffer_lsa_multimem_pointer(
        self,
        dtype: type[cutlass.Numeric],
        handle: int | cutlass.Integer,
    ) -> cute.Pointer:
        """Return a typed multicast pointer to a resource buffer using the LSA
        multimem mapping.

        Args:
            dtype: Element type of the returned pointer.
            handle: Resource-buffer handle (``ncclDevResourceHandle``); see
                :py:meth:`resource_buffer_local_pointer`.

        Returns:
            A ``cute.Pointer`` to ``dtype`` elements at the multicast address of
            the allocation.
        """
        ptr = _ir._nccl_ir_get_resource_buffer_lsa_multimem_pointer(
            self._to_ptr(at_entry=True), _ir._NcclDevResourceHandle(handle)
        )
        return cute.make_ptr(dtype, ptr)

    # === Resource-buffer CFT logical endpoints ===
    #
    # As Window.*_le_info, but addressing a resource buffer by handle. The CFT
    # variant takes no team: it resolves against the flat CFT team.
    def resource_buffer_cft_le_info(
        self,
        handle: int | cutlass.Integer,
        peer_cft: int | cutlass.Integer,
    ) -> CftLeInfo:
        """Resolve a resource buffer to the logical endpoint of a CFT peer.

        Requires a device communicator created with ``cft_caps`` including
        :py:attr:`~nccl.core.NcclCftCap.CFT`.

        Args:
            handle: ``ncclDevResourceHandle`` of the buffer, from
                :py:class:`~nccl.core.DevCommResource`.
            peer_cft: Rank within the flat CFT team
                (:py:attr:`CftTeamMode.FLAT`).

        Returns:
            The logical endpoint as a :py:class:`CftLeInfo`; its ``le_offset``
            is in bytes.
        """
        le_id = cutlass.Array(_ir._NcclCftLeId, 1)
        le_offset = cutlass.Array(_ir._SizeT, 1)
        _ir._nccl_ir_get_resource_buffer_cft_le_info(
            self._to_ptr(at_entry=True),
            _ir._NcclDevResourceHandle(handle),
            cutlass.Int32(peer_cft),
            le_id.data_ptr(),
            le_offset.data_ptr(),
        )
        return CftLeInfo(le_id[0], le_offset[0])

    def resource_buffer_peer_le_info(
        self,
        handle: int | cutlass.Integer,
        peer: int | cutlass.Integer,
    ) -> CftLeInfo:
        """Resolve a resource buffer to the logical endpoint of a peer given by
        world rank.

        Requires a device communicator created with ``cft_caps`` including
        :py:attr:`~nccl.core.NcclCftCap.CFT`.

        Args:
            handle: ``ncclDevResourceHandle`` of the buffer, from
                :py:class:`~nccl.core.DevCommResource`.
            peer: World rank of the peer; it must belong to the flat CFT team.
                Membership is not checked; a peer outside the team yields an
                invalid logical endpoint.

        Returns:
            The logical endpoint as a :py:class:`CftLeInfo`; its ``le_offset``
            is in bytes.
        """
        le_id = cutlass.Array(_ir._NcclCftLeId, 1)
        le_offset = cutlass.Array(_ir._SizeT, 1)
        _ir._nccl_ir_get_resource_buffer_peer_le_info(
            self._to_ptr(at_entry=True),
            _ir._NcclDevResourceHandle(handle),
            cutlass.Int32(peer),
            le_id.data_ptr(),
            le_offset.data_ptr(),
        )
        return CftLeInfo(le_id[0], le_offset[0])

    def resource_buffer_multimem_le_info(
        self,
        handle: int | cutlass.Integer,
    ) -> CftLeInfo:
        """Resolve a resource buffer to its multicast logical endpoint.

        Requires a device communicator created with ``cft_caps`` including
        :py:attr:`~nccl.core.NcclCftCap.MULTIMEM`.

        Args:
            handle: ``ncclDevResourceHandle`` of the buffer, from
                :py:class:`~nccl.core.DevCommResource`.

        Returns:
            The logical endpoint as a :py:class:`CftLeInfo`; its ``le_offset``
            is in bytes.
        """
        le_id = cutlass.Array(_ir._NcclCftLeId, 1)
        le_offset = cutlass.Array(_ir._SizeT, 1)
        _ir._nccl_ir_get_resource_buffer_multimem_le_info(
            self._to_ptr(at_entry=True),
            _ir._NcclDevResourceHandle(handle),
            le_id.data_ptr(),
            le_offset.data_ptr(),
        )
        return CftLeInfo(le_id[0], le_offset[0])

    def gin(
        self,
        context_id: int | cutlass.Integer = 0,
        *,
        backend_mask: GinBackendMask = GinBackendMask.ALL,
        resource_sharing_mode: GinResourceSharingMode = GinResourceSharingMode.GPU,
    ) -> Gin:
        """Select a GIN context created during host setup.

        Views selecting the same context share its resources; the sharing mode
        promises concurrency limits rather than creating separate partitions.
        This operation neither creates contexts nor fences outstanding work.
        The view and its communicator storage belong to the device function
        that calls this method.

        Args:
            context_id: Context index in ``[0, gin_context_count)``. The caller
                must ensure it is in range, including for DSL integer values.
            backend_mask: Compile-time backend mask. Only ``ALL`` is supported;
                ``ALL`` dispatches to the backend configured during host setup.
            resource_sharing_mode: Scope at which GIN network resources are
                shared: across the GPU, within each CTA, or exclusively by
                each thread. Defaults to ``GPU``.

        Returns:
            A :py:class:`Gin` view of the selected context.

        Raises:
            NotImplementedError: If ``backend_mask`` is not
                ``GinBackendMask.ALL``.
        """
        return Gin(
            self,
            context_id,
            backend_mask=backend_mask,
            resource_sharing_mode=resource_sharing_mode,
        )

    def gin_all_contexts(self) -> GinAllContexts:
        """Select every GIN context on this communicator for a barrier.

        The selector retains the communicator value without creating contexts,
        allocating device storage, or fencing work. Pass it to a GIN barrier
        session to synchronize across all contexts.

        Returns:
            A :py:class:`GinAllContexts` selector for this communicator.

        Raises:
            cutlass.DSLRuntimeError: If called outside ``@cute.jit`` /
                ``@cute.kernel`` code.
        """
        if self._value is None:
            raise cutlass.DSLRuntimeError("DevComm.gin_all_contexts is only available inside JIT")
        return GinAllContexts(self)
