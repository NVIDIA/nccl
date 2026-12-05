# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""CuTeDSL wrappers for the NCCL ReduceCopy device APIs."""

import cutlass
from cutlass import cute
from cutlass.base_dsl import Arch
from cutlass.cutlass_dsl import BaseDSL

from . import _nccl_device_ir as _ir
from ._coop import Coop
from ._team import Team
from ._window import SymmetricPointer

__all__ = [
    "local_reduce_sum_copy",
    "lsa_copy",
    "lsa_copy_tma",
    "lsa_reduce_sum",
    "lsa_reduce_sum_copy",
    "multimem_copy",
    "multimem_reduce_sum",
    "multimem_reduce_sum_copy",
]

_TMA_ALIGN_BYTES = 16


def _check_lsa_copy_tma_reqs(smem: cute.Pointer, smem_bytes: int | cutlass.Integer) -> None:
    BaseDSL._get_dsl().check_arch(lambda arch: arch >= Arch.sm_100)
    if isinstance(smem, cute.Pointer) and smem.alignment < _TMA_ALIGN_BYTES:
        raise ValueError(
            f"lsa_copy_tma: smem must be {_TMA_ALIGN_BYTES}-byte aligned, got "
            f"{smem.alignment}-byte alignment (allocate it with "
            f"byte_alignment={_TMA_ALIGN_BYTES})"
        )
    if isinstance(smem_bytes, int) and smem_bytes % _TMA_ALIGN_BYTES:
        raise ValueError(
            f"lsa_copy_tma: smem_bytes must be a multiple of {_TMA_ALIGN_BYTES}, got {smem_bytes}"
        )


def lsa_reduce_sum(
    coop: Coop,
    src: SymmetricPointer,
    dst: cute.Pointer,
    count: int | cutlass.Integer,
    team: Team,
) -> None:
    """Sum ``count`` contiguous elements from every team rank into local
    ``dst``.

    Each team rank's copy of ``src`` is read through the LSA window mapping and
    the elementwise sum is written to ``dst``. All threads of ``coop`` must make
    the call. It is not rank-collective: issue it from one rank per memory
    region, and synchronize with a barrier session before and after the call.
    The caller ensures that the ranges are valid and do not overlap unless the
    operation is exactly in place.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>`.

    Args:
        coop: Cooperative group that executes the reduction.
        src: Symmetric source, given by a window and a byte offset. Every team
            rank contributes the elements at the same offset of its window.
        dst: Local destination ``cute.Pointer`` to ``count`` elements, with the
            same element type as ``src``.
        count: Number of elements (not bytes) to reduce.
        team: LSA-accessible team of ranks whose data is reduced.

    Raises:
        TypeError: If ``src`` and ``dst`` have different element types.

    See Also:
        :cpp:func:`ncclLsaReduceSum`
        (:ref:`window, team <ncclLsaReduceSum-window-team>`,
        :ref:`symptr, team <ncclLsaReduceSum-symptr-team>`)
    """
    if src.dtype is not dst.dtype:
        raise TypeError("reduction endpoints must have matching dtypes")
    dst_ptr = cutlass.Pointer(dst, dtype=dst.dtype).tospace(cutlass.AddressSpace.generic)
    _ir._nccl_ir_lsa_reduce_sum(
        coop._to_ptr(),
        src.window._to_ptr(),
        _ir._SizeT(src.byte_offset),
        dst_ptr,
        _ir._SizeT(count),
        team._to_ptr(),
        src.dtype,
    )


def multimem_reduce_sum(
    coop: Coop,
    mc_src: cute.Pointer,
    dst: cute.Pointer,
    count: int | cutlass.Integer,
) -> None:
    """Sum ``count`` elements across ranks from multicast ``mc_src`` into local
    ``dst``.

    The reduction is performed on the multicast mapping. All threads of ``coop``
    must make the call. It is not rank-collective: issue it from one rank per
    memory region, and synchronize with a barrier session before and after the
    call. The caller ensures that the ranges are valid and do not overlap unless
    the operation is exactly in place.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>` except
    8-bit and 16-bit integers.

    Args:
        coop: Cooperative group that executes the reduction.
        mc_src: ``cute.Pointer`` to a multicast mapping, for example from
            :py:meth:`Window.multimem_pointer` or
            :py:meth:`SymmetricPointer.multimem_pointer`.
        dst: Local destination ``cute.Pointer`` to ``count`` elements, with the
            same element type as ``mc_src``.
        count: Number of elements (not bytes) to reduce.

    Raises:
        TypeError: If ``mc_src`` and ``dst`` have different element types, or
            the element type is not supported by the multimem variants.

    See Also:
        :cpp:func:`ncclMultimemReduceSum`
        (:ref:`raw pointers <ncclMultimemReduceSum-raw>`)
    """
    if mc_src.dtype is not dst.dtype:
        raise TypeError("reduction endpoints must have matching dtypes")
    mc_src_ptr = cutlass.Pointer(mc_src, dtype=mc_src.dtype).tospace(cutlass.AddressSpace.generic)
    dst_ptr = cutlass.Pointer(dst, dtype=dst.dtype).tospace(cutlass.AddressSpace.generic)
    _ir._nccl_ir_multimem_reduce_sum(
        coop._to_ptr(),
        mc_src_ptr,
        dst_ptr,
        _ir._SizeT(count),
        mc_src.dtype,
    )


def lsa_copy(
    coop: Coop,
    src: cute.Pointer,
    dst: SymmetricPointer,
    count: int | cutlass.Integer,
    team: Team,
) -> None:
    """Copy ``count`` contiguous elements from local ``src`` to every team
    rank's ``dst``.

    The destination of each team rank is written through the LSA window mapping
    (broadcast). All threads of ``coop`` must make the call. It is not
    rank-collective: issue it from one rank per memory region, and synchronize
    with a barrier session before and after the call. The caller ensures that
    the ranges are valid and do not overlap unless the operation is exactly in
    place.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>`.

    Args:
        coop: Cooperative group that executes the copy.
        src: Local source ``cute.Pointer`` to ``count`` elements.
        dst: Symmetric destination, given by a window and a byte offset; the
            elements at the same offset of every team rank's window are written.
            It must have the same element type as ``src``.
        count: Number of elements (not bytes) to copy.
        team: LSA-accessible team of ranks that receive the data.

    Raises:
        TypeError: If ``src`` and ``dst`` have different element types.

    See Also:
        :cpp:func:`ncclLsaCopy` (:ref:`window, team <ncclLsaCopy-window-team>`,
        :ref:`symptr, team <ncclLsaCopy-symptr-team>`)
    """
    if src.dtype is not dst.dtype:
        raise TypeError("copy endpoints must have matching dtypes")
    src_ptr = cutlass.Pointer(src, dtype=src.dtype).tospace(cutlass.AddressSpace.generic)
    _ir._nccl_ir_lsa_copy(
        coop._to_ptr(),
        src_ptr,
        dst.window._to_ptr(),
        _ir._SizeT(dst.byte_offset),
        _ir._SizeT(count),
        team._to_ptr(),
        src.dtype,
    )


def lsa_copy_tma(
    coop: Coop,
    src: cute.Pointer,
    dst: SymmetricPointer,
    count: int | cutlass.Integer,
    team: Team,
    *,
    smem: cute.Pointer,
    smem_bytes: int | cutlass.Integer,
) -> None:
    """Copy ``count`` contiguous elements from local ``src`` to every team
    rank's ``dst`` via TMA.

    Requires an SM100+ compile target (otherwise compilation fails the DSL's
    architecture check), a ``libnccl_device.bc`` built for SM100+, and a
    thread, warp, or CTA Coop. Source and destination must have matching dtypes, reside in global memory,
    and be 16-byte aligned. ``count * src.dtype.bytes`` must be a multiple of
    16. ``smem`` is shared scratch for the whole Coop, with a pointer alignment
    guarantee of at least 16 bytes. ``smem_bytes`` is its byte capacity, at
    least 32, including internal barrier storage. Python integer capacities must
    be multiples of 16. Concurrent calls must use disjoint scratch. The caller
    ensures valid ranges and synchronization around remote accesses.

    A Coop created with :py:meth:`Coop.lanes` or :py:meth:`Coop.warp_span` is
    not rejected in Python; in release builds the call copies nothing, and
    builds with device debug checks assert.

    All threads of ``coop`` must make the call. It is not rank-collective.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>`.

    Args:
        coop: Cooperative group that executes the copy: :py:meth:`Coop.thread`,
            :py:meth:`Coop.warp`, or :py:meth:`Coop.cta`.
        src: Local source ``cute.Pointer`` to ``count`` elements in global
            memory, 16-byte aligned.
        dst: Symmetric destination, given by a window and a byte offset, in
            global memory and 16-byte aligned. It must have the same element
            type as ``src``.
        count: Number of elements (not bytes) to copy.
        team: LSA-accessible team of ranks that receive the data.
        smem: ``cute.Pointer`` to shared-memory scratch for the whole Coop, at
            least 16-byte aligned.
        smem_bytes: Capacity of ``smem`` in bytes, at least 32; a Python integer
            must be a multiple of 16.

    Raises:
        TypeError: If ``src`` and ``dst`` have different element types.
        ValueError: If ``smem`` has a static alignment below 16 bytes, or
            ``smem_bytes`` is a Python integer that is not a multiple of 16.

    See Also:
        :cpp:func:`ncclLsaCopyTma`
        (:ref:`window, team <ncclLsaCopyTma-window-team>`,
        :ref:`symptr, team <ncclLsaCopyTma-symptr-team>`,
        :ref:`requirements <device_api_reducecopy_tma_requirements>`)
    """
    _check_lsa_copy_tma_reqs(smem, smem_bytes)
    if src.dtype is not dst.dtype:
        raise TypeError("copy endpoints must have matching dtypes")
    src_ptr = cutlass.Pointer(src, dtype=src.dtype).tospace(cutlass.AddressSpace.generic)
    smem_ptr = cutlass.Pointer(smem, dtype=smem.dtype).tospace(cutlass.AddressSpace.generic)
    _ir._nccl_ir_lsa_copy_tma(
        coop._to_ptr(),
        src_ptr,
        dst.window._to_ptr(),
        _ir._SizeT(dst.byte_offset),
        _ir._SizeT(count),
        team._to_ptr(),
        smem_ptr,
        cutlass.Int32(smem_bytes),
        src.dtype,
    )


def multimem_copy(
    coop: Coop,
    src: cute.Pointer,
    mc_dst: cute.Pointer,
    count: int | cutlass.Integer,
) -> None:
    """Copy ``count`` contiguous elements from local ``src`` to multicast
    ``mc_dst``.

    The store is replicated to all ranks through the multicast mapping. All
    threads of ``coop`` must make the call. It is not rank-collective: issue it
    from one rank per memory region, and synchronize with a barrier session
    before and after the call. The caller ensures that the ranges are valid and
    do not overlap unless the operation is exactly in place.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>` except
    8-bit and 16-bit integers.

    Args:
        coop: Cooperative group that executes the copy.
        src: Local source ``cute.Pointer`` to ``count`` elements.
        mc_dst: ``cute.Pointer`` to a multicast mapping, for example from
            :py:meth:`Window.multimem_pointer` or
            :py:meth:`SymmetricPointer.multimem_pointer`. It must have the same
            element type as ``src``.
        count: Number of elements (not bytes) to copy.

    Raises:
        TypeError: If ``src`` and ``mc_dst`` have different element types, or
            the element type is not supported by the multimem variants.

    See Also:
        :cpp:func:`ncclMultimemCopy`
        (:ref:`raw pointers <ncclMultimemCopy-raw>`)
    """
    if src.dtype is not mc_dst.dtype:
        raise TypeError("copy endpoints must have matching dtypes")
    src_ptr = cutlass.Pointer(src, dtype=src.dtype).tospace(cutlass.AddressSpace.generic)
    mc_dst_ptr = cutlass.Pointer(mc_dst, dtype=mc_dst.dtype).tospace(cutlass.AddressSpace.generic)
    _ir._nccl_ir_multimem_copy(
        coop._to_ptr(),
        src_ptr,
        mc_dst_ptr,
        _ir._SizeT(count),
        src.dtype,
    )


def lsa_reduce_sum_copy(
    coop: Coop,
    src: SymmetricPointer,
    dst: SymmetricPointer,
    count: int | cutlass.Integer,
    team: Team,
) -> None:
    """Sum ``count`` contiguous elements of ``src`` across ``team`` into every
    team rank's ``dst``.

    The elementwise sum of all team ranks' ``src`` is written to the ``dst`` of
    every team rank. All threads of ``coop`` must make the call. It is not
    rank-collective: issue it from one rank per memory region, and synchronize
    with a barrier session before and after the call. The caller ensures that
    the ranges are valid and do not overlap unless the operation is exactly in
    place.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>`.

    Args:
        coop: Cooperative group that executes the operation.
        src: Symmetric source, given by a window and a byte offset; every team
            rank contributes the elements at the same offset of its window.
        dst: Symmetric destination, given by a window and a byte offset, written
            on every team rank. It must have the same element type as ``src``.
        count: Number of elements (not bytes) to reduce and copy.
        team: LSA-accessible team of ranks that contribute and receive.

    Raises:
        TypeError: If ``src`` and ``dst`` have different element types.

    See Also:
        :cpp:func:`ncclLsaReduceSumCopy`
        (:ref:`window, team <ncclLsaReduceSumCopy-window-team>`,
        :ref:`symptr, team <ncclLsaReduceSumCopy-symptr-team>`)
    """
    if src.dtype is not dst.dtype:
        raise TypeError("reduction endpoints must have matching dtypes")
    _ir._nccl_ir_lsa_reduce_sum_copy(
        coop._to_ptr(),
        src.window._to_ptr(),
        _ir._SizeT(src.byte_offset),
        dst.window._to_ptr(),
        _ir._SizeT(dst.byte_offset),
        _ir._SizeT(count),
        team._to_ptr(),
        src.dtype,
    )


def multimem_reduce_sum_copy(
    coop: Coop,
    mc_src: cute.Pointer,
    mc_dst: cute.Pointer,
    count: int | cutlass.Integer,
) -> None:
    """Sum ``count`` elements from multicast ``mc_src`` and store the sum to
    multicast ``mc_dst``.

    Both the reduction and the store go through multicast mappings. All threads
    of ``coop`` must make the call. It is not rank-collective: issue it from one
    rank per memory region, and synchronize with a barrier session before and
    after the call. The caller ensures that the ranges are valid and do not
    overlap unless the operation is exactly in place.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>` except
    8-bit and 16-bit integers.

    Args:
        coop: Cooperative group that executes the operation.
        mc_src: ``cute.Pointer`` to a multicast mapping to reduce, for example
            from :py:meth:`Window.multimem_pointer` or
            :py:meth:`SymmetricPointer.multimem_pointer`.
        mc_dst: ``cute.Pointer`` to a multicast mapping to store to, with the
            same element type as ``mc_src``.
        count: Number of elements (not bytes) to reduce and copy.

    Raises:
        TypeError: If ``mc_src`` and ``mc_dst`` have different element types, or
            the element type is not supported by the multimem variants.

    See Also:
        :cpp:func:`ncclMultimemReduceSumCopy`
        (:ref:`raw pointers <ncclMultimemReduceSumCopy-raw>`)
    """
    if mc_src.dtype is not mc_dst.dtype:
        raise TypeError("reduction endpoints must have matching dtypes")
    mc_src_ptr = cutlass.Pointer(mc_src, dtype=mc_src.dtype).tospace(cutlass.AddressSpace.generic)
    mc_dst_ptr = cutlass.Pointer(mc_dst, dtype=mc_dst.dtype).tospace(cutlass.AddressSpace.generic)
    _ir._nccl_ir_multimem_reduce_sum_copy(
        coop._to_ptr(),
        mc_src_ptr,
        mc_dst_ptr,
        _ir._SizeT(count),
        mc_src.dtype,
    )


def local_reduce_sum_copy(
    coop: Coop,
    src: cute.Tensor,
    dst: cute.Tensor,
    count: int | cutlass.Integer,
) -> None:
    """Sum the rows of local ``src`` elementwise and copy the result to every
    row of ``dst``.

    Requires pointer-backed tensors of matching dtype with flat 2-D shape
    ``(rows, capacity)``, nonnegative integer row strides, and a static inner
    stride of 1. Processes ``count`` elements per row; it must fit both
    capacities. The caller ensures valid ranges and synchronization.

    Row strides are measured in elements, not bytes. The operation is local to
    the calling rank and uses no team or window. All threads of ``coop`` must
    make the call.

    Element types: any :ref:`ReduceCopy element type <cute_reducecopy>`.

    Args:
        coop: Cooperative group that executes the operation.
        src: Source ``cute.Tensor`` of shape ``(src_rows, capacity)``; its rows
            are summed.
        dst: Destination ``cute.Tensor`` of shape ``(dst_rows, capacity)``;
            every row receives the sum. It must have the same element type as
            ``src``.
        count: Number of elements (not bytes) per row to process.

    Raises:
        TypeError: If ``src`` and ``dst`` have different element types, or a
            tensor is not backed by a ``cute.Pointer``.
        ValueError: If a tensor does not have a flat 2-D layout, has non-integer
            strides, or does not have a statically known inner stride of 1.

    See Also:
        :cpp:func:`ncclLocalReduceSumCopy`
        (:ref:`strided <ncclLocalReduceSumCopy-strided>`)
    """
    if src.element_type is not dst.element_type:
        raise TypeError("reduction endpoints must have matching dtypes")
    for name, tensor in (("src", src), ("dst", dst)):
        if not isinstance(tensor.iterator, cute.Pointer):
            raise TypeError(f"{name} must be a pointer-backed tensor")
        layout = tensor.layout
        if not isinstance(layout, cute.Layout) or cute.rank(layout) != 2 or cute.depth(layout) != 1:
            raise ValueError(f"{name} must have a flat 2-D layout")
        stride = layout.stride
        if not all(cute.is_integer(step) for step in stride):
            raise ValueError(f"{name} must have integer strides")
        if not cute.is_static(stride[1]) or stride[1] != 1:
            raise ValueError(f"{name} must have a statically known inner stride of 1")

    src_ptr = cutlass.Pointer(src.iterator, dtype=src.element_type).tospace(
        cutlass.AddressSpace.generic
    )
    dst_ptr = cutlass.Pointer(dst.iterator, dtype=dst.element_type).tospace(
        cutlass.AddressSpace.generic
    )
    _ir._nccl_ir_local_reduce_sum_copy(
        coop._to_ptr(),
        cutlass.Int32(src.shape[0]),
        src_ptr,
        _ir._SizeT(src.stride[0]),
        cutlass.Int32(dst.shape[0]),
        dst_ptr,
        _ir._SizeT(dst.stride[0]),
        _ir._SizeT(count),
        src.element_type,
    )
