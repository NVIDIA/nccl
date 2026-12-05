# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Host argument preparation for CuTeDSL NCCL views.

Use :py:func:`to_cute` for explicit conversion of NCCL host objects to CuTeDSL
values. Host resources (the device communicator, windows, and resource handles,
but not ``NCCLTeam``) are also converted automatically when passed directly as
arguments to a ``@cute.jit`` function, for parameters that are not annotated
with a CuTeDSL type.

The ``make_fake_*`` factories provide type-only arguments for ``cute.compile``,
allowing compilation before NCCL resources are created. A placeholder is valid
only as an argument to ``cute.compile``; it carries no NCCL state and is never a
substitute for a real resource at execution.

.. warning::

    Compile-only placeholders must be replaced with real arguments before
    execution. CuTeDSL does not guarantee a runtime error if a placeholder
    is passed to a compiled callable.
"""

from typing import ClassVar, cast, overload

import cutlass

import nccl.core.resources as _resources
from nccl.core import resources
from nccl.core.team import NCCLTeam

from . import _handles
from ._comm import DevComm
from ._handles import GinBarrierHandle, LsaBarrierHandle, MultimemHandle
from ._team import Team
from ._window import Window

__all__ = [
    "make_fake_dev_comm",
    "make_fake_gin_barrier_handle",
    "make_fake_lsa_barrier_handle",
    "make_fake_multimem_handle",
    "make_fake_window",
    "to_cute",
]


@cutlass.register_jit_arg_adapter(
    _resources.DevCommResource, scope=cutlass.JitArgAdapterRegistry.CUDA_DIALECT_SCOPE
)
def _adapt_dev_comm_resource(resource: _resources.DevCommResource) -> DevComm:
    return DevComm(resource)


@cutlass.register_jit_arg_adapter(
    _resources.RegisteredWindowHandle, scope=cutlass.JitArgAdapterRegistry.CUDA_DIALECT_SCOPE
)
def _adapt_registered_window_handle(resource: _resources.RegisteredWindowHandle) -> Window:
    return Window(resource)


@cutlass.register_jit_arg_adapter(
    _resources.MultimemHandle, scope=cutlass.JitArgAdapterRegistry.CUDA_DIALECT_SCOPE
)
def _adapt_multimem_handle(handle: _resources.MultimemHandle) -> MultimemHandle:
    return MultimemHandle(handle)


@cutlass.register_jit_arg_adapter(
    _resources.LsaBarrierHandle, scope=cutlass.JitArgAdapterRegistry.CUDA_DIALECT_SCOPE
)
def _adapt_lsa_barrier_handle(handle: _resources.LsaBarrierHandle) -> LsaBarrierHandle:
    return LsaBarrierHandle(handle)


@cutlass.register_jit_arg_adapter(
    _resources.GinBarrierHandle, scope=cutlass.JitArgAdapterRegistry.CUDA_DIALECT_SCOPE
)
def _adapt_gin_barrier_handle(handle: _resources.GinBarrierHandle) -> GinBarrierHandle:
    return GinBarrierHandle(handle)


@overload
def to_cute(value: NCCLTeam) -> Team: ...


@overload
def to_cute(value: resources.DevCommResource) -> DevComm: ...


@overload
def to_cute(value: resources.RegisteredWindowHandle) -> Window: ...


@overload
def to_cute(value: resources.MultimemHandle) -> _handles.MultimemHandle: ...


@overload
def to_cute(value: resources.LsaBarrierHandle) -> _handles.LsaBarrierHandle: ...


@overload
def to_cute(value: resources.GinBarrierHandle) -> _handles.GinBarrierHandle: ...


def to_cute(value: object) -> object:
    """Convert a supported NCCL host object to its CuTeDSL view.

    Call outside JIT. Teams copy their fields; resource views retain the host
    object without taking ownership. Keep resources open until device work
    completes. Conversion allocates no NCCL resources or device storage. Each
    supported host type maps to one device type:

    - :py:class:`~nccl.core.NCCLTeam` -> :py:class:`~nccl.core.device.cute.Team`
    - :py:class:`~nccl.core.DevCommResource` -> :py:class:`~nccl.core.device.cute.DevComm`
    - :py:class:`~nccl.core.RegisteredWindowHandle` -> :py:class:`~nccl.core.device.cute.Window`
    - :py:class:`~nccl.core.MultimemHandle` -> :py:class:`~nccl.core.device.cute.MultimemHandle`
    - :py:class:`~nccl.core.LsaBarrierHandle` ->
      :py:class:`~nccl.core.device.cute.LsaBarrierHandle`
    - :py:class:`~nccl.core.GinBarrierHandle` ->
      :py:class:`~nccl.core.device.cute.GinBarrierHandle`

    Args:
        value: The host object to convert, of one of the types listed above.

    Returns:
        The device-side view of ``value``, of the type listed above for its host
        type.

    Raises:
        TypeError: If the object's type is not supported.

    See Also:
        :ref:`device_api_setup`
    """
    if isinstance(value, NCCLTeam):
        return Team(n_ranks=value.n_ranks, rank=value.rank, stride=value.stride)
    if isinstance(value, _resources.DevCommResource):
        return DevComm(value)
    if isinstance(value, _resources.RegisteredWindowHandle):
        return Window(value)
    if isinstance(value, _resources.MultimemHandle):
        return MultimemHandle(value)
    if isinstance(value, _resources.LsaBarrierHandle):
        return LsaBarrierHandle(value)
    if isinstance(value, _resources.GinBarrierHandle):
        return GinBarrierHandle(value)
    raise TypeError(
        f"to_cute does not support {type(value).__name__}; "
        "supported host types: nccl.core.NCCLTeam, nccl.core.DevCommResource, "
        "nccl.core.RegisteredWindowHandle, "
        "nccl.core.MultimemHandle, nccl.core.LsaBarrierHandle, nccl.core.GinBarrierHandle"
    )


class _CompileOnlyJitArgument:
    """Type-only JIT argument that deliberately has no ``__c_pointers__``.

    Omitting it is what marks the object compile-only: CuTeDSL takes a host
    argument that yields MLIR signature types but no execution argument as a
    placeholder rather than an unsupported type.
    """

    _real_cls: ClassVar[type]

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Make isinstance-based annotation checks see the real view class.

        Load-bearing: CuTeDSL validates an argument against its parameter
        annotation before it looks for an adapter, so a placeholder passed to
        a ``dev_comm: DevComm`` parameter is rejected without this.
        """
        return self._real_cls

    def __get_mlir_types__(self):
        """Return the MLIR argument types of the real view."""
        return self._real_cls.__get_mlir_types__()

    def __new_from_mlir_values__(self, values):
        """Reconstruct the real view used while tracing the function body.

        Called unbound on a bare prototype, since the real implementations
        populate an instance they derive from ``type(self)``.
        """
        prototype = object.__new__(self._real_cls)
        return self._real_cls.__new_from_mlir_values__(prototype, values)

    def __repr__(self) -> str:
        return f"<compile-only fake {self._real_cls.__name__}>"


class _FakeDevComm(_CompileOnlyJitArgument):
    _real_cls = DevComm


class _FakeWindow(_CompileOnlyJitArgument):
    _real_cls = Window


class _FakeMultimemHandle(_CompileOnlyJitArgument):
    _real_cls = MultimemHandle


class _FakeLsaBarrierHandle(_CompileOnlyJitArgument):
    _real_cls = LsaBarrierHandle


class _FakeGinBarrierHandle(_CompileOnlyJitArgument):
    _real_cls = GinBarrierHandle


def make_fake_dev_comm() -> DevComm:
    """Create a compile-only :py:class:`~nccl.core.device.cute.DevComm`
    placeholder.

    Takes no arguments. Pass the result only as an argument to ``cute.compile``,
    where it supplies the argument type without a device communicator. It is not
    valid to call the compiled function with it: replace it with
    ``to_cute(dev_comm_resource)`` before execution.

    Returns:
        A placeholder that type-checks as a
        :py:class:`~nccl.core.device.cute.DevComm`.
    """
    return cast(DevComm, _FakeDevComm())


def make_fake_window() -> Window:
    """Create a compile-only :py:class:`~nccl.core.device.cute.Window`
    placeholder.

    Takes no arguments. Pass the result only as an argument to ``cute.compile``,
    where it supplies the argument type without a registered window. It is not
    valid to call the compiled function with it: replace it with
    ``to_cute(window_resource)`` before execution.

    Returns:
        A placeholder that type-checks as a
        :py:class:`~nccl.core.device.cute.Window`.
    """
    return cast(Window, _FakeWindow())


def make_fake_multimem_handle() -> MultimemHandle:
    """Create a compile-only :py:class:`~nccl.core.device.cute.MultimemHandle`
    placeholder.

    Takes no arguments. Pass the result only as an argument to ``cute.compile``.
    It is not valid to call the compiled function with it: replace it with
    ``to_cute(host_handle)`` before execution.

    Returns:
        A placeholder that type-checks as a
        :py:class:`~nccl.core.device.cute.MultimemHandle`.
    """
    return cast(MultimemHandle, _FakeMultimemHandle())


def make_fake_lsa_barrier_handle() -> LsaBarrierHandle:
    """Create a compile-only :py:class:`~nccl.core.device.cute.LsaBarrierHandle`
    placeholder.

    Takes no arguments. Pass the result only as an argument to ``cute.compile``.
    It is not valid to call the compiled function with it: replace it with
    ``to_cute(host_handle)`` before execution.

    Returns:
        A placeholder that type-checks as a
        :py:class:`~nccl.core.device.cute.LsaBarrierHandle`.
    """
    return cast(LsaBarrierHandle, _FakeLsaBarrierHandle())


def make_fake_gin_barrier_handle() -> GinBarrierHandle:
    """Create a compile-only :py:class:`~nccl.core.device.cute.GinBarrierHandle`
    placeholder.

    Takes no arguments. Pass the result only as an argument to ``cute.compile``.
    It is not valid to call the compiled function with it: replace it with
    ``to_cute(host_handle)`` before execution.

    Returns:
        A placeholder that type-checks as a
        :py:class:`~nccl.core.device.cute.GinBarrierHandle`.
    """
    return cast(GinBarrierHandle, _FakeGinBarrierHandle())
