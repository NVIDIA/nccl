.. py:currentmodule:: nccl.core.device.cute

***************************
NCCL Device API for CuTeDSL
***************************

Overview
========

.. automodule:: nccl.core.device.cute
   :no-members:

For the C++ API that these bindings wrap, see :doc:`../api/device`. Host-side
setup is described in :doc:`communicator/device_setup`, and CuTeDSL itself in
the `CuTeDSL documentation
<https://docs.nvidia.com/cutlass/media/docs/pythonDSL/cute_dsl.html>`_.

CuTeDSL Execution Model
-----------------------

A CuTeDSL program has two kinds of functions. A ``@cute.jit`` function runs on
the host: CuTeDSL compiles it when it is called, or ahead of time when it is
passed to ``cute.compile``. A ``@cute.kernel`` function runs on the GPU and is
launched from a ``@cute.jit`` function with ``.launch(grid=..., block=...)``.

The host owns every NCCL resource. A ``@cute.jit`` function receives those
resources as arguments, and the kernels it launches see them as the
device-side views documented on this page (see :ref:`cute_jit_args`).

The device operations on those views (GIN transfers, barriers, ReduceCopy, and
so on) are calls into the NCCL device API. nccl4py declares each one as an
external CuTeDSL function, and CuTeDSL links ``libnccl_device.bc``, the LLVM
bitcode build of the NCCL device API, into every module that uses them.

Values created inside a kernel, such as :py:class:`Coop`, :py:class:`Gin`,
:py:class:`SymmetricPointer`, and the barrier sessions, are valid only within
the function that creates them. A collective operation must be called by every
thread of its :py:class:`Coop`.

Getting Started
===============

Requirements and Compatibility
------------------------------

- Python 3.10 or newer, and nccl4py installed with the extra for the CUDA major
  version: ``pip install 'nccl4py[cu12]'`` or ``pip install 'nccl4py[cu13]'``.
  The extra installs ``nvidia-cutlass-dsl`` 4.8 or a later 4.x and the matching
  ``nvidia-nccl-cuXX`` wheel.
- NCCL 2.32.6 or newer, with one GPU per rank.
- ``libnccl_device.bc`` must match exactly the NCCL version nccl4py was built
  against (the ``bindings`` version reported by ``nccl.core.show_versions()``)
  and come from the same NCCL build as the ``libnccl.so`` in use. It is taken
  from ``$NCCL_HOME/lib/`` if it exists there, and otherwise from the installed
  ``nvidia-nccl-cuXX`` wheel. nccl4py does not check the version; a mismatch
  can cause link errors or incorrect kernel behavior.
- A communicator that supports the device API
  (:py:attr:`~nccl.core.Communicator.device_api_support`). GIN operations also
  need a GIN transport (:py:attr:`~nccl.core.Communicator.gin_type` other than
  ``NONE``), LSA operations need peer access between the ranks of the LSA team,
  and multimem operations need multicast support.
- :py:func:`lsa_copy_tma` needs an SM100 or newer GPU and a
  ``libnccl_device.bc`` built for SM100 or newer.

Example
-------

The kernel below sends 1024 ``Int64`` values from rank 0 to rank 1 with
:py:meth:`Gin.put` and raises a signal on rank 1 when the data has arrived.
Rank 1 waits for the signal. Run it with exactly two ranks.

.. code-block:: python

   import cutlass
   import cutlass.cute as cute
   import nccl.core as nccl
   import nccl.core.device.cute as nccl_cute

   COUNT = 1024
   SIGNAL_ID = 0


   @cute.kernel
   def put_kernel(
       dev_comm: nccl_cute.DevComm,
       send_win: nccl_cute.Window,
       recv_win: nccl_cute.Window,
   ):
       team = dev_comm.team_world
       gin = dev_comm.gin(0)
       coop = nccl_cute.Coop.cta()
       src = nccl_cute.SymmetricPointer(send_win, cutlass.Int64)
       dst = nccl_cute.SymmetricPointer(recv_win, cutlass.Int64)
       if team.rank == 0:
           gin.put(
               coop, team, 1, dst, src, COUNT,
               remote_action=nccl_cute.GinSignalInc(SIGNAL_ID, strong=False),
           )
       if team.rank == 1:
           gin.wait_signal(coop, signal_id=SIGNAL_ID, least=1)


   @cute.jit
   def launch(
       dev_comm: nccl_cute.DevComm,
       send_win: nccl_cute.Window,
       recv_win: nccl_cute.Window,
   ):
       put_kernel(dev_comm, send_win, recv_win).launch(
           grid=[1, 1, 1], block=[32, 1, 1], cooperative=True
       )


   # Host side, on each rank, after nccl.Communicator.init and allocating
   # send_buf and recv_buf with COUNT int64 elements each:
   send_win = comm.register_window(send_buf)
   recv_win = comm.register_window(recv_buf)
   dev_comm = comm.create_dev_comm(
       requirements=nccl.NCCLDevCommRequirements(
           gin_connection_type=nccl.NcclGinConnectionType.FULL,
           gin_signal_count=1,
       )
   )
   launch(
       nccl_cute.runtime.to_cute(dev_comm),
       nccl_cute.runtime.to_cute(send_win),
       nccl_cute.runtime.to_cute(recv_win),
   )
   # Synchronize the device before closing dev_comm, send_win, and recv_win.

The complete, runnable form of this example is ``00_basic.py`` in the
`CuTeDSL examples directory
<https://github.com/NVIDIA/nccl/tree/master/bindings/nccl4py/examples/cute>`_,
which also has examples for the rest of the API.

.. _cute_jit_args:

Passing NCCL Objects as JIT Arguments
=====================================

.. py:currentmodule:: nccl.core.device.cute.runtime

Host-to-Device Type Mapping
---------------------------

Each supported host object has one device-side view:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Host object (``nccl.core``)
     - Device view (``nccl.core.device.cute``)
   * - :py:class:`~nccl.core.NCCLTeam`
     - :py:class:`~nccl.core.device.cute.Team`
   * - :py:class:`~nccl.core.DevCommResource`
     - :py:class:`~nccl.core.device.cute.DevComm`
   * - :py:class:`~nccl.core.RegisteredWindowHandle`
     - :py:class:`~nccl.core.device.cute.Window`
   * - :py:class:`~nccl.core.MultimemHandle`
     - :py:class:`~nccl.core.device.cute.MultimemHandle`
   * - :py:class:`~nccl.core.LsaBarrierHandle`
     - :py:class:`~nccl.core.device.cute.LsaBarrierHandle`
   * - :py:class:`~nccl.core.GinBarrierHandle`
     - :py:class:`~nccl.core.device.cute.GinBarrierHandle`

Explicit and Implicit Conversion
--------------------------------

:py:func:`to_cute` converts a host object to its view explicitly; calling the
view's constructor, such as ``DevComm(dev_comm_resource)``, is equivalent for
the resource types. Annotate a ``@cute.jit`` parameter with the view type to
accept a converted object.

The five resource types are also converted implicitly when passed directly to
a ``@cute.jit`` function, for a parameter that is unannotated or annotated
with the host type. CuTeDSL checks an argument against its annotation before
it converts it, so a parameter annotated with the view type rejects an
unconverted resource. :py:class:`~nccl.core.NCCLTeam` is never converted
implicitly.

.. code-block:: python

   @cute.jit
   def launch_explicit(dev_comm: nccl_cute.DevComm):
       ...


   @cute.jit
   def launch_implicit(dev_comm: nccl.DevCommResource):
       ...


   launch_explicit(nccl_cute.runtime.to_cute(dev_comm_resource))
   launch_implicit(dev_comm_resource)

.. autofunction:: to_cute

Resource Lifetime and Argument Scope
------------------------------------

A view borrows its host resource without taking ownership, and conversion
allocates no NCCL resources or device storage. Keep each resource open until
all GPU work that uses it has completed. A view can be reused across launches.

:py:class:`~nccl.core.device.cute.DevComm`, :py:class:`~nccl.core.device.cute.Window`,
and the handles are dynamic arguments: their values are supplied on every
call, so one compiled function can run with different resources. A
:py:class:`~nccl.core.device.cute.Team` holds only its three fields and owns
no resource.

.. _cute_compile_only:

Compiling without NCCL Resources
--------------------------------

The ``make_fake_*`` factories create compile-only arguments for
``cute.compile``. They supply the argument type, so a function can be compiled
before the communicator, windows, or handles exist. A placeholder carries no
NCCL state and is never a substitute for a real resource: call the compiled
function with real arguments.

.. code-block:: python

   compiled = cute.compile(
       launch,
       nccl_cute.runtime.make_fake_dev_comm(),
       nccl_cute.runtime.make_fake_window(),
   )
   # After creating the real resources:
   compiled(
       nccl_cute.runtime.to_cute(dev_comm_resource),
       nccl_cute.runtime.to_cute(window_resource),
   )

.. warning::

   CuTeDSL does not guarantee a runtime error if a placeholder is passed to a
   compiled function.

.. autofunction:: make_fake_dev_comm

.. autofunction:: make_fake_window

.. autofunction:: make_fake_multimem_handle

.. autofunction:: make_fake_lsa_barrier_handle

.. autofunction:: make_fake_gin_barrier_handle

.. py:currentmodule:: nccl.core.device.cute

Execution Groups and Teams
==========================

.. autoclass:: Coop
   :members:

.. autoclass:: DevComm
   :members:

.. autoclass:: Team
   :members:

.. autoclass:: CftTeamMode
   :members:
   :undoc-members:

Memory Access
=============

.. autoclass:: Window
   :members:

.. autoclass:: SymmetricPointer
   :members:
   :special-members: __add__, __sub__

.. autoclass:: MultimemHandle(handle)
   :members:
   :no-show-inheritance:

.. autoclass:: CftLeInfo
   :members:

GPU-Initiated Networking (GIN)
==============================

Contexts and Configuration
--------------------------

.. autoclass:: Gin

.. autoclass:: GinAllContexts
   :members:

.. autoclass:: GinBackendMask
   :members:
   :undoc-members:

.. autoclass:: GinResourceSharingMode
   :members:
   :undoc-members:

Transfers
---------

.. automethod:: Gin.put

.. automethod:: Gin.put_value

.. automethod:: Gin.get

.. autoclass:: GinDescriptorSmem
   :members:

.. autoclass:: GinOptFlag
   :members:
   :undoc-members:

.. autoclass:: GinSegmentType
   :members:
   :undoc-members:

Signals, Counters, and Shadows
------------------------------

.. automethod:: Gin.signal

.. automethod:: Gin.read_signal

.. automethod:: Gin.wait_signal

.. automethod:: Gin.reset_signal

.. automethod:: Gin.increase_signal_shadow

.. automethod:: Gin.wait_signal_meet_shadow

.. automethod:: Gin.wait_signal_follow_shadow

.. automethod:: Gin.signal_shadow_pointer

.. automethod:: Gin.read_counter

.. automethod:: Gin.wait_counter

.. automethod:: Gin.reset_counter

:py:class:`GinSignalInc` and :py:class:`GinSignalAdd` are ``remote_action``
values that update a signal on the target rank when the operation (a transfer
or a bare signal) is delivered there. :py:class:`GinCounterInc` is a
``local_action`` that increments a counter on the calling rank once the source
has been consumed.

.. autoclass:: GinSignalInc
   :members:

.. autoclass:: GinSignalAdd
   :members:

.. autoclass:: GinCounterInc
   :members:

.. autoclass:: GinSignalFollowResult
   :members:

Completion and Requests
-----------------------

.. automethod:: Gin.flush

.. automethod:: Gin.flush_async

.. automethod:: Gin.wait

.. autoclass:: GinRequest
   :members:

Memory Ordering and Scopes
--------------------------

.. autoclass:: MemoryOrder
   :members:
   :undoc-members:

.. autoclass:: ThreadScope
   :members:
   :undoc-members:

Barrier Sessions
================

:py:class:`LsaBarrierSession` synchronizes an LSA-accessible team through
memory, :py:class:`GinBarrierSession` synchronizes a team over GIN, and
:py:class:`HybridBarrierSession` combines an inner LSA stage with an outer GIN
stage. :py:class:`GinFenceLevel` selects the GIN completion guarantees of a GIN
or hybrid ``sync()``. :py:class:`LsaBarrierHandle` and
:py:class:`GinBarrierHandle` are device-side views of explicit barrier
resources that the host obtains from a ``DevCommResource``.

.. autoclass:: LsaBarrierSession
   :members:
   :no-show-inheritance:

.. autoclass:: GinBarrierSession
   :members:
   :no-show-inheritance:

.. autoclass:: HybridBarrierSession
   :members:
   :no-show-inheritance:

.. autoclass:: LsaBarrierHandle(handle)
   :members:
   :no-show-inheritance:

.. autoclass:: GinBarrierHandle(handle)
   :members:
   :no-show-inheritance:

.. autoclass:: GinFenceLevel
   :members:
   :undoc-members:

.. _cute_reducecopy:

ReduceCopy
==========

Reduce, copy (broadcast), and fused reduce-then-copy building blocks for
computation-fused kernels. The element type of the operands selects the
dtype-specialized device function; both endpoints must use the same element
type.

Supported element types are ``cutlass.Int8``, ``Uint8``, ``Int16``, ``Uint16``,
``Int32``, ``Uint32``, ``Int64``, ``Uint64``, ``Float16``, ``BFloat16``,
``Float32``, ``Float64``, ``Float8E4M3``, and ``Float8E5M2``. The multimem
functions (:py:func:`multimem_reduce_sum`, :py:func:`multimem_copy`, and
:py:func:`multimem_reduce_sum_copy`) do not support the 8-bit and 16-bit integer
types and raise ``TypeError`` for them.

These functions are not rank-collective: for a given memory region only one rank
must issue the call, and the caller is responsible for synchronizing with a
barrier session before and after the call. Source and destination regions must
not overlap unless the operation is exactly in place.

Copy
----

.. autofunction:: lsa_copy

.. autofunction:: lsa_copy_tma

.. autofunction:: multimem_copy

Reduction
---------

.. autofunction:: lsa_reduce_sum

.. autofunction:: multimem_reduce_sum

Fused Reduction and Copy
------------------------

.. autofunction:: lsa_reduce_sum_copy

.. autofunction:: multimem_reduce_sum_copy

.. autofunction:: local_reduce_sum_copy
