.. _api_flags:

************************
NCCL API Supported Flags
************************

The following show all flags which are supported by NCCL APIs.

.. _win_flags:

Window Registration Flags
-------------------------

.. c:macro:: NCCL_WIN_DEFAULT

 Register buffer into NCCL window with default behavior. The default behavior allows users to
 pass any offset to the buffer head address as the input of NCCL collective operations. However,
 this behavior can cause suboptimal performance in NCCL due to the asymmetric buffer usage.

.. c:macro:: NCCL_WIN_COLL_SYMMETRIC

 Register buffer into NCCL window, and users need to guarantee the offset to the buffer head address
 from all ranks must be equal when calling NCCL collective operations. It allows NCCL to operate
 buffer in a symmetric way and provide the best performance.

.. c:macro:: NCCL_WIN_STRICT_ORDERING

  Register buffer into NCCL window while ensuring strict ordering for window operations using the IB Verbs transport.
  This flag is mostly intended for buffers used for GIN VA Signals (see :ref:`devapi_signals`).

.. c:macro:: NCCL_WIN_GIN_ONLY

  Register the window for GIN operations only. Without this flag, registration enables all supported capabilities.
  Use this flag only for windows that will not be used by host collectives, LSA, or CFT operations.

.. c:macro:: NCCL_WIN_CFT_COUNTED

  Register buffer into NCCL window with CFT counted support for use
  in counted operations (see :ref:`CFT counted operations <cft_counted_operations>`). The user cannot exceed the 256GB limit
  of registered memory for counted windows.

.. c:macro:: NCCL_WIN_REQUIRED_ALIGNMENT

  Required alignment, in bytes, of the window's starting offset within its underlying virtual-memory allocation.
  The value is ``4096``. This requirement also applies to counted CFT windows.

.. _cta_policy_flags:

NCCL Communicator CTA Policy Flags
----------------------------------

.. c:macro:: NCCL_CTA_POLICY_DEFAULT

  Use the default CTA policy for NCCL communicator. In this policy, NCCL will automatically adjust resource usage and achieve
  maximal performance. This policy is suitable for most applications.

.. c:macro:: NCCL_CTA_POLICY_EFFICIENCY

  Use the CTA efficiency policy for NCCL communicator. In this policy, NCCL will optimize CTA usage and use minimal
  number of CTAs to achieve the decent performance when possible. This policy is suitable for applications which require
  better compute and communication overlap.

.. c:macro:: NCCL_CTA_POLICY_ZERO

  Use the Zero-CTA policy for NCCL communicator. In this policy, NCCL will use zero CTA whenever it can, even when that choice
  may sacrifice some performance. Select this mode when your application must preserve the maximum number of CTAs for compute kernels.

.. _comm_shrink_flags:

Communicator Shrink Flags
--------------------------

These flags modify the behavior of the ``ncclCommShrink`` operation.

.. c:macro:: NCCL_SHRINK_DEFAULT

   Default behavior. Shrink the parent communicator without affecting ongoing operations.
   Value: ``0x00``.

.. c:macro:: NCCL_SHRINK_ABORT

   First, terminate ongoing parent communicator operations, and then proceed with shrinking the communicator.
   This is used for error recovery scenarios where the parent communicator might be in a hung state.
   Resources of parent comm are still not freed, users should decide whether to call :c:func:`ncclCommAbort` on the parent communicator after shrink.
   Value: ``0x01``.

.. _gin_opt_flags:

GIN Optimization Flags
----------------------

These flags are backend-dependent optimization hints for GIN Device API operations (see :ref:`device_api_gin`).
Backends may ignore flags they do not support. Flags may be combined with a bitwise OR.

.. cpp:enumerator:: ncclGinOptFlagsDefault

   Default behavior; no optional flags are given to the backend.

.. cpp:enumerator:: ncclGinOptFlagsMaySkipCreditCheck

   Allows the backend to skip queue-credit availability checks.
   The caller must ensure sufficient queue capacity for all outstanding requests.

.. cpp:enumerator:: ncclGinOptFlagsAggregateRequests

   A user can specify this flag if more requests are expected in the near future.
   Implementations can reduce overhead by delaying some logic until after the batch is complete.
   For example, if a user posts N requests, this flag can be used for (N - 1) requests.
   However, the Nth request must not use this flag to ensure correctness.

.. cpp:enumerator:: ncclGinOptFlagWarp

   Lets the 32 lanes of a warp post their ``put`` or ``get`` requests together.
   All 32 lanes must make the call together, pass this flag and target the same peer; each lane may transfer a
   different number of bytes.

.. _rma_signal_flags:

RMA Signal Flags
----------------

(Since NCCL 2.33) These flags select the consumer of a signal produced by :c:func:`ncclPutSignal` or
:c:func:`ncclSignal`. Both operations are issued from host code, regardless of the selected consumer.

.. c:macro:: NCCL_SIGNAL_DEFAULT

   Selects the signal consumed by the host API :c:func:`ncclWaitSignal`.
   Value: ``0x00``.

.. c:macro:: NCCL_SIGNAL_DEV_ACCESS

   Selects the signal consumed by :cpp:func:`ncclRma::waitSignal` inside a CUDA kernel.
   See :ref:`device_api_rma` for setup and usage.
   Value: ``0x01``.
