******************************
Device-Initiated Communication
******************************

Starting with version 2.28, NCCL provides a device-side communication API, making it possible to use communication
primitives directly from user CUDA kernels.

Device API
----------

Device API consists of the following modules:

 * **LSA (Load/Store Accessible)** -- for communication between devices accessible via memory load/store operations,
   using CUDA P2P. This includes devices connected over NVLink and some devices connected over PCIe, so long as they
   have P2P connectivity with each other (as indicated by ``nvidia-smi topo -p2p p``). Up to NCCL 2.28.3, the
   availability of LSA was also subject to the :ref:`env_NCCL_P2P_LEVEL` distance check, but that is no longer the case
   with newer versions. See :ref:`LSA <device_api_lsa>`.
 * **Multimem** -- for communication between devices using the hardware multicast feature provided by
   NVLink SHARP (available on some datacenter GPUs since the Hopper generation).
 * **GIN (GPU-Initiated Networking)** -- for communication over the network (since NCCL 2.28.7).
 * **CFT (Compute Fabric Transport)** -- for communication through CUDA fabric logical endpoints
   (since NCCL 2.31). See :ref:`usage_cft`.
 * **Reduce, Broadcast, and Fused Building Blocks** — Building Blocks for Computation-Fused Kernels: reduce, copy
   (broadcast), and reduce-then-copy (see :ref:`device_api_reducecopy` in the API reference).

Requirements
------------

The device API relies on symmetric memory (see :ref:`window_reg`), which in turn depends on GPU virtual memory
management (see :ref:`env_NCCL_CUMEM_ENABLE`) and optionally -- for multimem support -- on NVLink SHARP (see
:ref:`env_NCCL_NVLS_ENABLE`). GIN supports multiple networking backends, each with their own set of requirements.

GIN has the following requirements:

* CUDA 12.2 or later when compiling the GPU code
* NVIDIA GPUs: Volta or newer. NVIDIA GPU drivers >= 510.40.3
* Using GIN for buffers that are backed by multiple ``cuMem`` segments requires DMA-BUF

The GIN **CPU Proxy** backend has the following requirements:

* NVIDIA NICs: CX4 or newer
* GPUDirect RDMA with the internal plugin:

  * If using DMA-BUF, rdma-core >= 34.0.
  * If using nvidia-peermem, Mellanox OFED >= 5.0 or DOCA.

The GIN **GDAKI** backend has the following requirements:

* NVIDIA NICs: CX4 or newer. rdma-core >= 44.0
* GPU Direct RDMA:

  * If using DMA-BUF, linux kernel >= 6.1.
  * If using nvidia-peermem on baremetal, linux kernel >= 5.12 and either Mellanox OFED or DOCA driver.
  * If using nvidia-peermem on virtualized environments, linux kernel >= 6.1 and either Mellanox OFED or DOCA driver.
  * Mellanox OFED and DOCA driver packages may replace some parts of the upstream drivers. If you plan to install any of those packages, you need Mellanox OFED >= 5.8 or DOCA >= 3.1.0.

When using host-backed buffers, the following additional limitations apply:

* Host segments must be allocated with ``CU_MEM_LOCATION_TYPE_HOST_NUMA``.
* DirectNIC is not supported.
* LSA Multimem is not supported.
* Host RMA APIs are not supported.

Using the host RMA API requires CUDA 12.5 or greater.

Building with NCCL_EMIT_LLVM_IR=1 (to generate readable LLVM intermediate representation code) requires CUDA 12.

CFT has the following requirements:

* CUDA 13.3 or later when compiling the GPU code.
* NVIDIA GPUs: Blackwell or newer. NVIDIA GPU drivers >= 610.43.02

See :ref:`usage_cft` and :ref:`device_api_cft` for CFT setup and API details.

Cross-Version Compatibility
----------------------------
NCCL assumes the compile-time version of the device code is the same as the compile-time version of the
corresponding host code (i.e., the call to :c:func:`ncclDevCommCreate`).
Starting with NCCL 2.29, the host-side structures are versioned, to enable
cross-version compatibility checks. In general, the compile-time version cannot be
newer than the runtime version (e.g., the version of ``libnccl.so``). As of NCCL 2.29,
backwards compatibility is supported for kernels utilizing LSA and multimem, i.e.,
a kernel compiled with NCCL 2.29.2/2.29.3 should continue to work when running
with NCCL 2.29.7.  Kernels utilizing GIN are currently not backwards compatible and
need to be recompiled when NCCL is upgraded.

Host-Side Setup
---------------

To perform communication from the device kernel, a device communicator needs to be created first, using
:c:func:`ncclDevCommCreate`.
Data transfer operations on buffers require symmetric memory windows (see :ref:`window_reg`). A custom
communication kernel can then be launched using the standard CUDA syntax. The code excerpt below demonstrates
these steps:

.. code:: C

  int main() {
    [...]
    NCCLCHECK(ncclCommInitRank(&comm, nranks, id, rank));

    /* Buffer initialization and window creation */
    char* buffer;
    size_t size = 256*1048576;
    NCCLCHECK(ncclMemAlloc((void**)&buffer, size));
    ncclWindow_t win;
    NCCLCHECK(ncclCommWindowRegister(comm, buffer, size, &win, NCCL_WIN_COLL_SYMMETRIC));

    /* Get device communicator */
    ncclDevComm devComm;
    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    int nCTAs = 16;
    reqs.lsaBarrierCount = nCTAs;
    NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));

    /* Launch user kernel */
    customKernel<<<nCTAs, 512>>>(devComm, win);
    [...]
  }

Depending on the kernel and application requirements, the same window can be used for input and output, or multiple
windows may be needed. When creating a device communicator, the resources that the kernel will need should be specified
via the requirements list (see :c:type:`ncclDevCommRequirements`). In the above example we specify just the number of
barriers that our LSA kernel will need, in this case one for each CTA the kernel
is to be launched on (16, each CTA running 512 threads).

Simple LSA Kernel
-----------------

.. code:: C

  template <typename T>
  __global__ void inPlaceAllReduceKernel(ncclDevComm devComm, ncclWindow_t win, size_t offset, size_t count) {
    ncclLsaBarrierSession<ncclCoopCta> bar { ncclCoopCta(), devComm, ncclTeamTagLsa(), blockIdx.x };
    bar.sync(ncclCoopCta(), cuda::memory_order_acquire);

    const int rank = devComm.lsaRank, nRanks = devComm.lsaSize;
    const int globalTid = threadIdx.x + blockDim.x * (rank + blockIdx.x * nRanks);
    const int globalNthreads = blockDim.x * gridDim.x * nRanks;

    for (size_t o = globalTid; o < count; o += globalNthreads) {
      T v = 0;
      for (int peer = 0; peer < nRanks; peer++) {
        T* inputPtr = (T*)ncclGetLsaPointer(win, offset, peer);
        v += inputPtr[o];
      }
      for (int peer = 0; peer < nRanks; peer++) {
        T* outputPtr = (T*)ncclGetLsaPointer(win, offset, peer);
        outputPtr[o] = v;
      }
    }

    bar.sync(ncclCoopCta(), cuda::memory_order_release);
  }

The above code excerpt shows a simple device kernel -- an in-place variant (the input buffer is reused for the output)
of AllReduce, utilizing LSA support (data is transferred via memory load/store instructions).

The start of the buffer is specified as a (byte-based) *offset* within the previously registered window *win* (see
:ref:`window_reg`); the buffer consists of *count* elements of type *T*.

Before the kernel can start processing data, it needs to ensure that all participants are ready. It creates a memory
barrier session *bar* (see :cpp:class:`ncclLsaBarrierSession`) and uses it to synchronize across all the threads of the CTA
(``ncclCoopCta()``; see :ref:`devapi_coops`) and the ranks of the communicator (*devComm*). ``ncclTeamTagLsa`` indicates
the subset of ranks the barrier will apply to (see :ref:`devapi_teams`) -- this kernel assumes that all ranks are
LSA-connected. *blockIdx.x* is the CTA's local index, used to select the barrier.

The kernel then calculates a globally unique index for each thread as well as the overall thread count, and can finally
start processing data, using an all-to-all communication pattern. In each iteration of the outer loop, every
participating thread loads a single input element from each communicator rank (the first inner loop).
:cpp:func:`ncclGetLsaPointer` is used to calculate the locally-accessible
address of the start of the buffer within each rank (remote device memory was previously mapped into the local address
space -- see :ref:`window_reg`). Extracted input data is accumulated and the result is stored back at each rank (the
second inner loop). Before the
kernel terminates, another memory synchronization needs to take place to ensure that all participants have finished
processing their data.

Note that this simple implementation would likely fall short of achieving the peak bandwidth, as it utilizes neither
vectorization nor loop unrolling. For optimized LSA reduce, copy, and fused reduce-then-copy building blocks (e.g. for
AllReduce, AllGather, ReduceScatter), see :ref:`device_api_reducecopy` in the Device API reference.

Multimem Device Kernel
----------------------

.. code-block:: C
  :emphasize-lines: 6,13,15,17-18

  int main() {
    [...]
    reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    int nCTAs = 16;
    reqs.lsaBarrierCount = nCTAs;
    reqs.lsaMultimem = true;
    NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));
    [...]
  }

  template <typename T>
  __global__ void inPlaceAllReduceKernel(ncclDevComm devComm, ncclWindow_t win, size_t offset, size_t count) {
    ncclLsaBarrierSession<ncclCoopCta> bar { ncclCoopCta(), devComm, ncclTeamTagLsa(), blockIdx.x, /*multimem*/true };
    [...]
    T* mmPtr = (T*)ncclGetLsaMultimemPointer(win, offset, devComm);
    for (size_t o = globalTid; o < count; o += globalNthreads) {
      T v = multimem_sum(mmPtr+o);
      multimem_st(mmPtr+o, v);
    }
    [...]
  }

The above code excerpt demonstrates modifications needed to the earlier code segments to enable multimem support (the
lines with critical changes are highlighted). On the host
side, ``lsaMultimem`` needs to be set in the requirements prior to creating the device communicator
(:c:func:`ncclDevCommCreate` will fail if the necessary hardware support is unavailable).

Within the device kernel, we can switch the memory barrier to a multimem-optimized variant by adding an extra argument
to the constructor. The processing loop is actually simpler with multimem: :cpp:func:`ncclGetLsaMultimemPointer` needs to
be invoked just once per kernel. The returned multicast memory pointer enables access to the device memory of all the
ranks of the communicator without having to iterate over them, and the data can be reduced in hardware. To keep this
example simple, the implementations of ``multimem_sum`` and ``multimem_st`` are not included; they need to be
implemented using PTX, e.g., ``multimem.ld_reduce.global.add`` and ``multimem.st.global``.

.. _devapi_coops:

Thread Groups
-------------

Many functions in the device API take a thread cooperative group (*coop*) as input to indicate which threads within the CTA
take part in the operation. NCCL's coop types follow the same interface as
`CUDA Cooperative Groups <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups>`_ --
``thread_rank()``, ``size()``, and ``sync()`` -- so a CUDA cooperative group, or any user-defined class providing that
interface, can be passed wherever a coop is expected. Common predefined choices are
``ncclCoopThread()``, ``ncclCoopWarp()``, and ``ncclCoopCta()``. Other thread-group choices and helpers are
listed below.

.. cpp:struct:: template<int nThreadsPow2> ncclCoopTile

   An aligned group of *nThreadsPow2* consecutive lanes within a warp. The size must be a positive power
   of two no greater than 32. ``ncclCoopThread`` and ``ncclCoopWarp`` are aliases for sizes 1 and 32.

.. cpp:struct:: ncclCoopLanes

   .. cpp:function:: ncclCoopLanes(uint32_t lmask = ~0u)

      Selects lanes within the calling warp using *lmask*. Only selected lanes participate, and every
      participating lane must supply the same mask.

.. cpp:struct:: ncclCoopWarpSpan

   .. cpp:function:: ncclCoopWarpSpan(int warp0, int nWarps, int id)

      Selects *nWarps* consecutive warps of the CTA, starting at *warp0*. The group must fit within the CTA.
      *id* must be in ``[0, 15)``. Two distinct warp spans with the same *id* must not execute collectives
      concurrently within the same CTA.

.. cpp:function:: ncclCoopLanes ncclCoopCoalesced()

   Returns the currently active lanes of the calling warp. Keep the returned group consistent across
   all participants of an operation.

.. cpp:function:: template<typename Coop> ncclCoopTile<32> ncclCoopCoalesced(Coop coop)
.. cpp:function:: ncclCoopLanes ncclCoopCoalesced(ncclCoopLanes coop)
.. cpp:function:: template<int nThreads> ncclCoopTile<nThreads> ncclCoopCoalesced(ncclCoopTile<nThreads> coop)

   Selects a warp-sized group within *coop*. For a tile or lane-mask group, preserves that group.
   The return type depends on the supplied group.

.. cpp:function:: template<int nThreadsPow2> uint32_t ncclCoopGetLaneMask(ncclCoopTile<nThreadsPow2> coop)
.. cpp:function:: uint32_t ncclCoopGetLaneMask(ncclCoopLanes coop)
.. cpp:function:: uint32_t ncclCoopGetLaneMask(ncclCoopWarpSpan coop)
.. cpp:function:: uint32_t ncclCoopGetLaneMask(ncclCoopCta coop)

   Returns the participating lane mask for a tile or lane-mask group. For CTA and warp-span groups,
   returns a mask containing all 32 lanes.

.. cpp:function:: template<int nThreads> bool ncclCoopIsThread(ncclCoopTile<nThreads> coop)
.. cpp:function:: bool ncclCoopIsThread(ncclCoopLanes coop)
.. cpp:function:: bool ncclCoopIsThread(ncclCoopWarpSpan coop)
.. cpp:function:: bool ncclCoopIsThread(ncclCoopCta coop)

   Reports whether the group type identifies exactly one participating thread at compile time.

.. cpp:function:: template<int nThreads> bool ncclCoopWithinWarp(ncclCoopTile<nThreads> coop)
.. cpp:function:: bool ncclCoopWithinWarp(ncclCoopLanes coop)
.. cpp:function:: bool ncclCoopWithinWarp(ncclCoopWarpSpan coop)
.. cpp:function:: bool ncclCoopWithinWarp(ncclCoopCta coop)

   Reports whether the group type is confined to a single warp.

.. cpp:function:: template<int nThreads, typename T> T ncclCoopBcast(ncclCoopTile<nThreads> coop, T value, int root, bool entrySync = true)
.. cpp:function:: template<typename T> T ncclCoopBcast(ncclCoopLanes coop, T value, int root, bool entrySync = true)
.. cpp:function:: template<typename T> T ncclCoopBcast(ncclCoopWarpSpan coop, T value, int root, bool entrySync = true)
.. cpp:function:: template<typename T> T ncclCoopBcast(ncclCoopCta coop, T value, int root, bool entrySync = true)

   Broadcasts *value* from group rank *root*. All group members must participate with the same *root*,
   which must be a valid group rank. For CTA and warp-span groups, ``sizeof(T)`` must be at most 16 bytes.
   If *entrySync* is false, callers must ensure the group has already synchronized before the broadcast.

**Non-collective calls.** Not every function that takes a *coop* uses all of its threads to perform the operation.
For functions such as :cpp:func:`ncclGin::put`, :cpp:func:`ncclGin::signal`, and :cpp:func:`ncclGin::waitSignal`,
every thread that is a member of the coop must call the function together, passing the same arguments, but only a
single thread of the coop actually performs the operation; the other member threads simply block on
entry and exit via ``coop.sync()``, so that the whole coop observes a consistent state before and after the call.
This means passing a larger coop (e.g. ``ncclCoopCta()`` instead of a single thread) does **not** parallelize the
operation itself (e.g. it will not speed up a single ``put``'s data transfer) -- its purpose is to let a warp or CTA
synchronize around a single logical operation. ``ncclGin::put`` and similar functions (e.g. ``get``, ``putValue``,
``signal``) default their *coop* argument to ``ncclCoopThread()``, whereas ``waitSignal`` and ``waitCounter`` take
*coop* as a required argument instead (no default).

**Collective calls.** :cpp:func:`ncclGin::multicast` is different: each thread of the coop passes its own
destination, and the threads that have one issue their transfers themselves, so the work is spread across the coop.

A few functions use the coop for a different purpose: for example, :cpp:func:`ncclGin::flush` performs an acquire
that, by default, waits for any ``put`` that is executed-before it from the calling thread's perspective (``put``
itself performs a release). What changes with the coop argument is not which puts *can* be drained, but which
threads establish that executed-before relationship: calling ``flush`` with a CTA-wide coop (e.g. ``ncclCoopCta()``)
has every thread of the CTA join a ``coop.sync()`` before the drain, so puts issued by any thread of the CTA --
including ones issued individually with ``ncclCoopThread()`` -- are guaranteed executed-before the flush. Calling
``flush`` with ``ncclCoopThread()`` skips that cross-thread synchronization, so only puts the calling thread already
knows to be executed-before (its own, or others made visible by some other synchronization) are guaranteed drained.

Check each function's reference entry for its exact behavior.

.. _devapi_teams:

Teams
-----

To address remote ranks or perform barriers, NCCL refers to subsets of ranks within a communicator as "teams".
NCCL provides five predefined ones:

 * ``ncclTeamWorld()`` -- the "world" team, encompassing all the ranks of a given communicator.
 * ``ncclTeamLsa()`` -- all the peers accessible from the local rank using load/store operations.
 * ``ncclTeamRail()`` -- the set of peers that have the same rank number within their LSA team (a rail team is
   orthogonal to an LSA team).
 * ``ncclTeamCft()`` -- the CFT team for CUDA fabric logical endpoint unicast operations.
 * ``ncclTeamCftMultimem()`` -- the CFT team for CUDA fabric logical endpoint multicast operations.

The ``ncclTeam`` structure contains fairly self-explanatory elements ``nRanks``, ``rank``, and ``stride``. The device
API contains functions to verify team membership, convert rank numbers between teams, etc. The world and LSA teams are
always contiguous (stride ``1``), whereas the rail team is typically not -- its stride equals the size of the LSA team
(the assumption is thus that each rank *n* within the local LSA team has direct network connectivity with corresponding
ranks *n* of all remote LSA teams).

Team descriptor
^^^^^^^^^^^^^^^

Team functions are available in host code with a :c:type:`ncclComm_t`
argument and, where noted, in device code with a :c:type:`ncclDevComm`
argument.

.. cpp:struct:: ncclTeam

   Describes a team relative to the calling rank.

   .. cpp:member:: int nRanks

      Number of ranks in the team.

   .. cpp:member:: int rank

      Index of the calling rank in the team.

   .. cpp:member:: int stride

      Stride between consecutive team members in the rank space used to define the team.

   ``ncclTeam_t`` is a typedef of ``ncclTeam``.

Team tags
^^^^^^^^^

.. cpp:struct:: ncclTeamTagWorld
.. cpp:struct:: ncclTeamTagLsa
.. cpp:struct:: ncclTeamTagRail

   Empty tag types selecting the world, LSA, or rail team in APIs whose
   overload is chosen by team kind, such as barrier-session constructors.

CFT teams
^^^^^^^^^

CFT-specific teams and layout modes are documented under
:ref:`CFT Teams <device_api_cft_teams>`.

Rank conversion
^^^^^^^^^^^^^^^

The following functions do not communicate or synchronize. They perform
arithmetics on team descriptors. Except where explicitly stated, callers must
provide a valid rank in the source team. :cpp:func:`ncclTeamRankIsMember` and
:cpp:func:`ncclTeamRankToTeam` are callable from host and device code.

.. cpp:function:: bool ncclTeamRankIsMember(ncclTeam_t a, ncclTeam_t b, int bPeer)

   Returns ``true`` if rank *bPeer* of team *b* is also a member of team *a*.

.. cpp:function:: int ncclTeamRankToTeam(ncclTeam_t a, ncclTeam_t b, int bPeer)

   Converts rank *bPeer* in team *b* to its rank index in team *a*. Call
   :cpp:func:`ncclTeamRankIsMember` first if membership is not already known.
   The result is undefined if the rank is not a member of *a*.

.. cpp:function:: int ncclTeamRankToWorld(ncclDevComm const& comm, ncclTeam team, int rank)
.. c:function:: int ncclTeamRankToWorld(ncclComm_t comm, ncclTeam_t team, int rank)

   Converts *rank* in *team* to a world rank in *comm*. The input rank must be
   a valid member of *team*.

.. cpp:function:: int ncclTeamRankToLsa(ncclDevComm const& comm, ncclTeam team, int rank)
.. c:function:: int ncclTeamRankToLsa(ncclComm_t comm, ncclTeam_t team, int rank)

   Converts *rank* in *team* to a rank in the calling rank's LSA team. The
   result is meaningful only when that rank belongs to the LSA team. The host
   overload returns ``-1`` if initialization of the communicator's device
   state fails.

Team construction
^^^^^^^^^^^^^^^^^

.. cpp:function:: ncclTeam_t ncclTeamInnerFactor(ncclTeam_t parent, int innerSize)

   Splits the *parent* team into inner teams of *innerSize* consecutive ranks and
   returns the inner team containing the calling rank. The returned team has
   *innerSize* ranks and stride ``parent.stride``. *innerSize* must be positive
   and divide ``parent.nRanks``.

.. cpp:function:: ncclTeam_t ncclTeamOuterFactor(ncclTeam_t parent, int innerSize)

   Treats consecutive groups of *innerSize* ranks as inner teams and returns
   the outer team containing the calling rank's position across those groups.
   The result has ``parent.nRanks / innerSize`` ranks and stride
   ``parent.stride * innerSize``. *innerSize* must be positive and divide
   ``parent.nRanks``.

.. cpp:function:: int ncclTeamRankInDifference(ncclTeam_t parent, ncclTeam_t subset, int index)

   Interprets *parent* and *subset* as sets of ranks and returns, as an index in
   *parent*, element *index* of ``parent - subset``. *subset* must be a subset
   of *parent*, and *index* must be in
   ``[0, parent.nRanks - subset.nRanks)``. The function does not validate
   these preconditions.

.. _devapi_segment_types:

Segment Types
-------------

The ``SegmentType`` template parameter of :cpp:func:`ncclGin::put` and :cpp:func:`ncclGin::get` describes the physical memory composition
of the source and destination virtual addresses.  Three tag types are defined:

* ``ncclGin_SegmentDevice`` (default) — the virtual addresses only contain ``cuMem`` segments of type ``CU_MEM_LOCATION_TYPE_DEVICE``.
* ``ncclGin_SegmentHostNuma`` — the virtual addresses only contain ``cuMem`` segments of type ``CU_MEM_LOCATION_TYPE_HOST_NUMA``.
* ``ncclGin_SegmentMixed`` — the virtual addresses contain a mix of ``CU_MEM_LOCATION_TYPE_DEVICE`` and ``CU_MEM_LOCATION_TYPE_HOST_NUMA`` segments.

Host-Accessible Device Pointer Functions
----------------------------------------

Starting with version 2.29, NCCL provides host-accessible functions that enable host code to obtain pointers to LSA
memory regions.

The four functions are :c:func:`ncclGetLsaMultimemDevicePointer` (multimem base pointer),
:c:func:`ncclGetMultimemDevicePointer` (multimem base pointer with custom handle),
:c:func:`ncclGetLsaDevicePointer` (LSA peer pointer), and :c:func:`ncclGetPeerDevicePointer`
(world rank peer pointer). Functions automatically discover the associated communicator from
the window object and return ``ncclResult_t`` error codes.

Usage Example:

.. code:: C

  int main() {
    [...]
    // Allocate symmetric memory buffer
    char* buffer;
    size_t size = 256 * 1024 * 1024;  // 256 MB buffer
    NCCLCHECK(ncclMemAlloc((void**)&buffer, size));

    // Create window with the allocated buffer
    ncclWindow_t win;
    NCCLCHECK(ncclCommWindowRegister(comm, buffer, size, &win, NCCL_WIN_COLL_SYMMETRIC));

    // Get host-accessible pointers
    void* multimemPtr;
    void* lsaPtr;
    void* peerPtr;

    // Get multimem pointer (returns nullptr if multimem not supported)
    NCCLCHECK(ncclGetLsaMultimemDevicePointer(win, 0, &multimemPtr));
    if (multimemPtr == nullptr) {
        // Multimem not available, use fallback
    }

    // Get LSA pointer for peer 1
    NCCLCHECK(ncclGetLsaDevicePointer(win, 0, 1, &lsaPtr));

    // Get peer pointer for world rank 2
    NCCLCHECK(ncclGetPeerDevicePointer(win, 0, 2, &peerPtr));

    // Use pointers in custom kernels or legacy code
    customKernel<<<nCTAs, 256>>>(multimemPtr, lsaPtr, peerPtr);

    // Cleanup
    NCCLCHECK(ncclCommWindowDeregister(comm, &win));
    // Device pointers are invalidated after window deregistration
    NCCLCHECK(ncclMemFree(buffer));
    [...]
  }

Important notes: Pointer lifetime is limited to the shorter of Window and Communicator lifetime. Functions should be called once
and pointers cached for reuse. For detailed function documentation, see :ref:`device_api_host_functions`.

GIN Device Kernel
-----------------

The following illustrates pure GIN AlltoAll: all peer data moves over the network. The host creates a :c:type:`ncclDevComm` with
GIN-specific resources, registers symmetric memory windows (see :ref:`window_reg`), and launches a kernel that performs the
collective using GIN.

.. code-block:: C
  :emphasize-lines: 8-11,15-45

  // Grid width (CTAs). Must match reqs.worldGinBarrierCount and reqs.ginSignalCount.
  #define NCCL_DEVICE_CTA_COUNT 16
  #define NCCL_DEVICE_THREADS_PER_CTA 512

  int main() {
    [...]
    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.worldGinBarrierCount = NCCL_DEVICE_CTA_COUNT;
    reqs.ginSignalCount = NCCL_DEVICE_CTA_COUNT;
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));
    [...]
  }

  template <typename T>
  __global__ void PureGinAlltoAllKernel(ncclWindow_t sendwin, size_t sendoffset,
                                        ncclWindow_t recvwin, size_t recvoffset,
                                        size_t count, struct ncclDevComm devComm) {
    int ginContext = 0; // single context for simplicity
    unsigned int signalIndex = blockIdx.x;
    ncclGin gin { devComm, ginContext };
    uint64_t signalValue = gin.readSignal(signalIndex);

    ncclGinBarrierSession<ncclCoopCta> bar { ncclCoopCta(), gin, ncclTeamTagWorld(), blockIdx.x };
    bar.sync(ncclCoopCta(), cuda::memory_order_acquire, ncclGinFenceLevel::None);

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int nthreads = blockDim.x * gridDim.x;

    const size_t size = count * sizeof(T);
    for (int r = tid; r < devComm.nRanks; r += nthreads) {
      gin.put(ncclTeamWorld(devComm), r,
          recvwin, recvoffset + devComm.rank * size,
          sendwin, sendoffset + r * size,
          size, ncclGin_WeakSignalInc{signalIndex});
    }

    // Wait only on the CTA whose blockIdx.x (signalIndex) accumulates all puts to this rank.
    int receivingCta = (devComm.rank % nthreads) / blockDim.x;
    if (blockIdx.x == receivingCta)
      gin.waitSignal(ncclCoopCta(), signalIndex, signalValue + devComm.nRanks);

    gin.flush(ncclCoopCta());
    bar.sync(ncclCoopCta(), cuda::memory_order_release, ncclGinFenceLevel::None);
  }

The above code excerpt shows the GIN-related host setup for NCCL 2.30 and later (highlighted lines) together with the
``PureGinAlltoAllKernel`` kernel definition. GPU-initiated networking is available since NCCL 2.28.7. Version-specific host and
kernel changes for older NCCL builds are summarized under :ref:`deviceapi_gin_compat` at the end of this section.

In :c:type:`ncclDevCommRequirements`, :c:member:`ncclDevCommRequirements.worldGinBarrierCount` reserves slots for :cpp:class:`ncclGinBarrierSession`
(network-side barriers) and :c:member:`ncclDevCommRequirements.ginSignalCount` reserves per-CTA signals for completion. Both are set to the number of CTAs
in the launch grid (here ``NCCL_DEVICE_CTA_COUNT``), matching ``gridDim.x``, so each thread block uses
``blockIdx.x`` as its barrier index and signal index. GIN relies on these
barriers and signals for cross-rank synchronization and for tracking asynchronous work. Set ``ginConnectionType`` to
:c:enumerator:`NCCL_GIN_CONNECTION_FULL <ncclGinConnectionType_t.NCCL_GIN_CONNECTION_FULL>` to connect each rank to all peers (see :c:enum:`ncclGinConnectionType_t`).
:c:func:`ncclDevCommCreate` fails if GIN cannot be provided.

On the device, GIN barriers synchronize across ranks over the network. Each thread block uses ``blockIdx.x`` to select its
barrier so blocks can coordinate with corresponding blocks on other nodes. A single GIN context is used here. Construct
:cpp:class:`ncclGin` with context index ``0``. Each thread block reads its own per-CTA signal slot (``signalIndex == blockIdx.x``)
before :cpp:func:`bar.sync <ncclGinBarrierSession::sync>` at kernel entry. The :cpp:class:`ncclGinBarrierSession`
uses ``ncclTeamTagWorld()`` and ``blockIdx.x``. The barrier ensures all ranks are ready before the AlltoAll exchange (:cpp:func:`bar.sync <ncclGinBarrierSession::sync>`
at kernel entry).

Unlike AllReduce-style kernels, for AlltoAll the per-thread index only needs to be unique *within this rank*. That index
then selects the destination peer. The main data transfer is performed using the one-sided :cpp:func:`ncclGin::put`, launched in parallel on all
participating threads with one :cpp:func:`ncclGin::put` per destination peer. The loop is needed whenever the communicator size
exceeds the number of threads that take part in the loop (here, ``threadIdx.x + blockIdx.x * blockDim.x`` stepping by
``blockDim.x * gridDim.x``). :cpp:func:`ncclGin::put` takes the usual arguments: destination rank, destination and source windows and
offsets, transfer size, and optional actions. This example passes ``ncclGin_WeakSignalInc{signalIndex}`` as *remoteAction* so the
destination rank receives one completion increment once the payload is settled. The receiver waits for the count of completed
incoming puts for that signal slot.

Each CTA uses ``signalIndex = blockIdx.x`` on its outgoing :cpp:func:`ncclGin::put` operations. On the destination rank, each
peer's :cpp:func:`ncclGin::put` contributes one increment to the signal slot indexed by that sender CTA's ``blockIdx.x``. All CTAs
participate in issuing :cpp:func:`ncclGin::put`, but only the *receiving CTA*, a single thread block on this rank, must
observe completion for that rank's signal slot. The kernel sets ``receivingCta = (devComm.rank % nthreads) / blockDim.x`` so
that exactly that thread block runs :cpp:func:`ncclGin::waitSignal` for ``signalIndex == receivingCta``. Every other CTA skips
:cpp:func:`ncclGin::waitSignal` and only issues :cpp:func:`ncclGin::put` and later :cpp:func:`ncclGin::flush`.

Once the signal watched by ``receivingCta`` has been incremented ``nRanks`` times, every peer has deposited its contribution into
this rank's receive buffer and the buffer is ready for consumption. That CTA's :cpp:func:`ncclGin::waitSignal` blocks until that threshold
using ``signalValue + devComm.nRanks``, because each peer issues one inbound :cpp:func:`ncclGin::put` that advances this rank's counter
for that ``signalIndex``. Before terminating, the kernel still calls :cpp:func:`ncclGin::flush` on all CTAs to
commit outstanding outgoing :cpp:func:`ncclGin::put` operations. While :cpp:func:`ncclGin::flush` does not guarantee full remote completion of every
side effect, it does ensure the local send buffer is safe to reuse from this kernel's perspective. After :cpp:func:`ncclGin::waitSignal`
and :cpp:func:`ncclGin::flush`, :cpp:func:`bar.sync <ncclGinBarrierSession::sync>` runs again. The barrier is added so that all ranks complete the collective before any
rank exits the kernel.

.. _deviceapi_gin_multi_backend:

Multiple GIN Backends
^^^^^^^^^^^^^^^^^^^^^

A single communicator can load more than one GIN backend at a time (for example, both
:c:enumerator:`NCCL_GIN_TYPE_PROXY <ncclGinType_t.NCCL_GIN_TYPE_PROXY>` and
:c:enumerator:`NCCL_GIN_TYPE_GDAKI <ncclGinType_t.NCCL_GIN_TYPE_GDAKI>`).
Each :c:type:`ncclDevComm` only supports a single backend. To use several backends concurrently,
create one device communicator per backend and drive each with its own :cpp:class:`ncclGin` object.

Call :c:func:`ncclCommQueryProperties` and inspect :c:member:`ncclCommProperties_t.ginSupport` to discover which
backends are available before requesting one:

.. code-block:: C

  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCLCHECK(ncclCommQueryProperties(comm, &props));

  bool hasProxy = props.ginSupport[NCCL_GIN_TYPE_PROXY];
  bool hasGdaki = props.ginSupport[NCCL_GIN_TYPE_GDAKI];

Request a specific backend for a device communicator by setting :c:member:`ncclDevCommRequirements.ginType`; leave
it at the default :c:enumerator:`NCCL_GIN_TYPE_NONE <ncclGinType_t.NCCL_GIN_TYPE_NONE>` to accept whichever backend
the communicator picks. :c:func:`ncclDevCommCreate` fails if the requested backend is not supported.

.. code-block:: C

  ncclDevCommRequirements reqsProxy = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqsProxy.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  reqsProxy.ginSignalCount = 1;
  reqsProxy.ginType = NCCL_GIN_TYPE_PROXY;
  NCCLCHECK(ncclDevCommCreate(comm, &reqsProxy, &devCommProxy));

  ncclDevCommRequirements reqsGdaki = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqsGdaki.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
  reqsGdaki.ginSignalCount = 1;
  reqsGdaki.ginType = NCCL_GIN_TYPE_GDAKI;
  NCCLCHECK(ncclDevCommCreate(comm, &reqsGdaki, &devCommGdaki));

On the device, construct one :cpp:class:`ncclGin` per device communicator. Signal and counter indices are local
to each device communicator, so ``signal 0`` on ``devCommProxy`` is independent from ``signal 0`` on
``devCommGdaki``:

.. code-block:: C

  __global__ void multiBackendPutKernel(ncclDevComm devCommProxy, ncclDevComm devCommGdaki,
                                        ncclWindow_t window, size_t offsetProxy, size_t offsetGdaki) {
    ncclTeam world = ncclTeamWorld(devCommProxy);
    ncclGin ginProxy { devCommProxy, 0 };
    ncclGin ginGdaki { devCommGdaki, 0 };
    ncclGinSignal_t sig = 0; // signal 0 in each devComm's own signal table

    if (world.rank == 0) {
      ginProxy.put(world, 1, window, offsetProxy, window, offsetProxy, sizeof(uint64_t),
                   ncclGin_WeakSignalInc{sig});
      ginGdaki.put(world, 1, window, offsetGdaki, window, offsetGdaki, sizeof(uint64_t),
                   ncclGin_WeakSignalInc{sig});
    }
    if (world.rank == 1) {
      ginProxy.waitSignal(ncclCoopThread(), sig, 1);
      ginGdaki.waitSignal(ncclCoopThread(), sig, 1);
    }
  }

.. _deviceapi_gin_compat:

Compatibility adjustments
^^^^^^^^^^^^^^^^^^^^^^^^^

The host setup, kernel, and explanation above reflect the NCCL 2.30 version and later. When targeting an older build, use
the following as needed.

* **GPU-initiated networking (GIN) baseline** — GIN is available since NCCL 2.28.7. :c:func:`ncclDevCommCreate` and
  :cpp:class:`ncclGin` require a communicator that supports the device API and GIN.

* **Before NCCL 2.30 — no** ``worldGinBarrierCount`` — :cpp:class:`ncclGinBarrierSession` was only usable for rail
  connectivity, with the corresponding :c:member:`railGinBarrierCount <ncclDevCommRequirements.railGinBarrierCount>`. For world-team GIN barriers,
  set :c:member:`barrierCount <ncclDevCommRequirements.barrierCount>` to the number of CTAs (same as ``gridDim.x``). In the kernel, use the hybrid
  ``ncclBarrierSession`` with ``ncclTeamTagWorld()`` together with :cpp:class:`ncclGin` instead of
  :cpp:class:`ncclGinBarrierSession` with ``ncclTeamTagWorld()``.

* **Before NCCL 2.29.7 — no** :c:member:`ginConnectionType <ncclDevCommRequirements.ginConnectionType>` — Set :c:member:`ginForceEnable <ncclDevCommRequirements.ginForceEnable>` to ``true`` to enable full GIN
  connectivity (equivalent to :c:enumerator:`NCCL_GIN_CONNECTION_FULL <ncclGinConnectionType_t.NCCL_GIN_CONNECTION_FULL>` once :c:member:`ginConnectionType <ncclDevCommRequirements.ginConnectionType>` exists). The
  :c:member:`ginConnectionType <ncclDevCommRequirements.ginConnectionType>` field is available starting with NCCL 2.29.7 (see :c:type:`ncclDevCommRequirements` in
  :ref:`device_api_setup`).

* **Deprecated** :c:member:`ginForceEnable <ncclDevCommRequirements.ginForceEnable>` — Prefer :c:member:`ginConnectionType <ncclDevCommRequirements.ginConnectionType>` on NCCL 2.29.7 and later. ``ginForceEnable``
  is deprecated since NCCL 2.29.7.
