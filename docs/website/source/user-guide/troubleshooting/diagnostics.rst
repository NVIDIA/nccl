***********
Diagnostics
***********

.. highlight:: none

As of v2.31, NCCL provides a set of built-in diagnostics that can be helpful in identifying
the source of problems observed when running NCCL applications. The diagnostics fall into two
categories:

* **RAS diagnostics** passively collect and compare state information (GPU, CUDA driver, and NCCL
  configuration) across ranks, without exercising NCCL data paths.
* **Active diagnostics** exercise actual communication paths between GPUs to verify that they
  function correctly.

Ideally NCCL diagnostics should be the first course of action when troubleshooting NCCL problems.

The DIAG debug subsystem covers detailed information from both active and RAS diagnostics. Enable
these debug logs with ``NCCL_DEBUG=INFO`` (or ``TRACE``) and ``NCCL_DEBUG_SUBSYS=DIAG`` (or ``ALL``).
Selecting DIAG controls logging only; diagnostics must be triggered separately as described below.
Basic reports with the ``NCCL DIAG`` prefix bypass debug filtering: initialization reports go to
standard output, while on-demand RAS reports are returned over the RAS client connection.

RAS Diagnostics
---------------

RAS diagnostics provide a readiness probe for NCCL jobs by checking the selected GPU, CUDA driver,
and NCCL configuration information across ranks. They are part of the RAS subsystem and are
documented in :ref:`ras_diagnostics`.

Active Diagnostics
------------------

Active diagnostics verify that the communication paths NCCL intends to use actually work, by
exchanging data over them and validating the outcome. They run during communicator initialization,
helping diagnose problems that would otherwise surface only later, as hangs, data corruption, or
hard-to-attribute failures of collective operations. Because the checks run before any application
traffic, a reported failure indicates a problem in the system itself — e.g., in the GPU, the
interconnect, or the driver/system configuration — rather than in the application.

Running Active Diagnostics
^^^^^^^^^^^^^^^^^^^^^^^^^^

Active diagnostics are disabled by default. To run them, set ``NCCL_RUN_DIAGNOSTICS=1`` before
starting the application:

.. code::

  NCCL_RUN_DIAGNOSTICS=1 <application> [arguments]

The diagnostics run at each communicator initialization. The report is printed to the standard
output of the process hosting rank 0 of the communicator; each report line is prefixed with
``NCCL DIAG``. A run with no reported issues might look like:

.. code::

  NCCL DIAG === NCCL Diagnostics ===
  NCCL DIAG [OK]   p2p: verified P2P access in both directions between every GPU pair (56 peer accesses)
  NCCL DIAG NCCL diagnostics completed in 245.3 ms across 8 ranks

Result lines use the following tags:

* ``[OK]`` indicates that a check completed without reporting an issue.
* ``[INFO]`` identifies a condition that may require review, such as a failed verification or a
  check that could not be completed.

For a partial P2P result, the summary reports the number of GPU-to-GPU peer accesses that passed
verification out of the total number tested:

.. code::

  NCCL DIAG [INFO] p2p: only 52/56 GPU-to-GPU peer accesses passed verification

Diagnostics are informational only: a reported issue does not abort communicator initialization.

Available Checks
^^^^^^^^^^^^^^^^

P2P Check
"""""""""

The P2P check verifies direct Peer-to-Peer (P2P) access between GPUs. For every pair of GPUs in the
communicator that NCCL expects to communicate directly (e.g., over NVLink or PCIe), each GPU reads
from and writes to its peer, and the diagnostic validates the transferred data. The summary counts
each direction as one peer access. GPU pairs that communicate through an intermediate GPU rather
than direct peer access are excluded from the summary; their ``reason=indirect`` skip records are
available with ``NCCL_DEBUG=INFO`` and ``NCCL_DEBUG_SUBSYS=DIAG`` (or ``ALL``).

The P2P summary is printed directly to stdout by rank 0, independently of debug filtering.
Individual pair failures are reported only through the DIAG debug subsystem. When peer verification fails and DIAG
details are disabled by the debug level or subsystem filter, rank 0 prints one hint per run showing
how to enable them. The DIAG debug subsystem provides
failure types and affected source/destination ranks, connection paths and handles, expected and
observed values, and troubleshooting guidance, as well
as import, skip, and operation start/success records. These details use the normal debug output
and respect ``NCCL_DEBUG_FILE``. To enable them, use:

.. code:: shell

  NCCL_RUN_DIAGNOSTICS=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=DIAG <application> [arguments]

``NCCL_DEBUG=TRACE`` also includes these records when DIAG or ALL is selected. The default
subsystem list remains ``INIT,BOOTSTRAP,ENV``. The ``NCCL DIAG`` stdout report prefix is separate
from the DIAG debug subsystem; debug records retain the standard ``NCCL INFO`` prefix.
P2P debug records, including failures, start with ``P2P`` without a colon.
Each failed directed pair is reported once
by its P2P group leader, with the first recorded failure reason and applicable guidance.
The reverse direction is a separate pair and can produce its own failure report.
General RAS subsystem debug messages use the RAS subsystem; DIAG covers diagnostic details.

Conversely, a passing P2P
check makes intra-node or NVLink connectivity an unlikely culprit, directing the investigation
toward other components, such as the network between nodes or the application itself.

Network Bandwidth Check
"""""""""""""""""""""""

The network bandwidth check runs ``ib_write_bw`` from the ``perftest`` package over the physical
InfiniBand devices selected by NCCL. It runs only when the communicator uses a network transport
across at least two hosts and requires ``ib_write_bw`` to be installed on every participating
node. The client endpoint of
each measurement connects to the server endpoint's host name, so host names must be resolvable
between the nodes of the communicator. See :doc:`networking_troubleshooting` for instructions on
running the tool manually.

The check uses NCCL's preferred local NET assignment for each rank.
RMA/GIN endpoints outside the combined NET assignment on a host are reported as not covered.
CollNet coverage reuses NET devices. Assumptions:

* Processes on each host have the same ordered device inventory for each plugin.
* Each exposed RDMA device has one verbs port, identified through sysfs. This concerns system
  configuration; the underlying NIC may have multiple physical ports.
* Merged devices have equal member counts across paired hosts. Matching positions in the
  plugin's member lists identify the intended connections (subnet-aware routing is not supported).

Nodes (ordered by their first rank) form a ring and are checked pairwise in exactly two phases:
pairs starting at even positions run in phase 0 and pairs starting at odd positions in phase 1
(on an odd ring the wrapping pair is skipped; its nodes are covered by their other neighbors).
Tests run in at most two sequential batches (one per phase), with tests within each batch running
in parallel. Both batches are same-rail unless an active NCCL graph uses cross-NIC; then the second
batch prefers one cross-rail rotation, falling back to same-rail for device groups with no cross-rail
candidates. Same-rail tests require matching topology rails and planes; cross-rail tests require
matching planes. Duplicate physical pairs run once per direction across
ranks. Pairs that would reuse an endpoint are skipped; omitted same-rail tests are reported as incomplete
coverage. Physical-plane conflicts are summarized without changing the pairing.

Each physical pair uses an assigned rank at each endpoint, preferring common CUDA with DMA-BUF,
then CUDA, then host buffers, with Data Direct when supported. Equivalent ranks share tests in
round-robin order across both batches. GPU tests use that rank's GPU; host tests inherit its CPU affinity.
Matching RMA/GIN endpoints assigned to the same rank contribute settings without adding tests.
The tool runs with the ``NCCL_IB_SL``, ``NCCL_IB_TC``, ``NCCL_IB_GID_INDEX``,
``NCCL_IB_PCI_RELAXED_ORDERING`` and ``NCCL_IB_OOO_RQ`` settings, and with the traffic class of the
communicator when ``NCCL_IB_SL`` or ``NCCL_IB_TC`` is unset. With the internal IB network, unset
settings follow NCCL's defaults and the GID index is the one NCCL selects.
Built-in RMA/GIN traffic-class selection also uses ``NCCL_GIN_IB_TC``.

Rank 0 reports minimum, median, and maximum bandwidth across physical tests, separately for
same-rail and sampled cross-rail coverage. Summaries include completed-test counts, memory modes,
and deviations greater than 20 percent from the median. Up to eight outlier pairs per category
are listed with their hosts, NICs, ranks, and bandwidth; any remaining outliers are counted.
Incomplete coverage produces an ``[INFO]`` reason and retains successful measurements.
For details, rerun with
``NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=DIAG``. Example output is shown below:

.. code::

  node0:24563 NCCL DIAG [OK] net bw: 376.1/391.5/398.2 Gbit/s min/median/max same-rail bw (8/8 physical tests, memory=cuda+dmabuf; no outliers) in comm 0x7a3f9b2c41d05e88
  node0:24563 NCCL DIAG [INFO] net bw: incomplete coverage: physical tests failed: 1; for details, rerun with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=DIAG in comm 0x7a3f9b2c41d05e88
  node0:24563 NCCL DIAG [INFO] net bw: 376.1/391.5/398.2 Gbit/s min/median/max same-rail bw (7/8 physical tests, memory=cuda+dmabuf; incomplete coverage; no outliers) in comm 0x7a3f9b2c41d05e88

Each measurement streams 1000 messages using NCCL's point-to-point network chunk size
(``NCCL_P2P_NET_CHUNKSIZE``), adjusted for merged devices. Measurements exceeding the per-tool
timeout are reported as ``tool run timed out``.
The check defaults to a 20-second overall time allocation, separate from the per-tool timeout that
guards each individual ``ib_write_bw`` run. When that time runs out, all nodes skip the remaining
measurements together and report incomplete coverage. The deadline is checked before each batch;
already-started tools finish under their own ten-second watchdog.
