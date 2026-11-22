***
RAS
***

.. highlight:: none

Since NCCL 2.24, the reliability, availability, and serviceability (RAS) subsystem can be used to query the health of
NCCL jobs during execution.  This can help with the diagnosis and debugging of crashes and hangs.  RAS is a low-overhead
infrastructure that NCCL users and developers can use while the application is running.  It provides a global view of
the state of the running application and can aid in the detection of outliers such as unresponsive processes.  With
that information, users can then narrow down on the suspected root cause(s) through other techniques such as interactive
debugging, system log analysis, etc.

Principle of Operation
----------------------

RAS is built into NCCL and launches during NCCL initialization.  It consists of a set of threads (one per process) that
establish connections with each other, forming a network that the RAS threads then use to exchange information and
monitor each other's health.  In a typical configuration, the RAS network traffic (which uses plain TCP/IP sockets on
top of the bootstrap/out-of-band network interface that NCCL uses during initialization) should not compete with the
main NCCL traffic (which utilizes RDMA networking).  RAS is lightweight and should not interfere with the main NCCL job;
as such, it is enabled by default (but see :ref:`env_NCCL_RAS_ENABLE`).

The RAS threads communicate with each other about any changes to the job configuration; they also exchange regular
keep-alive messages.  If a NCCL process crashes or hangs, the RAS threads running on other NCCL processes
learn about it through the RAS network connections to that process being shut down or becoming unresponsive.

RAS Queries
-----------

The RAS threads also listen for client connections on ``localhost``, port ``28028`` (these defaults can be changed using
:ref:`env_NCCL_RAS_ADDR`).  The ``ncclras`` binary client can be used to connect to that socket and query the RAS
subsystem for the current job status, which is then printed to standard output.  The client accepts the ``-h`` and
``-p`` arguments to specify the host name and port, ``-v`` to produce a more verbose output in case of problems, and
``-t`` to specify a different timeout (``5`` seconds by default; `0` disables the timeout).

As the client communication protocol is fully text-based, standard networking tools such as telnet or netcat can be used
instead of the ``ncclras`` binary.  The relevant commands include ``STATUS``, ``VERBOSE STATUS`` (equivalent to the
``ncclras`` client's ``-v`` argument), and ``TIMEOUT <seconds>`` (equivalent to ``-t``); e.g., ``echo verbose status |
nc localhost 28028``.

Irrespective of how the query is submitted, the receiving RAS thread sends back the job summary information as well as
the summary information about all the NCCL communicators; the latter is collected from all the job's processes so, for
jobs experiencing problems or ones that are particularly large, the response may take several seconds to generate.  In
case any issues were encountered, additional information is provided.

Sample Output
-------------

This section contains excerpts of the RAS status output.  Please note that the exact format and scope of the information
being made available varies from release to release; the excerpts are provided for illustrative purposes only.  For a
more machine-friendly format, see :ref:`ras_json` below.

Here's an example output from a job that is progressing normally:

.. code::

  Job summary
  ===========

    Nodes  Processes         GPUs  Processes     GPUs
  (total)   per node  per process    (total)  (total)
        4          8            1         32       32

We've got a job consisting of 32 GPUs (1 GPU per process) running on 4 nodes.

.. code::

  Communicators... (0.00s)
  =============

  Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors
      #  in group  per comm  per node  per comm  in group
      0         8         4         1         4        32   RUNNING      OK

The GPUs are split into 8 communicators, 1 GPU per node.  RAS attempts to make the summary output as short as possible
by grouping together objects having the same size and other important properties.

When GPU progress collection is disabled or unavailable, jobs that are actively communicating during the RAS query
can sometimes show a host-counter mismatch:

.. code::

  Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors
      #  in group  per comm  per node  per comm  in group
      0         1         4         8        32        32   RUNNING  MISMATCH

The output indicates that there is an inconsistency in the information provided by different communicator ranks.
Additional information is printed underneath (in this case it's in the Warnings section, indicating a potentially lower
severity):

.. code::

  Warnings
  ========

  #0-0 (27a079b828ff1a75) MISMATCH
    Communicator ranks have different collective operation counts
    26 ranks have launched up to operation 6650
    6 ranks have launched up to operation 6649
    Rank 0 -- GPU 0 managed by process 483072 on node 172.16.64.210
    Rank 2 -- GPU 2 managed by process 483074 on node 172.16.64.210
    Rank 3 -- GPU 3 managed by process 483075 on node 172.16.64.210
    Rank 4 -- GPU 4 managed by process 483076 on node 172.16.64.210
    Rank 5 -- GPU 5 managed by process 483077 on node 172.16.64.210
    Rank 7 -- GPU 7 managed by process 483079 on node 172.16.64.210

Communicators are referred to using the ``#<x>-<y>`` identifiers, where ``<x>`` is the group number from the
summary output and ``<y>`` is the communicator number within the group, both starting with 0 (in this example there is
only one (32-GPU) communicator so, unsurprisingly, the identifier is ``#0-0``).  The identifier is followed by a
communicator hash, which is a value that can be found in NCCL's regular debug output as well, and the rank information.
RAS groups together the ranks with the same relevant property (the count of issued collective operations in
this case; starting with NCCL 2.26, this is broken down per collective operation type).  If a group constitutes an
outlier, RAS prints additional information about each group member.  By default
this is done if the group size is at most 25% of the total *and* the group has no more than 10 members; enabling verbose
output relaxes this to under 50% of the total and lifts the group size limit.  With GPU progress counters enabled,
each listed rank of a count mismatch also shows its GPU progress in parentheses (see :ref:`ras_gpu_progress`).

The particular case above should not be a cause for concern, as long as the counts increase across repeated queries.
NCCL collectives, being optimized for speed, can easily outpace the RAS collective queries, especially if the size of
the collectives is fairly small.  An application may also exhibit work imbalance, with certain ranks routinely arriving
to the collective operations later than others -- an experience with a particular workload is needed to determine what's
normal and what's not.  However, if the output does not change across subsequent RAS queries, it may indicate that the
communicator is "stuck" for some reason, which could warrant an investigation.

Similar effects can sometimes be observed during communicator initialization or tear-down:

.. code::

  Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors
      #  in group  per comm  per node  per comm  in group
      0         1         4       1-2        32        32  FINALIZE  MISMATCH
      1         7         4         1         4        28   RUNNING      OK
      2         1         4         1         4         4      INIT      OK

  [...]

  #0-0 (9e17999afaa87dbb) MISMATCH
    Communicator ranks have different status
    26 ranks have status UNKNOWN
    4 ranks have status RUNNING
    Rank 0 -- GPU 0 managed by process 507285 on node 172.16.64.210
    Rank 8 -- GPU 0 managed by process 1598388 on node 172.16.64.212
    Rank 16 -- GPU 0 managed by process 3500071 on node 172.16.64.213
    Rank 24 -- GPU 0 managed by process 2405067 on node 172.16.64.222
    2 ranks have status FINALIZE
    Rank 4 -- GPU 4 managed by process 507289 on node 172.16.64.210
    Rank 20 -- GPU 4 managed by process 3500075 on node 172.16.64.213

The above snapshot depicts a transitional situation as the initial, 32-GPU communicator is being replaced by eight 4-GPU
communicators (one of which is still initializing, so it is listed separately (group ``#2``) from the already
initialized seven (group ``#1``)).  The
32-GPU communicator (``#0-0``) is being torn down, with two ranks in the middle of :c:func:`ncclCommFinalize`, four ranks that
have *not* called :c:func:`ncclCommFinalize` yet, and the remaining 26 ranks "unknown" -- meaning that they didn't provide any
information about that communicator when RAS was collecting data, simply because their call to :c:func:`ncclCommFinalize` has
already completed so they are in fact no longer that communicator's members (NCCL 2.26 and later print ``NOCOMM``
instead).  Again, as long as the situation is
resolved when the query is repeated, it can be ignored.

Here's an excerpt from an invocation right after artificially creating a problem with one of the job processes:

.. code::

  Communicators... (2.05s)
  =============

  Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors
      #  in group  per comm  per node  per comm  in group
      0         1         4       7-8        32        32   RUNNING  INCOMPLETE

  Errors
  ======

  INCOMPLETE
    Missing communicator data from 1 job process
    Process 3487984 on node 172.16.64.213 managing GPU 5

  #0-0 (cf264af53edbe986) INCOMPLETE
    Missing communicator data from 1 rank
    The missing rank: 21

  Warnings
  ========

  TIMEOUT
    Encountered 2 communication timeouts while gathering communicator data

In this case the summary takes a few seconds to generate because RAS waits for the data from the process experiencing
problems (the process is unresponsive -- it was stopped -- but RAS doesn't know it yet).  Repeated queries should be
much faster because once RAS determines that a process is unresponsive, it reconfigures the RAS network to route around
it.

RAS will attempt to reestablish communication with the unresponsive process; if it's unable to do so for 60 seconds, it
will declare the process dead (permanently):

.. code::

  Errors
  ======

  DEAD
    1 job process is considered dead (unreachable via the RAS network)
    Process 3487984 on node 172.16.64.213 managing GPU 5

  #0-0 (cf264af53edbe986) INCOMPLETE
    Missing communicator data from 1 rank
    The missing rank: 21

RAS will simply stop attempting to communicate with such processes over the RAS network anymore, leaving it up to the
user to determine if any additional action is warranted.

.. _ras_gpu_progress:

GPU Progress Diagnostics
------------------------

GPU progress counters extend status queries with completed-work counts, active operation types, and host-observed
no-progress ages. They do not trace individual phases inside a kernel. Collection is disabled by default. To enable
it, set ``NCCL_RAS_DEVICE_ENABLE=1`` in every application process before communicator initialization, with
``NCCL_RAS_ENABLE=1`` (the RAS default). Exactly ``1`` enables collection; setting the variable only on the
``ncclras`` client does not enable counters in an already-running application.

.. code::

  NCCL_RAS_ENABLE=1 NCCL_RAS_DEVICE_ENABLE=1 <application> [arguments]

From another terminal, query the running job:

.. code::

  ncclras
  ncclras -v
  ncclras -f json

These are status queries, separate from the ``-D`` readiness checks described in :ref:`ras_diagnostics` and the
peer-event monitoring mode described below.

No-Progress Threshold
^^^^^^^^^^^^^^^^^^^^^

``NCCL_RAS_AGE_THRESHOLD_SEC``, set on the application processes, is how long an operation type may go without
progress before RAS reports a verdict on it. The default is 30 seconds; values of 0 or less use the default, and values
above 65534 (about 18 hours) are capped at 65534. A rank's no-progress age only grows while it has work in flight, so
an idle job is not reported as hung.

If the counters cannot be set up, communicator initialization still succeeds: those ranks report
``DEVICE_COUNTER_UNAVAILABLE``, and the host-side membership, count and error reporting stays available. Queries read
the latest published counters and do not run anything on the GPU.

Interpreting Results
^^^^^^^^^^^^^^^^^^^^

* ``STUCK``: all communicator ranks responded, all are active on the same operation type, and every rank's
  no-progress age for that type exceeds the threshold.
* ``BLOCKED``: responding ranks have a known mixture of active and inactive states for an operation type, and at
  least one active rank exceeds the no-progress threshold. Inactive ranks are not necessarily the fault source.
* ``MISMATCH``: communicator membership/lifecycle or operation counts differ. With fresh, fully covered GPU evidence,
  a count mismatch requires at least one pending rank for that operation type to exceed the no-progress threshold.
  If no rank is pending, as when only the root of a Reduce has fallen behind, the ranks that launched more must
  instead have kept their completed counts unchanged for longer than the threshold.
  When any responding rank lacks a fresh snapshot or coverage is incomplete, the original host-count mismatch
  reporting is retained without this time gate. Membership/lifecycle mismatches are also not time-gated.
* ``COUNTER_MIRROR_STALE``: the snapshot expired, or the first sample did not arrive in time. It is not proof of
  a failed GPU or of the initiating bad rank; stale evidence is not used for GPU-derived verdicts.
* ``DEVICE_COUNTER_UNAVAILABLE``: setup has not succeeded or the first sample is still pending within its waiting
  window. This can coexist with a host-side ``MISMATCH``.

GPU-derived verdicts use only ranks with fresh snapshots; ranks whose counters are stale, unavailable or disabled are
treated like missing ranks. ``STUCK`` requires fresh snapshots from every communicator rank; ``MISMATCH`` and
``BLOCKED`` may describe the fresh subset, which the detail output identifies as partial evidence. The detail output
summarizes excluded ranks by reason and lists each one with its reason and snapshot age: by default inside a
``MISMATCH`` or ``BLOCKED`` block whose GPU-derived details exclude them, and with ``-v`` also in a standalone
``COUNTER_MIRROR_STALE`` block. If no rank has a fresh snapshot, there are no GPU-derived verdicts.
The status ``RUNNING`` means that a communicator is initialized and not finalizing or aborted; it does not guarantee
forward progress and can coexist with ``STUCK`` or ``BLOCKED`` in the ``Errors`` column.

For example, consider four active AllReduce ranks with launched counts of 100, completed counts of 99, and
no-progress ages of 40, 35, 42 and 45 seconds. With fresh snapshots and the default 30-second threshold, an
illustrative response is:

.. code::

  Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors      No progress  Counter snapshot
      #  in group  per comm  per node  per comm  in group
      0         1         1         4         4         4   RUNNING  STUCK       45.0s

  Warnings
  ========

  #0-0 (0000000000001234) STUCK: AllReduce; all 4 ranks active; no progress for 45.0s
    Counters: launched=100, completed=99
    Rank placement (1 node, 4 ranks):
      rank=0 host=10.0.0.1 pid=10000 gpu=0
      rank=1 host=10.0.0.1 pid=10001 gpu=1
      rank=2 host=10.0.0.1 pid=10002 gpu=2
      rank=3 host=10.0.0.1 pid=10003 gpu=3

The summary's ``No progress`` column shows the maximum rank age for operation types with qualified progress
verdicts in that communicator group, not a communicator-wide timer. The fresh-snapshot column is blank. If the ages
were instead 40, 35, 2 and 45 seconds, with the same counts and active states, no progress verdict would qualify:
the summary would show ``RUNNING`` / ``OK`` with a blank ``No progress`` column. Per-rank JSON can still report the
individual ages. ``OK`` means no reported condition was established by the query, not proof that the application is healthy.

Default progress-detail selection uses ``STUCK > MISMATCH > BLOCKED``. The summary retains all detected conditions;
membership/lifecycle and ungated host mismatches are not severity-filtered. Use ``-v`` to bypass severity filtering.
There is no limit on the number of MISMATCH/STUCK detail blocks. Rank placement prints one line per rank when the
group is expanded, and is bounded as follows:

* Count MISMATCH lists the ranks of each count group that meets the outlier conditions above; its count
  summaries are always retained.
* STUCK/BLOCKED rank placement is expanded only for groups of at most 10 ranks, or 100 with ``-v``. These two
  verdicts do not use the percentage-based outlier conditions. Larger groups retain the verdict and counter summary,
  followed by a line stating that placement was omitted; per-rank locations remain available in the JSON output.

Additional Status Examples
^^^^^^^^^^^^^^^^^^^^^^^^^^

The following independent examples use illustrative identifiers and the default 30-second no-progress threshold.
Unless stated otherwise, all ranks responded and GPU snapshots are fresh with complete counter coverage. They
illustrate the classification and output, not confirmed hardware failures.

Partial Activity: BLOCKED
"""""""""""""""""""""""""

Four ranks have each launched 100 AllReduce operations and completed 99. Ranks 0 and 1 are active, with no progress
for 40 and 35 seconds; ranks 2 and 3 are not active and have only recently become pending. Counts agree across ranks,
so this case produces ``BLOCKED`` without a count mismatch:

.. code::

  #0-0 (0000000000001235) BLOCKED: partial-active AllReduce (2 of 4 ranks active=1); no progress for 40.0s
    2 of 4 ranks active on AllReduce: launched=100 completed=99
    Inactive rank placement (1 node, 2 ranks):
      rank=2 host=10.0.0.2 pid=10002 gpu=0
      rank=3 host=10.0.0.2 pid=10003 gpu=1

The placement identifies the inactive ranks, not necessarily the root cause. The active ranks may be waiting for
them, but this output alone does not establish a dependency or explain why a rank has not become active.

GPU Completion-Count Mismatch Across Nodes
""""""""""""""""""""""""""""""""""""""""""

All eight ranks have launched 100 AllReduce operations. Six completed all 100 and are inactive; ranks 1 and
5 completed 99, remain active, and have made no observed progress for 40 and 42 seconds. The summary reports
``MISMATCH,BLOCKED``. Default detail selection displays the MISMATCH block; ``-v`` also shows the BLOCKED detail:

.. code::

  #0-0 (0000000000001236) MISMATCH
    Communicator ranks have different AllReduce completed operation counts
    6 ranks have completed up to operation 100
    2 ranks have completed up to operation 99
    Rank 1 -- GPU 1 managed by process 10001 on node 10.0.0.1 (launched=100, pending=1, active=1, no progress=40.0s)
    Rank 5 -- GPU 1 managed by process 10005 on node 10.0.0.2 (launched=100, pending=1, active=1, no progress=42.0s)

Here the two lagging ranks are 25% of the communicator and pass the default outlier conditions. Rank numbers are
communicator-local, while GPU numbers are local to the corresponding processes. If the difference were recent and
no pending rank exceeded the age threshold, the GPU count difference alone would not qualify as a MISMATCH verdict.

Unavailable Counters with a Host Mismatch
"""""""""""""""""""""""""""""""""""""""""

Suppose counter collection was requested, but the counters could not be set up on any of four ranks.
The host counts are 100, 100, 100 and 99. The summary reports ``MISMATCH,DEVICE_COUNTER_UNAVAILABLE``, and the host
count difference is still reported without a GPU no-progress age:

.. code::

  #0-0 (0000000000001237) MISMATCH
    GPU progress evidence is unavailable; GPU-derived details are unknown
    Device counters unavailable: 4/4 ranks (INIT_FAILED 4)
    Communicator ranks have different AllReduce operation counts
    3 ranks have launched up to operation 100
    Rank 3 has launched up to operation 99 -- GPU 1 managed by process 10003 on node 10.0.0.2 (GPU progress unavailable)

``INIT_FAILED`` covers any counter setup failure; consult NCCL logs for the underlying failure. This differs from
intentionally disabled counters, which are not themselves reported as ``DEVICE_COUNTER_UNAVAILABLE``. Neither case
prevents the original host-count mismatch reporting.

A Stale Snapshot Is Not STUCK
"""""""""""""""""""""""""""""

Suppose every rank's last accepted counter sample is eight seconds old, and those samples show all four ranks active
on AllReduce with 40 seconds of no progress. With the default five-second freshness limit, the old active bits,
counts and ages cannot establish a verdict: the summary reports only ``COUNTER_MIRROR_STALE``, leaves
``No progress`` blank, and shows the oldest snapshot age in ``Counter snapshot``. The detail block is printed only
with ``-v``:

.. code::

  Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors      No progress  Counter snapshot
      #  in group  per comm  per node  per comm  in group
      0         1         1         4         4         4   RUNNING  COUNTER_MIRROR_STALE                stale 8.0s

  #0-0 (0000000000001238) COUNTER_MIRROR_STALE
    GPU counter snapshot stale: 4/4 ranks, max age 8.0s (SNAPSHOT_EXPIRED 4)
    Excluded rank placement (1 node, 4 ranks):
      rank=0 host=10.0.0.1 pid=10000 gpu=0: SNAPSHOT_EXPIRED, age 8.0s
      rank=1 host=10.0.0.1 pid=10001 gpu=1: SNAPSHOT_EXPIRED, age 8.0s
      rank=2 host=10.0.0.1 pid=10002 gpu=2: SNAPSHOT_EXPIRED, age 8.0s
      rank=3 host=10.0.0.1 pid=10003 gpu=3: SNAPSHOT_EXPIRED, age 8.0s

A stale snapshot does not identify a failed GPU; the sampler may have been delayed. If host counts also differ, a
host MISMATCH can coexist with the stale-counter condition, and its detail block includes the stale summary line.

.. _ras_json:

JSON Output
-----------

Starting with NCCL 2.28.7, RAS can generate output in JSON format to support machine-parsable metrics collection.

The ``ncclras`` binary gains an additional option ``-f`` followed by an argument: ``text`` or ``json``, with ``text``
being the default.  The equivalent wire-level protocol command is ``SET FORMAT <format>``.  The abbreviated example
below shows the original status fields; GPU progress extensions are described after it:

.. code::

  {
    "nccl_version": "2.29.1",
    "cuda_runtime_version": 13000,
    "cuda_driver_version": 13000,
    "timestamp": "2025-12-19 13:06:53",
    "communicators_count": 1,
    "communicators": [
      {
        "hash": "0xae94423cfbb2ef4a",
        "secondary_hash": "0xb7e7187447156001:0xb8242ed28a71381e",
        "size": 2,
        "ranks_count": 1,
        "missing_ranks_count": 1,
        "ranks": [
          {
            "rank": 0,
            "host": "172.16.64.245",
            "pid": 1524344,
            "cuda_dev": 0,
            "nvml_dev": 0,
            "status": {
              "init_state": 0,
              "async_error": 0,
              "finalize_called": false,
              "destroy_flag": false,
              "abort_flag": false
            },
            "collective_counts": {
              "Broadcast": 0,
              "Reduce": 0,
              "AllGather": 0,
              "ReduceScatter": 0,
              "AllReduce": 0
            }
          }
        ],
        "missing_ranks": [
          {
            "rank": 1,
            "host": "172.16.64.245",
            "pid": 1524345,
            "cuda_dev": 1,
            "nvml_dev": 1,
            "status": {
              "unresponsive": true,
              "considered_dead": false
            }
          }
        ]
      }
    ],
    "ras": {
      "collection_time_sec": 0.000,
      "timeouts_count": 0
    }
  }

The JSON output is considerably more verbose than the text one, which is optimized for human consumption. Current
status responses include the collected rank data and the same progress classification used by text output, without
the human-oriented detail filtering or placement limits.

Most of the fields should be fairly self-explanatory, with the possible exception of:

* ``secondary_hash``: can be used in conjunction with ``hash`` to create a communicator identifier that is guaranteed to
  be unique (which ``hash`` by itself is not, although in practice collisions are highly unlikely).
* ``nvml_dev``: normally the same as ``cuda_dev``, unless `CUDA_VISIBLE_DEVICES` is being used (in which case
  ``cuda_dev`` may not be unique among ranks on a single node, whereas ``nvml_dev`` always is).
* ``init_state``: ``0`` (:c:enumerator:`ncclSuccess <ncclResult_t.ncclSuccess>`) if a rank is fully initialized, ``7`` (:c:enumerator:`ncclInProgress <ncclResult_t.ncclInProgress>`) if initialization is
  still ongoing; any other value indicates an error.
* ``async_error``: the value that would be returned if the rank called :c:func:`ncclCommGetAsyncError`.
* ``unresponsive``: `true` if RAS was unable to reach the rank when collecting data -- this is the most common
  reason why a rank would be considered missing.  There are, however, corner cases during communicator initialization
  and termination when a process may be reachable but does not consider itself to be a member of a given communicator.

GPU Progress Fields
^^^^^^^^^^^^^^^^^^^

Status JSON with these fields declares ``schema_version: 2``; the earlier output, without the fields and without
``schema_version``, counts as version 1.  Version 2 preserves ``collective_counts`` for existing consumers.
The progress fields correspond to :ref:`ras_gpu_progress`:

* Per-communicator ``analysis`` includes ``errors``, time-qualified ``hang_verdicts``, affected operation-type lists
  (such as ``stuck_slots`` and ``blocked_slots``), and ``complete_rank_set``. ``host_count_mismatch_slots`` lists the
  operation types whose differing launched counts the text output reports: at once when GPU evidence is missing
  (counters disabled, stale or unavailable on any rank, or operations outside the counters), and otherwise only once
  pending work, or a leading rank's last completion when nothing is pending, is older than the age threshold.
* Per-rank ``diagnostics`` includes ``counter_enabled``, ``counter_monitor.status`` and ``reason``, and
  ``snapshot.fresh`` and ``age_ms``. ``fresh`` tells whether RAS used the rank's GPU evidence, with the freshness
  limit of that job. ``age_ms`` is the time since the last sample was read or, if the first sample is late, since
  monitor setup; it is ``null`` while ``counter_monitor.status`` is ``disabled`` or ``unavailable``.
* ``diagnostics.slots`` contains ``launched``, ``completed``, ``active``, ``coverage``,
  ``launched_device_comparable`` and ``no_progress_sec`` for each operation type with activity. An operation type that
  is not listed has, while ``snapshot.fresh`` is ``true``, ``completed`` 0, ``active`` ``false`` and
  ``no_progress_sec`` 0; with ``fresh`` ``false`` its GPU values are unknown. Only the operation types in
  ``collective_counts`` have a host count: one of them missing from a non-null ``slots`` has ``launched`` 0, and
  every other type always reports ``launched`` and ``launched_device_comparable`` as ``null``.
  ``launched_device_comparable`` is
  ``false`` when graph replays are missing from the host count or coverage is incomplete, and ``null`` while
  ``fresh`` is ``false``; ``launched`` and ``completed`` must then not be subtracted to infer pending work.
  ``age_ms`` and ``no_progress_sec`` are local host-observed durations in milliseconds and in whole seconds, not
  timestamps to compare between hosts. ``slots`` is
  ``null`` when ``counter_enabled`` is ``false``; the host counts remain in ``collective_counts``.
* Unknown or unusable values are ``null``, not zero or ``false``. With incomplete coverage, a fresh ``active: true``
  can remain valid while ``completed`` is ``null``; an absent active bit is then reported as ``null`` rather than
  ``false``.
* The top-level ``ras`` object adds ``age_threshold_sec`` and ``hang_severity``: the most severe verdict in any
  communicator's ``hang_verdicts`` (``STUCK``, then ``MISMATCH``, then ``BLOCKED``), or ``NONE``. ``NONE`` does not
  exclude other conditions in ``errors``, such as ``ERROR``, ``INCOMPLETE``, unavailable or stale counters, or a
  membership/lifecycle or ungated host-count ``MISMATCH``. A communicator with no fresh snapshot on any rank (counters
  disabled, stale or unavailable) has empty ``hang_verdicts``, and a host-count mismatch then appears only in
  ``errors`` and ``host_count_mismatch_slots``; with counters disabled on every rank of the job, ``hang_severity`` is
  ``NONE``.

Monitoring Mode
---------------

Starting with NCCL 2.29, RAS adds a monitoring mode for real-time status updates.

The ``ncclras`` binary gains an additional option ``-m`` that switches it to monitoring mode.  The equivalent wire-level
protocol command is ``MONITOR``.

When in monitoring mode, the RAS client prints a welcome message and does not terminate until it is interrupted or the
job finishes:

.. code::

  RAS Monitor Mode - watching for peer changes (Ctrl+C to exit)...
  ================================================================

A sample event of interest could be a process being declared dead:

.. code::

   [2025-12-19 13:07:07] PEER_DEAD: Process 1524345 on node 172.16.64.245 managing GPU 1

Monitoring mode can also be used in conjunction with JSON output:

.. code::

  {
    "timestamp": "2025-12-19 13:07:07",
    "group": "LIFECYCLE",
    "event": "PEER_DEAD",
    "peer": {
      "host": "172.16.64.245",
      "pid": 1524345,
      "cuda_devs": [1],
      "nvml_devs": [1]
    },
    "details": ""
  }

Unlike in the previously shown communicator output (where each rank was printed separately), here the entity of concern
is a `process` so ``cuda_devs`` and ``nvml_devs`` need to be arrays (since a process can manage multiple GPUs).

Control Commands
----------------

Starting with NCCL 2.31, RAS adds a ``CONTROL`` command namespace for adjusting NCCL behavior at run time,
out-of-band, and consistently across the whole job.  Unlike ``STATUS`` and ``MONITOR`` (which only *read* the
job's state), ``CONTROL`` commands *modify* the running job.

The first such command toggles the NCCL profiler's event mask, so that profiling (NCCL Telemetry, NCCL
Inspector, and other Profiler-based plugins) can be enabled or disabled dynamically, without restarting the
job:

.. code::

  ncclras CONTROL PROFILER_MASK none            # disable all profiler events job-wide
  ncclras CONTROL PROFILER_MASK coll,kernelch   # enable a subset of events
  ncclras CONTROL PROFILER_MASK all             # enable all events
  ncclras CONTROL PROFILER_MASK 0x42            # raw hexadecimal mask

The equivalent wire-level command is ``CONTROL PROFILER_MASK <value>`` (e.g., ``echo "CONTROL PROFILER_MASK
none" | nc localhost 28028``), to which RAS replies ``OK``.  The ``<value>``
may be ``none``, ``all``, a hexadecimal (``0x``-prefixed) or decimal integer, or a comma-separated list of
event names (``group``, ``coll``, ``p2p``, ``proxyop``, ``proxystep``, ``proxyctrl``, ``kernelch``,
``netplugin``, ``groupapi``, ``collapi``, ``p2papi``, ``kernellaunch``, ``cecoll``, ``cesync``, ``cebatch``).

The change is applied to the entire job: the contacted RAS thread broadcasts the new mask over the RAS
network and every process updates its profiler event mask, taking effect as each rank receives the control
command.  A profiler plugin must be loaded for the change to have any effect; with the mask set to ``0`` the
plugin stays resident but no event callbacks fire, so the profiling overhead drops to near zero.

The mask is sampled when NCCL work is enqueued, so the change applies to operations enqueued after it
arrives.  Work already captured into a CUDA graph keeps the mask that was in effect at capture time until
the graph is recaptured.

.. _ras_diagnostics:

RAS Diagnostics
---------------

RAS diagnostics provide a readiness probe for NCCL jobs by comparing GPU inventory, PCI configuration, CUDA and
NVIDIA graphics driver versions, network devices, and NCCL configuration across ranks.

RAS diagnostics run asynchronously, so collection and reporting may be delayed. For short-lived communicators, this may
result in incomplete information.

Available Checks
^^^^^^^^^^^^^^^^

The report includes results for the following checks:

* **GPU inventory:** Checks that communicator ranks report the same number of GPUs and use the same GPU model.
* **CUDA driver version:** Checks that all ranks report the same CUDA version supported by the driver.
* **NVIDIA graphics driver version:** Checks that the graphics driver version reported through NVML is consistent across
  all ranks.
* **Volatile ECC errors:** Checks volatile SRAM and DRAM ECC error counters for the GPU used by each rank.
* **Xid and SXid events:** Scans the host kernel log for GPU Xids and NVSwitch SXids, maps each event to the host
  where it was detected, and classifies it into predefined guidance groups using the
  `Xid Error Catalog <https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html>`_ and
  `Fabric Manager guide <https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html>`_.
* **NVLink state:** Reports the issues the NVLink fabric raises for a GPU, such as degraded bandwidth or an unhealthy
  route. Also checks that ranks report the same number of NVLinks, that every link is active, and that all active
  links run at the same speed.
* **Network-device consistency:** Checks the network devices the network plugin exposes:

  * All ranks use the same network plugin.
  * Each device is present on every node.
  * The type, speed, link layer, port state, Data Direct use, rail, plane and position in the plugin's device order
    of each device are consistent across ranks.
  * Rails are assigned where NCCL merges devices by rail.
  * Every port whose state can be read is active.
  * The devices used within one node are consistent with each other.

  The report shows one line per communicator when the check passes. Per-device details are available with
  ``NCCL_DEBUG=INFO`` and ``NCCL_DEBUG_SUBSYS=DIAG``.
* **NCCL environment:** Checks that ``NCCL_*`` environment-variable names and values are consistent across ranks.
* **PCI configuration:** Runs ``rdma_topo check`` to validate the PCI topology and PCI Access Control Services (ACS)
  configuration used for GPUDirect RDMA.
* **IOMMU mode and groups:** If ``rdma_topo check`` cannot provide a conclusive result, checks the IOMMU mode of
  topology-selected GPUs and NICs and compares the IOMMU groups of associated GPU/NIC pairs.
* **ATS state:** If ``rdma_topo check`` cannot provide a conclusive result, checks the Address Translation Services
  (ATS) state of topology-selected NICs.

.. note::

   RAS diagnostics do not exercise NCCL data paths and do not provide a comprehensive assessment of cluster health.

PCI-Related Checks
""""""""""""""""""

RAS first runs ``rdma_topo check``. If the check passes or identifies a configuration problem, the result is conclusive
and reported directly. Otherwise, RAS performs heuristic fallback checks on the GPU/NIC pairs selected by NCCL:

* Determines the IOMMU mode of each relevant GPU and NIC (disabled, passthrough, or DMA remapping).
* Compares the IOMMU groups of associated GPU/NIC pairs when groups are present.
* Inspects ``ATSCtl`` in ``lspci -D -vvv`` output to determine the ATS state of each relevant NIC.

The fallback checks can identify conditions that merit review, but do not provide the same platform-aware conclusion
as ``rdma_topo check``.

Xid and SXid Events
"""""""""""""""""""

The Xid/SXid check first tries ``/dev/kmsg`` and falls back to ``dmesg``, then
``/var/log/kern.log``, ``/var/log/messages``, and ``/var/log/syslog`` when necessary. When a regular log file is used,
only the active file is scanned; rotated log files are not inspected. Its first run reports events recorded since the
local RAS thread started. Each later run reports events recorded since the preceding Xid/SXid scan. The scan interval
is shared by initialization-triggered and on-demand RAS diagnostics in the process.

.. note::

   Xid guidance assumes an NVIDIA Ampere architecture or newer GPU. For earlier GPU architectures, use the
   `archived NVIDIA Xid documentation <https://docs.nvidia.com/deploy/xid-errors/archive/index.html>`_ to interpret
   the reported code.

Prerequisites
^^^^^^^^^^^^^

RAS diagnostics require the RAS subsystem to be enabled, which is the default; see
:ref:`env_NCCL_RAS_ENABLE`.

.. note::

   Some checks can provide more complete results when optional system tools are available or the process has elevated
   privileges. The PCI-related checks use ``rdma_topo`` for the platform-aware audit and ``lspci`` for ATS inspection.
   Access to the required PCI information may require elevated privileges.

Running During Communicator Initialization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Initialization-triggered diagnostics are disabled by default. To run them, set
``NCCL_RUN_RAS_DIAGNOSTICS=1`` before starting the application:

.. code::

  NCCL_RUN_RAS_DIAGNOSTICS=1 <application> [arguments]

Setting ``NCCL_RUN_RAS_DIAGNOSTICS=1`` triggers diagnostics at each communicator initialization. Each request is scoped
to the newly initialized communicator, and the report is printed to the standard output of the process hosting rank 0
for that communicator.

Running On Demand
^^^^^^^^^^^^^^^^^

RAS diagnostics can be requested at any time while an application is running, regardless of whether
``NCCL_RUN_RAS_DIAGNOSTICS`` is set. An on-demand request runs diagnostics for all communicators currently known to the
responding RAS peers.

RAS diagnostics can be triggered through the ``ncclras`` client with the ``-D`` option:

.. code::

  ncclras -D
  ncclras -h <host> -p 28028 -D

RAS diagnostics can also be triggered directly through the text protocol with netcat:

.. code::

  echo diagnostics | nc <host> 28028

RAS returns the report over the TCP connection that submitted the request. The ``ncclras`` client prints the response
to its standard output.

.. warning::

   ``NCCL_RAS_ADDR`` configures the RAS listening address used by NCCL processes. When a non-default address is
   configured, the host and port in the ``ncclras`` or netcat command must be updated accordingly. See
   :ref:`env_NCCL_RAS_ADDR` for address configuration and security considerations.

Output Format
^^^^^^^^^^^^^

Each report line starts with the host name and process ID of the NCCL process that initiated the request, followed by
``NCCL DIAG``. A report includes a header, result lines organized by check and communicator, and a completion line.
These reports bypass ``NCCL_DEBUG`` and ``NCCL_DEBUG_SUBSYS`` filtering and are not redirected by
``NCCL_DEBUG_FILE``. The DIAG debug subsystem covers detailed information from both active and RAS diagnostics;
select it with ``NCCL_DEBUG=INFO`` (or ``TRACE``) and ``NCCL_DEBUG_SUBSYS=DIAG`` (or ``ALL``).
General RAS subsystem debug messages use the RAS subsystem.

For example, an on-demand report with no reported issues might look like:

.. code::

  node042:12345 NCCL DIAG === RAS Diagnostics ===
  node042:12345 NCCL DIAG [OK]   GPU inventory: 4x NVIDIA H100 per node consistent across 8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   CUDA driver version: 13000 consistent across 8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   ECC: no uncorrected volatile errors across 8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   NVLink: 18 links per GPU, all active at consistent speed, no fabric issues across 8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   NCCL environment: NCCL_* env vars consistent across 8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   rdma_topo check: passed on 8/8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   Xid/SXid: no events requiring immediate attention across 2 hosts
  node042:12345 NCCL DIAG [OK]   NVIDIA graphics driver version: 610.47.03 consistent across 8 ranks in comm 0x1234
  node042:12345 NCCL DIAG [OK]   Net device: NIC configuration consistent across 2 nodes in comm 0x1234 (network plugin IB)
  node042:12345 NCCL DIAG RAS diagnostics completed in 12.3 ms across 8 RAS peers

.. note::

   Some checks may be omitted from the report when they are not applicable. For example, the NVLink check is omitted
   on PCIe-only systems and the network-device check is skipped for network plugins other than the recognized
   verbs-based InfiniBand/RoCE plugins.

Result lines use the following tags:

* ``[OK]`` indicates that a check completed without reporting an issue.
* ``[INFO]`` identifies a condition that may require review, such as inconsistent values or unavailable, partial, or
  incomplete information.

A check can use multiple lines to group ranks by value:

.. code::

  node042:12345 NCCL DIAG [INFO] NCCL environment: mismatch across 8 ranks in comm 0x1234 for NCCL_DEBUG
  node042:12345 NCCL DIAG [INFO] NCCL environment: NCCL_DEBUG=INFO on rank(s) {0,1,2,3}
  node042:12345 NCCL DIAG [INFO] NCCL environment: NCCL_DEBUG=WARN on rank(s) {4,5,6,7}
  node042:12345 NCCL DIAG [INFO] NCCL environment: 1 NCCL_* env var(s) differ across ranks in comm 0x1234

Rank lists contain a limited number of entries. If a group contains additional ranks, the list ends with an ellipsis
and reports the total group size.

Concurrent Requests
^^^^^^^^^^^^^^^^^^^

If an NCCL process already has a diagnostics request in progress, including one triggered during communicator
initialization, a new on-demand command returns:

.. code::

  BUSY: diagnostics already in progress

In this case, the request is not queued and must be retried after the current request completes. This restriction is per
process and applies only to on-demand requests. Initialization-triggered requests and requests from other NCCL processes
can run concurrently.

.. highlight:: shell
