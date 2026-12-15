<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# C: Per-Collective Configuration

This is the C implementation using per-collective configuration with AllReduce,
Broadcast, AllGather, ReduceScatter, and Reduce.

## Build

From this directory:

```shell
make [MPI=1] [MPI_HOME=<path-to-mpi>] [NCCL_HOME=<path-to-nccl>] [CUDA_HOME=<path-to-cuda>]
```

Run `make clean` before switching between pthread and MPI builds.

## Run

### When compiled for pthreads (default)

```shell
NTHREADS=2 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING ./collective_config
```

Omit `NTHREADS` to use all visible GPUs.

### When compiled for MPI

```shell
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING mpirun -np 2 ./collective_config
```

Use the site's normal placement and environment-forwarding options for
multi-node MPI runs. The common launcher assigns one GPU per thread or local
MPI rank, and `util_broadcast` distributes rank 0's NCCL bootstrap ID.
The shared `util_barrier` helper synchronizes host ranks using the launcher's
pthread barrier or `MPI_Barrier`. CUDA stream synchronization separately waits
for device work to complete.

## Expected output

A successful run includes:

```text
NULL config (inherit): verified on all ranks
per-call minCTAs=maxCTAs=2, tag=42: verified on all ranks
per-call RING_SIMPLE: verified on all ranks
AllGather after unsupported Tree selection: verified on all ranks
Collective config example completed successfully!
```

## Code walk-through

### Per-collective configuration

Always initialize configs with `NCCL_COLLCONFIG_INITIALIZER`. Unset fields inherit
defaults; passing NULL also inherits defaults. All ranks must use matching
settings and issue collectives in the same order.

| Collective | What it demonstrates |
| --- | --- |
| AllReduce | Defaults, per-call CTA bounds of 2–2 versus communicator bounds 4–8, tag 42, and Tree/Ring protocol selections |
| Broadcast | `cgaClusterSize=1` and a caller-owned, rank-local launch-completion event |
| AllGather | Ring/Simple with rank-ordered output segments; unsupported Tree selection with fallback |
| ReduceScatter | Ring/Simple; input has `nranks * recvcount` elements |
| Reduce | CTA bounds 1–2, EFFICIENCY policy, tag 43, and a sample vendor extension; only the root's output is checked |

The grouped AllReduce calls use different configs and separate output buffers.
Config storage and referenced options remain alive through `ncclGroupEnd`.
If setting `cgaClusterSize` in a group, use the same value throughout the group.

The Broadcast event is created with `cudaEventDisableTiming` on each rank.
It signals launch completion, not completion of data transfers (before CUDA
12.3 it is recorded before launch). The example still synchronizes the stream
before checking results and keeps the event alive until cleanup.

Official NCCL ignores vendor extensions. The Reduce extension is illustrative
and changes no execution behavior. Metadata fields `size`, `magic`, and `version`
are supplied by the initializer and must not be edited.

### Profiler tags

Set `userProfilerTag` on each configuration to identify its collective calls in
a profiler plugin:

```c
ncclCollConfig_t allreduce_config = NCCL_COLLCONFIG_INITIALIZER;
allreduce_config.userProfilerTag = 42;

ncclCollConfig_t reduce_config = NCCL_COLLCONFIG_INITIALIZER;
reduce_config.userProfilerTag = 43;
```

A profiler plugin receives the tag with the call's events. Tags do not affect
execution or algorithm selection; the default value is 0 (untagged).

### Unsupported algorithms and fallback

The example selects Tree and Ring with LL, LL128, and Simple. Set
`forceAlgSelection=0` to allow automatic tuning when a selection is unavailable:

```c
ncclCollConfig_t config = NCCL_COLLCONFIG_INITIALIZER;
config.algSelection = "RING_LL128";
config.forceAlgSelection = 0; // Allow automatic tuning if this choice is unavailable.
```

If LL128 is supported and eligible, NCCL uses the requested selection. If it is
unavailable, NCCL retunes automatically and the collective still completes.
With `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING`, the
unsupported-hardware case includes a message like:

```text
algSelection: selected set unavailable for AllReduce; falling back to automatic selection
AllReduce requesting RING_LL128 (fallback allowed): verified on all ranks
```

This message appears only when that selection is unavailable; on LL128-capable
hardware the LL128 cases may run without fallback. Automatic tuning chooses the
replacement, so the example does not assume a particular fallback protocol.
Do not force LL128 with `NCCL_PROTO` to test fallback: environment constraints
take precedence and could leave no supported implementation.

The AllGather fallback case requests Tree/Simple. Tree does not support
AllGather, so this case falls back on every platform:

```c
ncclCollConfig_t fallback = NCCL_COLLCONFIG_INITIALIZER;
fallback.algSelection = "TREE_SIMPLE";
fallback.forceAlgSelection = 0;
ncclAllGatherConfig(sendbuff, recvbuff, sendcount, ncclFloat, comm, stream, &fallback);
```

Expected output, with NCCL log prefixes omitted:

```text
Requesting TREE_SIMPLE for AllGather: unsupported; allowing automatic fallback
config->algSelection "TREE_SIMPLE" cannot be honored for AllGather; falling back to automatic selection
AllGather after unsupported Tree selection: verified on all ranks
```

With the default `forceAlgSelection=1`, the unsupported selection returns
`ncclInvalidArgument`. The example uses 0 to verify the fallback result.

Selection tags match prefixes: `RING_LL` also matches `RING_LL128`. The LL cases
use `RING_LL+^RING_LL128` and `TREE_LL+^TREE_LL128` to request LL specifically.

### NVLS fallback and forced selection

The example also requests NVLS/Simple for AllReduce, AllGather, and
ReduceScatter, first allowing fallback and then forcing the selection:

```c
ncclCollConfig_t nvls = NCCL_COLLCONFIG_INITIALIZER;
nvls.algSelection = "NVLS_SIMPLE";
nvls.nvlsCTAs = 2;
nvls.forceAlgSelection = 1; // Use 0 to allow automatic fallback instead.
```

With `forceAlgSelection=0`, an unavailable NVLS selection falls back to automatic
tuning and the output is verified. With 1, the call either succeeds and its
output is verified, or returns `ncclInvalidArgument` when the selection cannot
be satisfied. The example catches that specific error, reports it, and continues:

```text
Running NVLS AllReduce (forceAlgSelection=1)
Rank 0: NVLS AllReduce (forceAlgSelection=1): selection unavailable; caught ncclInvalidArgument, skipping
```

Each forced attempt uses a fresh blocking communicator. A rejected attempt is
aborted; it is not reused for later collectives. Other errors remain fatal.
The NVLS cases are skipped for a one-rank run, which bypasses algorithm selection.
NVLS eligibility depends on hardware and topology. Use `NCCL_DEBUG=INFO` with
`NCCL_DEBUG_SUBSYS=INIT,ENV,COLL,TUNING` to see the actual algorithm and fallback
messages. A successful call alone does not establish that NVLS ran: environment
algorithm/protocol overrides take precedence even with `forceAlgSelection=1`.

### Environment precedence

Use a new program invocation for each comparison; NCCL caches environment
settings. Start with unrelated tuning overrides unset, including configuration
file overrides, and propagate the same environment to every MPI rank.

Valid environment values override per-call config, which overrides communicator
config. Compare the normal run above with:

```shell
# Both communicator and per-call CTA bounds become 1–1.
NTHREADS=2 NCCL_DEBUG=INFO NCCL_MIN_CTAS=1 NCCL_MAX_CTAS=1 ./collective_config

# AllReduce follows Tree/Simple even when its per-call config requests Ring/LL128.
NTHREADS=2 NCCL_DEBUG=INFO NCCL_ALGO=allreduce:Tree NCCL_PROTO=allreduce:Simple ./collective_config
```

Scope Tree to AllReduce: a global Tree-only constraint would exclude algorithms
needed by AllGather and ReduceScatter. The final AllGather Tree request still
falls back because its per-call selection is unsupported for that collective.
A per-call `maxCTAs` cannot exceed the communicator's limit. Actual resource
usage depends on the selected implementation.

For an Open MPI build, for example:

```shell
NCCL_MIN_CTAS=1 NCCL_MAX_CTAS=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING \
  mpirun -np 2 -x NCCL_MIN_CTAS -x NCCL_MAX_CTAS -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS ./collective_config
```

The program prints requested settings and verifies data, not the effective
algorithm. For actual algorithm/protocol decisions, use an NCCL library built
with `TRACE=1` and run with `NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING`;
inspect the per-call `Best tuning` records.
