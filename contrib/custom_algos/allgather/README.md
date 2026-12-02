# Custom AllGather Kernels for Multi-Domain GB200/GB300 Clusters

This directory contains a custom CUDA kernel, `RailRR_LsaSTMC`, that implements
an **AllGather** collective across multiple NVLink domains using the NCCL
**Device API**:

- intra-domain: NVLink multicast stores (`multimem.st`)
- inter-domain: GPU-Initiated Networking (GIN) puts over IB / RoCE

Target hardware: **GB200/GB300 NVL72** (sm_100, Blackwell) — 4 GPUs per node,
~900 GB/s NVLink per GPU, CX-7/CX-8 NICs at ~50 GB/s/rail (~2 rails/GPU). The
samples fuse inter-node communication into a single GPU kernel, keeping every NIC
and NVLink busy without going through standard NCCL collective entry points.

The kernel uses only public NCCL headers (`nccl.h`, `nccl_device.h`) and the
multicast helpers under `nccl_device/impl/`.

---

## Motivation: Pitfalls of the NCCL RailRing_LsaSTMC kernel

NCCL's standard AllGather is a **topology-ordered ring** (`RailRing_LsaSTMC`): it
hops over NVLink within a domain, but takes one IB hop per domain boundary and
threads all `D` domains in series. Its inter-domain latency therefore grows as
**`D − 1` sequential hops**, so achievable bandwidth collapses as domains are added.

Every AllGather algorithm moves the same
`(N−1)·M` bytes, so the only lever is the number of serial latency steps.
**RailRR** removes them: it is a direct all-to-all across domains (one hop,
`D − 1` parallel puts), so its inter-domain latency does not grow with `D`.

---

## Kernel

The kernel works with any CTA size of at least two warps (default
`blockDim.x = 256`, tunable up to 512):
- **warp 0** — GIN warp: drives all inter-domain puts and signal waits
- **warps 1+** — broadcast warps: multicast-store arrived data across the NVLink domain

`K` = rail ranks (= number of domains), `M` = elements per rank.

### `RailRR` — [`kernels/rr_ag_kernel.cuh`](kernels/rr_ag_kernel.cuh)

Direct all-to-all. Each rank puts its `M` elements straight to all `K − 1` rail
peers, landing in final position with no ring forwarding. Round-robin puts
(chunk-outer, peer-inner) spread NIC bandwidth so every peer starts receiving at
once. The broadcast warps store self first (always available), then poll each
domain's signal non-blocking and multicast-store whatever has arrived, never
stalling on a straggler.

Signal layout: `(K − 1) * numCTAs` (one signal per sending peer per CTA).

---

## Building

NCCL must be built first (`make src.build`), then:

```bash
make -C contrib/custom_algos/allgather MPI=1
```

| Variable    | Default               | Description                |
|-------------|-----------------------|----------------------------|
| `MPI_HOME`  | detected from `mpicc` | Path to MPI installation.  |
| `CUDA_HOME` | `/usr/local/cuda`     | Path to CUDA installation. |
| `DEBUG=1`   | off                   | Debug build (`-O0 -G -g`). |

Three binaries are written to `build/test/custom_algos/allgather/`:

- `allgather` — bench driver (correctness + NCCL baseline + sweep)
- `test_correctness` — per-iteration correctness gate (exits non-zero on failure)
- `bench_tune` — offline parameter sweep into CSV

Requires CUDA ≥ 12.2 (C++17), compute capability ≥ 9.0 (for `multimem.st`), MPI,
and an NCCL GIN-capable IB/RoCE fabric.

---

## Running

The binaries are MPI applications. Benchmark vs the NCCL baseline:

```bash
mpirun -np <N> build/test/custom_algos/allgather/allgather \
    --min-bytes 32M --max-bytes 2G
```

Correctness (per-iteration verify, exits non-zero on failure):

```bash
mpirun -np <N> build/test/custom_algos/allgather/test_correctness --sizes 32M,128M,512M
```

Key `allgather` flags: `--min/max-bytes`, `--ctas N`, `--threads N` (per CTA),
`--chunk-bytes B`, `--tune-csv PATH`, `--skip-nccl`. GIN needs an
environment like:

```bash
export NCCL_NET=IB NCCL_NVLS_ENABLE=1 NCCL_GIN_ENABLE=1 NCCL_GIN_TYPE=3
export NCCL_GIN_NCONNECTIONS=4 NCCL_IB_DATA_DIRECT=1 NCCL_DMABUF_ENABLE=1
```

### Tuning

`bench_tune` sweeps `chunk × ctas × threads × size`, verifies each
point, and emits a CSV keyed by `(kernel, gpd, D, sizeBytes)`. `merge_tune.py`
keeps the best PASS row per key; feed the result back with `--tune-csv`:

```bash
mpirun -np <N> build/test/custom_algos/allgather/bench_tune --output-csv tune.csv \
    --ctas 32,64,128,256 --chunks 32K,64K,128K,256K,512K \
    --threads 256,512 --min-bytes 32M --max-bytes 2G
python3 merge_tune.py --input tune.csv --output best.csv
```

Threads per CTA trade GIN concurrency against store bandwidth: with few CTAs,
more broadcast warps per CTA can help; with many CTAs, 256 leaves headroom.
Tune CSVs without a `threads` column fall back to `--threads` (default 256).

The tuned config is topology-dependent, so sweep on the target and load the
result via `--tune-csv`. The drivers request one GIN
context per CTA; on GB200 this avoids sharing a QP/context between CTAs, and
the kernels use the cheaper CTA-local GIN resource-sharing mode. The fallback
uses 32 KB chunks, 256 threads (eight warps) per CTA, and a size-adaptive
16--128 CTA launch.
It selects CTAs from each rank's source bytes (16 through 1 MB, 28 through 2 MB,
32 through 4 MB, 64 through 8 MB, 96 through 16 MB, then 128). The 2 MB point
uses 32 when `K <= 4`, where each GIN warp has fewer peer puts to issue. Thus
small transfers do not pay for mostly empty GIN contexts, while large transfers
still expose enough concurrency to fill the NIC. `--ctas`, `--custom-ctas`,
and matching `--tune-csv` rows take precedence over this fallback. High CTA
counts are important at large sizes:
each CTA contributes only one GIN warp, so too few CTAs underfill the NIC even
when hundreds of broadcast threads are active.

---

## Results

![GB300 AllGather: RailRR speedup over NCCL symmetric AllGather](figures/railrr_speedup_gb300.png)

GB300, RailRR algorithmic bandwidth divided by NCCL's symmetric AllGather (mean of 3 trials), for 4 and 16 GPUs per
NVLink domain, D = 2..32 domains and 16 MB..1 GB. The gain is largest where latency dominates: small
messages across many domains (up to 3.25x at 16 MB, D = 32, 4 GPUs/domain). At 512 MB and above both are
bandwidth-bound and RailRR is between 0.90x and 1.23x of NCCL. The best launch configuration is
topology-dependent; tune on the target.

RailRR / NCCL algorithmic bandwidth (above 1 = RailRR faster), 4 GPUs per domain:

| D | 16 MB | 32 MB | 64 MB | 128 MB | 256 MB | 512 MB | 1 GB |
|---|---|---|---|---|---|---|---|
| 2 | 1.03 | 1.15 | 1.15 | 1.14 | 1.14 | 1.19 | 1.23 |
| 4 | 1.35 | 1.17 | 1.06 | 1.12 | 1.07 | 0.90 | 1.08 |
| 8 | 1.61 | 1.44 | 1.19 | 1.01 | 1.03 | 1.04 | 0.93 |
| 16 | 2.40 | 2.07 | 1.70 | 1.39 | 1.05 | 1.04 | 1.05 |
| 32 | 3.25 | 2.83 | 2.49 | 1.82 | 1.40 | 1.04 | 1.02 |

16 GPUs per domain:

| D | 16 MB | 32 MB | 64 MB | 128 MB | 256 MB | 512 MB | 1 GB |
|---|---|---|---|---|---|---|---|
| 2 | 1.03 | 1.04 | 1.01 | 1.01 | 1.07 | 1.03 | 1.10 |
| 4 | 1.40 | 1.22 | 1.09 | 1.00 | 1.00 | 1.04 | 1.08 |
| 8 | 1.89 | 1.81 | 1.45 | 1.14 | 1.00 | 1.05 | 1.16 |
| 16 | 1.96 | 2.17 | 2.07 | 1.57 | 1.09 | 1.04 | 1.17 |
| 32 | 2.43 | 1.28 | 2.48 | 2.45 | 1.76 | 1.20 | 1.07 |
