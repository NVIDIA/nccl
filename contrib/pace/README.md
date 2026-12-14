# PACE — Parallelism-Aware Collective Engine

PACE is a parallelism-aware collective engine for LLM training and inference.
It fuses the memory operations that frameworks otherwise insert around
communication — layout conversion, arbitrary 3-D strided reads, dtype casting,
scaling, and multi-tensor packing/unpacking — directly into the collective
kernels, and exposes a *parallelism* interface rather than the traditional
contiguous-buffer collective interface: a compute kernel's output feeds straight
into PACE, and PACE's output is consumed directly by the next kernel.

PACE is built strictly on top of NCCL's public host and **GIN (GPU Interface for
Networking) / LSA (Load/Store Accessible)** device APIs (`nccl.h`,
`nccl_device.h`, `nccl_device/*.h`), with zero modifications to NCCL core.

This `contrib/` entry contains three parallelism-aware collectives:

* **All-Gather (`AGComm`)** — FSDP/FSDP2 parameter all-gather (multi-tensor list, on-the-wire `fp32→bf16` cast, NVLS hardware multicast, bidirectional Ring-TMA, and true 0-SM Copy-Engine + Host IB Verbs).
* **Reduce-Scatter (`RSComm`)** — FSDP/FSDP2 gradient reduce-scatter (multi-tensor list, `fp32`/`bf16` input/output conversion, `SUM`/`AVG`/`PREMUL_SUM` + pre/post scaling, NVLS hardware `multimem.ld_reduce`, and pipelined TMA/ThreadCopy Ring).
* **Scatter-Gather (`SGComm`)** — Ulysses-CP All-to-All (`(S, H, D) ↔ (S/P, H·P, D)`) with a 4-warp hardware **3-D TMA** kernel supporting arbitrary 16-byte-aligned 3-D strided inputs (e.g. `qkv[:, 0, :, :]`, `qkv[:, :, 0, :]`, `(H, S, D).transpose(0, 1)`) at zero copy-in/copy-out overhead, plus 0-SM Copy-Engine + Host IB Verbs.

## Maintainers

| Maintainer | Area |
|---|---|
| @Chaser-wind | All |
| @Gaojiaqi | All |

## Release Notes

### v0.2.0

* **Pure C++20 Host Extension + Runtime DeepJIT Compilation**: Removed all AOT `.cu` files, `-rdc`/`-dlink`, and generated template TUs (`scripts/gen_*_inst.py`). `pace_cpp` now builds in ~10 seconds as a pure C++20 host extension and compiles architecture-specific CUBINs on demand via vendored [DeepJIT](csrc/third_party/deep_jit/) with content-addressed disk caching (`PACE_JIT_*`).
* **Automatic TMA / ThreadCopy Backend Split (`kernel_backend`)**: Automatically selects Hopper/Blackwell hardware **TMA** (`sm_90a`, `sm_100a`, `sm_103a`) or **ThreadCopy** (pre-Hopper / consumer Blackwell `sm_120`), overridable via `CommConfig.kernel_backend` or `PACE_KERNEL_BACKEND`.
* **NVLS Hardware Multicast (`multimem`) for AG & RS**: Added Producer/Consumer NVLS Multimem kernels (`multimem.st.v4` for AG including fused `fp32→bf16` with decoupled `multimem.st` / local store bursts, `multimem.ld_reduce.v4` for RS across all 4 `bf16`/`fp32` combinations with 16× `v4` compact 256T P/C on `Nlr <= 4` and 8× `v4` 512T P/C on larger domains), adaptive `kSubBytes` P/C chunking (`~1 MiB / Nlr`), and Blackwell 256-bit `v8` local HBM copies. Communication buffers automatically use zero-overhead IPC (`cudaMalloc` + `cudaIpc`) on single-node when NVLS is not active and CUDA VMM (`ncclMemAlloc` + `ncclCommWindowRegister`) otherwise, with automatic launch-time fallback whenever `multimem_ptr` is unavailable.
* **4-Warp Hardware 3-D TMA Any-Topology SG Kernel**: Replaced separate contiguous/strided SG paths with a unified 4-warp (128T) / 6-warp (192T multi-node) 7-stage hardware 3-D TMA kernel (`kStoreDepth=5`) with batched `fence.release.sys` + parallel warp-lane `st.relaxed.sys.global` signaling. Accepts contiguous, `strided_S`, `strided_H`, `strided_S+H`, and transposed `(H, S, D).transpose(0, 1)` views across single-rank, NVL hypernodes, pure RDMA, and hierarchical NVL+RDMA.
* **True 0-SM Multi-Node Host IB Verbs & `d2d_over_p2p`**: Added an optional `dlopen`'d `libibverbs` / `libmlx5` GPUDirect RDMA host progress thread (`PACE_ZERO_SM_RDMA_BACKEND=auto|ib_verbs|gin_cord`) so multi-node 0-SM AG/SG consume strictly 0 SMs (with automatic fallback to NCCL GIN coordinator), plus `d2d_over_p2p` staging on AG & SG 0-SM to avoid local D2D copy-engine contention.
* **NCCL-Aligned SM Budgets, `p2p_domain_size` & Pure-RDMA Tuning**: Aligned default SM recommendations to NCCL's CUPTI-profiled SM budgets (`32` SMs intranode/NVL hypernodes, `16–32` SMs multi-node NVL+IB, `16` SMs pure RDMA), added `CommConfig.p2p_domain_size` / `PACE_P2P_DOMAIN_SIZE`, added dynamic sub-slotting for RS Mode 3 and SG Regime C, and added automatic cross-stream launch serialization on shared communicators.

### v0.1.0

* Initial release of PACE `contrib/pace` with AOT-compiled `AGComm`, `RSComm`, and `SGComm` built on NCCL GIN.

## Motivation

In LLM training and inference, a surprisingly large share of compute cycles is spent *gluing* compute kernels and communication kernels together rather than on useful work inside either.

The mismatch lies in memory layout and dtype. On one side, a compute kernel's output often spans multiple non-contiguous regions (e.g., per-parameter lists in FSDP2 or QKV-split views in attention) or lives in a different dtype (`fp32` master weights vs `bf16` wire format). On the other side, collective outputs arrive in rank-major order while downstream operators expect token-major or per-parameter layouts, forcing frameworks to insert `cast`, `cat`, `transpose`, `permute`, and `contiguous` passes around every communication step. These glue ops perform zero FLOPs yet add extra HBM passes, kernel launches, and synchronization points — often accounting for **up to ~10% of end-to-end training time** and cutting effective communication throughput by **2× or more** on high-bandwidth NVLink fabrics.

PACE absorbs these prologue and epilogue memory operations directly into the collective kernels so frameworks pass compute outputs straight in and consume collective outputs straight out.

## Collectives & Capabilities

Every PACE collective is structured as three fused stages — **prologue**, **communication**, and **epilogue**:

| Capability | `AGComm` (FSDP AG) | `RSComm` (FSDP RS) | `SGComm` (Ulysses-CP) |
|---|---|---|---|
| Multi-tensor (list) input | ✅ | ✅ | ✅ |
| On-the-wire dtype conversion | ✅ `fp32→bf16` | ✅ `fp32`↔`bf16` | — |
| General 3-D strided input | — | — | ✅ `strided_S`, `strided_H`, transposed |
| Reduction & scaling factors | — | ✅ `SUM`/`AVG`/`PREMUL_SUM` + pre/post mul | — |
| NVLS Hardware Multicast | ✅ `multimem.st` | ✅ `multimem.ld_reduce` | — |
| Hardware TMA (Hopper/Blackwell) | ✅ 1-D TMA Ring | ✅ 1-D TMA Ring | ✅ 3-D TMA (4-warp, 7-stage) |
| True 0-SM (Copy-Engine + IB Verbs) | ✅ (+ CUDA Graph, `d2d_over_p2p`) | — | ✅ (+ CUDA Graph, `d2d_over_p2p`) |
| Arbitrary `p2p_domain_size` (incl. `1`) | ✅ | ✅ | ✅ |

## Performance Benchmarks

Measured on **NVIDIA GB300 NVL72** trays (4× GB300 per tray, NV18 NVLink / MNNVL, 4× 800 Gb/s InfiniBand per tray), CUDA 13.5, PyTorch 2.15, NCCL 2.32.6 (`BF16`, algbw in **GB/s**, 10 warmup + 30 timed iterations, bit-exact / tolerance verified). SM counts are aligned to NCCL's CUPTI-profiled budgets (`32` SMs on `1×4` & `4×4 NVL16` vs NCCL `24–32` SMs; `16` SMs AG/SG & `32` SMs RS on `2×4 IB` vs NCCL `16` SMs; `16` SMs on `2×4` pure RDMA vs NCCL `8` SMs).

### 1. Pure Collective Microbenchmarks (PACE vs Pure NCCL, Contiguous BF16)

Comparison against raw NCCL collectives (`all_gather_into_tensor`, `reduce_scatter_tensor`, `all_to_all_single`) with **no** extra pre/post glue operations, showing all three SM kernel backends side-by-side (**NVLS Multimem**, **TMA**, and **ThreadCopy**):

*Buffer allocation & automatic SM backend dispatch*: At `Comm::Connect()` time, single-node communicators without NVLS take the zero-overhead IPC path (`cudaMalloc` + `cudaIpcMemHandle`), while multi-node or NVLS-enabled communicators allocate CUDA VMM buffers (`ncclMemAlloc` + `ncclCommWindowRegister`). At launch time, **NVLS Multimem** is selected orthogonally to `kernel_backend` when `multimem_ptr` is available and enabled (`auto` for `nvl_local_ranks >= 8`, overridable via `PACE_{AG,RS}_MULTIMEM` / `PACE_DISABLE_MULTIMEM`), automatically falling back when `multimem_ptr == nullptr`. Otherwise, `kernel_backend="auto"` selects **TMA** (`sm_90`/`sm_100+` except `sm_120`, 16B-aligned) or **ThreadCopy**:
* **AG TMA**: auto-selects **1-hop Direct-Push TMA** for all NVLink domains (`nvl_local_ranks >= 2`, both single-node and multi-node NVL+IB) whenever per-peer slots fit, and **1-D TMA Ring** for `nvl_local_ranks == 1` (pure RDMA / single-rank) or tight-buffer fallback (overridable via `PACE_AG_HYPERNODE_DIRECT=0|1|auto`).
* **RS TMA**: auto-selects **1-D TMA Ring** (`1×4`, `2×4 IB`, pure RDMA) and **Direct-Push TMA** on single-node hypernodes (`nvl_local_ranks > 8`) when NVLS Multimem is unavailable/disabled (overridable via `PACE_RS_HYPERNODE_DIRECT=0|1|auto`).
* **SG**: auto-selects **3-D TMA** on Hopper/Blackwell and **ThreadCopy** elsewhere.

| Topology | Collective | Backend | 16 MiB (PACE / NCCL) | 64 MiB (PACE / NCCL) | 256 MiB (PACE / NCCL) |
|---|---|---|---:|---:|---:|
| **4×4 NVL16 Hypernode**<br>(`16× GB300`, `32 SM` vs NCCL `24–32 SM`) | **AG** | **NVLS Multimem** *(auto)* | **323.0** / 126.4 (**256%**) | 462.9 / 479.7 (96%) | 505.6 / 658.4 (77%) |
| | | **Direct-Push TMA** *(non-NVLS auto)* | **300.8** / 126.4 (**238%**) | 471.2 / 479.7 (98%) | 549.8 / 658.4 (84%) |
| | | TMA Ring / ThreadCopy Ring | 53.3 / 47.6 | 165.5 / 158.7 | 484.4 / 426.7 |
| | **RS** | **NVLS Multimem** *(auto)* | **281.6** / 120.8 (**233%**) | **457.9** / 377.7 (**121%**) | 592.3 / 661.7 (90%) |
| | | **Direct-Push TMA** *(non-NVLS auto)* | **222.4** / 120.8 (**184%**) | 330.0 / 377.7 (87%) | 432.7 / 661.7 (65%) |
| | | TMA Ring / ThreadCopy Ring | 91.9 / 71.2 | 222.5 / 213.3 | 482.4 / 438.2 |
| | **SG** (`s0g1`) | **3-D TMA** *(auto)* | **245.2** / 78.2 (**314%**) | **455.1** / 319.8 (**142%**) | 601.0 / 615.1 (98%) |
| | | ThreadCopy | **200.6** / 78.2 (**257%**) | **408.4** / 319.8 (**128%**) | 540.3 / 615.1 (88%) |
| **1×4 NVLink**<br>(`4× GB300`, `32 SM` vs NCCL `32 SM`) | **AG** | **Direct-Push TMA** *(auto)* | **352.3** / 266.0 (**132%**) | 513.6 / 615.6 (83%) | 680.0 / 711.7 (96%) |
| | | NVLS Multimem *(opt-in)* | **354.3** / 266.0 (**133%**) | 515.8 / 615.6 (84%) | 599.0 / 711.7 (84%) |
| | | TMA Ring / ThreadCopy Ring | 209.6 / 209.2 | 519.5 / 505.2 | 677.0 / 675.9 |
| | **RS** | **TMA Ring** *(auto)* | 249.3 / 269.9 (92%) | 449.9 / 618.2 (73%) | 628.2 / 689.0 (91%) |
| | | NVLS Multimem *(opt-in)* | **286.3** / 269.9 (**106%**) | 454.9 / 618.2 (74%) | 582.4 / 689.0 (85%) |
| | | ThreadCopy Ring | 231.9 / 269.9 (86%) | 495.9 / 618.2 (80%) | 649.2 / 689.0 (94%) |
| | **SG** (`s0g1`) | **3-D TMA** *(auto)* | **312.9** / 173.0 (**181%**) | **550.9** / 539.5 (**102%**) | **700.4** / 643.9 (**109%**) |
| | | ThreadCopy | **262.3** / 173.0 (**152%**) | 529.9 / 539.5 (98%) | **697.2** / 643.9 (**108%**) |
| **2×4 NVLink + IB RDMA**<br>(`8× GB300`, `16 SM` AG/SG, `32 SM` RS) | **AG** | **Direct-Push TMA** *(auto)* | **193.0** / 108.6 (**178%**) | **274.0** / 264.6 (**104%**) | **426.8** / 378.9 (**113%**) |
| | | NVLS Multimem *(opt-in)* | **191.6** / 108.6 (**176%**) | **315.5** / 264.6 (**119%**) | 319.8 / 378.9 (84%) |
| | | TMA Ring / ThreadCopy Ring | 96.9 / 89.1 | **273.1** / 256.3 | **387.8** / 364.1 |
| | **RS** | **TMA Ring** *(auto)* | 116.8 / 159.1 (73%) | 243.6 / 301.6 (81%) | **446.0** / 378.1 (**118%**) |
| | | NVLS Multimem *(opt-in)* | **186.9** / 159.1 (**117%**) | 274.9 / 301.6 (91%) | **388.6** / 378.1 (**103%**) |
| | | ThreadCopy Ring | 100.8 / 159.1 (63%) | 240.6 / 301.6 (80%) | **441.2** / 378.1 (**117%**) |
| | **SG** (`s0g1`) | **3-D TMA** *(auto)* | **96.3** / 83.4 (**115%**) | 149.7 / 153.4 (98%) | 174.7 / 182.9 (96%) |
| | | ThreadCopy | **92.3** / 83.4 (**111%**) | 147.1 / 153.4 (96%) | 168.4 / 182.9 (92%) |
| **2×4 Pure RDMA**<br>(`p2p_domain_size=1` vs `NCCL_P2P_DISABLE=1`, `16 SM`) | **AG** | **TMA Ring** *(auto)* | 70.0 / 77.0 (91%) | **96.5** / 86.8 (**111%**) | **101.4** / 98.0 (**103%**) |
| | | ThreadCopy Ring | 70.4 / 77.0 (91%) | **98.9** / 86.8 (**114%**) | **105.0** / 98.0 (**107%**) |
| | **RS** | **TMA Ring** *(auto)* | 66.7 / 67.2 (99%) | 98.1 / 98.6 (99%) | 103.8 / 105.9 (98%) |
| | | ThreadCopy Ring | 62.9 / 67.2 (94%) | 97.1 / 98.6 (98%) | 103.7 / 105.9 (98%) |
| | **SG** (`s0g1`) | **3-D TMA** *(auto)* | 76.2 / 87.2 (87%) | 97.3 / 103.3 (94%) | 105.3 / 107.2 (98%) |
| | | ThreadCopy | 66.7 / 87.2 (76%) | 91.4 / 103.3 (89%) | 102.2 / 107.2 (95%) |

*(Note: on `1×4` GB300, pure NCCL's `NCCL_ALGO=NVLS` at `24 SM` measures `532.0` AG / `471.7` RS GB/s at 256 MiB while default NCCL selects `RING` at `32 SM`; PACE's tuned NVLS Multimem at `24–32 SM` reaches `514–599` AG / `532–582` RS GB/s. On dedicated communication streams where more SMs are available, increasing `num_sms=64` further lifts 256 MiB throughput to `636` AG / `625` RS / `629` SG on `4×4 NVL16` and `743` AG / `716` RS / `768` SG on `1×4`.)*

### 2. Real-Workload End-to-End Benchmarks (PACE Fused vs PyTorch + NCCL with Pre/Post Glue Ops)

In real LLM training workloads, PyTorch + NCCL requires extra memory passes before and/or after the collective (measured with pre-allocated staging buffers so allocator overhead is excluded from the baseline):

* **Ulysses-CP Forward (`s1g0`, QKV `strided_H` view)**: `copy_` out of `qkv[:, :H, :]` → `dist.all_to_all_single` → reshape vs fused `SGComm.scatter_gather(q_view, 1, 0)`.
* **Ulysses-CP Backward (`s0g1`)**: `dist.all_to_all_single` → `permute(1, 0, 2, 3).contiguous()` vs fused `SGComm.scatter_gather(x, 0, 1)`.
* **FSDP2 All-Gather (8-tensor `fp32→bf16` bucket)**: per-tensor cast+pack into flat `bf16` buffer → `dist.all_gather_into_tensor` → per-tensor unpack vs fused `AGComm.all_gather(fp32_list, out=bf16_list, input_dtype_mapping=(torch.float32, torch.bfloat16))`.
* **FSDP2 Reduce-Scatter (8-tensor `bf16→fp32` `AVG` + post-scale bucket, exact FP32 accumulation)**: per-tensor cast+pack to flat `fp32` buffer → `dist.reduce_scatter_tensor(AVG)` → `mul_(scale)` vs fused `RSComm.reduce_scatter(bf16_list, red_op=AVG, extra_post_mul=scale, out_dtype=torch.float32)`.

| Topology | Real Workload | 16 MiB (PACE / PyTorch+NCCL) | 64 MiB (PACE / PyTorch+NCCL) | 256 MiB (PACE / PyTorch+NCCL) |
|---|---|---:|---:|---:|
| **4×4 NVL16 Hypernode** (`32 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **245.7** / 72.7 (**3.38×**) | **454.6** / 275.2 (**1.65×**) | **596.0** / 333.0 (**1.79×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **250.6** / 65.4 (**3.83×**) | **454.2** / 259.9 (**1.75×**) | **597.7** / 302.0 (**1.98×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **288.5** / 41.2 (**7.00×**) | **439.2** / 162.0 (**2.71×**) | **486.5** / 324.2 (**1.50×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **133.5** / 49.7 (**2.69×**) | **243.3** / 160.1 (**1.52×**) | **300.4** / 215.0 (**1.40×**) |
| **1×4 NVLink** (`32 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **309.6** / 134.9 (**2.30×**) | **546.2** / 307.1 (**1.78×**) | **683.4** / 340.6 (**2.01×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **310.0** / 118.1 (**2.62×**) | **548.3** / 286.1 (**1.92×**) | **692.8** / 311.0 (**2.23×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **184.9** / 52.4 (**3.53×**) | **433.1** / 196.4 (**2.21×**) | **544.2** / 329.3 (**1.65×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **136.0** / 67.5 (**2.02×**) | **267.2** / 192.1 (**1.39×**) | **318.0** / 217.9 (**1.46×**) |
| **2×4 NVLink + IB RDMA** (`16–32 SM`) | **Ulysses-CP Fwd** (`strided_H`) | **96.0** / 84.2 (**1.14×**) | **148.9** / 126.9 (**1.17×**) | **174.1** / 146.2 (**1.19×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **97.3** / 82.2 (**1.18×**) | **149.4** / 122.8 (**1.22×**) | **174.5** / 140.0 (**1.25×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **89.5** / 51.8 (**1.73×**) | **217.6** / 170.9 (**1.27×**) | **282.0** / 237.9 (**1.19×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **80.2** / 68.7 (**1.17×**) | **151.2** / 124.1 (**1.22×**) | **249.0** / 150.4 (**1.66×**) |
| **2×4 Pure RDMA** (`p2p=1`, `16 SM`) | **Ulysses-CP Fwd** (`strided_H`) | 76.2 / 78.2 (0.97×) | **97.3** / 90.0 (**1.08×**) | **105.4** / 94.3 (**1.12×**) |
| | **Ulysses-CP Bwd** (`post-permute`) | **76.2** / 76.4 (**1.00×**) | **96.3** / 88.3 (**1.09×**) | **105.4** / 89.9 (**1.17×**) |
| | **FSDP2 AG** (8× `fp32→bf16`) | **65.1** / 48.1 (**1.35×**) | **94.6** / 71.8 (**1.32×**) | **103.7** / 84.6 (**1.23×**) |
| | **FSDP2 RS** (8× `bf16→fp32` AVG+scale) | **39.0** / 38.4 (**1.02×**) | **49.2** / 47.2 (**1.04×**) | **52.2** / 48.8 (**1.07×**) |

### 3. True 0-SM Multi-Node (`ib_verbs` vs `gin_cord`) & Peer Staging (`d2d_over_p2p`)

When `num_sms == 0`, AG and SG execute data movement via CUDA Copy Engines instead of SM-resident kernels so communication can overlap with full-SM compute (e.g., persistent GEMM / FlashAttention):

* **True 0-SM Multi-Node RDMA (`ib_verbs` Host Cord vs `gin_cord` 1-SM Kernel)**:
  * Single-domain (`n_lsa_teams == 1`) 0-SM AG/SG launch **0 GPU kernels**. Across multiple P2P domains (`n_lsa_teams > 1`), `PACE_ZERO_SM_RDMA_BACKEND` (highest priority) or `AGZeroSMConfig.rdma_backend` / `SGZeroSMConfig.rdma_backend` chooses between:
    * `"auto"` *(default)*: tries runtime `dlopen("libibverbs.so.1")` / `libmlx5` GPUDirect RDMA with an all-rank consensus check and runs a background CPU progress thread (`ZeroSmHostCord`, **0 GPU kernels**); automatically falls back to `"gin_cord"` if any rank lacks IB Verbs.
    * `"ib_verbs"`: forces the true 0-SM Host Cord (raises an error if unavailable).
    * `"gin_cord"`: forces the 1-SM GPU coordinator kernel (`pace_{ag,sg}_zero_sm_cord_kernel`).
  * Inspect the active backend at runtime via `comm.zero_sm_rdma_backend` (`"ib_verbs"`, `"gin_cord"`, or `"none"`).

  **GB300 `2×4 NVLink + IB` (64 MiB, BF16) — Idle vs Full-SM Compute Overlap (~20 ms full-SM kernel):**

  | Collective (`num_sms=0`) | Idle `gin_cord` / `ib_verbs` (GB/s) | Under Full-SM Compute: `gin_cord` → **`ib_verbs`** | Overlap Speedup | GPU Kernels (`gin_cord` / `ib_verbs`) |
  |---|---:|---:|---:|---|
  | **AG 0-SM** (64 MiB) | 269.2 / **277.3** | 20.304 ms → **`0.328 ms`** | **61.8×** | 1 / **0** |
  | **SG 0-SM** (64 MiB, `s0g1`) | **121.4** / 111.8 | 20.517 ms → **`0.910 ms`** | **22.6×** | 1 / **0** |

  *(Under `2×4` pure RDMA `p2p_domain_size=1`, multi-QP `ib_verbs` also outperforms `gin_cord` at idle: AG bcast 256 MiB **103.6** vs 95.6 GB/s = 106.8% NCCL; SG `s0g1` 16/64/256 MiB **63.5 / 84.1 / 89.6** vs 43.6 / 64.4 / 80.5 GB/s.)*

* **0-SM Peer Staging (`d2d_over_p2p`)**:
  * Even with 0 GPU kernels, local intra-GPU D2D copies can stall behind a saturated full-SM compute kernel, whereas NVLink P2P DMA continues making progress concurrently.
  * Setting `ag_zero_sm.d2d_over_p2p = True` or `sg_zero_sm.d2d_over_p2p = True` (default `False`; collective option that must match on every rank) stages local D2D copies through the next NVLink peer in the local LSA team using one private staging slot (`16 KiB × slot_unroll`) per rank. It is automatically ignored when `num_sms > 0` or `p2p_domain_size == 1`.
  * **Tradeoff**: Adds NVLink traffic and one staging slot per rank, which lowers **idle** throughput; keep it `False` unless overlapping 0-SM communication with heavy compute.

  **GB300 `1×4 NVLink` AG 0-SM (`d2d_over_p2p`: `False → True`, slowest-rank median latency):**

  | AG 0-SM Configuration | Idle (`off → on`) | Under ~20 ms Full-SM Compute (`off → on`) | Overlap Speedup |
  |---|---:|---:|---:|
  | 64 MiB/rank (256 MiB out), Direct (`u=8192`) | 0.457 → 0.830 ms | 21.472 → **`1.742 ms`** | **12.3×** |
  | 64 MiB/rank (256 MiB out), Cached Graph (`u=256`) | 1.170 → 1.430 ms | 21.144 → **`1.451 ms`** | **14.6×** |
  | 1 GiB/rank (4 GiB out), Direct (`u=1024, R=4`) | 7.978 → 11.812 ms | 28.077 → **`11.832 ms`** (272.2 vs 114.7 GB/s busbw) | **2.37×** |

## Software Prerequisites

* **Python** ≥ 3.12, **PyTorch** ≥ 2.10
* **C++20 host compiler** (GCC ≥ 11 or Clang ≥ 15)
* **CUDA Toolkit** ≥ 12.4 (`nvcc` available on `PATH` or via `PACE_JIT_NVCC_COMPILER` for runtime DeepJIT compilation; CUDA ≥ 12.9 recommended for Blackwell `sm_100a`/`sm_103a`)
* **NCCL** ≥ 2.30 with GIN device API (**NCCL ≥ 2.31** recommended for LSA Multimem)
* *(Optional)* `rdma-core` (`libibverbs`, `libmlx5`) for true 0-SM multi-node Host IB Verbs GPUDirect RDMA (loaded via `dlopen` at runtime; falls back cleanly to the NCCL GIN coordinator if unavailable)

## Build

`pace_cpp` is a pure **C++20** PyTorch host extension with **zero AOT `.cu` files**. No `TORCH_CUDA_ARCH_LIST` is required — device kernels under `pace/include/pace_jit/` are compiled on first use for the exact active GPU architecture and cached on disk.

```bash
# Using system NCCL (>= 2.30 with GIN):
pip install --no-build-isolation .          # or: python setup.py build_ext --inplace

# Or linking a custom NCCL install statically into pace_cpp:
NCCL_DIR=/path/to/nccl-install \
python setup.py build_ext --inplace         # or: python setup.py bdist_wheel
```

### Build-Time Environment Variables (`setup.py`)

| Variable | Default | Effect |
|---|---|---|
| `NCCL_DIR` | system NCCL | Path to an NCCL install containing `include/` and `lib/libnccl_static.a`. When set, `libnccl_static.a` is linked with `-Wl,--exclude-libs,ALL` so PACE resolves against the exact NCCL it was built with. |
| `PACE_TIMEOUT_DEBUG` | `1` (on) | Enables kernel-side spinloop timeout diagnostics. |
| `PACE_ARRIVAL_DEBUG` | `0` (off) | Enables opt-in kernel-entry arrival beacons for multi-node hang triage. |
| `PACE_FAST_DEBUG` | `0` (off) | Uses shorter timeout thresholds for fast hang triage. |

### Runtime Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `PACE_JIT_CACHE_DIR` | `~/.cache/deep_jit` (or temp) | On-disk CUBIN cache directory (shared across runs; safe for multi-rank concurrent access). |
| `PACE_JIT_NVCC_COMPILER` | `nvcc` on `PATH` | Explicit path to `nvcc` for runtime DeepJIT compilation. |
| `PACE_JIT_COMPILE_THREADS` | CPU count | Parallel JIT worker threads. |
| `PACE_JIT_DEBUG` | `0` | Verbose JIT logging, `-lineinfo`, `ptxas -v`, and PTX/SASS dump. |
| `PACE_JIT_PTXAS_VERBOSE` | `0` | Print `ptxas` register/smem usage for compiled kernels. |
| `PACE_KERNEL_BACKEND` | `auto` | Overrides `CommConfig.kernel_backend`: `auto` (`tma` on `sm_90`/`sm_100+` except `sm_120`, `thread` otherwise), `tma`, or `thread`. |
| `PACE_P2P_DOMAIN_SIZE` | `0` (auto) | Overrides effective P2P/LSA domain size when `CommConfig.p2p_domain_size == 0` (e.g. `1` forces pure RDMA; `4` or `8` partitions an MNNVL rack). |
| `PACE_ZERO_SM_RDMA_BACKEND` | `auto` | Multi-node 0-SM RDMA transport for AG & SG: `auto` (prefers `ib_verbs` if available, else `gin_cord`), `ib_verbs`, or `gin_cord`. |
| `PACE_DISABLE_MULTIMEM` | `0` | Set to `1` to disable NVLS LSA multimem allocation/kernels (`PACE_AG_MULTIMEM` / `PACE_RS_MULTIMEM` control per-collective opt-out). |
| `PACE_IB_HCA` / `PACE_IB_GID_INDEX` | falls back to `NCCL_IB_*` | IB/RoCE HCA filter and GID index for the Host IB Verbs transport (also honors `PACE_IB_QPS_PER_PEER`, `PACE_IB_DATA_DIRECT`). |

## Configuration & API Reference

### `CommConfig` (`pace.utils`, re-exported from `pace`, `pace.ag`, `pace.rs`, `pace.sg`)

Every collective accepts a single `CommConfig` dataclass (fields not applicable to a given collective are ignored):

| Field | Default | Applies to | Effect |
|---|---|---|---|
| `slot_unroll` | `16` | AG / RS / SG | Staging slot size in units of `16 KiB` (`1024 × float4`). |
| `nvl_ring_size` | `4` | AG / RS / SG | Intra-domain NVLink/P2P staging ring depth. |
| `rdma_ring_size` | `4` | AG / RS / SG | Inter-domain RDMA staging ring depth. |
| `num_sms` | `32` | AG / RS / SG | SM-resident kernel grid size. `0` selects the 0-SM (Copy-Engine + Host IB Verbs) path on AG/SG. |
| `kernel_backend` | `"auto"` | AG / RS / SG | `"auto"`, `"tma"`, or `"thread"`. |
| `p2p_domain_size` | `0` | AG / RS / SG | `0` = auto-detect from NCCL LSA team; positive integer overrides the logical P2P domain size (e.g. `1` = pure RDMA). |
| `use_wg` | `False` | RS | Prefer warp-group primitives for small messages. |
| `ag_zero_sm` | `AGZeroSMConfig()` | AG | Knobs for `num_sms == 0` AG (detailed below). |
| `sg_zero_sm` | `SGZeroSMConfig()` | SG | Knobs for `num_sms == 0` SG (detailed below). |

#### `AGZeroSMConfig` / `SGZeroSMConfig` (`pace.utils`, re-exported from `pace`)

| Field | Default | Applies to | Effect |
|---|---|---|---|
| `rdma_backend` | `"auto"` | AG / SG | Multi-node 0-SM RDMA coordinator: `"auto"` (prefers true 0-SM `ib_verbs` Host Cord, falls back to 1-SM `gin_cord`), `"ib_verbs"`, or `"gin_cord"`. Overridden by `PACE_ZERO_SM_RDMA_BACKEND`. |
| `d2d_over_p2p` | `False` | AG / SG | Collective flag (must match across ranks). Stages local D2D copies via the next NVLink peer in the local LSA team (costs 1 extra `16 KiB × slot_unroll` slot/rank) so 0-SM copies overlap with full-SM compute without D2D stalling. Ignored when `p2p_domain_size == 1`. |
| `use_ring` | `True` | AG | Inter-node RDMA schedule: ring-forward to next rail peer (`True`) vs broadcast to every other node's rail peer (`False`). |
| `use_graph` | `False` | AG / SG | Capture the 0-SM copy schedule into a cached CUDA graph (`False` = direct stream submission). |
| `force_graph_capture` | `False` | AG / SG | Debug: re-capture + re-instantiate the CUDA graph every call instead of reusing the cache. |
| `min_graph_nodes` | `32` | AG / SG | Minimum estimated graph-node count before graph mode activates (tiny ops stay on direct submission). |

```python
from pace import AGZeroSMConfig
from pace.ag import AGComm

# True 0-SM multi-node AG with peer staging for compute-overlapped workloads:
cfg = AGComm.get_recommended_config(num_local_ranks, world_size, num_sms=0)
cfg.ag_zero_sm = AGZeroSMConfig(
    rdma_backend="auto",   # "ib_verbs" (0 GPU kernels) if available, else "gin_cord" (1 SM)
    d2d_over_p2p=True,     # opt-in peer staging when overlapping with full-SM compute
    use_graph=True,
)
ag = AGComm(group, num_local_ranks, config=cfg)
print("active 0-SM RDMA backend:", ag.zero_sm_rdma_backend)
```

All three communicators inherit from `BaseComm` and expose:
* `get_recommended_config(num_local_ranks, num_ranks, ...)` — topology- and GPU-aware recommended `CommConfig` (used automatically when `config=None`).
* Inspection properties: `p2p_domain_size`, `num_p2p_domains`, `nccl_lsa_team_size`, `get_stream()`, `capture()`, `destroy()`.

### Collective APIs

#### 1. `AGComm` (`pace.ag`)
```python
from pace.ag import AGComm

ag = AGComm(group, num_local_ranks)  # or pass config=AGComm.get_recommended_config(..., num_sms=32)
out, evt = ag.all_gather(
    tensors,                                              # Tensor or List[Tensor] (contiguous)
    out=out_tensors,                                      # optional pre-allocated Tensor or List[Tensor]
    input_dtype_mapping=(torch.float32, torch.bfloat16),  # optional wire cast (num_sms > 0)
    previous_event=None,
    async_finish=False,
)
```
Helpers: `get_split_tensors(tensors, output)`, `get_gathered_tensors(tensors, output)`, `get_comm_slots(tensors)`, `zero_sm_rdma_backend`.

#### 2. `RSComm` (`pace.rs`)
```python
from pace.rs import RSComm

rs = RSComm(group, num_local_ranks)
out, evt = rs.reduce_scatter(
    grads,                                                # Tensor or List[Tensor] (contiguous)
    red_op=dist.ReduceOp.AVG,                             # SUM, AVG, or PREMUL_SUM
    extra_mul=1.0,                                        # pre-reduction scalar
    extra_post_mul=0.5,                                   # post-reduction scalar
    out_dtype=torch.float32,                              # torch.float32 (default) or torch.bfloat16
    out=None,                                             # optional 1-D pre-allocated output tensor
    previous_event=None,
    async_finish=False,
)
```
Helpers: `out_numel_alignment()`, `get_split_tensors(tensors, output, tight=False)`, `get_call_times(tensors)`.

#### 3. `SGComm` (`pace.sg`)
```python
from pace.sg import SGComm

sg = SGComm(group, num_local_ranks)
# Accepts contiguous OR any 16B-aligned 3-D (S, H, D) strided view (strided_S, strided_H, transposed)
q_slice = qkv[:, :, 0, :]                                 # non-contiguous strided_H view, zero copy-in!
out, evt = sg.scatter_gather(
    q_slice,                                              # Tensor or List[Tensor], shaped (S, H, D)
    scatter_dim=0, gather_dim=1,                          # (0, 1) forward or (1, 0) backward
    out=None,                                             # optional pre-allocated output Tensor(s)
    previous_event=None,
    async_finish=False,
)
```
Helpers: `get_split_tensors(tensors, output)`, `get_comm_slots(tensors)`, `is_ring_mode()`, `zero_sm_rdma_backend`.

## Usage & Tests

Minimal correctness and performance test harnesses live under [`test/`](test/):

```bash
# Single-node GPU tests (set --num-processes to your local GPU count):
python test/test_ag.py --num-processes 4 --seq-len 1048576
python test/test_rs.py --num-processes 4 --num-sms 32 --seq-len 1048576
python test/test_sg.py --num-processes 4 --num-sms 32
python test/test_sg.py --num-processes 4 --num-sms 32 --strided   # + strided-S / strided-H (QKV-view) inputs
```

For multi-node runs, launch one process per GPU with `torchrun` or set `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, and `RANK` (see [`test/utils.py`](test/utils.py) `init_dist`).

## License & Third-Party Notices

PACE is licensed under the **Apache License, Version 2.0** (see [`../../LICENSE.txt`](../../LICENSE.txt)).
Third-party software (including the vendored MIT-licensed DeepJIT CUDA header subset) is documented in [`ThirdPartyNotices.txt`](ThirdPartyNotices.txt).
