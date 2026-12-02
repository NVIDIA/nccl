/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 *************************************************************************/

// main.cu
//
// Host-side driver for the multi-domain AllGather sample kernel RailRR_LsaSTMC:
// a direct all-to-all across domains with round-robin GIN puts, with arrived data
// multicast-stored to the domain's LSA peers.
//
// What it demonstrates:
//   1. Initialising NCCL and an ncclDevComm with GIN + LSA support.
//   2. Registering symmetric send/recv windows.
//   3. Launching custom CUDA kernels that drive inter-domain GIN puts.
//   4. Running ncclAllGather as a baseline for side-by-side comparison.
//
// Only public NCCL headers are used:
//   nccl.h         - host API (ncclComm, ncclWindow, ncclMemAlloc, ...)
//   nccl_device.h  - device API used by the kernels (ncclDevComm, ncclGin)
//
// Run with MPI:
//   mpirun -np <N> ./allgather [options]

#include <algorithm>
#include <functional>
#include <getopt.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <cuda_runtime.h>
#include <mpi.h>

#include "nccl.h"
#include "nccl_device.h"

#include "common.h"
#include "kernels/rr_ag_kernel.cuh"

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------

static constexpr size_t DEFAULT_MIN_BYTES   = 32UL  << 20;  // 32 MB
static constexpr size_t DEFAULT_MAX_BYTES   = 2UL   << 30;  // 2 GB
static constexpr int    DEFAULT_MAX_CTAS    = 128;
static constexpr int    DEFAULT_WARMUP      = 100;
static constexpr int    DEFAULT_ITERS       = 500;
static constexpr size_t DEFAULT_CHUNK_BYTES = 32UL << 10;   // 32 KB
static constexpr int    DEFAULT_THREADS     = 256;          // per CTA; tune CSV overrides

// A fixed 128-CTA launch keeps GIN busy for large transfers, but is expensive
// when each rank contributes only a few MiB: every CTA still needs a GIN
// context, barrier, signals, and a kernel work partition.  Keep roughly enough
// work per CTA to amortize that fixed cost, then ramp to the large-message
// concurrency setting.  This is only the no-tune/no-CLI fallback; --ctas,
// --custom-ctas, and a matching tune-CSV row remain authoritative.
static int defaultCtas(size_t totalBytes, int nRanks, int railRanks) {
    const size_t bytesPerRank = (totalBytes + nRanks - 1) / nRanks;
    if (bytesPerRank <= (1UL << 20)) return 16;
    if (bytesPerRank <= (2UL << 20)) return railRanks <= 4 ? 32 : 28;
    if (bytesPerRank <= (4UL << 20)) return 32;
    if (bytesPerRank <= (8UL << 20)) return 64;
    if (bytesPerRank <= (16UL << 20)) return 96;
    return DEFAULT_MAX_CTAS;
}

// ---------------------------------------------------------------------------
// Result row
// ---------------------------------------------------------------------------

struct BenchRow {
    char   label[32];
    int    ctas;          // NCCL channel count / custom-kernel CTA count; 0 = NCCL default
    int    threads;       // custom-kernel threads per CTA; 0 = n/a (NCCL)
    size_t sizeBytes;
    double algBwGBps;
    double busBwGBps;
    double timeUs;
    int    errors;
};

// Parse a comma-separated CTA list. "default"/"def"/"0" -> 0 (NCCL auto).
static std::vector<int> parseCtaList(const char* s) {
    std::vector<int> v;
    if (!s) return v;
    char* dup = strdup(s);
    char* save = nullptr;
    for (char* tok = strtok_r(dup, ",", &save); tok; tok = strtok_r(nullptr, ",", &save)) {
        while (*tok == ' ' || *tok == '\t') tok++;
        if (!strncmp(tok, "default", 7) || !strcmp(tok, "def")) v.push_back(0);
        else v.push_back(atoi(tok));
    }
    free(dup);
    return v;
}

// Write all result rows to a machine-readable CSV. The `gin` column reflects
// the NCCL_GIN_ENABLE env in effect, so host (gin=0) vs GIN (gin=1) runs are
// self-describing and can be merged on (label, ctas, gin, size_bytes).
static void writeCsv(const char* path, const std::vector<BenchRow>& rows) {
    FILE* f = fopen(path, "w");
    if (!f) { fprintf(stderr, "warning: cannot open %s for writing\n", path); return; }
    const char* e = getenv("NCCL_GIN_ENABLE");
    int gin = (e && atoi(e) != 0) ? 1 : 0;
    fprintf(f, "label,ctas,gin,size_bytes,size_mb,algbw_gbs,busbw_gbs,time_us,errors,threads\n");
    for (const BenchRow& r : rows) {
        char cta[12];
        if (r.ctas == 0) snprintf(cta, sizeof(cta), "default");
        else             snprintf(cta, sizeof(cta), "%d", r.ctas);
        fprintf(f, "%s,%s,%d,%zu,%zu,%.4f,%.4f,%.2f,%d,%d\n",
                r.label, cta, gin, r.sizeBytes, (size_t)(r.sizeBytes >> 20),
                r.algBwGBps, r.busBwGBps, r.timeUs, r.errors, r.threads);
    }
    fclose(f);
    printf("wrote CSV: %s (%zu rows)\n", path, rows.size());
    fflush(stdout);
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Opts {
    size_t minBytes   = DEFAULT_MIN_BYTES;
    size_t maxBytes   = DEFAULT_MAX_BYTES;
    int    numCtas    = DEFAULT_MAX_CTAS;
    bool   ctasExplicit = false;
    int    warmup     = DEFAULT_WARMUP;
    int    iters      = DEFAULT_ITERS;
    size_t chunkBytes = DEFAULT_CHUNK_BYTES;
    int    threads    = DEFAULT_THREADS;
    const char* tuneCsv = nullptr;
    bool   skipNccl   = false;
    bool   ncclOnly   = false;       // run only the NCCL baseline (skip custom kernels)
    bool   noSymmetric = false;      // skip symmetric window reg for the NCCL baseline
                                     // (host path: plain AllGather; symmetric needs GIN)
    const char* ncclCtas   = nullptr;// e.g. "default,1,2,4,8"; null => NCCL default only
    const char* customCtas = nullptr;// e.g. "1,2,4,8"; null => tune/CLI ctas (no sweep)
    const char* outputCsv  = nullptr;// machine-readable results CSV
    bool   help       = false;
};

static void printHelp(const char* argv0) {
    fprintf(stderr,
        "Usage: mpirun -np <N> %s [options]\n"
        "\n"
        "Options:\n"
        "  --min-bytes <B>        smallest message size (suffixes: K/M/G).  default 32M\n"
        "  --max-bytes <B>        largest  message size (suffixes: K/M/G).  default 2G\n"
        "  --ctas <N>             CTAs per custom-kernel launch.            default auto\n"
        "  --warmup <N>           warmup iterations per size.                default 100\n"
        "  --iters <N>            timed iterations per size.                 default 500\n"
        "  --chunk-bytes <B>      GIN put chunk size.                        default 32K\n"
        "  --threads <N>          threads per CTA (multiple of 32, 64..512). default 256\n"
        "  --tune-csv <path>      load per-(kernel,gpd,D,size) config from CSV.\n"
        "  --skip-nccl            skip NCCL baseline sweep.\n"
        "  --nccl-only            run only the NCCL baseline (skip custom kernels).\n"
        "  --no-symmetric         NCCL baseline uses plain (non-symmetric) AllGather;\n"
        "                         required for the host path (GIN off) across domains.\n"
        "  --nccl-ctas <list>     comma list of NCCL channel counts to sweep,\n"
        "                         e.g. 'default,1,2,4,8'. default: NCCL default only.\n"
        "  --custom-ctas <list>   comma list of CTA counts to sweep for custom\n"
        "                         kernels, e.g. '1,2,4,8'. default: tune/CLI ctas.\n"
        "  --output-csv <path>    write machine-readable results CSV.\n"
        "  -h, --help             show this help.\n",
        argv0);
}

static void parseArgs(int argc, char** argv, Opts& o) {
    static struct option longopts[] = {
        {"min-bytes",   required_argument, 0, 'a'},
        {"max-bytes",   required_argument, 0, 'b'},
        {"ctas",        required_argument, 0, 'C'},
        {"warmup",      required_argument, 0, 'w'},
        {"iters",       required_argument, 0, 'n'},
        {"chunk-bytes", required_argument, 0, 'B'},
        {"tune-csv",    required_argument, 0, 't'},
        {"skip-nccl",   no_argument,       0, 'X'},
        {"nccl-only",   no_argument,       0, 1001},
        {"nccl-ctas",   required_argument, 0, 1002},
        {"custom-ctas", required_argument, 0, 1003},
        {"output-csv",  required_argument, 0, 1004},
        {"no-symmetric",no_argument,       0, 1005},
        {"threads",     required_argument, 0, 1007},
        {"help",        no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "ha:b:C:w:n:B:t:X", longopts, nullptr)) != -1) {
        switch (opt) {
            case 'a': o.minBytes   = parseBytes(optarg); break;
            case 'b': o.maxBytes   = parseBytes(optarg); break;
            case 'C': o.numCtas = atoi(optarg); o.ctasExplicit = true; break;
            case 'w': o.warmup     = atoi(optarg); break;
            case 'n': o.iters      = atoi(optarg); break;
            case 'B': o.chunkBytes = parseBytes(optarg); break;
            case 't': o.tuneCsv    = optarg; break;
            case 'X': o.skipNccl   = true; break;
            case 1001: o.ncclOnly   = true;   break;
            case 1002: o.ncclCtas   = optarg; break;
            case 1003: o.customCtas = optarg; break;
            case 1004: o.outputCsv  = optarg; break;
            case 1005: o.noSymmetric = true;  break;
            case 1007: o.threads    = atoi(optarg); break;
            case 'h':
            default:  o.help       = true; return;
        }
    }
}

// ---------------------------------------------------------------------------
// Bench helpers
// ---------------------------------------------------------------------------

// Build the list of message sizes to sweep (powers of 2 from min to max).
static std::vector<size_t> buildSizes(size_t minBytes, size_t maxBytes) {
    std::vector<size_t> v;
    for (size_t s = minBytes; s <= maxBytes; s *= 2) v.push_back(s);
    return v;
}

// Time `iters` back-to-back launches of `launch(cnt, chunkElts)`. Returns the
// per-iteration time in seconds (mean). Recvbuf is memset before the sweep.
template <typename LaunchFn>
static double timeLaunch(LaunchFn launch, size_t cnt, size_t chunkElts,
                         float* recvbuf, size_t recvBytes,
                         int warmup, int iters,
                         cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1) {
    for (int i = 0; i < warmup; i++) {
        CUDACHECK(cudaMemsetAsync(recvbuf, 0, recvBytes, stream));
        launch(cnt, chunkElts);
        CUDACHECK(cudaGetLastError());
    }
    CUDACHECK(cudaStreamSynchronize(stream));

    CUDACHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; i++)
        launch(cnt, chunkElts);
    CUDACHECK(cudaEventRecord(ev1, stream));
    CUDACHECK(cudaStreamSynchronize(stream));

    float ms = 0;
    CUDACHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return (double)ms / 1000.0 / iters;
}

// Average a (algBw, busBw, timeSec) tuple across ranks.
static void averageMetrics(double& algBw, double& busBw,
                           double& timeSec, int nRanks) {
    double a = 0, b = 0, t = 0;
    MPICHECK(MPI_Allreduce(&algBw,   &a, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
    MPICHECK(MPI_Allreduce(&busBw,   &b, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
    MPICHECK(MPI_Allreduce(&timeSec, &t, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
    algBw   = a / nRanks;
    busBw   = b / nRanks;
    timeSec = t / nRanks;
}

// Print one result row in a consistent format.
static void printRow(int rank, const BenchRow& r) {
    if (rank != 0) return;
    char cta[12], thr[12];
    if (r.ctas == 0) snprintf(cta, sizeof(cta), "def");
    else             snprintf(cta, sizeof(cta), "%d", r.ctas);
    if (r.threads == 0) snprintf(thr, sizeof(thr), "-");
    else                snprintf(thr, sizeof(thr), "%d", r.threads);
    printf("  %-14s cta=%-4s thr=%-3s %5zuMB  %10.2f GB/s  %10.2f GB/s  %9.1f us  %s\n",
           r.label, cta, thr, r.sizeBytes >> 20, r.algBwGBps, r.busBwGBps,
           r.timeUs, r.errors == 0 ? "PASS" : "FAIL");
    fflush(stdout);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    MPICHECK(MPI_Init(&argc, &argv));

    int rank = 0, nRanks = 0;
    MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &nRanks));

    Opts opts;
    parseArgs(argc, argv, opts);
    if (opts.help) {
        if (rank == 0) printHelp(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (!validThreads(opts.threads)) {
        if (rank == 0)
            fprintf(stderr, "ERROR: --threads %d invalid (multiple of 32 in [64, 512])\n",
                    opts.threads);
        MPI_Finalize();
        return 1;
    }

    // Bind to a GPU based on local rank.
    RankInfo ri = getRankInfo(rank, nRanks);
    int devCount = 0;
    CUDACHECK(cudaGetDeviceCount(&devCount));
    int dev = ri.localRank % devCount;
    CUDACHECK(cudaSetDevice(dev));

    const int G = ri.ranksOnHost;

    // Init the main NCCL comm early so we can ask NCCL for the true rail size
    // instead of guessing K = nodes (only correct when each node is its own
    // NVLink island). Windows are registered later, after buffer allocation.
    ncclUniqueId id;
    if (rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
    MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

    ncclComm_t comm;
    {
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        NCCLCHECK(ncclCommInitRankConfig(&comm, nRanks, id, rank, &cfg));
    }

    const int K = ncclTeamRail(comm).nRanks;
    const int gpd = nRanks / K;   // GPUs per domain (topology key for the tune CSV)
    const bool needGin = (K > 1);

    std::vector<TuneEntry> tune = loadTuneCsv(opts.tuneCsv);

    if (rank == 0) {
        printf("AllGather custom-kernels benchmark\n");
        printf("  ranks=%d  gpus/node=%d  rail-ranks(K)=%d  needGin=%s\n",
               nRanks, G, K, needGin ? "yes" : "no");
        printf("  size range=%zuMB..%zuMB  ctas=",
               opts.minBytes >> 20, opts.maxBytes >> 20);
        if (opts.ctasExplicit) printf("%d", opts.numCtas);
        else                   printf("auto(16..%d by bytes/rank)", DEFAULT_MAX_CTAS);
        printf("  chunk=%zuKB  threads=%d  warmup=%d  iters=%d\n",
               opts.chunkBytes >> 10, opts.threads, opts.warmup, opts.iters);
        if (opts.tuneCsv)
            printf("  tune-csv=%s (%zu entries)\n", opts.tuneCsv, tune.size());
        fflush(stdout);
    }

    // Symmetric send + recv buffers sized for the largest sweep point.
    const size_t maxRecvBytes = opts.maxBytes;
    const size_t maxSendBytes = opts.maxBytes / nRanks;
    const size_t maxSendCount = maxSendBytes / sizeof(float);

    float *sendbuf = nullptr, *recvbuf = nullptr;
    NCCLCHECK(ncclMemAlloc((void**)&sendbuf, maxSendBytes));
    NCCLCHECK(ncclMemAlloc((void**)&recvbuf, maxRecvBytes));

    cudaStream_t stream;
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t ev0, ev1;
    CUDACHECK(cudaEventCreate(&ev0));
    CUDACHECK(cudaEventCreate(&ev1));

    // Fill sendbuf with a position+rank-dependent pattern so the verify pass
    // (which compares against NCCL's own AllGather output) catches intra-block
    // reordering, not just cross-rank misplacement.
    {
        int b = (int)((maxSendCount + 255) / 256);
        initPatternKernel<<<b, 256, 0, stream>>>(sendbuf, maxSendCount,
                                                 (unsigned)(rank + 1) * 2246822519u);
        CUDACHECK(cudaStreamSynchronize(stream));
    }

    auto sizes = buildSizes(opts.minBytes, opts.maxBytes);
    std::vector<BenchRow> ncclRows, rrRows;
    std::vector<BenchRow> allRows;   // every row emitted, for --output-csv

    // CTA configs to sweep for the NCCL baseline (0 = NCCL auto/default).
    std::vector<int> ncclCtaCfgs = parseCtaList(opts.ncclCtas);
    if (ncclCtaCfgs.empty()) ncclCtaCfgs.push_back(0);   // default only
    // Whether we are sweeping (multiple NCCL cta cfgs or an explicit custom list).
    const bool sweeping = (opts.ncclCtas != nullptr) || (opts.customCtas != nullptr);

    // ---------------------------------------------------------------------
    // NCCL baseline (separate buffers + comm so its perf isn't poisoned
    // by the GIN-aware comm config used for the custom kernels). Swept over
    // the requested channel counts: cfg.minCTAs==maxCTAs pins NCCL to exactly
    // N channels; cta==0 leaves NCCL free to auto-select.
    // ---------------------------------------------------------------------
    if (!opts.skipNccl) {
        if (rank == 0) { printf("\n== NCCL baseline (ncclAllGather) ==\n"); fflush(stdout); }

        float *baseSend = nullptr, *baseRecv = nullptr;
        NCCLCHECK(ncclMemAlloc((void**)&baseSend, maxSendBytes));
        NCCLCHECK(ncclMemAlloc((void**)&baseRecv, maxRecvBytes));
        {
            int b = (int)((maxSendCount + 255) / 256);
            initKernel<<<b, 256, 0, stream>>>(baseSend, maxSendCount, (float)(rank + 1));
            CUDACHECK(cudaStreamSynchronize(stream));
        }

        for (int ctaCfg : ncclCtaCfgs) {
            if (rank == 0 && sweeping) {
                if (ctaCfg == 0) printf("  -- NCCL channels: default --\n");
                else             printf("  -- NCCL channels: %d --\n", ctaCfg);
                fflush(stdout);
            }

            ncclUniqueId id;
            if (rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
            MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

            ncclComm_t bcomm;
            ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
            if (ctaCfg > 0) { cfg.minCTAs = ctaCfg; cfg.maxCTAs = ctaCfg; }
            NCCLCHECK(ncclCommInitRankConfig(&bcomm, nRanks, id, rank, &cfg));
            // Symmetric windows drive NCCL's symmetric-memory AllGather (the GIN
            // kernel). Across IB-separated domains that path requires GIN, so the
            // host baseline (GIN off) must use --no-symmetric -> plain AllGather.
            ncclWindow_t bsw = nullptr, brw = nullptr;
            if (!opts.noSymmetric) {
                NCCLCHECK(ncclGroupStart());
                NCCLCHECK(ncclCommWindowRegister(bcomm, baseSend, maxSendBytes, &bsw, NCCL_WIN_COLL_SYMMETRIC));
                NCCLCHECK(ncclCommWindowRegister(bcomm, baseRecv, maxRecvBytes, &brw, NCCL_WIN_COLL_SYMMETRIC));
                NCCLCHECK(ncclGroupEnd());
            }

            for (size_t sizeBytes : sizes) {
                size_t cnt = sizeBytes / sizeof(float) / nRanks;
                auto launch = [&](size_t, size_t) {
                    NCCLCHECK(ncclAllGather(baseSend, baseRecv, cnt, ncclFloat,
                                            bcomm, stream));
                };
                double timeSec = timeLaunch(launch, cnt, 0, baseRecv, sizeBytes,
                                            opts.warmup, opts.iters,
                                            stream, ev0, ev1);
                double algBw = (double)sizeBytes / timeSec / 1e9;
                double busBw = algBw * (double)(nRanks - 1) / (double)nRanks;
                averageMetrics(algBw, busBw, timeSec, nRanks);

                BenchRow r;
                snprintf(r.label, sizeof(r.label), "NCCL");
                r.ctas      = ctaCfg;
                r.threads   = 0;
                r.sizeBytes = sizeBytes;
                r.algBwGBps = algBw;
                r.busBwGBps = busBw;
                r.timeUs    = timeSec * 1e6;
                r.errors    = 0;
                if (ctaCfg == 0) ncclRows.push_back(r);  // legacy summary uses default
                allRows.push_back(r);
                printRow(rank, r);
            }

            if (!opts.noSymmetric) {
                NCCLCHECK(ncclCommWindowDeregister(bcomm, bsw));
                NCCLCHECK(ncclCommWindowDeregister(bcomm, brw));
            }
            NCCLCHECK(ncclCommDestroy(bcomm));
        }

        NCCLCHECK(ncclMemFree(baseSend));
        NCCLCHECK(ncclMemFree(baseRecv));
    }
    CUDACHECK(cudaStreamSynchronize(stream));
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

    // In --nccl-only mode we are done with the compute; skip all custom
    // kernels (they require GIN, which the host baseline runs with disabled).
    if (opts.ncclOnly) {
        if (opts.outputCsv && rank == 0) writeCsv(opts.outputCsv, allRows);
        NCCLCHECK(ncclCommDestroy(comm));
        NCCLCHECK(ncclMemFree(sendbuf));
        NCCLCHECK(ncclMemFree(recvbuf));
        CUDACHECK(cudaEventDestroy(ev0));
        CUDACHECK(cudaEventDestroy(ev1));
        CUDACHECK(cudaStreamDestroy(stream));
        MPICHECK(MPI_Finalize());
        return 0;
    }

    // ---------------------------------------------------------------------
    // Windows for the custom-kernel comm (comm was created earlier).
    // ---------------------------------------------------------------------
    ncclWindow_t sw, rw;
    NCCLCHECK(ncclGroupStart());
    NCCLCHECK(ncclCommWindowRegister(comm, sendbuf, maxSendBytes, &sw, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclCommWindowRegister(comm, recvbuf, maxRecvBytes, &rw, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclGroupEnd());

    // Helper: run a single kernel over the size sweep. Each size does (a) a
    // quick correctness pass and (b) a timed sweep.
    //
    //   displayLabel - human label for the output table.
    //   tuneKey      - key used to look up (chunk, ctas, threads) in the tune CSV;
    //                  must match the kernel name emitted by bench_tune.
    //   sigPerCta    - GIN signal slots needed per CTA for this kernel.
    //   launch       - builds + launches the kernel for the resolved config:
    //                  launch(cnt, chunkElts, ctas, threads, dc).
    //
    // A FRESH devComm is created per (size, ctas), sized to that config, as
    // bench_tune does; this matches the production "one devComm per op" usage.
    // Device-resident golden reference + mismatch counter for GPU-side verify
    // (avoids multi-GB D2H + host compare loops that would idle every GPU).
    float* refDev = nullptr;
    int*   dCount = nullptr;
    NCCLCHECK(ncclMemAlloc((void**)&refDev, maxRecvBytes));
    CUDACHECK(cudaMalloc((void**)&dCount, sizeof(int)));
    // Failed configs -> non-zero exit. Identical on every rank (corrErr is MPI_MAX).
    int benchFailures = 0;
    auto sweepKernel = [&](const char* displayLabel, const char* tuneKey,
                           int sigPerCta,
                           std::function<void(size_t, size_t, int, int, ncclDevComm)> launch,
                           std::vector<BenchRow>& out)
    {
        if (rank == 0) { printf("\n== %s ==\n", displayLabel); fflush(stdout); }

        // CTA counts to sweep: explicit --custom-ctas list, else a single pass
        // using the tune/CLI ctas (sentinel -1 => resolve per size from tune).
        std::vector<int> ctasList = parseCtaList(opts.customCtas);
        if (ctasList.empty()) ctasList.push_back(-1);

        // Loop size-outer: the golden-reference AllGather is computed ONCE per
        // size (it depends only on the message size + fixed input, not on CTAs
        // or which kernel), then each CTA config is verified cheaply against
        // that cached device copy -- a single kernel launch + on-device compare,
        // no extra collective. The timed sweep that follows is pure timing (no
        // AllGather / D2H / barrier in the hot path) so GPUs stay busy.
        for (size_t sizeBytes : sizes) {
            size_t cnt       = sizeBytes / sizeof(float) / nRanks;
            size_t cb        = lookupChunk(tune, tuneKey, gpd, K, sizeBytes, opts.chunkBytes);
            size_t chunkElts = cb / sizeof(float);
            int    thr       = lookupThreads(tune, tuneKey, gpd, K, sizeBytes, opts.threads);

            // Ground truth for this size: NCCL's own AllGather, kept on-device.
            NCCLCHECK(ncclAllGather(sendbuf, recvbuf, cnt, ncclFloat, comm, stream));
            CUDACHECK(cudaMemcpyAsync(refDev, recvbuf, sizeBytes,
                                      cudaMemcpyDeviceToDevice, stream));

            for (int ctasChoice : ctasList) {
                int ctaFallback = opts.ctasExplicit ? opts.numCtas
                                                    : defaultCtas(sizeBytes, nRanks, K);
                int ctas = (ctasChoice > 0) ? ctasChoice
                                            : lookupCtas(tune, tuneKey, gpd, K, sizeBytes,
                                                         ctaFallback);

                // Fresh devComm sized for this ctas.
                ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
                reqs.lsaMultimem     = true;
                reqs.ginForceEnable  = true;
                reqs.ginContextCount = ctas;
                reqs.barrierCount    = ctas;
                reqs.ginSignalCount  = sigPerCta * ctas;
                ncclDevComm dc;
                NCCLCHECK(ncclDevCommCreate(comm, &reqs, &dc));

                auto doLaunch = [&](size_t c, size_t ce) { launch(c, ce, ctas, thr, dc); };

                // Correctness (cheap): one launch, compared on-device vs the
                // cached reference. Checked per CTA config: some bugs only
                // show with 2+ CTAs. No extra AllGather here.
                CUDACHECK(cudaMemsetAsync(recvbuf, 0, sizeBytes, stream));
                doLaunch(cnt, chunkElts);
                CUDACHECK(cudaGetLastError());
                int errs = verifyAgainstRefDev(recvbuf, refDev,
                                               sizeBytes / sizeof(float), dCount, stream);
                // 0/1 flag + MAX, not a count sum (a sum can wrap int to 0 = false PASS).
                int bad = (errs != 0);
                int corrErr = 0;
                MPICHECK(MPI_Allreduce(&bad, &corrErr, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));

                // Skip timing a failed config (a no-op finishes instantly = bogus
                // high BW). corrErr is uniform, so averageMetrics is skipped
                // symmetrically (no hang).
                double timeSec = 0.0, algBw = 0.0, busBw = 0.0;
                if (corrErr) {
                    benchFailures++;
                } else {
                    timeSec = timeLaunch(doLaunch, cnt, chunkElts, recvbuf, sizeBytes,
                                         opts.warmup, opts.iters,
                                         stream, ev0, ev1);
                    algBw = (double)sizeBytes / timeSec / 1e9;
                    busBw = algBw * (double)(nRanks - 1) / (double)nRanks;
                    averageMetrics(algBw, busBw, timeSec, nRanks);
                }

                BenchRow r;
                snprintf(r.label, sizeof(r.label), "%s", displayLabel);
                r.ctas      = ctas;
                r.threads   = thr;
                r.sizeBytes = sizeBytes;
                r.algBwGBps = algBw;
                r.busBwGBps = busBw;
                r.timeUs    = timeSec * 1e6;
                r.errors    = corrErr;
                out.push_back(r);
                allRows.push_back(r);
                printRow(rank, r);

                NCCLCHECK(ncclDevCommDestroy(comm, &dc));
            }
        }
    };

    // -----------------------------------------------------------------
    // RailRR (round-robin all-to-all)
    // -----------------------------------------------------------------
    if (needGin) {
        sweepKernel("RailRR", "RailRR",
            K - 1,                                   // (K-1) signal slots per CTA
            [&](size_t cnt, size_t chunkElts, int ctas, int thr, ncclDevComm dc) {
                launchRailRR_LsaSTMC<float>(ctas, thr, stream,
                                   sw, rw, cnt, dc, chunkElts);
            },
            rrRows);
    }
    CUDACHECK(cudaStreamSynchronize(stream));
    MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ---------------------------------------------------------------------
    // Summary table (only meaningful for the single-config comparison; in a
    // CTA sweep there are many rows per size, so rely on --output-csv instead).
    // ---------------------------------------------------------------------
    if (rank == 0 && sweeping)
        printf("\n== CTA sweep complete; see --output-csv for results ==\n");
    if (rank == 0 && !sweeping) {
        printf("\n== Summary (algBW, GB/s) ==\n");
        printf("  %-18s", "Size");
        if (!opts.skipNccl) printf("  %10s", "NCCL");
        printf("  %10s\n", "RailRR");

        for (size_t i = 0; i < sizes.size(); i++) {
            size_t sizeMB = sizes[i] >> 20;
            printf("  %5zu MB           ", sizeMB);
            if (!opts.skipNccl && i < ncclRows.size())
                printf("  %10.2f", ncclRows[i].algBwGBps);
            else if (!opts.skipNccl)
                printf("  %10s", "-");
            if (i < rrRows.size()) printf("  %10.2f", rrRows[i].algBwGBps);
            else                   printf("  %10s", "-");
            printf("\n");
        }
        fflush(stdout);
    }

    if (opts.outputCsv && rank == 0) writeCsv(opts.outputCsv, allRows);

    // Teardown
    NCCLCHECK(ncclCommWindowDeregister(comm, sw));
    NCCLCHECK(ncclCommWindowDeregister(comm, rw));
    NCCLCHECK(ncclCommDestroy(comm));
    NCCLCHECK(ncclMemFree(sendbuf));
    NCCLCHECK(ncclMemFree(recvbuf));
    NCCLCHECK(ncclMemFree(refDev));
    CUDACHECK(cudaFree(dCount));
    CUDACHECK(cudaEventDestroy(ev0));
    CUDACHECK(cudaEventDestroy(ev1));
    CUDACHECK(cudaStreamDestroy(stream));

    // Non-zero exit if any config failed correctness (uniform across ranks).
    int exitCode = benchFailures ? 1 : 0;
    MPICHECK(MPI_Finalize());
    return exitCode;
}
