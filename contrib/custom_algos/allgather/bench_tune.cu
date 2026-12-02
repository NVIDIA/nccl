/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 *************************************************************************/

// bench_tune.cu
//
// Offline parameter sweep for the RailRR_LsaSTMC AllGather sample kernel. For each
// (kernel, message size, chunkBytes, ctas) point, runs a small
// warmup + timed iteration loop and emits one CSV row.
//
// The resulting CSV can be post-processed (per (kernel, size) pick the
// chunk configuration with the best median bandwidth) and passed
// back to ./allgather via --tune-csv.
//
// Every (kernel, size, chunk, ctas, threads) point is verified for
// correctness (3 iters vs an NCCL golden reference, position-encoded) before timing, so
// a fast-but-wrong configuration cannot win the merge step.
//
// CSV format (header + rows):
//   kernel,gpd,D,sizeBytes,chunkBytes,ctas,threads,status,algBwGBps,timeUs
//
// `status` is "PASS" or "FAIL". FAIL rows are emitted with algBwGBps=0 and
// timeUs=0; merging should filter `status == 'PASS'` before picking winners.
//
// Run with MPI:
//   mpirun -np <N> ./bench_tune --output-csv tune.csv [options]
//
// Options:
//   --min-bytes  <B>        smallest message size           (default 32M)
//   --max-bytes  <B>        largest  message size           (default 512M)
//   --ctas       <list>     comma-separated CTA counts      (default 32,64,128,256)
//   --chunks     <list>     comma-separated chunk-bytes     (default 32K,64K,128K,256K,512K)
//   --threads    <list>     comma-separated threads/CTA     (default 256,512)
//   --warmup     <N>        warmup iterations               (default 50)
//   --iters      <N>        timed iterations                (default 100)
//   --output-csv <path>     output file                     (default tune.csv)

#include <algorithm>
#include <functional>
#include <getopt.h>
#include <stdio.h>
#include <string.h>

#include <cuda_runtime.h>
#include <mpi.h>

#include "nccl.h"
#include "nccl_device.h"

#include "common.h"
#include "kernels/rr_ag_kernel.cuh"

struct Opts {
    size_t minBytes   = 32UL  << 20;
    size_t maxBytes   = 512UL << 20;
    std::vector<int>    ctas;
    std::vector<size_t> chunks;
    std::vector<int>    threads;       // threads per CTA
    int warmup        = 50;
    int iters         = 100;
    const char* outputCsv = "tune.csv";
    bool help         = false;
};

static void printHelp(const char* argv0) {
    fprintf(stderr,
        "Usage: mpirun -np <N> %s --output-csv tune.csv [options]\n", argv0);
}

template <typename T>
static std::vector<T> parseIntList(const char* s) {
    std::vector<T> v;
    char buf[256]; snprintf(buf, sizeof(buf), "%s", s);
    char* tok = strtok(buf, ",/");
    while (tok) {
        v.push_back((T)atoll(tok));
        tok = strtok(nullptr, ",/");
    }
    return v;
}

static std::vector<size_t> parseByteList(const char* s) {
    std::vector<size_t> v;
    char buf[256]; snprintf(buf, sizeof(buf), "%s", s);
    char* tok = strtok(buf, ",/");
    while (tok) {
        v.push_back(parseBytes(tok));
        tok = strtok(nullptr, ",/");
    }
    return v;
}

static void parseArgs(int argc, char** argv, Opts& o) {
    static struct option longopts[] = {
        {"min-bytes",   required_argument, 0, 'a'},
        {"max-bytes",   required_argument, 0, 'b'},
        {"ctas",        required_argument, 0, 'C'},
        {"chunks",      required_argument, 0, 'B'},
        {"threads",     required_argument, 0, 'T'},
        {"warmup",      required_argument, 0, 'w'},
        {"iters",       required_argument, 0, 'n'},
        {"output-csv",  required_argument, 0, 'o'},
        {"help",        no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "ha:b:C:B:T:w:n:o:", longopts, nullptr)) != -1) {
        switch (opt) {
            case 'a': o.minBytes = parseBytes(optarg); break;
            case 'b': o.maxBytes = parseBytes(optarg); break;
            case 'C': o.ctas     = parseIntList<int>(optarg); break;
            case 'B': o.chunks   = parseByteList(optarg); break;
            case 'T': o.threads  = parseIntList<int>(optarg); break;
            case 'w': o.warmup   = atoi(optarg); break;
            case 'n': o.iters    = atoi(optarg); break;
            case 'o': o.outputCsv = optarg; break;
            case 'h':
            default:  o.help     = true; return;
        }
    }
    if (o.ctas.empty())    o.ctas    = {32, 64, 128, 256};
    if (o.chunks.empty())  o.chunks  = {32UL << 10, 64UL << 10, 128UL << 10,
                                        256UL << 10, 512UL << 10};
    if (o.threads.empty()) o.threads = {256, 512};
}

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
    for (int t : opts.threads) {
        if (!validThreads(t)) {
            if (rank == 0)
                fprintf(stderr, "ERROR: --threads %d invalid (multiple of 32 in [64, 512])\n", t);
            MPI_Finalize();
            return 1;
        }
    }

    RankInfo ri = getRankInfo(rank, nRanks);
    int devCount = 0;
    CUDACHECK(cudaGetDeviceCount(&devCount));
    CUDACHECK(cudaSetDevice(ri.localRank % devCount));

    const int G = ri.ranksOnHost;

    // Init NCCL early so we can query the true rail size before sizing signals.
    // K = nRanks/G would only equal rail.nRanks
    // when each node is its own NVLink island; with NCCL_NVLS_ENABLE the LSA
    // team spans the full NVL72 segment and rail.nRanks = #islands.
    ncclUniqueId id;
    if (rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
    MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

    ncclComm_t comm;
    ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
    NCCLCHECK(ncclCommInitRankConfig(&comm, nRanks, id, rank, &cfg));

    const int K = ncclTeamRail(comm).nRanks;
    const int gpd = nRanks / K;   // GPUs per domain (topology key for the tune CSV)
    const bool needGin = (K > 1);

    auto sizes = [&]() {
        std::vector<size_t> v;
        for (size_t s = opts.minBytes; s <= opts.maxBytes; s *= 2) v.push_back(s);
        return v;
    }();

    if (rank == 0) {
        printf("AllGather tune sweep\n");
        printf("  ranks=%d  gpus/node=%d  rail-ranks(K)=%d\n", nRanks, G, K);
        printf("  sizes=%zuMB..%zuMB  ctas=%zu  chunks=%zu  threads=%zu\n",
               opts.minBytes >> 20, opts.maxBytes >> 20,
               opts.ctas.size(), opts.chunks.size(), opts.threads.size());
        printf("  output=%s\n", opts.outputCsv);
        fflush(stdout);
    }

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

    {
        int b = (int)((maxSendCount + 255) / 256);
        initPatternKernel<<<b, 256, 0, stream>>>(sendbuf, maxSendCount,
                                                 (unsigned)(rank + 1) * 2246822519u);
        CUDACHECK(cudaStreamSynchronize(stream));
    }

    ncclWindow_t sw, rw;
    NCCLCHECK(ncclGroupStart());
    NCCLCHECK(ncclCommWindowRegister(comm, sendbuf, maxSendBytes, &sw, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclCommWindowRegister(comm, recvbuf, maxRecvBytes, &rw, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclGroupEnd());

    // Create a devComm sized for one CTA count. RailRR's GIN signal layout is
    // K-1 slots per CTA, so it depends only on ctas. Chunk/size/threads only change
    // the absolute signal *value* (sender and receiver agree on the new baseline),
    // so they safely share a devComm: one FRESH devComm per ctas.
    auto makeDevComm = [&](int ctas, int sigCount) {
        ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        reqs.lsaMultimem     = true;
        reqs.ginForceEnable  = true;
        reqs.ginContextCount = ctas;
        reqs.barrierCount    = ctas;
        reqs.ginSignalCount  = sigCount;
        ncclDevComm dc;
        NCCLCHECK(ncclDevCommCreate(comm, &reqs, &dc));
        return dc;
    };

    FILE* csv = nullptr;
    if (rank == 0) {
        csv = fopen(opts.outputCsv, "w");
        if (!csv) {
            fprintf(stderr, "ERROR: cannot open %s for writing\n", opts.outputCsv);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(csv, "kernel,gpd,D,sizeBytes,chunkBytes,ctas,threads,"
                     "status,algBwGBps,timeUs\n");
        fflush(csv);
    }

    auto emit = [&](const char* kernel, size_t sizeBytes, size_t cb,
                    int ctas, int thr, const char* status,
                    double algBw, double timeUs) {
        if (rank == 0) {
            fprintf(csv, "%s,%d,%d,%zu,%zu,%d,%d,%s,%.4f,%.2f\n",
                    kernel, gpd, K, sizeBytes, cb, ctas, thr, status, algBw, timeUs);
            fflush(csv);
        }
    };

    // Verify one launch produces a correct AllGather output. Repeats 3 times
    // (same pattern main.cu uses) to catch stale-RDMA bugs from prior iters.
    // Returns true on PASS, false on FAIL.
    auto verifyOk = [&](std::function<void(size_t, size_t)> launch,
                        size_t cnt, size_t chunkElts, size_t sizeBytes) -> bool {
        // Golden reference: NCCL's own AllGather of the (position-encoded) input,
        // so the comparison catches intra-block chunk/element reordering.
        CUDACHECK(cudaMemsetAsync(recvbuf, 0, sizeBytes, stream));
        NCCLCHECK(ncclAllGather(sendbuf, recvbuf, cnt, ncclFloat, comm, stream));
        CUDACHECK(cudaStreamSynchronize(stream));
        std::vector<float> ref(sizeBytes / sizeof(float));
        CUDACHECK(cudaMemcpy(ref.data(), recvbuf, sizeBytes, cudaMemcpyDeviceToHost));

        for (int ci = 0; ci < 3; ci++) {
            CUDACHECK(cudaMemsetAsync(recvbuf, 0, sizeBytes, stream));
            launch(cnt, chunkElts);
            CUDACHECK(cudaGetLastError());
            CUDACHECK(cudaStreamSynchronize(stream));
            // 0/1 flag + MAX, not a count sum (a sum can wrap int to 0 = false PASS).
            int bad = (verifyAgainstRef(recvbuf, ref, rank) != 0);
            int anyBad = 0;
            MPICHECK(MPI_Allreduce(&bad, &anyBad, 1, MPI_INT, MPI_MAX,
                                   MPI_COMM_WORLD));
            if (anyBad) return false;
        }
        return true;
    };

    // Helper: time `iters` launches of `launch(cnt, chunkElts)`. Returns
    // mean per-iteration time in seconds.
    auto timeIt = [&](std::function<void(size_t, size_t)> launch,
                      size_t cnt, size_t chunkElts, size_t recvBytes) {
        for (int i = 0; i < opts.warmup; i++) {
            CUDACHECK(cudaMemsetAsync(recvbuf, 0, recvBytes, stream));
            launch(cnt, chunkElts);
        }
        CUDACHECK(cudaStreamSynchronize(stream));

        CUDACHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < opts.iters; i++)
            launch(cnt, chunkElts);
        CUDACHECK(cudaEventRecord(ev1, stream));
        CUDACHECK(cudaStreamSynchronize(stream));

        float ms = 0;
        CUDACHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return (double)ms / 1000.0 / opts.iters;
    };

    auto avgAlgBw = [&](double sizeBytes, double timeSec) {
        double algBw = sizeBytes / timeSec / 1e9;
        double a = 0;
        MPICHECK(MPI_Allreduce(&algBw, &a, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
        return a / nRanks;
    };

    // ---- Sweep, CTA-outer with a fresh devComm per CTA count ----
    // Each devComm starts with zeroed signal shadows. Size/chunk/threads vary safely
    // within it (same per-CTA slot layout, consistent baseline).
    for (int ctas : opts.ctas) {

        // RailRR: one devComm per ctas (fixed layout = K-1 slots per CTA).
        if (needGin) {
            ncclDevComm dc = makeDevComm(ctas, (K - 1) * ctas);
            for (size_t sizeBytes : sizes) {
                size_t cnt    = sizeBytes / sizeof(float) / nRanks;
                for (size_t cb : opts.chunks) {
                    size_t chunkElts = cb / sizeof(float);
                    for (int thr : opts.threads) {
                        auto launch = [&](size_t c, size_t ce) {
                            launchRailRR_LsaSTMC<float>(ctas, thr, stream,
                                               sw, rw, c, dc, ce);
                        };
                        if (!verifyOk(launch, cnt, chunkElts, sizeBytes)) {
                            emit("RailRR", sizeBytes, cb, ctas, thr, "FAIL", 0.0, 0.0);
                            continue;
                        }
                        double t  = timeIt(launch, cnt, chunkElts, sizeBytes);
                        double bw = avgAlgBw((double)sizeBytes, t);
                        emit("RailRR", sizeBytes, cb, ctas, thr, "PASS", bw, t * 1e6);
                    }
                }
            }
            NCCLCHECK(ncclDevCommDestroy(comm, &dc));
        }
    }

    if (rank == 0 && csv) {
        fclose(csv);
        printf("wrote %s\n", opts.outputCsv);
    }

    NCCLCHECK(ncclCommWindowDeregister(comm, sw));
    NCCLCHECK(ncclCommWindowDeregister(comm, rw));
    NCCLCHECK(ncclCommDestroy(comm));
    NCCLCHECK(ncclMemFree(sendbuf));
    NCCLCHECK(ncclMemFree(recvbuf));
    CUDACHECK(cudaEventDestroy(ev0));
    CUDACHECK(cudaEventDestroy(ev1));
    CUDACHECK(cudaStreamDestroy(stream));

    MPICHECK(MPI_Finalize());
    return 0;
}
