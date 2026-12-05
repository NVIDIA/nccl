/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 *************************************************************************/

// test_correctness.cu
//
// Dedicated correctness validator for the RailRR_LsaSTMC AllGather sample kernel.
// For each (threads, message size) configuration, runs N iterations and
// verifies after EACH iteration. Per-iteration verification is required to
// catch stale-RDMA bugs that can hide in single-shot tests (when one
// kernel's late RDMA writes are masked by the next iteration's memset).
//
// Exits non-zero on any verification failure.
//
// Run with MPI:
//   mpirun -np <N> ./test_correctness [options]
//
// Options:
//   --sizes <list>     comma-separated sizes (suffixes K/M/G). default: 32M,128M,512M
//   --iters <N>        iterations per config.                  default: 10
//   --ctas <N>         CTAs per kernel launch.                 default: 128
//   --chunk-bytes <B>  GIN put chunk size.                     default: 32K
//   --threads <list>   comma-separated threads/CTA.            default: 256,512
//   -h, --help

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
    std::vector<size_t> sizes;
    int    iters      = 10;
    int    numCtas    = 128;
    size_t chunkBytes = 32UL << 10;
    std::vector<int> threads; // threads per CTA to test
    bool   help       = false;
};

static void printHelp(const char* argv0) {
    fprintf(stderr,
        "Usage: mpirun -np <N> %s [options]\n"
        "  --sizes <list>        comma-separated sizes (default 32M,128M,512M)\n"
        "  --iters <N>           iterations per config         (default 10)\n"
        "  --ctas <N>            CTAs per kernel               (default 128)\n"
        "  --chunk-bytes <B>     GIN put chunk size            (default 32K)\n"
        "  --threads <list>      comma-separated threads/CTA   (default 256,512)\n",
        argv0);
}

static std::vector<int> parseIntCsv(const char* s) {
    std::vector<int> v;
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", s);
    for (char* tok = strtok(buf, ","); tok; tok = strtok(nullptr, ","))
        v.push_back(atoi(tok));
    return v;
}

static std::vector<size_t> parseSizeList(const char* s) {
    std::vector<size_t> v;
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", s);
    char* tok = strtok(buf, ",");
    while (tok) {
        v.push_back(parseBytes(tok));
        tok = strtok(nullptr, ",");
    }
    return v;
}

static void parseArgs(int argc, char** argv, Opts& o) {
    static struct option longopts[] = {
        {"sizes",       required_argument, 0, 's'},
        {"iters",       required_argument, 0, 'n'},
        {"ctas",        required_argument, 0, 'C'},
        {"chunk-bytes", required_argument, 0, 'B'},
        {"threads",     required_argument, 0, 'T'},
        {"help",        no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "hs:n:C:B:T:", longopts, nullptr)) != -1) {
        switch (opt) {
            case 's': o.sizes      = parseSizeList(optarg); break;
            case 'n': o.iters      = atoi(optarg); break;
            case 'C': o.numCtas    = atoi(optarg); break;
            case 'B': o.chunkBytes = parseBytes(optarg); break;
            case 'T': o.threads    = parseIntCsv(optarg); break;
            case 'h':
            default:  o.help       = true; return;
        }
    }
    if (o.sizes.empty()) {
        o.sizes = {32UL << 20, 128UL << 20, 512UL << 20};
    }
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

    // Init NCCL early so K reflects the true rail size.
    ncclUniqueId id;
    if (rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
    MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

    ncclComm_t comm;
    {
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        NCCLCHECK(ncclCommInitRankConfig(&comm, nRanks, id, rank, &cfg));
    }

    const int K = ncclTeamRail(comm).nRanks;
    const bool needGin = (K > 1);

    if (rank == 0) {
        printf("AllGather correctness test\n");
        printf("  ranks=%d  gpus/node=%d  rail-ranks(K)=%d  needGin=%s\n",
               nRanks, G, K, needGin ? "yes" : "no");
        printf("  sizes=");
        for (size_t s : opts.sizes) printf(" %zuMB", s >> 20);
        printf("\n  iters=%d  ctas=%d  chunk=%zuKB\n",
               opts.iters, opts.numCtas, opts.chunkBytes >> 10);
        fflush(stdout);
    }

    size_t maxBytes = 0;
    for (size_t s : opts.sizes) maxBytes = std::max(maxBytes, s);
    const size_t maxRecvBytes = maxBytes;
    const size_t maxSendBytes = maxBytes / nRanks;
    const size_t maxSendCount = maxSendBytes / sizeof(float);

    float *sendbuf = nullptr, *recvbuf = nullptr;
    NCCLCHECK(ncclMemAlloc((void**)&sendbuf, maxSendBytes));
    NCCLCHECK(ncclMemAlloc((void**)&recvbuf, maxRecvBytes));

    cudaStream_t stream;
    CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Input is stamped per-iteration inside runConfig; sendbuf just needs to
    // exist for window registration below.

    // Windows for the comm created earlier.
    ncclWindow_t sw, rw;
    NCCLCHECK(ncclGroupStart());
    NCCLCHECK(ncclCommWindowRegister(comm, sendbuf, maxSendBytes, &sw, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclCommWindowRegister(comm, recvbuf, maxRecvBytes, &rw, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclGroupEnd());

    int totalFailures = 0;

    // Helper: run one (label, launchFn, devComm-requirements) and verify
    // after every iteration.
    auto runConfig = [&](const char* label,
                         const ncclDevCommRequirements& reqs,
                         std::function<void(ncclDevComm&, size_t, size_t)> launch)
    {
        ncclDevComm dc;
        NCCLCHECK(ncclDevCommCreate(comm, &reqs, &dc));

        int failures = 0;
        const int stampBlocks = (int)((maxSendCount + 255) / 256);
        for (size_t sizeBytes : opts.sizes) {
            size_t cnt = sizeBytes / sizeof(float) / nRanks;
            size_t chunkElts = opts.chunkBytes / sizeof(float);
            std::vector<float> ref(sizeBytes / sizeof(float));

            int localFails = 0;
            for (int it = 0; it < opts.iters; it++) {
                // Per-iteration pattern: a fixed one can't expose a late write
                // left over from the prior iteration (stale == expected). A
                // correct kernel has no straggler, so this never false-fails.
                initPatternKernel<<<stampBlocks, 256, 0, stream>>>(sendbuf, maxSendCount,
                    (unsigned)((rank + 1) * 2246822519u) ^ (0x9e3779b9u * (unsigned)(it + 1)));

                // Reference for this iteration's input via NCCL AllGather.
                CUDACHECK(cudaMemsetAsync(recvbuf, 0, sizeBytes, stream));
                NCCLCHECK(ncclAllGather(sendbuf, recvbuf, cnt, ncclFloat, comm, stream));
                CUDACHECK(cudaStreamSynchronize(stream));
                CUDACHECK(cudaMemcpy(ref.data(), recvbuf, sizeBytes, cudaMemcpyDeviceToHost));

                // Drain any stale RDMA from a prior kernel before this memset.
                MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
                CUDACHECK(cudaMemsetAsync(recvbuf, 0, sizeBytes, stream));
                launch(dc, cnt, chunkElts);
                CUDACHECK(cudaGetLastError());
                CUDACHECK(cudaStreamSynchronize(stream));

                // 0/1 flag + MAX, not a count sum (a sum can wrap int to 0 = false PASS).
                int bad = (verifyAgainstRef(recvbuf, ref, rank) != 0);
                int anyBad = 0;
                MPICHECK(MPI_Allreduce(&bad, &anyBad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
                if (anyBad) localFails++;
            }

            if (rank == 0) {
                printf("  %-22s  %5zuMB  iters=%d  %s%s\n",
                       label, sizeBytes >> 20, opts.iters,
                       localFails ? "FAIL (" : "PASS",
                       localFails ? "iters failed" : "");
                fflush(stdout);
            }
            failures += localFails;
        }

        NCCLCHECK(ncclDevCommDestroy(comm, &dc));
        return failures;
    };

    // ----- RailRR (round-robin all-to-all) -----
    if (needGin) {
        ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        reqs.lsaMultimem     = true;
        reqs.ginForceEnable  = true;
        reqs.ginContextCount = opts.numCtas;
        reqs.barrierCount    = opts.numCtas;
        reqs.ginSignalCount  = (K - 1) * opts.numCtas;
        for (int thr : opts.threads) {
            char label[40];
            snprintf(label, sizeof(label), "RailRR (thr=%d)", thr);
            totalFailures += runConfig(label, reqs,
                [&](ncclDevComm& dc, size_t cnt, size_t chunkElts) {
                    launchRailRR_LsaSTMC<float>(opts.numCtas, thr, stream,
                                       sw, rw, cnt, dc, chunkElts);
                });
        }
    }

    if (rank == 0) {
        printf("\n%s: %d configurations with verification failures\n",
               totalFailures == 0 ? "OK" : "FAIL", totalFailures);
    }

    NCCLCHECK(ncclCommWindowDeregister(comm, sw));
    NCCLCHECK(ncclCommWindowDeregister(comm, rw));
    NCCLCHECK(ncclCommDestroy(comm));
    NCCLCHECK(ncclMemFree(sendbuf));
    NCCLCHECK(ncclMemFree(recvbuf));
    CUDACHECK(cudaStreamDestroy(stream));

    MPICHECK(MPI_Finalize());
    return totalFailures == 0 ? 0 : 1;
}
