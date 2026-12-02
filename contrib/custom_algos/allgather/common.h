/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 *************************************************************************/

// common.h
//
// Host-side helpers shared by the AllGather sample drivers:
//   main.cu             - correctness + NCCL baseline + latency sweep
//   test_correctness.cu - dedicated correctness validation
//   bench_tune.cu       - offline chunk/CTA sweep -> CSV

#pragma once

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>
#include <mpi.h>
#include "nccl.h"

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------

#define MPICHECK(cmd) do {                                          \
    int _e = (cmd);                                                 \
    if (_e != MPI_SUCCESS) {                                        \
        fprintf(stderr, "MPI error %s:%d code=%d\n",                \
                __FILE__, __LINE__, _e);                            \
        exit(EXIT_FAILURE);                                         \
    }                                                               \
} while (0)

#define CUDACHECK(cmd) do {                                         \
    cudaError_t _e = (cmd);                                         \
    if (_e != cudaSuccess) {                                        \
        fprintf(stderr, "CUDA error %s:%d '%s'\n",                  \
                __FILE__, __LINE__, cudaGetErrorString(_e));        \
        exit(EXIT_FAILURE);                                         \
    }                                                               \
} while (0)

#define NCCLCHECK(cmd) do {                                         \
    ncclResult_t _r = (cmd);                                        \
    if (_r != ncclSuccess) {                                        \
        fprintf(stderr, "NCCL error %s:%d '%s'\n",                  \
                __FILE__, __LINE__, ncclGetErrorString(_r));        \
        exit(EXIT_FAILURE);                                         \
    }                                                               \
} while (0)

// ---------------------------------------------------------------------------
// Bench constants
// ---------------------------------------------------------------------------

// L2 flush buffer: must exceed GPU L2 cache (H100: ~50 MB) so each timed
// iteration starts from a cold L2.
#define L2_FLUSH_BYTES (128 << 20)

// Pick a sensible number of timed iterations based on message size. Small
// messages need many iters for timing resolution; large messages are slow
// enough that ~10 iters give a stable reading.
static inline int defaultTimedIters(size_t sizeBytes) {
    if (sizeBytes <= (size_t)(8  << 20)) return 100;
    if (sizeBytes <= (size_t)(64 << 20)) return  40;
    if (sizeBytes <= (size_t)(256<< 20)) return  20;
    return 10;
}

// ---------------------------------------------------------------------------
// Rank info: local rank within a node + ranks-per-host
// ---------------------------------------------------------------------------

struct RankInfo {
    int localRank;
    int ranksOnHost;
};

static inline uint64_t hostHash_(const char* s) {
    uint64_t h = 5381;
    for (; *s; s++) h = ((h << 5) + h) ^ (uint64_t)*s;
    return h;
}

static inline RankInfo getRankInfo(int rank, int nRanks) {
    char hostname[1024];
    gethostname(hostname, sizeof(hostname));
    uint64_t myHash = hostHash_(hostname);
    std::vector<uint64_t> hashes(nRanks);
    MPICHECK(MPI_Allgather(&myHash, sizeof(uint64_t), MPI_BYTE,
                           hashes.data(), sizeof(uint64_t), MPI_BYTE,
                           MPI_COMM_WORLD));
    int localRank = 0, total = 0;
    for (int i = 0; i < nRanks; i++) {
        if (hashes[i] == myHash) {
            if (i < rank) localRank++;
            total++;
        }
    }
    return {localRank, total};
}

// ---------------------------------------------------------------------------
// Byte-size parsing: "32M" -> 32 << 20, "1G" -> 1 << 30, etc.
// ---------------------------------------------------------------------------

static inline size_t parseBytes(const char* s) {
    char* end;
    double val = strtod(s, &end);
    if (*end == 'K' || *end == 'k') val *= 1024;
    else if (*end == 'M' || *end == 'm') val *= 1024 * 1024;
    else if (*end == 'G' || *end == 'g') val *= 1024.0 * 1024.0 * 1024.0;
    return (size_t)val;
}

// ---------------------------------------------------------------------------
// Buffer init + verify
// ---------------------------------------------------------------------------

// Tag each rank's send buffer with its rank value so the receiver can check
// "recv[r * count + i] == r + 1" after AllGather.
__global__ void initKernel(float* buf, size_t n, float val) {
    size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x;
    if (i < n) buf[i] = val;
}

// Fill buf with a deterministic, position- AND rank-dependent finite pattern in
// [1, 2). Every (rank, i) hashes to its own mantissa, so values vary *within*
// each rank's block (unlike initKernel's per-rank constant). Paired with a
// reference AllGather (see verifyAgainstRef), this exposes ANY misplacement --
// cross-rank block swaps and intra-block element/chunk reordering alike. The
// forced exponent keeps every value in [1,2): always finite, never NaN, so
// exact float equality is a valid comparison.
__global__ void initPatternKernel(float* buf, size_t n, unsigned rankSeed) {
    size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x;
    if (i >= n) return;
    unsigned h = (unsigned)(i & 0xffffffffu) * 2654435761u + rankSeed;
    h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12; h *= 0x297a2d39u; h ^= h >> 15;
    unsigned bits = 0x3f800000u | (h & 0x007fffffu);   // sign 0, exp 127 -> [1,2)
    buf[i] = __int_as_float((int)bits);
}

// Verify a device buffer against a host golden reference with exact float
// equality. AllGather is pure data movement, so a correct kernel reproduces
// NCCL's own output bit-for-bit. Returns the number of mismatched elements.
static inline int verifyAgainstRef(const float* devBuf,
                                   const std::vector<float>& ref, int rank) {
    std::vector<float> host(ref.size());
    CUDACHECK(cudaMemcpy(host.data(), devBuf, ref.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
    int errors = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (host[i] != ref[i]) {
            if (errors < 10)
                fprintf(stderr, "  [rank %d] recv[%zu]=%f expected(ref)=%f\n",
                        rank, i, host[i], ref[i]);
            errors++;
        }
    }
    return errors;
}

// Device-side exact compare of `a` vs `b`; accumulates mismatch count. Grid-
// stride so a fixed launch geometry covers any n. Keeps verification on the GPU
// (no multi-GB D2H + host loop that would idle every rank's GPU).
__global__ void compareKernel(const float* a, const float* b, size_t n,
                              int* mismatches) {
    size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = threadIdx.x + (size_t)blockIdx.x * blockDim.x; i < n; i += stride)
        if (a[i] != b[i]) atomicAdd(mismatches, 1);
}

// Verify devBuf against a device-resident golden reference on the GPU. Only a
// single int (the mismatch count) crosses to the host. Returns that count.
static inline int verifyAgainstRefDev(const float* devBuf, const float* refDev,
                                      size_t n, int* dCount, cudaStream_t s) {
    CUDACHECK(cudaMemsetAsync(dCount, 0, sizeof(int), s));
    compareKernel<<<1024, 256, 0, s>>>(devBuf, refDev, n, dCount);
    CUDACHECK(cudaGetLastError());
    int h = 0;
    CUDACHECK(cudaMemcpyAsync(&h, dCount, sizeof(int), cudaMemcpyDeviceToHost, s));
    CUDACHECK(cudaStreamSynchronize(s));
    return h;
}

// Verify AllGather output: rank r's chunk should contain (float)(r+1).
// Returns the number of mismatched elements observed on this rank.
static inline int verifyAllGather(float* devBuf, size_t totalElems,
                                  int nRanks, size_t count, int rank) {
    std::vector<float> host(totalElems);
    CUDACHECK(cudaMemcpy(host.data(), devBuf, totalElems * sizeof(float),
                         cudaMemcpyDeviceToHost));
    int errors = 0;
    for (int r = 0; r < nRanks; r++) {
        float expected = (float)(r + 1);
        for (size_t i = 0; i < count; i++) {
            if (host[r * count + i] != expected) {
                if (errors < 10) {
                    fprintf(stderr,
                            "  [rank %d] recv[%d][%zu]=%f expected=%f\n",
                            rank, r, i, host[r * count + i], expected);
                }
                errors++;
            }
        }
    }
    return errors;
}

// ---------------------------------------------------------------------------
// Tune CSV: per-(kernel, gpd, D, size) best launch configuration
//
// CSV format (one header row, then rows) keyed by (kernel, gpd, D, sizeBytes):
//   kernel,gpd,D,sizeBytes,chunkBytes,ctas,threads
//   RailRR,16,8,134217728,524288,2,512
//
// gpd = GPUs per domain, D = number of domains (both part of the key). sizeBytes
// is exact bytes (MB collapses sub-MB sizes). Trailing columns are optional: rows
// without ctas or threads use the caller's fallback.
// ---------------------------------------------------------------------------

struct TuneEntry {
    char   kernel[32];
    int    gpd;        // GPUs per domain (LSA team size)
    int    D;          // number of domains (rail team size)
    size_t sizeBytes;  // size key: exact bytes (MB collapses sub-MB sizes)
    size_t chunkBytes;
    int    ctas;       // 0 -> unset (use fallback)
    int    threads;    // 0 -> unset (use fallback)
};

// Threads per CTA: warp 0 issues GIN puts, the rest do LSA stores, so at least
// 2 warps. 512 is the cap under -maxrregcount=96 (64K regs per SM).
static inline bool validThreads(int t) {
    return t >= 64 && t <= 512 && t % 32 == 0;
}

static inline std::vector<TuneEntry> loadTuneCsv(const char* path) {
    std::vector<TuneEntry> entries;
    if (!path) return entries;
    FILE* fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "warning: could not open tune CSV '%s'\n", path);
        return entries;
    }
    char line[256];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return entries; }  // header
    while (fgets(line, sizeof(line), fp)) {
        TuneEntry e;
        size_t cb = 0;
        int ctas = 0, thr = 0;
        int nf = sscanf(line, "%31[^,],%d,%d,%zu,%zu,%d,%d",
                        e.kernel, &e.gpd, &e.D, &e.sizeBytes, &cb, &ctas, &thr);
        if (nf >= 5) {   // kernel,gpd,D,sizeBytes,chunkBytes minimum
            e.chunkBytes = cb;
            e.ctas       = (nf >= 6) ? ctas : 0;
            e.threads    = (nf >= 7) ? thr  : 0;
            entries.push_back(e);
        }
    }
    fclose(fp);
    return entries;
}

static inline size_t lookupChunk(const std::vector<TuneEntry>& tune,
                                 const char* kernel, int gpd, int D, size_t sizeBytes,
                                 size_t fallback) {
    for (const auto& e : tune)
        if (strcmp(e.kernel, kernel) == 0 && e.gpd == gpd && e.D == D && e.sizeBytes == sizeBytes)
            return e.chunkBytes;
    return fallback;
}

// Tuned CTA count for (kernel, gpd, D, size); falls back if absent/unset (<=0).
static inline int lookupCtas(const std::vector<TuneEntry>& tune,
                             const char* kernel, int gpd, int D, size_t sizeBytes,
                             int fallback) {
    for (const auto& e : tune)
        if (strcmp(e.kernel, kernel) == 0 && e.gpd == gpd && e.D == D && e.sizeBytes == sizeBytes)
            return e.ctas > 0 ? e.ctas : fallback;
    return fallback;
}

// Tuned threads/CTA for (kernel, gpd, D, size); falls back if absent/unset/invalid.
static inline int lookupThreads(const std::vector<TuneEntry>& tune,
                                const char* kernel, int gpd, int D, size_t sizeBytes,
                                int fallback) {
    for (const auto& e : tune)
        if (strcmp(e.kernel, kernel) == 0 && e.gpd == gpd && e.D == D && e.sizeBytes == sizeBytes)
            return validThreads(e.threads) ? e.threads : fallback;
    return fallback;
}
