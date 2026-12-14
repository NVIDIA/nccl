/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "model.h"
#include "comm.h"
#include "core.h"

#include <algorithm>
#include <cmath>
#include <limits>

enum ncclSymkLsaA2AAllGatherKernel {
  ncclSymkLsaA2AAllGatherKernel_LL,
  ncclSymkLsaA2AAllGatherKernel_LLMC,
  ncclSymkLsaA2AAllGatherKernel_TmaST,
  ncclSymkLsaA2AAllGatherKernel_ST,
  ncclSymkLsaA2AAllGatherKernel_TmaSTMC,
  ncclSymkLsaA2AAllGatherKernel_STMC,
  ncclSymkLsaA2AAllGatherKernel_Count,
};

enum ncclSymkLsaA2AReduceScatterKernel {
  ncclSymkLsaA2AReduceScatterKernel_LL,
  ncclSymkLsaA2AReduceScatterKernel_TmaLD,
  ncclSymkLsaA2AReduceScatterKernel_LD,
  ncclSymkLsaA2AReduceScatterKernel_LDMC,
  ncclSymkLsaA2AReduceScatterKernel_Count,
};

enum ncclSymkLsaA2AAllReduceKernel {
  ncclSymkLsaA2AAllReduceKernel_LL,
  ncclSymkLsaA2AAllReduceKernel_LLMC,
  ncclSymkLsaA2AAllReduceKernel_TmaLD,
  ncclSymkLsaA2AAllReduceKernel_LD,
  ncclSymkLsaA2AAllReduceKernel_LDMC,
  ncclSymkLsaA2AAllReduceKernel_Count,
};

struct ncclSymkLsaA2ACtaScalingCurve {
  double ctaScale[2];
};

struct ncclSymkLsaA2AKernelTuningParameters {
  float selectionCostPercent; // Fractional ranking cost per requested CTA.
  double baseLatencyUs;
  double rankLatencyUs;
  double transferCtaBandwidthGbps;
  double smallChunkCtaBw; // GB/s per CTA for 2 KiB chunks; zero uses the bulk rate.
  double reduceScalarCtaBw; // GB/s per CTA for the scalar tail; zero uses the bulk rate.
  double llCtaBw; // GB/s per CTA for rank-independent LL compute work.
  double peakBandwidthGbps;
  struct ncclSymkLsaA2ACtaScalingCurve ctaScalingCurve;
  double fullOverlapCtas;
  bool peakRankEfficiency;
  double ctaTroughLatUs;
  double ctaTroughPeakBw;
  double reduceScalarLatUs; // Per-scalar-iteration latency floor.
  double reducePackedLatUs; // LDMC startup for nonempty packed work.
  double smoothMaxExponent = 0.0; // At four ranks.
  double smoothMaxExponentDrop = 0.0; // Per rank doubling.
  double smoothMaxMinExponent = 0.0;
};

struct ncclSymkLsaA2AReduceScatterTuningParameters {
  struct ncclSymkLsaA2AKernelTuningParameters defaultParameters;
  // Sum rows prefer their datatype specialization, then the shared row.
  struct ncclSymkLsaA2AKernelTuningParameters fp16Bf16SumParameters;
  struct ncclSymkLsaA2AKernelTuningParameters fp8SumParameters;
  struct ncclSymkLsaA2AKernelTuningParameters sharedSumParameters;
};

enum ncclSymkLsaA2AArch {
  ncclSymkLsaA2AArch_SM100,
  ncclSymkLsaA2AArch_SM103,
  ncclSymkLsaA2AArch_Rubin,
  ncclSymkLsaA2AArch_Count,
};

struct ncclSymkLsaA2AArchTuningParameters {
  struct ncclSymkLsaA2AReduceScatterTuningParameters reduceScatter[ncclSymkLsaA2AReduceScatterKernel_Count];
  struct ncclSymkLsaA2AKernelTuningParameters allGather[ncclSymkLsaA2AAllGatherKernel_Count];
  struct ncclSymkLsaA2AKernelTuningParameters allReduce[ncclSymkLsaA2AAllReduceKernel_Count];
};

static constexpr struct ncclSymkLsaA2AKernelTuningParameters lsaA2AParameters(
  float selectionCostPercent, double baseLatUs, double rankLatUs, double ctaBw, double smallChunkCtaBw,
  double reduceScalarCtaBw, double llCtaBw, double peakBw, bool peakRankEfficiency = false,
  double reduceScalarLatUs = 0.0, double reducePackedLatUs = 0.0, double smoothMaxExponent = 0.0,
  double smoothMaxExponentDrop = 0.0, double smoothMaxMinExponent = 0.0) {
  return {selectionCostPercent,
          baseLatUs,
          rankLatUs,
          ctaBw,
          smallChunkCtaBw,
          reduceScalarCtaBw,
          llCtaBw,
          peakBw,
          {{1.0, 1.0}},
          0.0,
          peakRankEfficiency,
          0.0,
          0.0,
          reduceScalarLatUs,
          reducePackedLatUs,
          smoothMaxExponent,
          smoothMaxExponentDrop,
          smoothMaxMinExponent};
}

// Rows follow ncclSymkLsaA2AArch; Rubin and later architectures share the VR parameters.
// clang-format off: hand-aligned tuning columns
static constexpr struct ncclSymkLsaA2AArchTuningParameters lsaA2AArchTuningParameters[ncclSymkLsaA2AArch_Count] = {
  // GB200 (SM100).
  {
    {}, // ReduceScatter: no fitted rows.
    // AllGather.
    {
      // CTA cost    base us  rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  CTA scale [8,32]  full overlap CTAs  peak rank eff.
      {  0.0200f,    7.1084,  0.1065,  15.87,    0.0,            0.0,             2.32,        250.0,     {{0.99, 0.69}},   0.0,               false},          // LL
      {  0.0200f,    7.4229,  0.1030,  27.46,    0.0,            0.0,             2.1932,      316.0699,  {{1.0, 1.0}},     3.3805,            true},           // LLMC
      {  0.0200f,    10.0618, 0.0679,  64.1577,  0.0,            0.0,             0.0,         671.6052,  {{1.0, 1.0}},     0.0,               false},          // TmaST
      {  0.0200f,    10.5902, 0.0563,  64.4810,  0.0,            0.0,             0.0,         650.4378,  {{1.0, 1.0}},     0.0,               false},          // ST
      {  0.0200f,    8.2723,  0.0623,  51.55,    0.0,            0.0,             0.0,         715.1451,  {{1.0, 1.0}},     0.0,               true},           // TmaSTMC
      {  0.0200f,    8.3313,  0.0561,  50.83,    0.0,            0.0,             0.0,         715.1451,  {{1.0, 1.0}},     0.0,               true},           // STMC
    },
    // AllReduce.
    {
      //               CTA cost    base us    rank us    CTA GB/s   2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  peak rank eff.  scalar us  packed us  exp at 4 ranks  exp drop / rank doubling  min exp
      lsaA2AParameters(0.0100f,    4.0465,    0.0738,    23.2543,   0.0,            0.0,             1.8190,      235.4482),                                                                                              // LL
      lsaA2AParameters(0.0100f,    3.6343,    0.0631,    58.1674,   0.0,            0.0,             1.7596,      320.1997,  true),                                                                                       // LLMC
      lsaA2AParameters(0.0100f,    9.0861,    0.2300,    71.2905,   14.8794,        7.6217,          0.0,         590.2086),                                                                                              // TmaLD/TmaST
      lsaA2AParameters(0.0100f,    9.2979,    0.2307,    48.1862,   10.7756,        8.0072,          0.0,         567.0280),                                                                                              // LD/ST
      lsaA2AParameters(0.0100f,    9.0463,    0.0313,    46.7769,   0.0,            0.0,             0.0,         1024.6382, true,           0,         0,         5.6,            0.6,                      2.0),        // LDMC/STMC
    }
  },
  // GB300 (SM103).
  {
    // ReduceScatter.
    {
      // LL.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s
        lsaA2AParameters(0.0200f,    6.4586,   0.0129,  8.6531,   0,              0,               2.1255,      248.9148),  // Default
        {}, // No FP16/BF16 Sum specialization.
        {}, // No FP8 Sum specialization.
      },
      // TmaLD.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s
        lsaA2AParameters(0.0200f,    5.9025,   0.2089,  46.7794,  9.5412,         7.3964,          0,           640.7738),  // Default
        lsaA2AParameters(0.0200f,    5.9025,   0.2089,  41.1659,  7.3839,         3.6620,          0,           640.7738),  // FP16/BF16 Sum
        lsaA2AParameters(0.0200f,    5.9025,   0.2089,  24.6948,  6.5968,         0.4053,          0,           640.7738),  // FP8 Sum
      },
      // LD.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  peak rank eff.  scalar us
        lsaA2AParameters(0.0200f,    9.6736,   0.2801,  26.0000,  12.3392,        7.3964,          0,           660),                                  // Default
        lsaA2AParameters(0.0200f,    8.4739,   0.2096,  16.9749,  9.5826,         4.0022,          0,           660.0000),                             // FP16/BF16 Sum
        lsaA2AParameters(0.0200f,    8.4739,   0.2096,  15.8819,  9.3889,         1.9578,          0,           660.0000,  false,          2.2213),    // FP8 Sum
      },
      // LDMC.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  peak rank eff.  scalar us  packed us
        lsaA2AParameters(0.0200f,    10.9124,  0.0736,  24.5386,  0,              0,               0,           750.1525,  true),                                 // Default
        {}, // No FP16/BF16 Sum specialization.
        {}, // No FP8 Sum specialization.
        lsaA2AParameters(0.0200f,    8.432277, 0.0736,  24.5386,  0,              0,               0,           750.1525,  true,           2.068846,  2.480123),  // Shared Sum
      },
    },
    // AllGather.
    {
      // CTA cost    base us  rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  CTA scale [8,32]  full overlap CTAs  peak rank eff.  trough us  trough GB/s
      {  0.0200f,    7.1084,  0.1065,  15.87,    0.0,            0.0,             2.32,        250.0,     {{0.99, 0.69}},   0.0,               false},                                  // LL
      {  0.0200f,    7.4229,  0.0439,  27.46,    0.0,            0.0,             2.1932,      316.0699,  {{1.0, 1.0}},     3.3805,            true},                                   // LLMC
      {  0.0200f,    10.0618, 0.0679,  64.1577,  0.0,            0.0,             0.0,         671.6052,  {{1.0, 1.0}},     0.0,               false,          12.1475,   639.6826},    // TmaST
      {  0.0200f,    10.5902, 0.0563,  64.4810,  0.0,            0.0,             0.0,         650.4378,  {{1.0, 1.0}},     0.0,               false},                                  // ST
      {  0.0200f,    8.2723,  0.0623,  51.55,    0.0,            0.0,             0.0,         715.1451,  {{1.0, 1.0}},     0.0,               true},                                   // TmaSTMC
      {  0.0200f,    8.3313,  0.0561,  50.83,    0.0,            0.0,             0.0,         715.1451,  {{1.0, 1.0}},     0.0,               true},                                   // STMC
    },
    // AllReduce.
    {
      //               CTA cost    base us    rank us    CTA GB/s   2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  peak rank eff.  scalar us  packed us  exp at 4 ranks  exp drop / rank doubling  min exp
      lsaA2AParameters(0.0100f,    3.4316,    0.0681,    23.4305,   0.0,            0.0,             1.8531,      235.5022),                                                                                              // LL
      lsaA2AParameters(0.0100f,    3.5680,    0.0579,    56.9024,   0.0,            0.0,             1.8472,      322.0835,  true),                                                                                       // LLMC
      lsaA2AParameters(0.0100f,    8.8779,    0.2687,    70.8789,   16.0058,        12.7651,         0.0,         581.5283),                                                                                              // TmaLD/TmaST
      lsaA2AParameters(0.0100f,    8.7755,    0.2661,    48.7606,   12.2219,        24.0354,         0.0,         558.9515),                                                                                              // LD/ST
      lsaA2AParameters(0.0100f,    9.2161,    0.0240,    48.6733,   0.0,            0.0,             0.0,         1014.2604, true,           0,         0,         5.6,            0.6,                      2.0),        // LDMC/STMC
    }
  },
  // VR (Rubin and later).
  {
    // ReduceScatter.
    {
      // LL.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s
        lsaA2AParameters(0.0100f,    10.1682,  0.1318,  8.6659,   0,              0,               1.5849,      378.2311),  // Default
        {}, // No FP16/BF16 Sum specialization.
        {}, // No FP8 Sum specialization.
      },
      // TmaLD.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s
        lsaA2AParameters(0.0100f,    13.2601,  0.8953,  30.7000,  7.7706,         7.4807,          0,           1040.0000), // Default
        lsaA2AParameters(0.0100f,    13.2601,  0.8953,  37.2708,  5.9251,         3.0701,          0,           1004.8552), // FP16/BF16 Sum
        lsaA2AParameters(0.0100f,    13.2601,  0.8953,  23.4600,  5.6772,         0.3082,          0,           1004.8552), // FP8 Sum
      },
      // LD.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s
        lsaA2AParameters(0.0100f,    13.2750,  1.0829,  17.9128,  9.4630,         5.6894,          0,           692.0016),  // Default
        lsaA2AParameters(0.0100f,    13.2750,  1.0829,  10.6581,  7.3404,         2.9289,          0,           692.0016),  // FP16/BF16 Sum
        lsaA2AParameters(0.0100f,    13.2750,  1.0829,  10.1315,  7.1995,         1.3376,          0,           692.0016),  // FP8 Sum
      },
      // LDMC.
      {
        //               CTA cost    base us   rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  peak rank eff.
        lsaA2AParameters(0.0100f,    11.7527,  0.2263,  15.1821,  0,              0,               0,           1134.4294, true),           // Default
        {}, // No FP16/BF16 Sum specialization.
        {}, // No FP8 Sum specialization.
      },
    },
    // AllGather.
    {
      // CTA cost    base us  rank us  CTA GB/s  2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  CTA scale [8,32]  full overlap CTAs  peak rank eff.
      {  0.0200f,    7.90,    0.29,    18.05,    0.0,            0.0,             1.50,        380.00,    {{0.88, 0.60}},   0.00,              false},          // LL
      {  0.0200f,    8.02,    0.24,    26.63,    0.0,            0.0,             1.55,        497.24,    {{1.00, 1.00}},   1.52,              true},           // LLMC
      {  0.0200f,    22.60,   0.30,    73.98,    0.0,            0.0,             0.00,        1170.00,   {{1.00, 1.00}},   0.00,              false},          // TmaST
      {  0.0200f,    16.59,   0.31,    74.10,    0.0,            0.0,             0.00,        1000.00,   {{1.00, 1.00}},   0.00,              false},          // ST
      {  0.0200f,    19.51,   0.19,    61.09,    0.0,            0.0,             0.00,        1237.49,   {{1.00, 1.00}},   0.00,              true},           // TmaSTMC
      {  0.0200f,    16.14,   0.22,    61.21,    0.0,            0.0,             0.00,        1100.15,   {{1.00, 1.00}},   0.00,              true},           // STMC
    },
    // AllReduce.
    // No datatype specializations needed for AR constants.
    {
      //               CTA cost    base us    rank us    CTA GB/s   2 KiB CTA GB/s  scalar CTA GB/s  LL CTA GB/s  peak GB/s  peak rank eff.  scalar us  packed us  exp at 4 ranks  exp drop / rank doubling  min exp
      lsaA2AParameters(0.0100f,    3.0728,    0.0756,    25.0188,   0,              0,               1.6689,      346.3975),                                                                                              // LL
      lsaA2AParameters(0.0100f,    3.1691,    0.0654,    63.6576,   0,              0,               1.6267,      520.2188,  true),                                                                                       // LLMC
      lsaA2AParameters(0.0100f,    11.2029,   0.3742,    63.1928,   10.8361,        8.4400,          0,           908.8153),                                                                                              // TmaLD/TmaST
      lsaA2AParameters(0.0100f,    10.6800,   0.4016,    35.4584,   7.2951,         6.8343,          0,           813.3217),                                                                                              // LD/ST
      lsaA2AParameters(0.0100f,    12.0209,   0,         35.7418,   0,              0,               0,           1900.0000, true,           0,         0,         5.6,            0.6,                      2.0),        // LDMC/STMC
    }
  },
};
// clang-format on

static const struct ncclSymkLsaA2AArchTuningParameters* lsaA2AArchTuningForComm(const struct ncclComm* comm) {
  if (RUBIN_AND_LATER(comm->minCompCap)) return &lsaA2AArchTuningParameters[ncclSymkLsaA2AArch_Rubin];
  if (comm->minCompCap == 103) return &lsaA2AArchTuningParameters[ncclSymkLsaA2AArch_SM103];
  if (comm->minCompCap == 100) return &lsaA2AArchTuningParameters[ncclSymkLsaA2AArch_SM100];
  return nullptr;
}

static int lsaA2AAllGatherKernelIndex(enum ncclSymkKernelId kernelId) {
  switch (kernelId) {
  case ncclSymkKernelId_AllGather_LL:
    return ncclSymkLsaA2AAllGatherKernel_LL;
  case ncclSymkKernelId_AllGather_LLMC:
    return ncclSymkLsaA2AAllGatherKernel_LLMC;
  case ncclSymkKernelId_AllGather_TmaST:
    return ncclSymkLsaA2AAllGatherKernel_TmaST;
  case ncclSymkKernelId_AllGather_ST:
    return ncclSymkLsaA2AAllGatherKernel_ST;
  case ncclSymkKernelId_AllGather_TmaSTMC:
    return ncclSymkLsaA2AAllGatherKernel_TmaSTMC;
  case ncclSymkKernelId_AllGather_STMC:
    return ncclSymkLsaA2AAllGatherKernel_STMC;
  default:
    return -1;
  }
}

static int lsaA2AReduceScatterKernelIndex(enum ncclSymkKernelId kernelId) {
  switch (kernelId) {
  case ncclSymkKernelId_ReduceScatter_LL:
    return ncclSymkLsaA2AReduceScatterKernel_LL;
  case ncclSymkKernelId_ReduceScatter_TmaLD:
    return ncclSymkLsaA2AReduceScatterKernel_TmaLD;
  case ncclSymkKernelId_ReduceScatter_LD:
    return ncclSymkLsaA2AReduceScatterKernel_LD;
  case ncclSymkKernelId_ReduceScatter_LDMC:
    return ncclSymkLsaA2AReduceScatterKernel_LDMC;
  default:
    return -1;
  }
}

static int lsaA2AAllReduceKernelIndex(enum ncclSymkKernelId kernelId) {
  switch (kernelId) {
  case ncclSymkKernelId_AllReduce_AGxLL_R:
    return ncclSymkLsaA2AAllReduceKernel_LL;
  case ncclSymkKernelId_AllReduce_AGxLLMC_R:
    return ncclSymkLsaA2AAllReduceKernel_LLMC;
  case ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST:
    return ncclSymkLsaA2AAllReduceKernel_TmaLD;
  case ncclSymkKernelId_AllReduce_RSxLD_AGxST:
    return ncclSymkLsaA2AAllReduceKernel_LD;
  case ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC:
    return ncclSymkLsaA2AAllReduceKernel_LDMC;
  default:
    return -1;
  }
}

static int lsaA2AActiveCtas(size_t logicalBytes, int requestedCtas) {
  size_t cells = logicalBytes / NCCL_SYM_KERNEL_CELL_SIZE + (logicalBytes % NCCL_SYM_KERNEL_CELL_SIZE != 0);
  size_t cellsPerCta = divUp(cells, size_t(requestedCtas));
  return (int)divUp(cells, cellsPerCta);
}

// Apply measured effective-CTA scaling for AllGather kernels.
static double lsaA2AAllGatherCtaScale(const struct ncclSymkLsaA2AKernelTuningParameters* tuning,
                                      enum ncclSymkKernelId kernelId, int nRanks, int activeCtas) {
  if (kernelId == ncclSymkKernelId_AllGather_TmaSTMC && activeCtas == 1) return 1.1445;
  if (kernelId != ncclSymkKernelId_AllGather_LL || nRanks <= 4 || activeCtas <= 4 || activeCtas >= 64) {
    return 1.0;
  }

  static constexpr double log2CtaPositions[] = {2.0, 3.0, 5.0, 6.0};
  static constexpr int positionCount = sizeof(log2CtaPositions) / sizeof(log2CtaPositions[0]);
  static_assert(positionCount - 2 == sizeof(tuning->ctaScalingCurve.ctaScale) / sizeof(double),
                "CTA scale positions and fitted values differ");
  double log2ActiveCtas = std::log2(static_cast<double>(activeCtas));
  for (int upper = 1; upper < positionCount; upper++) {
    if (log2ActiveCtas <= log2CtaPositions[upper]) {
      double lowerScale = upper == 1 ? 1.0 : tuning->ctaScalingCurve.ctaScale[upper - 2];
      double upperScale = upper == positionCount - 1 ? 1.0 : tuning->ctaScalingCurve.ctaScale[upper - 1];
      double fraction =
        (log2ActiveCtas - log2CtaPositions[upper - 1]) / (log2CtaPositions[upper] - log2CtaPositions[upper - 1]);
      return lowerScale + fraction * (upperScale - lowerScale);
    }
  }
  return 1.0;
}

static const struct ncclSymkLsaA2AKernelTuningParameters* lsaA2AParametersForKernel(
  const struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId) {
  const struct ncclSymkLsaA2AArchTuningParameters* archTuning = lsaA2AArchTuningForComm(input->comm);
  if (archTuning == nullptr) return nullptr;
  int arIndex = lsaA2AAllReduceKernelIndex(kernelId);
  if (arIndex >= 0) {
    if (input->func != ncclFuncAllReduce || archTuning->allReduce[arIndex].transferCtaBandwidthGbps <= 0.0)
      return nullptr;
    return &archTuning->allReduce[arIndex];
  }
  int rsIndex = lsaA2AReduceScatterKernelIndex(kernelId);
  if (rsIndex >= 0) {
    if (input->func != ncclFuncReduceScatter) return nullptr;
    const struct ncclSymkLsaA2AReduceScatterTuningParameters& parameters = archTuning->reduceScatter[rsIndex];
    if (parameters.defaultParameters.transferCtaBandwidthGbps <= 0.0) return nullptr;
    if (input->redOp == ncclSum && input->devRedOp == ncclDevSum) {
      switch (input->datatype) {
      case ncclFloat16:
      case ncclBfloat16:
        if (parameters.fp16Bf16SumParameters.transferCtaBandwidthGbps > 0.0) return &parameters.fp16Bf16SumParameters;
        break;
      case ncclFloat8e4m3:
      case ncclFloat8e5m2:
        if (parameters.fp8SumParameters.transferCtaBandwidthGbps > 0.0) return &parameters.fp8SumParameters;
        break;
      case ncclFloat32:
        break;
      default:
        return &parameters.defaultParameters;
      }
      if (parameters.sharedSumParameters.transferCtaBandwidthGbps > 0.0) {
        return &parameters.sharedSumParameters;
      }
    }
    return &parameters.defaultParameters;
  }
  int kernelIndex = lsaA2AAllGatherKernelIndex(kernelId);
  return kernelIndex < 0 ? nullptr : &archTuning->allGather[kernelIndex];
}

ncclResult_t ncclSymkLsaA2AModel(const struct ncclTuningInput_t* input, enum ncclSymkKernelId kernelId,
                                 int requestedCtas, float* timeUs, bool* modeled, float* selectionCostPercent) {
  *modeled = false;
  *timeUs = 0.0f;
  int nRanks = input->comm->nRanks;
  if (input->nWorks < 1) return ncclSuccess;
  int typeSize = ncclTypeSize(input->datatype);
  if (typeSize <= 0 || input->count > std::numeric_limits<size_t>::max() / typeSize) return ncclSuccess;
  // Legacy grouped tuning carries the aggregate bytes separately from the first work's count.
  size_t logicalBytes = input->nWorks > 1 ? input->nBytes : input->count * typeSize;
  if (logicalBytes == 0) return ncclSuccess;
  const struct ncclSymkLsaA2AKernelTuningParameters* tuning = lsaA2AParametersForKernel(input, kernelId);
  if (tuning == nullptr) return ncclSuccess;

  constexpr double bytesPerUsPerGbps = 1.e9 / 1.e6;
  bool isLowLatencyMulticast = kernelId == ncclSymkKernelId_AllGather_LLMC;
  bool exposeCtaComputeTime = kernelId == ncclSymkKernelId_AllGather_LL && RUBIN_AND_LATER(input->comm->minCompCap);
  bool isReduceScatter = lsaA2AReduceScatterKernelIndex(kernelId) >= 0;
  bool isAllReduceUnicast =
    kernelId == ncclSymkKernelId_AllReduce_RSxLD_AGxST || kernelId == ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST;
  bool isAllReduceLdmc = kernelId == ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC;
  bool isLoadStoreMulticast =
    kernelId == ncclSymkKernelId_AllGather_TmaSTMC || kernelId == ncclSymkKernelId_AllGather_STMC ||
    kernelId == ncclSymkKernelId_ReduceScatter_LDMC || kernelId == ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC;
  bool isAllReduceLoadStore = isAllReduceUnicast || (isLoadStoreMulticast && input->func == ncclFuncAllReduce);
  double rankLatencyUs = (nRanks - 1) * tuning->rankLatencyUs;
  double rankEfficiency = tuning->peakRankEfficiency ? (double)(nRanks - 1) / nRanks : 1.0;
  // AR counts reduction loads and distribution stores; multicast splits CTA work across ranks.
  // AR LL/LLMC reduce every rank's input, including the local input when in-place.
  double ctaCopies = nRanks;
  double peakCopies = nRanks - 1;
  if (isAllReduceLoadStore) {
    constexpr double phases = 2.0;
    ctaCopies = phases;
    peakCopies = phases * peakCopies / nRanks;
    if (isLoadStoreMulticast) ctaCopies /= nRanks;
  } else if (isLoadStoreMulticast) {
    ctaCopies = 1.0;
  } else if (!isReduceScatter && !isLowLatencyMulticast && input->func != ncclFuncAllReduce) {
    ctaCopies -= input->inPlace != 0;
  }
  int activeCtas = lsaA2AActiveCtas(logicalBytes, requestedCtas);
  double scaledCtas = activeCtas * lsaA2AAllGatherCtaScale(tuning, kernelId, nRanks, activeCtas);
  double peakBandwidthGbps = tuning->peakBandwidthGbps;
  // The 0.9 correction lowers
  // the ceiling at small scales and vanishes as rank count grows.
  if (isAllReduceLdmc) peakBandwidthGbps /= 1.0 + 0.9 / nRanks;
  double extraLatencyUs = 0.0;
  if (kernelId == ncclSymkKernelId_AllGather_TmaST && input->comm->minCompCap >= 100 &&
      !RUBIN_AND_LATER(input->comm->minCompCap)) {
    if (tuning->ctaTroughPeakBw > 0.0 && activeCtas >= 14 && activeCtas % 4 == 2) {
      if (tuning->ctaTroughLatUs < 0.0) return ncclSuccess;
      peakBandwidthGbps = std::min(peakBandwidthGbps, tuning->ctaTroughPeakBw);
      extraLatencyUs = tuning->ctaTroughLatUs;
    }
  }
  double ctaTransferTimeUs =
    ctaCopies * logicalBytes / (scaledCtas * tuning->transferCtaBandwidthGbps * bytesPerUsPerGbps);
  double ctaComputeTimeUs = 0.0;
  if (tuning->llCtaBw > 0.0) {
    ctaComputeTimeUs = logicalBytes / (scaledCtas * tuning->llCtaBw * bytesPerUsPerGbps);
  }
  // AR's fabric traffic excludes the local share; multicast uses the shared rank-efficiency flag.
  double peakTransferTimeUs =
    peakCopies == 0.0 ? 0.0 : peakCopies * logicalBytes / (peakBandwidthGbps * rankEfficiency * bytesPerUsPerGbps);
  double bandwidthBoundTimeUs = exposeCtaComputeTime ?
                                  ctaComputeTimeUs + std::max(ctaTransferTimeUs, peakTransferTimeUs) :
                                  std::max(ctaComputeTimeUs + ctaTransferTimeUs, peakTransferTimeUs);
  double exponent = tuning->smoothMaxExponent;
  if (tuning->smoothMaxExponentDrop != 0.0) exponent -= tuning->smoothMaxExponentDrop * std::log2(nRanks / 4.0);
  exponent = std::max(tuning->smoothMaxMinExponent, exponent);
  if (exponent > 0.0) {
    // Normalize the p-norm by the larger time to avoid overflow.
    double ratio = std::min(ctaComputeTimeUs + ctaTransferTimeUs, peakTransferTimeUs) / bandwidthBoundTimeUs;
    bandwidthBoundTimeUs *= std::pow(1.0 + std::pow(ratio, exponent), 1.0 / exponent);
  }
  if (kernelId == ncclSymkKernelId_ReduceScatter_LD || kernelId == ncclSymkKernelId_ReduceScatter_TmaLD ||
      isAllReduceUnicast) {
    // Follow reduce_scatter.cuh and all_reduce.cuh: bulk chunks, then 2 KiB small chunks,
    // then the scalar tail. Each chunk loop rounds down to complete rank/CTA
    // groups. Misaligned buffers use this aligned-work approximation; their
    // scalar prefix and skipped chunk loops are not modeled.
    // AR and RS use the kernel's ordinary LD or TMA bulk chunk size.
    size_t fullChunk = (ncclSymkTmaKernelMask() >> kernelId & 1) ? ncclSymkDeepBytePerChunk : ncclSymkBytePerChunk;
    constexpr size_t smallChunk = ncclSymkSmallBytePerChunk;
    size_t group = size_t(nRanks) * activeCtas;
    size_t fullBytes = (logicalBytes / (group * fullChunk)) * (group * fullChunk);
    size_t smallBytes = ((logicalBytes - fullBytes) / (group * smallChunk)) * (group * smallChunk);
    size_t endsBytes = logicalBytes - fullBytes - smallBytes;

    // Each remainder rate independently defaults to the normal CTA bandwidth.
    double endsCtaBw = tuning->reduceScalarCtaBw > 0.0 ? tuning->reduceScalarCtaBw : tuning->transferCtaBandwidthGbps;
    double smallChunkCtaBw = tuning->smallChunkCtaBw > 0.0 ? tuning->smallChunkCtaBw : tuning->transferCtaBandwidthGbps;
    // Reuse the common compute and peak times in proportion to each portion's bytes.
    double endsFraction = double(endsBytes) / logicalBytes;
    double smallFraction = double(smallBytes) / logicalBytes;
    double fullFraction = double(fullBytes) / logicalBytes;
    // Compare CTA and peak limits separately for each portion before adding them.
    double endsTimeUs =
      std::max(ctaComputeTimeUs * endsFraction + ctaCopies * endsBytes / (scaledCtas * endsCtaBw * bytesPerUsPerGbps),
               peakTransferTimeUs * endsFraction);
    // reduceEnds handles one element per thread in each iteration. Bandwidth
    // alone misses the latency of partially occupied scalar iterations.
    size_t iterationBytes = size_t(activeCtas) * ncclSymkMaxThreads * typeSize;
    double scalarTimeUs = tuning->reduceScalarLatUs * divUp(endsBytes, iterationBytes);
    endsTimeUs = std::max(endsTimeUs, scalarTimeUs);
    double smallTimeUs = std::max(ctaComputeTimeUs * smallFraction +
                                    ctaCopies * smallBytes / (scaledCtas * smallChunkCtaBw * bytesPerUsPerGbps),
                                  peakTransferTimeUs * smallFraction);
    double fullTimeUs = bandwidthBoundTimeUs * fullFraction;
    bandwidthBoundTimeUs = endsTimeUs + smallTimeUs + fullTimeUs;
  }
  if (kernelId == ncclSymkKernelId_ReduceScatter_LDMC) {
    // reduceMultimem distributes complete 4 KiB chunks across all CTA warps,
    // then processes the remainder one element per thread. Assume aligned pointers.
    size_t tailBytes = logicalBytes % ncclSymkMultimemDeepBytePerChunk;
    size_t packedBytes = logicalBytes - tailBytes;
    size_t threads = size_t(activeCtas) * ncclSymkMaxThreads;
    size_t scalarIterations = divUp(tailBytes, threads * typeSize);
    // Scalar latency raises tail time above its bandwidth limit; zero is neutral.
    double scalarBandwidthTimeUs = bandwidthBoundTimeUs * double(tailBytes) / logicalBytes;
    double scalarTimeUs = tuning->reduceScalarLatUs * scalarIterations;
    bandwidthBoundTimeUs += std::max(0.0, scalarTimeUs - scalarBandwidthTimeUs);
    extraLatencyUs += packedBytes > 0 ? tuning->reducePackedLatUs : 0.0;
  }
  double estimateUs;
  if (isLowLatencyMulticast) {
    double overlapFraction = std::min(1.0, tuning->fullOverlapCtas / activeCtas);
    double exposedShorterTimeUs = (1.0 - overlapFraction) * std::min(rankLatencyUs, bandwidthBoundTimeUs);
    estimateUs = tuning->baseLatencyUs + std::max(rankLatencyUs, bandwidthBoundTimeUs) + exposedShorterTimeUs;
  } else {
    estimateUs = tuning->baseLatencyUs + rankLatencyUs + extraLatencyUs + bandwidthBoundTimeUs;
  }
  if (!std::isfinite(estimateUs) || !(estimateUs > 0.0)) return ncclSuccess;
  *timeUs = static_cast<float>(estimateUs);
  if (selectionCostPercent != nullptr) *selectionCostPercent = tuning->selectionCostPercent;
  *modeled = true;
  return ncclSuccess;
}
