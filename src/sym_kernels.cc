/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "sym_kernels.h"
#include "alloc.h"
#include "comm.h"
#include "checks.h"
#include "device.h"
#include "nccl_device/core.h"
#include "transport.h"
#include "tuning.h"
#include <cmath>
#include <cfloat>

constexpr ncclSymkKernelMask kernelMask_STMC =
  1ull << ncclSymkKernelId_AllGather_LLMC | 1ull << ncclSymkKernelId_AllGather_STMC |
  1ull << ncclSymkKernelId_AllGather_TmaSTMC | 1ull << ncclSymkKernelId_AllReduce_AGxLLMC_R |
  1ull << ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC | 1ull << ncclSymkKernelId_ReduceScatter_LDMC |
  1ull << ncclSymkKernelId_AllGather_RailRing_LsaSTMC;

constexpr ncclSymkKernelMask kernelMask_LDMC = 1ull << ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC |
                                               1ull << ncclSymkKernelId_ReduceScatter_LDMC |
                                               1ull << ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC;

constexpr ncclSymkKernelMask kernelMask_GenkSimple =
  1ull << ncclSymkKernelId_AllReduce_Ring_Simple | 1ull << ncclSymkKernelId_AllReduce_Tree_Simple |
  1ull << ncclSymkKernelId_AllGather_Ring_Simple | 1ull << ncclSymkKernelId_ReduceScatter_Ring_Simple |
  1ull << ncclSymkKernelId_Broadcast_Ring_Simple | 1ull << ncclSymkKernelId_Reduce_Ring_Simple;
constexpr ncclSymkKernelMask kernelMask_GenkLL =
  1ull << ncclSymkKernelId_AllReduce_Ring_LL | 1ull << ncclSymkKernelId_AllReduce_Tree_LL |
  1ull << ncclSymkKernelId_AllGather_Ring_LL | 1ull << ncclSymkKernelId_ReduceScatter_Ring_LL |
  1ull << ncclSymkKernelId_Broadcast_Ring_LL | 1ull << ncclSymkKernelId_Reduce_Ring_LL;
constexpr ncclSymkKernelMask kernelMask_GenkLL128 =
  1ull << ncclSymkKernelId_AllReduce_Ring_LL128 | 1ull << ncclSymkKernelId_AllReduce_Tree_LL128 |
  1ull << ncclSymkKernelId_AllGather_Ring_LL128 | 1ull << ncclSymkKernelId_ReduceScatter_Ring_LL128 |
  1ull << ncclSymkKernelId_Broadcast_Ring_LL128 | 1ull << ncclSymkKernelId_Reduce_Ring_LL128;
constexpr ncclSymkKernelMask kernelMask_Genk = kernelMask_GenkSimple | kernelMask_GenkLL | kernelMask_GenkLL128;
constexpr ncclSymkKernelMask kernelMask_GenkTree = 1ull << ncclSymkKernelId_AllReduce_Tree_Simple |
                                                   1ull << ncclSymkKernelId_AllReduce_Tree_LL |
                                                   1ull << ncclSymkKernelId_AllReduce_Tree_LL128;
constexpr ncclSymkKernelMask kernelMask_GenkRing = kernelMask_Genk & ~kernelMask_GenkTree;
constexpr ncclSymkKernelMask kernelMask_GenkLL128Reduce =
  1ull << ncclSymkKernelId_AllReduce_Ring_LL128 | 1ull << ncclSymkKernelId_AllReduce_Tree_LL128 |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_LL128 | 1ull << ncclSymkKernelId_Reduce_Ring_LL128;
constexpr ncclSymkKernelMask kernelMask_GenkReduce =
  1ull << ncclSymkKernelId_AllReduce_Ring_Simple | 1ull << ncclSymkKernelId_AllReduce_Tree_Simple |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_Simple | 1ull << ncclSymkKernelId_Reduce_Ring_Simple |
  1ull << ncclSymkKernelId_AllReduce_Ring_LL | 1ull << ncclSymkKernelId_AllReduce_Tree_LL |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_LL | 1ull << ncclSymkKernelId_Reduce_Ring_LL | kernelMask_GenkLL128Reduce;
// GenK kernels enabled by default: all of them on a single LSA team, none with GIN.
// TODO: Remove when GenK kernels are enabled by hardware support alone.
constexpr ncclSymkKernelMask kernelMask_GenkDefault = kernelMask_Genk;
constexpr ncclSymkKernelMask kernelMask_GenkDefaultGin = 0;

constexpr ncclSymkKernelMask kernelMask_LL =
  1ull << ncclSymkKernelId_AllReduce_AGxLL_R | 1ull << ncclSymkKernelId_AllReduce_AGxLLMC_R |
  1ull << ncclSymkKernelId_AllGather_LL | 1ull << ncclSymkKernelId_AllGather_LLMC |
  1ull << ncclSymkKernelId_ReduceScatter_LL | 1ull << ncclSymkKernelId_AllReduce_Ring_LL |
  1ull << ncclSymkKernelId_AllReduce_Tree_LL | 1ull << ncclSymkKernelId_AllGather_Ring_LL |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_LL | 1ull << ncclSymkKernelId_Broadcast_Ring_LL |
  1ull << ncclSymkKernelId_Reduce_Ring_LL | kernelMask_GenkLL128 | 1ull << ncclSymkKernelId_AlltoAll_LL;

constexpr ncclSymkKernelMask kernelMask_Bcast = 1ull << ncclSymkKernelId_Broadcast_Ring_Simple |
                                                1ull << ncclSymkKernelId_Broadcast_Ring_LL |
                                                1ull << ncclSymkKernelId_Broadcast_Ring_LL128;
constexpr ncclSymkKernelMask kernelMask_Reduce = 1ull << ncclSymkKernelId_Reduce_Ring_Simple |
                                                 1ull << ncclSymkKernelId_Reduce_Ring_LL |
                                                 1ull << ncclSymkKernelId_Reduce_Ring_LL128;

constexpr ncclSymkKernelMask kernelMask_A2A = 1ull << ncclSymkKernelId_AlltoAll_LL;
// AlltoAll_Generic does not use the LL scratch, and which of the direct-NVLink, rail GIN and CFT resources it needs
// depends on its variant, so it has its own availability check (ncclSymkA2AGenericAvailable) and is kept out of the
// generic masks.
constexpr ncclSymkKernelMask kernelMask_A2AGeneric = 1ull << ncclSymkKernelId_AlltoAll_Generic;

constexpr ncclSymkKernelMask kernelMask_Cft = 1ull << ncclSymkKernelId_AllGather_RailA2A_Cft;

constexpr ncclSymkKernelMask kernelMask_AG =
  kernelMask_Cft | 1ull << ncclSymkKernelId_AllGather_LL | 1ull << ncclSymkKernelId_AllGather_LLMC |
  1ull << ncclSymkKernelId_AllGather_ST | 1ull << ncclSymkKernelId_AllGather_STMC |
  1ull << ncclSymkKernelId_AllGather_TmaST | 1ull << ncclSymkKernelId_AllGather_TmaSTMC |
  1ull << ncclSymkKernelId_AllGather_RailRing_LsaSTMC | 1ull << ncclSymkKernelId_AllGather_Ring_Simple |
  1ull << ncclSymkKernelId_AllGather_Ring_LL | 1ull << ncclSymkKernelId_AllGather_Ring_LL128;

constexpr ncclSymkKernelMask kernelMask_AR =
  1ull << ncclSymkKernelId_AllReduce_AGxLLMC_R | 1ull << ncclSymkKernelId_AllReduce_AGxLL_R |
  1ull << ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC | 1ull << ncclSymkKernelId_AllReduce_RSxLD_AGxST |
  1ull << ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST | 1ull << ncclSymkKernelId_AllReduce_Ring_Simple |
  1ull << ncclSymkKernelId_AllReduce_Tree_Simple | 1ull << ncclSymkKernelId_AllReduce_Ring_LL |
  1ull << ncclSymkKernelId_AllReduce_Tree_LL | 1ull << ncclSymkKernelId_AllReduce_Ring_LL128 |
  1ull << ncclSymkKernelId_AllReduce_Tree_LL128;

constexpr ncclSymkKernelMask kernelMask_RS =
  1ull << ncclSymkKernelId_ReduceScatter_LD | 1ull << ncclSymkKernelId_ReduceScatter_LDMC |
  1ull << ncclSymkKernelId_ReduceScatter_TmaLD | 1ull << ncclSymkKernelId_ReduceScatter_LL |
  1ull << ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD | 1ull << ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_Simple | 1ull << ncclSymkKernelId_ReduceScatter_Ring_LL |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_LL128;

constexpr ncclSymkKernelMask kernelMask_LSA =
  1ull << ncclSymkKernelId_AllReduce_AGxLL_R | 1ull << ncclSymkKernelId_AllReduce_AGxLLMC_R |
  1ull << ncclSymkKernelId_AllReduce_RSxLD_AGxST | 1ull << ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC |
  1ull << ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST | 1ull << ncclSymkKernelId_AllReduce_Ring_Simple |
  1ull << ncclSymkKernelId_AllReduce_Tree_Simple | 1ull << ncclSymkKernelId_AllGather_LL |
  1ull << ncclSymkKernelId_AllGather_LLMC | 1ull << ncclSymkKernelId_AllGather_ST |
  1ull << ncclSymkKernelId_AllGather_STMC | 1ull << ncclSymkKernelId_AllGather_TmaST |
  1ull << ncclSymkKernelId_AllGather_TmaSTMC | 1ull << ncclSymkKernelId_AllGather_Ring_Simple |
  1ull << ncclSymkKernelId_ReduceScatter_LL | 1ull << ncclSymkKernelId_ReduceScatter_LD |
  1ull << ncclSymkKernelId_ReduceScatter_LDMC | 1ull << ncclSymkKernelId_ReduceScatter_TmaLD |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_Simple | 1ull << ncclSymkKernelId_Broadcast_Ring_Simple |
  1ull << ncclSymkKernelId_Reduce_Ring_Simple | 1ull << ncclSymkKernelId_AllReduce_Ring_LL |
  1ull << ncclSymkKernelId_AllReduce_Tree_LL | 1ull << ncclSymkKernelId_AllGather_Ring_LL |
  1ull << ncclSymkKernelId_ReduceScatter_Ring_LL | 1ull << ncclSymkKernelId_Broadcast_Ring_LL |
  1ull << ncclSymkKernelId_Reduce_Ring_LL | kernelMask_GenkLL128 | 1ull << ncclSymkKernelId_AlltoAll_LL;

constexpr ncclSymkKernelMask kernelMask_GinOnly = 1ull << ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD |
                                                  1ull << ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC |
                                                  1ull << ncclSymkKernelId_AllGather_RailRing_LsaSTMC;
constexpr ncclSymkKernelMask kernelMask_GinCapable = kernelMask_GinOnly | kernelMask_Genk;

constexpr ncclSymkKernelMask kernelMask_Tma =
  1ull << ncclSymkKernelId_AllGather_TmaST | 1ull << ncclSymkKernelId_AllGather_TmaSTMC |
  1ull << ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST | 1ull << ncclSymkKernelId_ReduceScatter_TmaLD;

constexpr ncclSymkKernelMask kernelMask_DynamicSmem = kernelMask_Tma | kernelMask_Cft | kernelMask_A2AGeneric;

constexpr ncclSymkKernelMask kernelMask_Symk = (kernelMask_AG | kernelMask_AR | kernelMask_RS) & ~kernelMask_Genk;

ncclSymkKernelMask ncclSymkLLKernelMask() {
  return kernelMask_LL;
}
ncclSymkKernelMask ncclSymkDynamicSmemKernelMask() {
  return kernelMask_DynamicSmem;
}
ncclSymkKernelMask ncclSymkTmaKernelMask() {
  return kernelMask_Tma;
}

ncclSymkKernelMask ncclSymkGinKernelMask() {
  return kernelMask_GinOnly | kernelMask_A2A | kernelMask_A2AGeneric;
}

ncclSymkKernelMask ncclGenkKernelMask() {
  return kernelMask_Genk;
}

ncclSymkKernelMask ncclSymkCftKernelMask() {
  return kernelMask_Cft;
}

ncclSymkKernelMask ncclSymkAGKernelMask() {
  return kernelMask_AG;
}

ncclSymkKernelMask ncclSymkARKernelMask() {
  return kernelMask_AR;
}

ncclSymkKernelMask ncclSymkRSKernelMask() {
  return kernelMask_RS;
}

ncclSymkKernelMask ncclSymkNonGenkKernelMask() {
  return kernelMask_Symk;
}

int ncclSymkKernelMaxWarps(ncclSymkKernelId kernelId, int red, ncclDataType_t ty) {
  int kernelIndex = ncclSymkGetKernelIndex(kernelId, red, ty);
  int maxThreads = kernelIndex < 0 ? 0 : ncclSymkKernelMaxThreads[kernelIndex];
  if (maxThreads <= 0) maxThreads = ncclSymkMaxThreads;
  return std::max(1, maxThreads / WARP_SIZE);
}

// Return a device-specific grid limit at which every CTA of this exact kernel
// can be resident. Use the lower occupancy of the normal and instrumented
// variants because either may be selected after tuning.
static ncclResult_t ncclSymkKernelMaxResidentCtas(ncclSymkKernelId kernelId, int red, ncclDataType_t ty,
                                                  int* maxResidentCtas) {
  *maxResidentCtas = 1;
#if !defined(NCCL_OS_WINDOWS)
  int kernelIndex = ncclSymkGetKernelIndex(kernelId, red, ty);
  if (kernelIndex < 0 || ncclSymkKernelList[kernelIndex] == nullptr) return ncclSuccess;

  int threads = ncclSymkKernelMaxThreads[kernelIndex];
  if (threads <= 0) threads = ncclSymkMaxThreads;

  int blocksPerSmLimit = 0;
  void* variants[2] = {ncclSymkKernelList[kernelIndex], ncclSymkKernelListProfile[kernelIndex]};
  for (void* fn : variants) {
    if (fn == nullptr) continue;
    int blocksPerSm;
    CUDACHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, fn, threads, /*dynamicSMemSize=*/0));
    if (blocksPerSmLimit == 0 || blocksPerSm < blocksPerSmLimit) {
      blocksPerSmLimit = blocksPerSm;
    }
  }

  int cudaDev;
  int multiprocessorCount;
  CUDACHECK(cudaGetDevice(&cudaDev));
  CUDACHECK(cudaDeviceGetAttribute(&multiprocessorCount, cudaDevAttrMultiProcessorCount, cudaDev));
  *maxResidentCtas = std::max(1, std::min(ncclSymkMaxBlocks, blocksPerSmLimit * multiprocessorCount));
#endif
  return ncclSuccess;
}

// Host picker: true when nBytes is large enough for this kernel's TMA deep loop at nBlocks.
bool ncclSymkTmaDeepEligible(struct ncclComm* comm, ncclSymkKernelId k, size_t nBytes, int nBlocks) {
  int bytePerChunk = 0;
  int chunkMod = 0; // imodFast32 divisor on deep-loop chunk count (see src/device/symmetric/*.cuh)
  switch (k) {
  case ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST:
  case ncclSymkKernelId_ReduceScatter_TmaLD:
    bytePerChunk = ncclSymkDeepBytePerChunk;
    chunkMod = comm->nRanks * nBlocks;
    break;
  case ncclSymkKernelId_AllGather_TmaST:
    // Picker bar uses the 16 B-aligned deep tier; the 256 B TMA tier may still be skipped.
    bytePerChunk = ncclSymkBytePerChunk;
    chunkMod = nBlocks;
    break;
  case ncclSymkKernelId_AllGather_TmaSTMC:
    bytePerChunk = ncclSymkMultimemDeepBytePerChunk;
    chunkMod = 1;
    break;
  default:
    WARN("Unexpected kernel id %d in ncclSymkTmaDeepEligible", (int)k);
    return false;
  }
  if (bytePerChunk == 0 || chunkMod == 0) return false;
  return nBytes >= (size_t)bytePerChunk * (size_t)chunkMod;
}

static ncclSymkKernelMask kernelMask_coll(ncclFunc_t coll) {
  switch (coll) {
  case ncclFuncBroadcast:
    return kernelMask_Bcast;
  case ncclFuncReduce:
    return kernelMask_Reduce;
  case ncclFuncAlltoAll:
    return kernelMask_A2A | kernelMask_A2AGeneric;
  case ncclFuncAllGather:
    return kernelMask_AG;
  case ncclFuncAllReduce:
    return kernelMask_AR;
  case ncclFuncReduceScatter:
    return kernelMask_RS;
  default:
    return 0;
  }
}

NCCL_PARAM(SymGinKernelsEnable, "SYM_GIN_KERNELS_ENABLE", 1)
NCCL_PARAM(SymkLLScratchSize, "SYMK_LL_SCRATCH_SIZE", 256 << 10)
NCCL_PARAM(SymRsGinChunkSize, "SYM_RS_GIN_CHUNK_SIZE", -1)
NCCL_PARAM(SymGinBuffMaxSize, "SYM_GINBUFF_MAX_SIZE", 0)
NCCL_PARAM(SymAgGinChunkSize, "SYM_AG_GIN_CHUNK_SIZE", -1)
NCCL_PARAM(SymA2AGinChunkSize, "SYM_A2A_GIN_CHUNK_SIZE", -1)
NCCL_PARAM(SymA2APeersPerIssue, "SYM_A2A_PEERS_PER_ISSUE", 0)
NCCL_PARAM(SymTmaEnable, "SYM_TMA_ENABLE", 1)
#ifdef SYM_GENK
NCCL_PARAM(SymGenkEnable, "SYM_GENK_ENABLE", 1)
#else
NCCL_PARAM(SymGenkEnableRequested, "SYM_GENK_ENABLE", 0)
int64_t ncclParamSymGenkEnable() {
  static bool warned = false;
  if (!warned) {
    warned = true;
    if (ncclParamSymGenkEnableRequested() != 0) {
      ATTN("NCCL_SYM_GENK_ENABLE is set but NCCL was built without GENK kernels (SYM_GENK=0)");
    }
  }
  return 0;
}
#endif

static bool ncclSymGinKernelsEnabled(struct ncclComm* comm) {
  if (!ncclParamSymGinKernelsEnable()) return false;
  struct ncclGinState const& ginState = comm->ginState;
  for (int i = 0; i < ginState.numActiveBackends; i++) {
    if (ginState.backends[i].supportsStrongSignals) return true;
  }
  return false;
}

static bool ncclGenkGinAvailable(struct ncclComm* comm) {
#if !defined(NCCL_OS_WINDOWS)
  if (comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL) return false;

  struct ncclGinState const& ginState = comm->ginState;
  for (int i = 0; i < ginState.numActiveBackends; i++) {
    if (ginState.backends[i].ginType == NCCL_GIN_TYPE_PROXY) return true;
  }
#else
  (void)comm;
#endif
  return false;
}

// TODO: Remove NCCL_SYM_GENK_KERNELS_ENABLE and its parsing, down to ncclGenkUserMask, when GenK kernels are enabled
// by hardware support alone.
DEFINE_NCCL_PARAM(ncclParamSymGenkKernelsEnable, const char*, NCCL_SYM_GENK_KERNELS_ENABLE, nullptr,
                  NCCL_PARAM_FLAG_NONE, NCCL_PARAM_DEFAULT,
                  "Comma-separated GenK kernels to enable, replacing the defaults; a leading ^ enables all but "
                  "those listed. Accepts kernel names (e.g. AllReduce_Ring_Simple) and the groups ALL, NONE, RING, "
                  "TREE, LL, LL128, SIMPLE, AllReduce, ReduceScatter, AllGather, Broadcast, Reduce.");

// Names in NCCL_SYM_GENK_KERNELS_ENABLE that select several GenK kernels.
static const ncclOption<ncclSymkKernelMask> ncclGenkGroups[] = {
  {"ALL", kernelMask_Genk, nullptr},
  {"NONE", 0, nullptr},
  {"RING", kernelMask_GenkRing, nullptr},
  {"TREE", kernelMask_GenkTree, nullptr},
  {"LL", kernelMask_GenkLL, nullptr},
  {"LL128", kernelMask_GenkLL128, nullptr},
  {"SIMPLE", kernelMask_GenkSimple, nullptr},
  {"AllReduce", (kernelMask_AR & kernelMask_Genk), nullptr},
  {"ReduceScatter", (kernelMask_RS & kernelMask_Genk), nullptr},
  {"AllGather", (kernelMask_AG & kernelMask_Genk), nullptr},
  {"Broadcast", (kernelMask_Bcast & kernelMask_Genk), nullptr},
  {"Reduce", (kernelMask_Reduce & kernelMask_Genk), nullptr},
};
constexpr int ncclGenkGroupCount = sizeof(ncclGenkGroups) / sizeof(ncclGenkGroups[0]);

constexpr int ncclGenkFirstKernelId = ncclSymkKernelId_AllReduce_Ring_Simple;
constexpr int ncclGenkKernelIdCount = ncclSymkKernelId_Reduce_Ring_LL128 - ncclGenkFirstKernelId + 1;
static_assert(kernelMask_Genk == ((1ull << ncclGenkKernelIdCount) - 1) << ncclGenkFirstKernelId,
              "GenK kernel IDs must be contiguous");

// Every name NCCL_SYM_GENK_KERNELS_ENABLE accepts: each GenK kernel, then the groups.
static ncclOptionSet<ncclSymkKernelMask, ncclGenkKernelIdCount + ncclGenkGroupCount> ncclGenkKernelNames() {
  ncclOptionSet<ncclSymkKernelMask, ncclGenkKernelIdCount + ncclGenkGroupCount> names = {};
  for (int i = 0; i < ncclGenkKernelIdCount; i++) {
    int const id = ncclGenkFirstKernelId + i;
    names.options[i] = {ncclSymKernelStr[id], 1ull << id, nullptr};
  }
  for (int g = 0; g < ncclGenkGroupCount; g++) names.options[ncclGenkKernelIdCount + g] = ncclGenkGroups[g];
  return names;
}

// GenK kernels listed in NCCL_SYM_GENK_KERNELS_ENABLE. False if it is unset, empty or invalid.
static bool ncclGenkUserMask(ncclSymkKernelMask* mask) {
  const char* list = ncclParamSymGenkKernelsEnable();
  // An empty value counts as unset, as it does for NCCL_PARAM integers.
  bool set = list != nullptr && list[0] != '\0';
  if (set && ncclParamBitsetOf<ncclSymkKernelMask>(ncclGenkKernelNames()).resolve(list, *mask) != ncclSuccess) {
    ATTN("NCCL_SYM_GENK_KERNELS_ENABLE=%s has an unknown GenK kernel or group; ignoring it", list);
    set = false;
  }
  // A leading ^ sets every bit that was not named, including bits that are not GenK kernels.
  *mask &= kernelMask_Genk;
  return set;
}

// TODO: Remove when GenK kernels are enabled by hardware support alone.
ncclSymkKernelMask ncclGenkEnabledMask(struct ncclComm* comm) {
  ncclSymkKernelMask genkUserEnableMask = 0;
  return ncclGenkUserMask(&genkUserEnableMask) ? genkUserEnableMask :
         ncclDevrIsOneLsaTeam(comm)            ? kernelMask_GenkDefault :
                                                 kernelMask_GenkDefaultGin;
}

// True if the communicator can run GenK kernels. False when the hardware does not support GenK, when
// NCCL_SYM_GENK_ENABLE=0, or when NCCL was built without GenK.
static bool ncclGenkAvailable(struct ncclComm* comm) {
  if (ncclParamSymGenkEnable() == 0 || comm->minCompCap < 90) return false;
  if (comm->nNodes > 1 && (!ncclSymGinKernelsEnabled(comm) || !ncclGenkGinAvailable(comm))) return false;
  return true;
}

extern int64_t ncclParamSymCTAs();

bool ncclSymkTmaAvailable(struct ncclComm* comm) {
  // TMA requires up to (8KB data + 8B mbarrier + alignment) x 16 warps SMEM.
  // SMEM is partitioned across the 16 warps such that each warp gets ncclTmaShmemScratchWarpSize() bytes.
  if (comm->maxSharedMemOptin < ncclTmaShmemScratchWarpSize() * 16) {
    return false;
  }
  return comm->minCompCap >= 100 && ncclParamSymTmaEnable();
}

static bool ncclSymkAlltoAllKernelForced(struct ncclComm* comm, ncclSymkKernelId kernelId) {
  int tuningId = NCCL_TUNING_SYM_KERNEL_ID_OFFSET + (int)kernelId;
  int tuningFunc = ncclTuningFuncIndex(ncclFuncAlltoAll);
  return comm->tuningContext.forced[tuningFunc] && comm->tuningContext.enabled[tuningId][tuningFunc];
}

bool ncclSymkAlltoAllLLForced(struct ncclComm* comm) {
  return ncclSymkAlltoAllKernelForced(comm, ncclSymkKernelId_AlltoAll_LL);
}

bool ncclSymkAlltoAllGenericForced(struct ncclComm* comm) {
  return ncclSymkAlltoAllKernelForced(comm, ncclSymkKernelId_AlltoAll_Generic);
}

bool ncclSymkAlltoAllForced(struct ncclComm* comm) {
  return ncclSymkAlltoAllLLForced(comm) || ncclSymkAlltoAllGenericForced(comm);
}

// The NVLink domain of AlltoAll_Generic is the CFT team: the ranks that it reaches without the network.
static int ncclSymkA2ADomainSize(struct ncclComm* comm) {
  return (int)ncclTeamCft(comm).nRanks;
}

// Resolves, once, whether AlltoAll_Generic can run on this communicator, and with which path: NVLink when the CFT team is
// the whole communicator, else hierarchical (NVLink inside the domain, GIN across), which needs NCCL_SYM_GIN_KERNELS_ENABLE
// and equal contiguous domains. The CFT team must be made of whole LSA teams, since the kernel orders the peers by LSA team
// (NCCL_CFT_TEAM_HIER_LSA). When the kernel is forced and cannot run, the reason is logged and every call fails.
static bool ncclSymkA2AComputeMode(struct ncclComm* comm, bool* hierarchicalOut) {
#if defined(NCCL_OS_WINDOWS)
  (void)comm, (void)hierarchicalOut;
  return false;
#else
  bool const forced = ncclSymkAlltoAllGenericForced(comm);
  int const nRanks = comm->nRanks;
  if (comm->gpuCftSupport < 13030 || comm->minCompCap < 100) {
    if (forced) {
      WARN("NCCL_SYM_KERNEL=AlltoAll_Generic needs CFT (CUDA 13.3 and an sm_100 or later device, not disabled by "
           "NCCL_CFT_ENABLE=0): CFT support %d, compute capability %d",
           comm->gpuCftSupport, comm->minCompCap);
    }
    return false;
  }
  int const domain = ncclSymkA2ADomainSize(comm);
  int const lsaRanks = (int)ncclTeamLsa(comm).nRanks;
  // A domain of one rank is the GIN-only case: hierarchical with nothing to do over NVLink. Since the CFT team must be whole
  // LSA teams, it only arises when the LSA teams also have one rank. It needs a network to talk to, so a single-rank
  // communicator is still rejected.
  if (nRanks <= 1 || domain % lsaRanks != 0) {
    if (forced) {
      WARN(
        "NCCL_SYM_KERNEL=AlltoAll_Generic needs at least 2 ranks and a CFT team of whole LSA teams, got %d ranks with "
        "a CFT team of %d and LSA teams of %d",
        nRanks, domain, lsaRanks);
    }
    return false;
  }
  bool const hierarchical = domain < nRanks;
  if (hierarchical && (!ncclSymGinKernelsEnabled(comm) || nRanks % domain != 0)) {
    if (forced) {
      WARN(
        "NCCL_SYM_KERNEL=AlltoAll_Generic across %d NVLink domains of %d ranks needs NCCL_SYM_GIN_KERNELS_ENABLE=1 and "
        "equal domains",
        nRanks / domain, domain);
    }
    return false;
  }
  *hierarchicalOut = hierarchical;
  return true;
#endif
}

bool ncclSymkA2AResolveMode(struct ncclComm* comm, bool* hierarchical) {
  struct ncclSymkState* symk = &comm->symkState;
  if (!symk->a2aModeResolved) {
    symk->a2aModeValid = ncclSymkA2AComputeMode(comm, &symk->a2aHierarchical);
    symk->a2aModeResolved = true;
    if (comm->rank == 0 && symk->a2aModeValid && ncclSymkAlltoAllGenericForced(comm)) {
      INFO(NCCL_INIT, "AlltoAll_Generic: %s", symk->a2aHierarchical ? "hierarchical (NVLink and GIN)" : "NVLink");
    }
  }
  if (!symk->a2aModeValid) return false;
  *hierarchical = symk->a2aHierarchical;
  return true;
}

ncclSymkA2AVariant ncclSymkA2AGenericVariant(struct ncclComm* comm) {
  bool hierarchical = false;
  if (!ncclSymkA2AResolveMode(comm, &hierarchical)) return ncclSymkA2AVariant_Nvl;
  return hierarchical ? ncclSymkA2AVariant_HierNvlGin : ncclSymkA2AVariant_Nvl;
}

int ncclSymkGetKernelIndex(struct ncclComm* comm, ncclSymkKernelId kernelId, int red, ncclDataType_t ty) {
  int variant = 0;
  if (kernelId == ncclSymkKernelId_AlltoAll_Generic) variant = (int)ncclSymkA2AGenericVariant(comm);
  return ncclSymkGetKernelIndex(kernelId, red, ty, variant);
}

static size_t ncclSymkAlltoAllLLScratchBudget() {
  int64_t param = ncclParamSymkLLScratchSize();
  if (param <= (int64_t)sizeof(ncclSymkAlltoAllLLScratchState)) return 0;
  size_t budget = std::min<size_t>((size_t)param, UINT32_MAX);
  return budget & ~(ncclSymkAlltoAllLLScratchAlignment - 1);
}

static size_t ncclSymkAlltoAllLLProvisionBytes(struct ncclComm* comm) {
  if (comm->symkState.initialized) return comm->symkState.alltoAllLLProvisionBytes;
  if (!ncclSymkAlltoAllLLForced(comm)) return 0;
  size_t scratchBudget = ncclSymkAlltoAllLLScratchBudget();
  if (scratchBudget <= sizeof(ncclSymkAlltoAllLLScratchState)) return 0;
  if (comm->nRanks <= 1) return ncclSymkAlltoAllLLMaxPayloadBytes;

  // Derive a topology-independent provision from four all-peer plane capacities.
  // Initialization compacts the actual GIN send planes after this limit is known.
  size_t planeBytes = ncclSymkAlltoAllLLPlaneCapacityForBudget(scratchBudget);
  size_t linesPerPeer = planeBytes / ncclSymkAlltoAllLLWireBytesPerLine / (comm->nRanks - 1);
  size_t scratchLimit = linesPerPeer * ncclSymkAlltoAllLLPayloadBytesPerLine;
  return std::min(ncclSymkAlltoAllLLMaxPayloadBytes, scratchLimit);
}

static ncclSymkKernelMask ncclSymkCftMask(struct ncclComm* comm) {
#if CUDART_VERSION >= 13030
  if (comm->minCompCap < 100 || comm->gpuCftSupport == 0 || !ncclParamSymTmaEnable()) return 0;
  ncclTeam ucTeam = ncclTeamCft(comm);
  ncclTeam mcTeam = ncclTeamCftMultimem(comm);
  if (ucTeam.nRanks <= 1 || ucTeam.nRanks != comm->nRanks || mcTeam.nRanks == 0 || ucTeam.nRanks % mcTeam.nRanks != 0 ||
      (mcTeam.nRanks > 1 && (!comm->gpuCftMulticastSupport || !comm->nvlsSupport)) ||
      (mcTeam.nRanks > 1 && ucTeam.nRanks > mcTeam.nRanks && !comm->gpuCftCountedSupport))
    return 0;
  int kernelIndex = ncclSymkGetKernelIndex(ncclSymkKernelId_AllGather_RailA2A_Cft, ncclDevSum, ncclInt8);
  if (ncclSymkKernelList[kernelIndex] == nullptr ||
      ncclSymkKernelMaxDynamicSmem[kernelIndex] < ncclSymkAllGatherCftHierSmemBytes)
    return 0;
  return kernelMask_Cft;
#else
  return 0;
#endif
}

size_t ncclSymkGinChunkBytes(ncclFunc_t func, bool* forced) {
  if (forced != nullptr) *forced = false;
  int64_t param;
  size_t defaultChunkBytes;
  switch (func) {
  case ncclFuncAllGather:
    param = ncclParamSymAgGinChunkSize();
    defaultChunkBytes = ncclSymkAllGather_RailRing_ChunkSize;
    break;
  case ncclFuncReduceScatter:
    param = ncclParamSymRsGinChunkSize();
    defaultChunkBytes = 128 << 10;
    break;
  default:
    return 0;
  }
  if (forced != nullptr) *forced = param > 0;
  size_t chunkBytes = param > 0 ? (size_t)param : defaultChunkBytes;
  chunkBytes = std::max(size_t(128), std::min(chunkBytes, size_t(1) << 30));
  return pow2Down(chunkBytes);
}

// NCCL_SYM_A2A_GIN_CHUNK_SIZE: the most bytes of one GIN message per rail peer of hier (one chunk of each of the D slices of
// the domain), also the unit of work per CTA when NCCL_SYM_CTAS is unset (gin.cc). Unset: 256 KiB. 0: no cap beyond half
// the rail GIN outbox.
static constexpr size_t ncclSymkA2AGinDefaultChunkBytes = 256 << 10;
size_t ncclSymkA2AGinChunkBytes() {
  int64_t param = ncclParamSymA2AGinChunkSize();
  if (param < 0) param = (int64_t)ncclSymkA2AGinDefaultChunkBytes;
  if (param == 0) return 0;
  size_t bytes = std::max(size_t(128), std::min((size_t)param, size_t(1) << 30));
  return pow2Down(bytes);
}

// NCCL_SYM_A2A_PEERS_PER_ISSUE: slots of the shared memory, one chunk per peer, loaded and written out per
// round. 0 (default): chosen per call from the CTA's slice (ncclSymkA2AChoosePeers); else clamped to
// [1, ncclSymkA2AMaxPeersPerIssue].
uint32_t ncclSymkA2APeersPerIssue() {
  int64_t param = ncclParamSymA2APeersPerIssue();
  if (param < 1) return 0;
  return (uint32_t)std::min<int64_t>(param, ncclSymkA2AMaxPeersPerIssue);
}

static uint32_t ncclSymkRsGinAccumBytesPerBlock() {
  return (uint32_t)alignUp(2 * ncclSymkGinChunkBytes(ncclFuncReduceScatter, nullptr), 128);
}

static void getRequirements_gin(struct ncclComm* comm, int* out_nBlocks, size_t* out_bufSize) {
  *out_nBlocks = 0;
  *out_bufSize = 0;
  for (int ldmc = 0; ldmc <= 1; ldmc++) {
    double lsaBw = ncclTuningGetLsaBw(comm);
    double ginBw = ncclTuningGetGinBw(comm);
    double ginLat = ncclTuningGetGinLat(comm);
    double smLat = ncclTuningGetSmLatReduceScatterRailA2A(comm, ldmc);
    double smMul, lsaMul, ginMul;
    ncclTuningGetBusMulReduceScatterRailA2A(comm, ldmc, &smMul, &lsaMul, &ginMul);
    // GIN could be throttled by LSA work
    double ginBwRenorm = std::min(lsaBw / lsaMul, ginBw / ginMul) * ginMul;
    size_t bufSize = ginBwRenorm * (ginLat + smLat);
    if (ncclParamSymGinBuffMaxSize() > 0) {
      // NCCL_SYM_GINBUFF_MAX_SIZE caps the staging estimate in bytes. It is rounded up to a power of two
      // per block below and kept at or above two chunks so the kernel's pipeline depth holds.
      size_t maxBufSize = std::max((size_t)ncclParamSymGinBuffMaxSize(), (size_t)ncclSymkRsGinAccumBytesPerBlock());
      bufSize = std::min(bufSize, maxBufSize);
      if (comm->rank == 0 && pow2Up(bufSize) > (size_t)ncclParamSymGinBuffMaxSize())
        ATTN("NCCL_SYM_GINBUFF_MAX_SIZE=%ld: rounded to the next higher power of 2, %zu bytes per block",
             (long)ncclParamSymGinBuffMaxSize(), pow2Up(bufSize));
    }
    int nBlocks = ncclTuningCalcSatBlocksReduceScatterRailA2A(comm, ldmc);
    if (comm->rank == 0) {
      double minLsaGinEffBw = std::min(lsaBw / lsaMul, ginBw / ginMul);
      INFO(NCCL_TUNING, "ReduceScatter_RailA2A_Lsa%s : satblocks=%d bufsize=%d effbw=%g", ldmc ? "LDMC" : "LD", nBlocks,
           (int)bufSize, minLsaGinEffBw * smMul);
    }
    *out_nBlocks = std::max(*out_nBlocks, nBlocks);
    *out_bufSize = std::max(*out_bufSize, bufSize);
  }
}

ncclResult_t ncclSymkInitOnce(struct ncclComm* comm) {
  // ncclTeamLsa() below calls this internally but drops the error code so we do it here.
  NCCLCHECK(ncclDevrInitOnce(comm));

  struct ncclSymkState* symk = &comm->symkState;
  if (!symk->initialized) {
    bool alltoAllLLForced = ncclSymkAlltoAllLLForced(comm);
    if (alltoAllLLForced) {
      NCCLCHECK(ncclSymkKernelMaxResidentCtas(ncclSymkKernelId_AlltoAll_LL, /*red=*/0, ncclUint8,
                                              &symk->alltoAllLLMaxResidentCtas));
    }

    struct ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    int lsaRanks = ncclTeamLsa(comm).nRanks;

    // Disable LSA multicast for cross-clique since NVLS isn't available across cliques.
    symk->hasLsaMultimem = ncclNvlsSymmetricMultimemEnabled(comm) && lsaRanks > 2 && !comm->p2pCrossClique;
    reqs.lsaMultimem = symk->hasLsaMultimem;
    reqs.lsaBarrierCount = ncclSymkMaxBlocks;
    ncclSymkKernelMask cftMask = ncclSymkCftMask(comm);
    if (cftMask != 0) {
      reqs.cftCaps |= NCCL_CFT;
      if (ncclTeamCftMultimem(comm).nRanks > 1) reqs.cftCaps |= NCCL_CFT_MULTIMEM;
      reqs.cftBarrierCount = ncclSymkMaxBlocks;
    }
    reqs.ginStrongSignalsRequired = false;
    reqs.ginVaSignalsRequired = false;

    // Preserve the existing LSA LL resource used by AllGather and
    // ReduceScatter. AlltoAll_LL uses the separate scratch resource below.
    struct ncclDevResourceRequirements lla2aReq;
    ncclLLA2ACreateRequirement(ncclSymkMaxBlocks,
                               ncclLLA2ACalcSlots(lsaRanks * ncclSymkMaxThreads, ncclSymkLLMaxEltSize),
                               &symk->kcomm.lsaLLA2A, &lla2aReq);
    lla2aReq.next = reqs.resourceRequirementsList;
    reqs.resourceRequirementsList = &lla2aReq;

    size_t alltoAllLLScratchBudget = alltoAllLLForced ? ncclSymkAlltoAllLLScratchBudget() : 0;
    symk->alltoAllLLProvisionBytes = (uint32_t)ncclSymkAlltoAllLLProvisionBytes(comm);
    size_t alltoAllLLReceivePlaneBytes =
      ncclSymkAlltoAllLLRequiredReceivePlaneBytes(comm->nRanks, symk->alltoAllLLProvisionBytes);
    size_t alltoAllLLSendPlaneBytes =
      ncclSymkAlltoAllLLRequiredSendPlaneBytes(comm->nRanks, lsaRanks, symk->alltoAllLLProvisionBytes);
    symk->kcomm.alltoAllLLScratch.receivePlaneBytes = (uint32_t)alltoAllLLReceivePlaneBytes;
    symk->kcomm.alltoAllLLScratch.sendPlaneBytes = (uint32_t)alltoAllLLSendPlaneBytes;

    if (comm->rank == 0 && alltoAllLLForced && symk->alltoAllLLProvisionBytes < ncclSymkAlltoAllLLMaxPayloadBytes) {
      INFO(NCCL_INIT,
           "AlltoAll_LL: NCCL_SYMK_LL_SCRATCH_SIZE=%zu supports %u bytes per peer at %d ranks; "
           "increase it to at least %zu bytes to support the %zu-byte kernel maximum",
           alltoAllLLScratchBudget, symk->alltoAllLLProvisionBytes, comm->nRanks,
           ncclSymkAlltoAllLLRequiredScratchBudgetBytes(comm->nRanks, ncclSymkAlltoAllLLMaxPayloadBytes),
           ncclSymkAlltoAllLLMaxPayloadBytes);
    }

    struct ncclDevResourceRequirements alltoAllLLScratchReq = {};
    if (symk->alltoAllLLProvisionBytes != 0) {
      alltoAllLLScratchReq.bufferSize =
        ncclSymkAlltoAllLLRequiredScratchBytes(comm->nRanks, lsaRanks, symk->alltoAllLLProvisionBytes);
      alltoAllLLScratchReq.bufferAlign = ncclSymkAlltoAllLLScratchAlignment;
      alltoAllLLScratchReq.outBufferHandle = &symk->kcomm.alltoAllLLScratch.bufHandle;
      alltoAllLLScratchReq.next = reqs.resourceRequirementsList;
      reqs.resourceRequirementsList = &alltoAllLLScratchReq;
    }

    struct ncclDevResourceRequirements ginInboxRailReq = {};
    struct ncclDevResourceRequirements ginOutboxReq = {};
    struct ncclDevResourceRequirements rsGinAccumReq = {};
    struct ncclDevResourceRequirements railSignalReq = {};
    bool needRailGinProvisioned = false; // The rail inbox/outbox and maxGinInboxBlocks below were set up.
    if (ncclSymGinKernelsEnabled(comm) && lsaRanks < comm->nRanks) {
      ncclSymkKernelMask enabledGinKernels = kernelMask_GinOnly | kernelMask_A2A;
      bool needAlltoAllGin = (enabledGinKernels & kernelMask_A2A) != 0 &&
                             comm->globalGinSupport == NCCL_GIN_CONNECTION_FULL && symk->alltoAllLLProvisionBytes != 0;
      bool needRailGin = (enabledGinKernels & ~kernelMask_A2A) != 0;

      // AlltoAll LL reuses this devComm's FULL GIN contexts and the unified
      // signal-free scratch resource created above. Rail inbox state remains
      // separate because it carries credits and signals that AlltoAll does not use.

      needRailGinProvisioned = needRailGin;
      if (needRailGin) {
        int maxBlocks;
        size_t bufSize;
        getRequirements_gin(comm, &maxBlocks, &bufSize);

        maxBlocks = std::max(maxBlocks, comm->config.minCTAs);
        maxBlocks = std::min(maxBlocks, comm->config.maxCTAs);
        if (ncclParamSymCTAs() >= 1) maxBlocks = ncclParamSymCTAs();
        maxBlocks = std::min(maxBlocks, ncclSymkMaxBlocks);
        symk->maxGinInboxBlocks = maxBlocks;
        symk->kcomm.rsGinAccumBytesPerBlock = ncclSymkRsGinAccumBytesPerBlock();

        rsGinAccumReq.bufferSize = (size_t)maxBlocks * symk->kcomm.rsGinAccumBytesPerBlock;
        rsGinAccumReq.bufferAlign = 128;
        rsGinAccumReq.outBufferHandle = &symk->kcomm.rsGinAccumBuf;
        rsGinAccumReq.next = reqs.resourceRequirementsList;
        reqs.resourceRequirementsList = &rsGinAccumReq;

        ncclGinInboxA2ACreateRequirement(ncclTeamRail(comm), maxBlocks, log2Up(bufSize), &symk->kcomm.ginInboxRail,
                                         &ginInboxRailReq);
        ginInboxRailReq.next = reqs.resourceRequirementsList;
        reqs.resourceRequirementsList = &ginInboxRailReq;

        ncclGinOutboxCreateRequirement(maxBlocks, log2Up(bufSize), &symk->kcomm.ginOutbox, &ginOutboxReq);
        ginOutboxReq.next = reqs.resourceRequirementsList;
        reqs.resourceRequirementsList = &ginOutboxReq;

        uint32_t railSignalCount = ncclTeamRail(comm).nRanks * ncclSymkMaxBlocks;
        railSignalReq.bufferSize = 0;
        railSignalReq.bufferAlign = 0;
        railSignalReq.outBufferHandle = nullptr;
        railSignalReq.ginSignalCount = railSignalCount;
        railSignalReq.outGinSignalStart = &symk->kcomm.ginSyncHandle.railSignals;
        railSignalReq.next = reqs.resourceRequirementsList;
        reqs.resourceRequirementsList = &railSignalReq;

        reqs.barrierCount = ncclSymkMaxBlocks;
      }

      // AlltoAll_LL only enters its world barrier while clearing receive
      // scratch at LL-flag rollover, so one hybrid barrier slot is sufficient.
      if (needAlltoAllGin) reqs.barrierCount = std::max(reqs.barrierCount, 1);

      if (needAlltoAllGin || needRailGin) {
        reqs.ginConnectionType = needAlltoAllGin ? NCCL_GIN_CONNECTION_FULL : NCCL_GIN_CONNECTION_RAIL;
        reqs.ginStrongSignalsRequired = needAlltoAllGin || needRailGin;
        reqs.ginVaSignalsRequired = needRailGin;
      }
    }

    // AlltoAll_Generic resources, only when the kernel is forced: CFT endpoints and barrier. Hier allocates nothing of its own:
    // it stages in the rail outbox, counts the arriving puts on the rail signals and syncs on the rail barrier, all provisioned
    // above (hier needs NCCL_SYM_GIN_KERNELS_ENABLE=1, see ncclSymkA2AComputeMode). Nothing here asks for FULL GIN connectivity.
    bool a2aHierarchical = false;
    if (ncclSymkAlltoAllGenericForced(comm) && ncclSymkA2AResolveMode(comm, &a2aHierarchical)) {
      reqs.cftCaps |= NCCL_CFT;
      reqs.cftBarrierCount = ncclSymkMaxBlocks;
      if (a2aHierarchical && !needRailGinProvisioned) {
        WARN(
          "AlltoAll_Generic: the hierarchical path needs the rail GIN outbox and signals, which were not provisioned");
        return ncclInternalError;
      }
    }

    // AlltoAll_Generic puts from every CTA: one GIN context per CTA (CTA sharing mode) instead of the default hint of 4.
    if (ncclSymkAlltoAllGenericForced(comm)) {
      // Upper bound on the CTAs any call can use: the comm min/max CTA config, then the NCCL_SYM_CTAS override (same order as
      // the rail GIN sizing above). A per-call config is itself clamped to the comm's maxCTAs, so this covers it.
      int ctas = ncclSymkMaxBlocks;
      ctas = std::max(ctas, comm->config.minCTAs);
      ctas = std::min(ctas, comm->config.maxCTAs);
      if (ncclParamSymCTAs() >= 1) ctas = (int)ncclParamSymCTAs();
      ctas = std::min(ctas, ncclSymkMaxBlocks);
      reqs.ginContextCount = std::max(reqs.ginContextCount, ctas);
      if (comm->rank == 0) INFO(NCCL_INIT, "AlltoAll_Generic: %d GIN contexts requested", reqs.ginContextCount);
    }

    symk->kcomm.a2aGinChunkBytes = (uint32_t)ncclSymkA2AGinChunkBytes();
    symk->kcomm.a2aPeersPerIssue = ncclSymkA2APeersPerIssue();
    if (comm->rank == 0 && symk->kcomm.a2aGinChunkBytes != 0 && ncclSymkAlltoAllGenericForced(comm)) {
      INFO(NCCL_INIT, "AlltoAll_Generic: NCCL_SYM_A2A_GIN_CHUNK_SIZE=%u, at most that many bytes per GIN message",
           symk->kcomm.a2aGinChunkBytes);
    }
    NCCLCHECK(ncclDevrCommCreateInternal(comm, &reqs, &symk->kcomm.devComm, /*isInternal=*/true,
                                         /*deviceCodeVersion=*/NCCL_VERSION_CODE));
    symk->kcomm.workStarted = comm->profiler.symWorkStarted;
    symk->kcomm.workCompleted = comm->profiler.symWorkCompleted;
    symk->kcomm.workPhases = comm->profiler.symWorkPhases;
    symk->initialized = true;
  }
  return ncclSuccess;
}

ncclResult_t ncclSymkFinalize(struct ncclComm* comm) {
  struct ncclSymkState* symk = &comm->symkState;
  if (symk->genkInitialized) {
    NCCLCHECK(ncclDevCommDestroy(comm, &symk->genkComm.devComm));
    symk->genkInitialized = false;
  }
  if (symk->initialized) {
    NCCLCHECK(ncclDevCommDestroy(comm, &symk->kcomm.devComm));
  }
  return ncclSuccess;
}

static bool ncclGenkReduceImplemented(int /*ncclDevRedOp_t*/ red) {
  return red == ncclDevSum || red == ncclDevProd || red == ncclDevMinMax;
}

static bool ncclSymkOtherReduceImplemented(int /*ncclDevRedOp_t*/ red, ncclDataType_t ty, ncclFunc_t coll) {
  bool isFloat;
  switch (ty) {
  case ncclFloat64:
  case ncclFloat32:
  case ncclFloat16:
  case ncclBfloat16:
  case ncclFloat8e4m3:
  case ncclFloat8e5m2:
    isFloat = true;
    break;
  default:
    isFloat = false;
    break;
  }
  if (coll == ncclFuncReduceScatter) {
    return (red == ncclDevSum || red == ncclDevSumPostDiv) && isFloat && ty != ncclFloat64;
  }
  return (red == ncclDevSum) && isFloat && ty != ncclFloat64;
}

static bool ncclSymkImplemented(ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty) {
  switch (coll) {
  case ncclFuncAlltoAll:
#if defined(NCCL_OS_WINDOWS)
    // generate.py excludes this GIN-capable kernel from the Windows table.
    return false;
#else
    return true;
#endif
  case ncclFuncBroadcast:
  case ncclFuncAllGather:
    return true;
  case ncclFuncReduce:
  case ncclFuncAllReduce:
  case ncclFuncReduceScatter:
    return ncclGenkReduceImplemented(red) || ncclSymkOtherReduceImplemented(red, ty, coll);
  default:
    return false;
  }
}

// AlltoAll_Generic: CFT moves whole 16-byte units, so it needs 16-byte aligned window offsets (the input offset, and the
// output via the relative offset) and per-peer bytes (nElts is the count per peer).
static bool ncclSymkA2AGenericAvailable(struct ncclComm* comm, ncclFunc_t coll, size_t nElts, bool symAligned16B,
                                        bool symInputAligned16B) {
#if defined(NCCL_OS_WINDOWS)
  return false;
#else
  if (coll != ncclFuncAlltoAll) return false;
  if (!comm->symkState.initialized || nElts == 0) return false;
  bool hierarchical;
  if (!ncclSymkA2AResolveMode(comm, &hierarchical)) return false;
  return symAligned16B && symInputAligned16B && nElts % 16 == 0;
#endif
}

ncclSymkKernelMask ncclSymkMask(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                                size_t nElts, bool symAligned16B, bool symInputAligned16B) {
  ncclSymkKernelMask kmask = kernelMask_coll(coll);
  ncclSymkKernelMask const genericMask =
    ncclSymkA2AGenericAvailable(comm, coll, nElts, symAligned16B, symInputAligned16B) ? kernelMask_A2AGeneric : 0;
  kmask &= ~kernelMask_A2AGeneric;

  bool const isReduction = coll == ncclFuncReduce || coll == ncclFuncAllReduce || coll == ncclFuncReduceScatter;
  if (isReduction) {
    if (!ncclGenkReduceImplemented(red)) kmask &= ~kernelMask_GenkReduce;
    if (!ncclSymkOtherReduceImplemented(red, ty, coll)) kmask &= kernelMask_GenkReduce;
  }

  bool hasSTMC = comm->symkState.hasLsaMultimem;
  bool hasLDMC = false;
  if (comm->symkState.hasLsaMultimem) {
    switch (ty) {
    case ncclInt32:
    case ncclUint32:
    case ncclInt64:
    case ncclUint64:
    case ncclFloat16:
    case ncclBfloat16:
      hasLDMC = red == ncclDevSum || red == ncclDevMinMax || red == ncclDevSumPostDiv;
      break;
    case ncclFloat8e4m3:
    case ncclFloat8e5m2:
      hasLDMC = red == ncclDevSum || red == ncclDevMinMax || red == ncclDevSumPostDiv;
      hasLDMC &= comm->compCap >= 100;
      break;
    case ncclFloat:
    case ncclDouble:
      hasLDMC = red == ncclDevSum || red == ncclDevSumPostDiv;
      break;
    default:
      break;
    }
  }
  if (!hasSTMC) kmask &= ~kernelMask_STMC;
  if (!hasLDMC) kmask &= ~kernelMask_LDMC;

  size_t rawBytes = nElts * ncclTypeSize(ty);
  size_t nBytes = coll == ncclFuncAlltoAll ? rawBytes : alignUp(rawBytes, NCCL_SYM_KERNEL_CELL_SIZE);
  size_t nBusBytes =
    (coll == ncclFuncAllGather || coll == ncclFuncReduceScatter || coll == ncclFuncAlltoAll ? comm->nRanks : 1) *
    nBytes;
  // LL kernels use 32-bit ints to track element counts and indices.
  if (nBusBytes >= (size_t(2) << 30)) kmask &= ~kernelMask_LL;
  // Any kernel might use 32-bit int to track unrolled loop chunks (which are going
  // to be at least 32 bytes per chunk)
  if (nBusBytes >= 32 * (size_t(2) << 30)) kmask = 0;

  if (!ncclSymkTmaAvailable(comm)) kmask &= ~kernelMask_Tma;
  if (!symAligned16B) kmask &= ~kernelMask_Tma;
  if (kmask & kernelMask_Cft) kmask &= ~kernelMask_Cft | ncclSymkCftMask(comm);

  // CFT uses its own teams; other specialized kernels require direct NVLink.
  if (!comm->isAllDirectNvlink) kmask &= kernelMask_Genk | kernelMask_Cft;
  if (!ncclGenkAvailable(comm)) kmask &= ~kernelMask_Genk;

  bool const hasGin = ncclSymGinKernelsEnabled(comm);
  bool const hasMultipleLsaTeams = comm->devrState.lsaTeamSize < comm->nRanks;
  if (hasMultipleLsaTeams) {
    kmask &= kernelMask_GinCapable | kernelMask_A2A | kernelMask_Cft;
    if (!hasGin) kmask &= ~(kernelMask_GinOnly | kernelMask_A2A);
    if (comm->globalGinSupport != NCCL_GIN_CONNECTION_FULL) kmask &= ~kernelMask_A2A;
  } else {
    kmask &= ~kernelMask_GinOnly;
  }
  // Remove AlltoAll from kmask when it is unsupported.
  if (!comm->symkState.initialized || comm->p2pCrossClique || nBytes == 0 ||
      nBytes > comm->symkState.alltoAllLLProvisionBytes) {
    kmask &= ~kernelMask_A2A;
  }

  // Remove generated symmetric kernels whose device implementation is not
  // available for this build's fatbin on the current architecture.
  for (int kernelId = 0; kernelId < ncclSymkKernelId_Count; kernelId++) {
    ncclSymkKernelMask bit = 1ull << kernelId;
    if (!(kmask & bit) || (kernelMask_Genk & bit)) continue;
    int kernelIndex = ncclSymkGetKernelIndex((ncclSymkKernelId)kernelId, red, ty);
    if (kernelIndex < 0 || !ncclSymkKernelAvailable(kernelIndex, comm->cudaArch)) kmask &= ~bit;
  }
  return kmask | genericMask;
}

bool ncclSymkAvailable(struct ncclComm* comm, ncclFunc_t coll, int /*ncclDevRedOp_t*/ red, ncclDataType_t ty,
                       size_t nElts, bool symAligned16B, bool symInputAligned16B, ncclSymkKernelMask* kernelMask) {
  ncclSymkKernelMask kmask = 0;
  if (comm->symmetricSupport && ncclSymkImplemented(coll, red, ty)) {
    kmask = ncclSymkMask(comm, coll, red, ty, nElts, symAligned16B, symInputAligned16B);
  }
  if (kernelMask != nullptr) *kernelMask = kmask;
  return kmask != 0;
}

const char* ncclSymkKernelIdToString(int kernelId) {
  if (kernelId < 0 || kernelId >= ncclSymkKernelId_Count) {
    return "Unknown";
  }
  return ncclSymKernelStr[kernelId];
}

int ncclSymkMaxChunkElts(struct ncclComm* comm, ncclSymkKernelId kernelId, int /*ncclDevRedOp_t*/ red,
                         ncclDataType_t ty) {
  bool isReduce = 1 & ((kernelMask_Reduce | kernelMask_AR | kernelMask_RS) >> (int)kernelId);
  int eltSize = ncclTypeSize(ty);
  int accMult = !isReduce ? 1 : eltSize < 4 ? 2 : 1;
  bool isGenk = 1 & (kernelMask_Genk >> (int)kernelId);
  int kernelIndex =
    isGenk ? ncclGenkGetKernelIndex(kernelId, red, ty) : ncclSymkGetKernelIndex(comm, kernelId, red, ty);
  if (kernelIndex < 0) return 0;
  int maxDynamicSmem = isGenk ? ncclGenkKernelMaxDynamicSmem[kernelIndex] : ncclSymkKernelMaxDynamicSmem[kernelIndex];
  return maxDynamicSmem / (eltSize * accMult);
}

/* this function fills in the devWork except nextWorkOffset */
ncclResult_t ncclSymkMakeDevWork(struct ncclComm* comm, struct ncclTaskColl* task, struct ncclSymkDevWork* outDevWork) {
  outDevWork->rootRank = task->root;
  outDevWork->redOpArg = task->opDev.scalarArg;
  outDevWork->nElts = task->count;
  outDevWork->chunkSizeBytes = task->chunkSizeBytes;
  outDevWork->inputWin = task->sendWin ? task->sendWin->vidmem : nullptr;
  outDevWork->inputOff =
    task->sendWin ? (uint8_t*)task->sendbuff - (uint8_t*)task->sendWin->userPtr : (size_t)task->sendbuff;
  outDevWork->outputWin = task->recvWin ? task->recvWin->vidmem : nullptr;
  outDevWork->outputOff =
    task->recvWin ? (uint8_t*)task->recvbuff - (uint8_t*)task->recvWin->userPtr : (size_t)task->recvbuff;
  outDevWork->sChannelId = 0xffff;
  outDevWork->nChannels = 0;
  return ncclSuccess;
}

ncclResult_t ncclGetSymRegType(struct ncclDevrWindow* sendWin, struct ncclDevrWindow* recvWin,
                               ncclSymRegType_t* winRegType) {
  bool isSendSymmReg = false;
  bool isRecvSymmReg = false;
  if (sendWin && (sendWin->winFlags & NCCL_WIN_COLL_SYMMETRIC)) isSendSymmReg = true;
  if (recvWin && (recvWin->winFlags & NCCL_WIN_COLL_SYMMETRIC)) isRecvSymmReg = true;
  // determine the registration type
  if (!isSendSymmReg && !isRecvSymmReg) {
    *winRegType = ncclSymSendNonregRecvNonreg;
  } else if (isSendSymmReg && !isRecvSymmReg) {
    *winRegType = ncclSymSendRegRecvNonreg;
  } else if (!isSendSymmReg && isRecvSymmReg) {
    *winRegType = ncclSymSendNonregRecvReg;
  } else if (isSendSymmReg && isRecvSymmReg) {
    *winRegType = ncclSymSendRegRecvReg;
  }
  return ncclSuccess;
}
