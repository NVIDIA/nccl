/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/
#include "config/algorithm_registry.h"
#include "nccl_tuner.h"  // NCCL_ALGO_*, NCCL_PROTO_*, NCCL_NUM_PROTOCOLS
#include "sym_kernels.h" // ncclSymkKernelId_*
#include "tuning.h"      // NCCL_TUNING_SYM_KERNEL_ID_OFFSET
#include "os.h"          // strncasecmp (portable across Linux/Windows)
#include <cstring>       // strlen

#define ALGBIT(p) ncclTuningMask::bit(p)
#define F_AR (1u << ncclFuncAllReduce)
#define F_AG (1u << ncclFuncAllGather)
#define F_RS (1u << ncclFuncReduceScatter)
#define F_BC (1u << ncclFuncBroadcast)
#define F_RD (1u << ncclFuncReduce)
#define F_A2A (1u << ncclFuncAlltoAll)
#define F_ALL (F_AR | F_AG | F_RS | F_BC | F_RD) // RING: all general collectives

// Each row's mask bit IS its cost-model tuning id, so the mask lines up 1:1 with
// src/tuning/cost_model.cc modelMap[] (collMask mirrors modelMap[].enabled[func]):
//   general    -> bit (algo*NCCL_NUM_PROTOCOLS + proto), the [0,21) space
//   Symk       -> bit (NCCL_TUNING_SYM_KERNEL_ID_OFFSET + symKernelId), [21,39)
//   Genk       -> bit (NCCL_TUNING_SYM_KERNEL_ID_OFFSET + symKernelId), [39,57)
//   CE         -> bit (NCCL_TUNING_CE_METHOD_ID_OFFSET + ceMethodId)
//   Additional Symk kernels use bits 57 to 60 (AlltoAll_LL, AllGather_RailA2A_Cft, AlltoAll_RailDirect_Cft_Simple, AlltoAll_Flat_Cft_Simple).
// Commented rows are algo/proto combinations that do not exist today; they mark where a
// future kernel would slot into the tuning-id space.
// IMPORTANT: this table must be consistent with the modelMap in src/tuning/cost_model.cc
// clang-format off:  hand-aligned table
static constexpr struct ncclAlgRegEntry algRegistry[] = {
  // name / mask / collMask / algo / proto / symkKernelId
  {"TREE_LL",                ALGBIT(0),  F_AR,               NCCL_ALGO_TREE,           NCCL_PROTO_LL,     -1},
  {"TREE_LL128",             ALGBIT(1),  F_AR,               NCCL_ALGO_TREE,           NCCL_PROTO_LL128,  -1},
  {"TREE_SIMPLE",            ALGBIT(2),  F_AR,               NCCL_ALGO_TREE,           NCCL_PROTO_SIMPLE, -1},
  {"RING_LL",                ALGBIT(3),  F_ALL,              NCCL_ALGO_RING,           NCCL_PROTO_LL,     -1},
  {"RING_LL128",             ALGBIT(4),  F_ALL,              NCCL_ALGO_RING,           NCCL_PROTO_LL128,  -1},
  {"RING_SIMPLE",            ALGBIT(5),  F_ALL,              NCCL_ALGO_RING,           NCCL_PROTO_SIMPLE, -1},
  // ALGBIT(6)  COLLNET_DIRECT x LL     -- combo not implemented
  // ALGBIT(7)  COLLNET_DIRECT x LL128  -- combo not implemented
  {"COLLNET_DIRECT_SIMPLE",  ALGBIT(8),  F_AR | F_AG | F_RS, NCCL_ALGO_COLLNET_DIRECT, NCCL_PROTO_SIMPLE, -1},
  // ALGBIT(9)  COLLNET_CHAIN x LL      -- combo not implemented
  // ALGBIT(10) COLLNET_CHAIN x LL128   -- combo not implemented
  {"COLLNET_CHAIN_SIMPLE",   ALGBIT(11), F_AR,               NCCL_ALGO_COLLNET_CHAIN,  NCCL_PROTO_SIMPLE, -1},
  // ALGBIT(12) NVLS x LL      -- combo not implemented
  // ALGBIT(13) NVLS x LL128   -- combo not implemented
  {"NVLS_SIMPLE",            ALGBIT(14), F_AR | F_AG | F_RS, NCCL_ALGO_NVLS,           NCCL_PROTO_SIMPLE, -1},
  // ALGBIT(15) NVLS_TREE x LL     -- combo not implemented
  // ALGBIT(16) NVLS_TREE x LL128  -- combo not implemented
  {"NVLSTREE_SIMPLE",        ALGBIT(17), F_AR,               NCCL_ALGO_NVLS_TREE,      NCCL_PROTO_SIMPLE, -1},
  // ALGBIT(18) PAT x LL     -- combo not implemented
  // ALGBIT(19) PAT x LL128  -- combo not implemented
  {"PAT_SIMPLE",             ALGBIT(20), F_AG | F_RS,        NCCL_ALGO_PAT,            NCCL_PROTO_SIMPLE, -1},
  // Symmetric AllReduce kernels
  {"SYMK_AGxLL_R",           ALGBIT(21), F_AR, -1, -1, ncclSymkKernelId_AllReduce_AGxLL_R},
  {"SYMK_AGxLLMC_R",         ALGBIT(22), F_AR, -1, -1, ncclSymkKernelId_AllReduce_AGxLLMC_R},
  {"SYMK_RSxTmaLD_AGxTmaST", ALGBIT(23), F_AR, -1, -1, ncclSymkKernelId_AllReduce_RSxTmaLD_AGxTmaST},
  {"SYMK_RSxLD_AGxST",       ALGBIT(24), F_AR, -1, -1, ncclSymkKernelId_AllReduce_RSxLD_AGxST},
  {"SYMK_RSxLDMC_AGxSTMC",   ALGBIT(25), F_AR, -1, -1, ncclSymkKernelId_AllReduce_RSxLDMC_AGxSTMC},
  // Symmetric AllGather kernels
  {"SYMK_LL",                ALGBIT(26), F_AG, -1, -1, ncclSymkKernelId_AllGather_LL},
  {"SYMK_LLMC",              ALGBIT(27), F_AG, -1, -1, ncclSymkKernelId_AllGather_LLMC},
  {"SYMK_TmaST",             ALGBIT(28), F_AG, -1, -1, ncclSymkKernelId_AllGather_TmaST},
  {"SYMK_ST",                ALGBIT(29), F_AG, -1, -1, ncclSymkKernelId_AllGather_ST},
  {"SYMK_TmaSTMC",           ALGBIT(30), F_AG, -1, -1, ncclSymkKernelId_AllGather_TmaSTMC},
  {"SYMK_STMC",              ALGBIT(31), F_AG, -1, -1, ncclSymkKernelId_AllGather_STMC},
  {"SYMK_RailRing_LsaSTMC",  ALGBIT(32), F_AG, -1, -1, ncclSymkKernelId_AllGather_RailRing_LsaSTMC},
  // Symmetric ReduceScatter kernels
  {"SYMK_LL",                ALGBIT(33), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_LL},
  {"SYMK_TmaLD",             ALGBIT(34), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_TmaLD},
  {"SYMK_LD",                ALGBIT(35), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_LD},
  {"SYMK_LDMC",              ALGBIT(36), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_LDMC},
  {"SYMK_RailA2A_LsaLD",     ALGBIT(37), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLD},
  {"SYMK_RailA2A_LsaLDMC",   ALGBIT(38), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_RailA2A_LsaLDMC},
  // Genk shares the tuning-ID space; collMask disambiguates repeated selection names.
  {"GENK_RING_SIMPLE",       ALGBIT(39), F_AR, -1, -1, ncclSymkKernelId_AllReduce_Ring_Simple},
  {"GENK_TREE_SIMPLE",       ALGBIT(40), F_AR, -1, -1, ncclSymkKernelId_AllReduce_Tree_Simple},
  {"GENK_RING_SIMPLE",       ALGBIT(41), F_AG, -1, -1, ncclSymkKernelId_AllGather_Ring_Simple},
  {"GENK_RING_SIMPLE",       ALGBIT(42), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_Ring_Simple},
  {"GENK_RING_SIMPLE",       ALGBIT(43), F_BC, -1, -1, ncclSymkKernelId_Broadcast_Ring_Simple},
  {"GENK_RING_SIMPLE",       ALGBIT(44), F_RD, -1, -1, ncclSymkKernelId_Reduce_Ring_Simple},
  {"GENK_RING_LL",           ALGBIT(45), F_AR, -1, -1, ncclSymkKernelId_AllReduce_Ring_LL},
  {"GENK_TREE_LL",           ALGBIT(46), F_AR, -1, -1, ncclSymkKernelId_AllReduce_Tree_LL},
  {"GENK_RING_LL",           ALGBIT(47), F_AG, -1, -1, ncclSymkKernelId_AllGather_Ring_LL},
  {"GENK_RING_LL",           ALGBIT(48), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_Ring_LL},
  {"GENK_RING_LL",           ALGBIT(49), F_BC, -1, -1, ncclSymkKernelId_Broadcast_Ring_LL},
  {"GENK_RING_LL",           ALGBIT(50), F_RD, -1, -1, ncclSymkKernelId_Reduce_Ring_LL},
  {"GENK_RING_LL128",        ALGBIT(51), F_AR, -1, -1, ncclSymkKernelId_AllReduce_Ring_LL128},
  {"GENK_TREE_LL128",        ALGBIT(52), F_AR, -1, -1, ncclSymkKernelId_AllReduce_Tree_LL128},
  {"GENK_RING_LL128",        ALGBIT(53), F_AG, -1, -1, ncclSymkKernelId_AllGather_Ring_LL128},
  {"GENK_RING_LL128",        ALGBIT(54), F_RS, -1, -1, ncclSymkKernelId_ReduceScatter_Ring_LL128},
  {"GENK_RING_LL128",        ALGBIT(55), F_BC, -1, -1, ncclSymkKernelId_Broadcast_Ring_LL128},
  {"GENK_RING_LL128",        ALGBIT(56), F_RD, -1, -1, ncclSymkKernelId_Reduce_Ring_LL128},
  {"SYMK_RailA2A_Cft",        ALGBIT(58), F_AG, -1, -1, ncclSymkKernelId_AllGather_RailA2A_Cft},
  // Copy-engine AllGather methods; eligibility is still checked before tuning.
  {"CE_UC", ALGBIT(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_UC), F_AG, -1, -1, -1},
  {"CE_MC", ALGBIT(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_MC), F_AG, -1, -1, -1},
  {"CE_HIER_DIRECT", ALGBIT(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_HierDirect), F_AG, -1, -1, -1},
  {"CE_HIER_PIPE", ALGBIT(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_HierPipe), F_AG, -1, -1, -1},
  {"CE_HIER_RING", ALGBIT(NCCL_TUNING_CE_METHOD_ID_OFFSET + ncclCeMethodId_AllGather_HierRing), F_AG, -1, -1, -1},
  // CFT AlltoAll kernels, opt-in only: the cost model never ranks them first. RailDirect: CFT inside each NVLink domain,
  // GIN across domains. Flat: CFT only, the CFT team is the whole communicator.
  {"SYMK_RailDirect_Cft_Simple",
   ALGBIT(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_AlltoAll_RailDirect_Cft_Simple), F_A2A, -1, -1,
   ncclSymkKernelId_AlltoAll_RailDirect_Cft_Simple},
  {"SYMK_Flat_Cft_Simple",
   ALGBIT(NCCL_TUNING_SYM_KERNEL_ID_OFFSET + ncclSymkKernelId_AlltoAll_Flat_Cft_Simple), F_A2A, -1, -1,
   ncclSymkKernelId_AlltoAll_Flat_Cft_Simple},
};
// clang-format on
static constexpr int algRegistryCount = (int)(sizeof(algRegistry) / sizeof(algRegistry[0]));

// OR of every selectable algorithm (the real rows) -- the base the parser negates ('^') against.
// The registry is compile-time constant, so this reduces to a single constant (no runtime loop).
static constexpr ncclTuningMask computeAllAlgBits() {
  ncclTuningMask m = 0;
  for (int i = 0; i < algRegistryCount; i++) m |= algRegistry[i].mask;
  return m;
}
static constexpr ncclTuningMask kAllAlgBits = computeAllAlgBits();

ncclTuningMask ncclAlgAllBits() {
  return kAllAlgBits;
}

ncclTuningMask ncclAlgTagMask(const char* tag) {
  if (tag == NULL || tag[0] == '\0') return 0;
  // A tag matches a registry name only from its start (case-insensitive), so "RING" selects
  // RING_LL/LL128/SIMPLE but not SYMK_RailRing_LsaSTMC, while "NVLS" still spans NVLS_SIMPLE and
  // NVLSTREE_SIMPLE. strncasecmp over the tag length is that prefix test: a shorter name hits its
  // '\0' before the tag ends and compares unequal.
  size_t tagLen = strlen(tag);
  ncclTuningMask m = 0;
  for (int i = 0; i < algRegistryCount; i++) {
    if (strncasecmp(algRegistry[i].name, tag, tagLen) == 0) m |= algRegistry[i].mask;
  }
  return m;
}

ncclTuningMask ncclAlgValidForFuncMask(ncclFunc_t func) {
  ncclTuningMask m = 0;
  for (int i = 0; i < algRegistryCount; i++) {
    if (algRegistry[i].collMask & (1u << func)) m |= algRegistry[i].mask;
  }
  return m;
}

const char* ncclAlgNameForGeneral(int algo, int proto) {
  for (int i = 0; i < algRegistryCount; i++) {
    if (algRegistry[i].algo == algo && algRegistry[i].proto == proto) return algRegistry[i].name;
  }
  return NULL;
}

const char* ncclAlgNameForSymk(int symkKernelId) {
  for (int i = 0; i < algRegistryCount; i++) {
    if (algRegistry[i].symkKernelId == symkKernelId) return algRegistry[i].name;
  }
  return NULL;
}
