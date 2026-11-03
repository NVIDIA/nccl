/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "core.h"
#include "tuning.h"
#include "cost_model.h"
#include "platforms/platforms.h"
#include "platforms/blackwell.h"
#include "comm.h"
#include "cudawrap.h"
#include <stdarg.h>

const ncclHierCeCalibration& ncclTuningHierCeCalibrationForComm(const struct ncclComm* /*comm*/) {
  // Use the Blackwell fit as the default until another platform supplies a calibration.
  return ncclBlackwellHierCeCalibration;
}

// Parse a map of prefixes to a list of elements. The first prefix is
// optional and, if not present, the list of elements will be applied
// to all prefixes. Only the first list of elements can lack a
// prefix. Prefixes (if present) are followed by a colon. Lists of
// elements are comma delimited. Mappings of prefix to the lists of
// elements are semi-colon delimited.
//
// For example:
//
//     NCCL_ALGO="ring,collnetdirect;allreduce:tree,collnetdirect;broadcast:ring"
// Enable ring and collnetdirect for all functions, then select tree
// and collnetdirect for allreduce and ring for broadcast.
//
//     NCCL_PROTO="LL,Simple;allreduce:^LL"
// Enable LL and Simple for all functions, but everything except LL
// for allreduce.
//
//     NCCL_PROTO="^LL128;allreduce:LL128"
// Enable everything but LL128, but only LL128 for allreduce.
static ncclResult_t parseList(const char* str, const char* const prefixElems[], int nprefixes,
                              const char* const elems[], int nelems, int* list, int* forced) {
  ncclResult_t ret = ncclSuccess;
  char* fullStr = strdup(str);
  char* tmpFullStr;
  char* fullToken = strtok_r(fullStr, ";", &tmpFullStr);
  char* subToken = nullptr;
  char* tokStr = nullptr;
  while (fullToken) {
    subToken = strdup(fullToken);
    char* tmpSubStr;
    char* prefix = strtok_r(subToken, ":", &tmpSubStr);
    if (prefix == NULL) {
      WARN("Empty entry when parsing \"%s\"", str);
      ret = ncclInvalidUsage;
      goto fail;
    }
    char* elemList = strtok_r(NULL, ":", &tmpSubStr);
    if (elemList == NULL) {
      if (fullToken != fullStr) {
        // It makes no sense for any entry other than the first to not have a prefix,
        // because then all the prefixes before the prefix-less entry would be
        // overwritten.
        WARN("All entries except the first must have a prefix: \"%s\"", str);
        ret = ncclInvalidUsage;
        goto fail;
      }
      elemList = prefix;
      prefix = NULL;
    }

    int unset, set;
    if (elemList[0] == '^') {
      unset = 1;
      set = 0;
      elemList++;
    } else {
      unset = 0;
      set = 1;
    }

    bool foundPrefix = false;
    for (int p = 0; p < nprefixes; p++) {
      if (prefix && strcasecmp(prefix, prefixElems[p]) != 0) continue;
      foundPrefix = true;
      for (int e = 0; e < nelems; e++) list[p * nelems + e] = unset;

      tokStr = strdup(elemList);
      char* tmpStr;
      char* elem = strtok_r(tokStr, ",", &tmpStr);
      while (elem) {
        int e;
        for (e = 0; e < nelems; e++) {
          if (strcasecmp(elem, elems[e]) == 0) {
            list[p * nelems + e] = set;
            forced[p] = 1;
            break;
          }
        }
        if (e == nelems) {
          WARN("Unrecognized element token \"%s\" when parsing \"%s\"", elem, str);
          ret = ncclInvalidUsage;
          goto fail;
        }
        elem = strtok_r(NULL, ",", &tmpStr);
      }
      free(tokStr);
      tokStr = nullptr;
    }
    if (!foundPrefix) {
      WARN("Unrecognized prefix token \"%s\" when parsing \"%s\"", prefix, str);
      ret = ncclInvalidUsage;
      goto fail;
    }
    free(subToken);
    subToken = nullptr;

    fullToken = strtok_r(NULL, ";", &tmpFullStr);
  }

exit:
  free(tokStr);
  free(subToken);
  free(fullStr);
  return ret;
fail:
  goto exit;
}

NCCL_PARAM(Ll128C2c, "LL128_C2C", 1);

// ncclTopoLL128Possible (graph/paths.cc) mirrors this rule to size the connection buffers: keep them in step
static int isLL128Enabled(int minCompCap, int maxCompCap, int interType, int intraType, int nRanks, int func, int algo,
                          int minDriverVersion) {
  int ret = 1;
  if (ncclParamLl128C2c() && minCompCap >= 90 && (!RUBIN_AND_LATER(minCompCap) || minDriverVersion >= 13030)) {
    // Rubin, Blackwell, and Hopper: Enable LL128 for all P2C and PXN if CUDA supports it.
    ret &= (interType <= PATH_PXN);
  } else {
    // Enable LL128 only up to PXB. Don't enable LL128 over PxN because PxN can encapsulate PxB or P2C links.
    ret &= (interType <= PATH_PXB);
    if (!ncclParamLl128C2c() && minCompCap >= 90)
      INFO(
        NCCL_GRAPH | NCCL_TUNING,
        "Disabling LL128 over all PxN connections (PXB and C2C). This ensures that no C2C link will be used by LL128.");
  }
  ret &= (intraType <= PATH_NVB);
  // Enable LL128 for interoperability between GPUs with different compcap (Hopper and above)
  ret &= (minCompCap == maxCompCap || minCompCap >= 90);
  ret &= !(minCompCap < 70 || (minCompCap == 90 && CUDART_VERSION == 11080 && func == ncclFuncAllReduce &&
                               algo == NCCL_ALGO_RING && nRanks == 2));
  return ret;
}

// Default tuner constants (positional initializers for C++17 compatibility)
static const ncclTunerConstants_t ncclTunerConstantsDefaults = {
    // baseLatencies
  {
    {6.8, 14.0, 8.4},  // Tree
    {6.6, 14.0, 8.4},  // Ring
    {0, 0, 0},         // Collnet Direct
    {0, 0, 0},         // Collnet Chain
    {0, 0, 0},         // NVLS
    {0, 0, 0},         // NVLS Tree
    {8.0, 8.0, 8.0}    // PAT
  },
    // hwLatencies
  {
    /* NVLINK */
    {
      {0.6, 1.25, 4.0}, // Tree (LL/LL128/Simple)
      {0.6, 1.9, 3.4},  // Ring (LL/LL128/Simple)
      {0, 0, 3.7},      // Collnet Direct (LL/LL128/Simple)
      {0, 0, 2.8},      // CollNetChain (LL/LL128/Simple)
      {0, 0, 25},       // NVLS (LL/LL128/Simple)
      {0, 0, 25},       // NVLSTree (LL/LL128/Simple)
      {0, 0, 4.0}       // PAT (LL/LL128/Simple)
    },
    /* PCI */
    {
      {1.0, 1.9, 4.0}, // Tree (LL/LL128/Simple)
      {1.0, 2.5, 5.7}, // Ring (LL/LL128/Simple)
      {0, 0, 3.7},     // Collnet Direct (LL/LL128/Simple)
      {0, 0, 2.8},     // CollNetChain (LL/LL128/Simple)
      {0, 0, 0},       // NVLS (LL/LL128/Simple)
      {0, 0, 0},       // NVLSTree (LL/LL128/Simple)
      {0, 0, 4.0}      // PAT (LL/LL128/Simple)
    },
    /* NET */
    {
      {5.0, 8.5, 14},   // Tree (LL/LL128/Simple)
      {2.7, 4.0, 14.0}, // Ring (LL/LL128/Simple)
      {0, 0, 31},       // Collnet Direct (LL/LL128/Simple)
      {0, 0, 30},       // CollNetChain (LL/LL128/Simple)
      {0, 0, 18},       // NVLS (LL/LL128/Simple)
      {0, 0, 20.9},     // NVLSTree (LL/LL128/Simple)
      {0, 0, 14}        // PAT (LL/LL128/Simple)
    },
  },
    // llMaxBws
  {
    {39.0, 39.0, 20.4}, /* Volta-N1/Intel-N2/Intel-N4) */
    {87.7, 22.5 /*avg of ring & tree*/, 19.0}, /* Ampere-N1/AMD-N2/AMD-N4) */
    {141.0, 45.0 /*avg of ring & tree*/, 35.0}, /* Hopper-N1/AMD-N2/AMD-N4) */
    {2 * 141.2, 2 * 45.0 /*avg of ring & tree*/, 2 * 35.0}, /* Blackwell-N1/AMD-N2/AMD-N4) */
    // For rubin this value is now per CTA and not an overall limit.
    {2.0, 0.6 /*avg of ring & tree*/, 0.46}, /* Rubin-N1/AMD-N2/AMD-N4) */
  },
    // perChMaxRingLL128Bws
  {
    {20.0, 20.0, 20.0}, /* Volta (N1/N2/N4) */
    {20.0, 20.0, 20.0}, /* Ampere (N1/N2/N4) */
    {36.7, 36.7, 36.7}, /* Hopper (N1/N2/N4) */
    {40.0, 40.0, 40.0}, /* Blackwell (N1/N2/N4) */
    // For rubin this value is per CTA and not per topology channel.
    {21.6, 17.5, 19.}, /* Rubin (N1/N2/N4) */
  },
    // perChMaxTreeLL128Bws
  {
    {20.0, 20.0, 20.0}, /* Volta (N1/N2/N4) */
    {20.0, 20.0, 20.0}, /* Ampere (N1/N2/N4) */
    {36.7, 36.7, 29.0}, /* Hopper (N1/N2/N4) */
    {55.6, 36.7, 20.0}, /* Blackwell (N1/N2/N4) */
    // For rubin this value is per CTA and not per topology channel.
    {11.20, 11.91, 11.91}, /* Rubin (N1/N2/N4) */
  },
    // perChMaxTreeBws
  {
    {26.5, 18.5, 10.0}, /* Volta (N1/N2/N4) */
    {24.0, 23.6, 17.8}, /* Ampere (N1/N2/N4) */
    {38.7, 41.4, 36.0}, /* Hopper (N1/N2/N4) */
    {70.0, 42.8, 24.0}, /* Blackwell (N1/N2/N4) */
    {-1.0, -1.0, -1.0}, /* Rubin (N1/N2/N4) */
  },
    // perChMaxNVLSTreeBws
  {
    {26.5, 18.5, 10.0}, /* Volta (N1/N2/N4) */
    {24.0, 23.6, 17.8}, /* Ampere (N1/N2/N4) */
    {0.0, 57.7, 45.5},  /* Hopper (N1/N2/N4) */
    {0.0, 96.0, 80.0},  /* Blackwell (N1/N2/N4) */
    {-1.0, -1.0, -1.0}, /* Rubin (N1/N2/N4) */
  }
};

float treeCorrectionFactor[NCCL_NUM_PROTOCOLS][24] = {
  {1.0, 1.0, 1.0, 1.0, .9, .8, .7, .7, .7, .7, .6, .5, .4, .4, .5, .6, .7, .8, .9, 1.0, 1.0, 1.0, 1.0, 1.0},
  {1.0, 1.0, 1.0, 1.0, 1.0, .9, .8, .8, .8, .7, .6, .6, .6, .6, .6, .6, .8, .9, .9, .9, .9, 1.0, 1.0, 1.0},
  {.9, .9, .9, .9, .9, .9, .9, .8, .7, .6, .6, .5, .5, .5, .5, .6, .7, .8, .7, .7, .8, .9, .9, .9}
};

// IMPORTANT: this table need must be consistent with the algRegistry in src/config/algorithm_registry.cc
static struct ncclTuningModelEntry_t modelMap[] = {
    /*
Initialize default, static models here
{mod_init, mod_sim, mod_final, enabled}
Enable order: Broadcast, Reduce, AllGather, ReduceScatter, AllReduce, AlltoAll
*/
  {ncclTuningTreeModelInit, ncclTuningTreeModelSim, nullptr, {0, 0, 0, 0, 1}, {}},       // Tree/LL
  {ncclTuningTreeModelInit, ncclTuningTreeModelSim, nullptr, {0, 0, 0, 0, 1}, {}},       // Tree/LL128
  {ncclTuningTreeModelInit, ncclTuningTreeModelSim, nullptr, {0, 0, 0, 0, 1}, {}},       // Tree/Simple
  {ncclTuningRingModelInit, ncclTuningRingModelSim, nullptr, {1, 1, 1, 1, 1}, {}},       // Ring/LL
  {ncclTuningRingModelInit, ncclTuningRingModelSim, nullptr, {1, 1, 1, 1, 1}, {}},       // Ring/LL128
  {ncclTuningRingModelInit, ncclTuningRingModelSim, nullptr, {1, 1, 1, 1, 1}, {}},       // Ring/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetDirect/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetDirect/LL128, disabled as there is no implementation
  {ncclTuningCollnetModelInit, ncclTuningCollnetModelSim, nullptr, {0, 0, 1, 1, 1}, {}}, // CollNetDirect/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetChain/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // CollNetChain/LL128, disabled as there is no implementation
  {ncclTuningCollnetModelInit, ncclTuningCollnetModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // CollNetChain/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLS/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLS/LL128, disabled as there is no implementation
  {ncclTuningNvlsModelInit, ncclTuningNvlsModelSim, nullptr, {0, 0, 1, 1, 1}, {}}, // NVLS/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLSTree/LL, disabled as there is no implementation
  {nullptr, nullptr, nullptr, {0}, {}}, // NVLSTree/LL128, disabled as there is no implementation
  {ncclTuningNvlsModelInit, ncclTuningNvlsModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // NVLSTree/Simple
  {nullptr, nullptr, nullptr, {0}, {}}, // PAT/LL
  {nullptr, nullptr, nullptr, {0}, {}}, // PAT/LL128
  {ncclTuningPatModelInit, ncclTuningPatModelSim, nullptr, {0, 0, 1, 1, 0}, {}}, // PAT/Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_AGxLL_R
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_AGxLLMC_R
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_RSxTmaLD_AGxTmaST
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_RSxLD_AGxST
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_RSxLDMC_AGxSTMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_LLMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_TmaST
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_ST
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_TmaSTMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_STMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_RailRing_LsaSTMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_TmaLD
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_LD
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_LDMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_RailA2A_LsaLD
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_RailA2A_LsaLDMC
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Ring_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Tree_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_Ring_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_Ring_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {1, 0, 0, 0, 0}, {}}, // Broadcast_Ring_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 1, 0, 0, 0}, {}}, // Reduce_Ring_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Ring_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Tree_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_Ring_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_Ring_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {1, 0, 0, 0, 0}, {}}, // Broadcast_Ring_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 1, 0, 0, 0}, {}}, // Reduce_Ring_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Ring_LL128
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 1}, {}}, // AllReduce_Tree_LL128
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_Ring_LL128
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 1, 0}, {}}, // ReduceScatter_Ring_LL128
  {nullptr, ncclTuningSymkModelSim, nullptr, {1, 0, 0, 0, 0}, {}}, // Broadcast_Ring_LL128
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 1, 0, 0, 0}, {}}, // Reduce_Ring_LL128
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 0, 1}, {}}, // AlltoAll_LL
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // AllGather_RailA2A_Cft
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 0, 1}, {}}, // AlltoAll_RailDirect_Cft_Simple
  {nullptr, ncclTuningSymkModelSim, nullptr, {0, 0, 0, 0, 0, 1}, {}}, // AlltoAll_Flat_Cft_Simple
  {nullptr, ncclTuningCeModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Unicast
  {nullptr, ncclTuningCeModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Multicast
  {nullptr, nullptr, nullptr, {0}, {}},             // CE Coll P2P Unicast
  {nullptr, ncclTuningCeModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Hierarchical Direct
  {nullptr, ncclTuningCeModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Hierarchical Pipe
  {nullptr, ncclTuningCeModelSim, nullptr, {0, 0, 1, 0, 0}, {}}, // CE AllGather Hierarchical Ring
};
static_assert(sizeof(modelMap) / sizeof(modelMap[0]) == NCCL_TUNING_COUNT,
              "The model table must cover every tuning entry");

/*
  Get a model entry from the model map.
  This will return the model entry for the given id.
  If the id is out of bounds, it will return an invalid argument error.
*/
static ncclResult_t getModelEntry(int compCap, int id, struct ncclTuningModelEntry_t** entry) {
  if (id < 0 || id >= NCCL_TUNING_COUNT) {
    return ncclInvalidArgument;
  }
  *entry = &modelMap[id]; // legacy fallback

  NCCLCHECK(ncclTuningGetModelPlatformEntry(compCap, id, entry));
  return ncclSuccess;
}

// What NCCL_PROTO says about LL128: 1 when it names LL128 for a function (the platform check is bypassed),
// 0 when it excludes LL128 for every function, -1 otherwise.
ncclResult_t ncclTuningLL128ProtoEnv(int* ll128) {
  *ll128 = -1;
  const char* protoStr = ncclGetEnv("NCCL_PROTO");
  if (protoStr == NULL) return ncclSuccess;
  int protoEnable[NCCL_NUM_FUNCTIONS * NCCL_NUM_PROTOCOLS];
  int forced[NCCL_NUM_FUNCTIONS] = {};
  for (int i = 0; i < NCCL_NUM_FUNCTIONS * NCCL_NUM_PROTOCOLS; i++) {
    protoEnable[i] = i % NCCL_NUM_PROTOCOLS == NCCL_PROTO_LL128 ? 2 : 1;
  }
  NCCLCHECK(parseList(protoStr, ncclFuncStr, NCCL_NUM_FUNCTIONS, ncclProtoStr, NCCL_NUM_PROTOCOLS, protoEnable,
                      forced));
  int named = 0, excluded = 1;
  for (int f = 0; f < NCCL_NUM_FUNCTIONS; f++) {
    int e = protoEnable[f * NCCL_NUM_PROTOCOLS + NCCL_PROTO_LL128];
    if (e == 1) named = 1;
    if (e != 0) excluded = 0;
  }
  *ll128 = named ? 1 : excluded ? 0 : -1;
  return ncclSuccess;
}

/*
  Pre-initialize the cost model for a communicator.
  Operations to run before the tuner plugin is initialized.
*/
ncclResult_t ncclTuningCostModelPreInit(struct ncclComm* comm) {
  comm->tuningContext.tuningConstants = ncclTunerConstantsDefaults;
  NCCLCHECK(ncclTuningPlatformPreInit(comm));
  return ncclSuccess;
}

// Append to buf at *offset and advance *offset by the full length of the
// output, written or not. Nothing is written once *offset reaches size, so
// with buf NULL and size 0 the calls only measure.
#ifdef NCCL_OS_LINUX
static void tuningAppend(char* buf, int size, int* offset, const char* fmt, ...) __attribute__((format(printf, 4, 5)));
#endif
static void tuningAppend(char* buf, int size, int* offset, const char* fmt, ...) {
  int room = *offset < size ? size - *offset : 0;
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(room > 0 ? buf + *offset : NULL, room, fmt, args);
  va_end(args);
  if (n > 0) *offset += n;
}

// Format the enabled Func/Proto/Algo matrix into buf and return its length
// without the terminator. With buf NULL and size 0 it only measures.
static int tuningFormatMatrix(char* buf, int size, const char* funcStr[], const int* protoEnable, const int* algoEnable,
                              const int* symKernelIdEnable) {
  int offset = 0;
  tuningAppend(buf, size, &offset, "\n     Function | ");
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    tuningAppend(buf, size, &offset, "%8s  ", ncclProtoStr[p]);
  }
  tuningAppend(buf, size, &offset, " | ");
  for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
    tuningAppend(buf, size, &offset, "%13s  ", ncclAlgoStr[a]);
  }
  tuningAppend(buf, size, &offset, " | ");
  for (int k = 0; k < ncclSymkKernelId_Count; k++) {
    tuningAppend(buf, size, &offset, "%13s  ", ncclSymkKernelIdToString(k));
  }
  tuningAppend(buf, size, &offset, "\n");

  for (int f = 0; f < NCCL_NUM_TUNING_FUNCTIONS; f++) {
    tuningAppend(buf, size, &offset, "%13s | ", funcStr[f]);
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      tuningAppend(buf, size, &offset, "%8d  ", f < NCCL_NUM_FUNCTIONS ? protoEnable[f * NCCL_NUM_PROTOCOLS + p] : -1);
    }
    tuningAppend(buf, size, &offset, " | ");
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
      tuningAppend(buf, size, &offset, "%13d  ", f < NCCL_NUM_FUNCTIONS ? algoEnable[f * NCCL_NUM_ALGORITHMS + a] : -1);
    }
    tuningAppend(buf, size, &offset, " | ");
    for (int k = 0; k < ncclSymkKernelId_Count; k++) {
      tuningAppend(buf, size, &offset, "%13d  ", symKernelIdEnable[f * ncclSymkKernelId_Count + k]);
    }
    tuningAppend(buf, size, &offset, "\n");
  }
  return offset;
}

/*
  Initialize the cost model for a communicator.
  This will initialize the cost model for all models that are enabled.
  If a model fails to initialize, it will be disabled and the error will be logged.
*/
ncclResult_t ncclTuningCostModelInit(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  const char* tuningFuncStr[NCCL_NUM_TUNING_FUNCTIONS] = {"Broadcast",     "Reduce",    "AllGather",
                                                          "ReduceScatter", "AllReduce", "AlltoAll"};
  // Protocols/Algorithms enable/disable, and user overrides.
  // All are enabled except ll128 which is enabled by default only in certain cases.
  int protoEnable[NCCL_NUM_FUNCTIONS * NCCL_NUM_PROTOCOLS];
  int algoEnable[NCCL_NUM_FUNCTIONS * NCCL_NUM_ALGORITHMS];
  int symKernelIdEnable[NCCL_NUM_TUNING_FUNCTIONS * ncclSymkKernelId_Count];
  int symKernelForced[NCCL_NUM_TUNING_FUNCTIONS] = {};
  // Functions named by NCCL_ALGO (an entry without a function prefix names all functions).
  int algoForced[NCCL_NUM_FUNCTIONS] = {};
  for (int f = 0; f < NCCL_NUM_FUNCTIONS; f++) {
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      protoEnable[f * NCCL_NUM_PROTOCOLS + p] = p == NCCL_PROTO_LL128 ? 2 : 1;
    }
    for (int a = 0; a < NCCL_NUM_ALGORITHMS; a++) {
      algoEnable[f * NCCL_NUM_ALGORITHMS + a] = 1;
    }
  }
  for (int f = 0; f < NCCL_NUM_TUNING_FUNCTIONS; f++) {
    for (int k = 0; k < ncclSymkKernelId_Count; k++) {
      symKernelIdEnable[f * ncclSymkKernelId_Count + k] = 1;
    }
  }
  const char* protoStr = ncclGetEnv("NCCL_PROTO");
  const char* algoStr = ncclGetEnv("NCCL_ALGO");
  const char* symKernelIdStr = ncclGetEnv("NCCL_SYM_KERNEL");
  if (protoStr) {
    INFO(NCCL_ENV, "NCCL_PROTO set by environment to %s", protoStr);
    NCCLCHECK(parseList(protoStr, ncclFuncStr, NCCL_NUM_FUNCTIONS, ncclProtoStr, NCCL_NUM_PROTOCOLS, protoEnable,
                        comm->tuningContext.forced));
  }
  if (algoStr) {
    INFO(NCCL_ENV, "NCCL_ALGO set by environment to %s", algoStr);
    NCCLCHECK(parseList(algoStr, ncclFuncStr, NCCL_NUM_FUNCTIONS, ncclAlgoStr, NCCL_NUM_ALGORITHMS, algoEnable,
                        algoForced));
  }
  if (symKernelIdStr) {
    INFO(NCCL_ENV, "NCCL_SYM_KERNEL set by environment to %s", symKernelIdStr);
    NCCLCHECK(parseList(symKernelIdStr, tuningFuncStr, NCCL_NUM_TUNING_FUNCTIONS, ncclSymKernelStr,
                        ncclSymkKernelId_Count, symKernelIdEnable, symKernelForced));
  }
  // parseList resets the list it fills for each function it names. For those functions, selecting algorithms also
  // excludes symmetric kernels and vice versa; functions named by neither variable keep their default.
  // GenK kernels count as algorithms here, not as symmetric kernels: see below.
  for (int f = 0; f < NCCL_NUM_TUNING_FUNCTIONS; f++) {
    int algoNamed = f < NCCL_NUM_FUNCTIONS ? algoForced[f] : 0;
    if (algoNamed && !symKernelForced[f]) {
      std::fill_n(symKernelIdEnable + f * ncclSymkKernelId_Count, ncclSymkKernelId_Count, 0);
    }
    if (symKernelForced[f] && !algoNamed && f < NCCL_NUM_FUNCTIONS) {
      std::fill_n(algoEnable + f * NCCL_NUM_ALGORITHMS, NCCL_NUM_ALGORITHMS, 0);
    }
    comm->tuningContext.forced[f] |= algoNamed | symKernelForced[f];
  }
  for (int i = 0; i < NCCL_TUNING_COUNT; i++) {
    struct ncclTuningModelEntry_t* model = nullptr;
    NCCLCHECKGOTO(getModelEntry(comm->minCompCap, i, &model), ret, fail);
    if (model == nullptr) {
      ret = ncclInternalError;
      goto fail;
    }
    for (int f = 0; f < NCCL_NUM_TUNING_FUNCTIONS; f++) {
      comm->tuningContext.enabled[i][f] = model->enabled[f];
    }
    if (model->init != nullptr) {
      NCCLCHECKGOTO(model->init(comm, i, comm->tuningContext.enabled[i], &model->internal), ret, fail);
    }
    // TODO: allow NCCL_ALGO=CE to force CE-only tuning; CE is currently excluded from algo/proto forcing.
    if (i >= NCCL_TUNING_CE_METHOD_ID_OFFSET) continue;
    int algo, proto, symKernelId;
    NCCLCHECK(ncclTuningExpandId(i, &algo, &proto, &symKernelId, nullptr));
    // A GenK kernel follows NCCL_ALGO and NCCL_PROTO, and the LL128 platform check, as the legacy kernel with its
    // algorithm and protocol does. NCCL_SYM_KERNEL does not select GenK kernels.
    if (symKernelId != ncclSymkKernelId_Count && ((ncclGenkKernelMask() >> symKernelId) & 1) != 0) {
      NCCLCHECK(ncclGenkGetAlgorithmProtocol((enum ncclSymkKernelId)symKernelId, &algo, &proto));
      symKernelId = ncclSymkKernelId_Count;
    }
    for (int f = 0; f < NCCL_NUM_TUNING_FUNCTIONS; f++) {
      // Disable LL128 when 1) it is not supported on the platform, and 2) user did not explicitly request it.
      // protoEnable[..] == 2 indicates that user did not set NCCL_PROTO=LL128 explicitly.
      if (f < NCCL_NUM_FUNCTIONS && proto == NCCL_PROTO_LL128 && protoEnable[f * NCCL_NUM_PROTOCOLS + proto] == 2 &&
          !isLL128Enabled(comm->minCompCap, comm->maxCompCap, comm->graphs[algo].typeInter,
                          comm->graphs[algo].typeIntra, comm->nRanks, f, algo, comm->minDriverVersion)) {
        comm->tuningContext.enabled[i][f] = 0;
      }
      // LL128 cannot run when a connection has no LL128 buffer (initLL128Buffers); GenK follows the legacy kernel
      if (proto == NCCL_PROTO_LL128 && comm->ll128Buffers == 0) comm->tuningContext.enabled[i][f] = 0;
      //  Check the user env vars only for functions that have a forced configuration and not already disabled.
      if (comm->tuningContext.forced[f] == 0 || comm->tuningContext.enabled[i][f] == 0) continue;
      comm->tuningContext.enabled[i][f] = 0;
      TRACE(NCCL_TUNING, "a/p/s %s/%s/%s enabled %d/%d/%d", ncclAlgoToString(algo), ncclProtoToString(proto),
            ncclSymkKernelIdToString(symKernelId),
            f < NCCL_NUM_FUNCTIONS && algo != NCCL_ALGO_UNDEF ? algoEnable[f * NCCL_NUM_ALGORITHMS + algo] : -1,
            f < NCCL_NUM_FUNCTIONS && proto != NCCL_PROTO_UNDEF ? protoEnable[f * NCCL_NUM_PROTOCOLS + proto] : -1,
            symKernelId != ncclSymkKernelId_Count ? symKernelIdEnable[f * ncclSymkKernelId_Count + symKernelId] : -1);
      if ((f < NCCL_NUM_FUNCTIONS && (algo != NCCL_ALGO_UNDEF && algoEnable[f * NCCL_NUM_ALGORITHMS + algo] != 0) &&
           (proto != NCCL_PROTO_UNDEF && protoEnable[f * NCCL_NUM_PROTOCOLS + proto] != 0)) ||
          (symKernelId != ncclSymkKernelId_Count && symKernelIdEnable[f * ncclSymkKernelId_Count + symKernelId] != 0)) {
        comm->tuningContext.enabled[i][f] = 1;
      }
    }
  }
  // TODO: Remove when GenK kernels are enabled by hardware support alone.
  ncclTuningGenkDisableByDefault(comm);

  if (comm->rank == 0 && (algoStr || protoStr || symKernelIdStr)) {
    int length = tuningFormatMatrix(NULL, 0, tuningFuncStr, protoEnable, algoEnable, symKernelIdEnable);
    char* funcAlgoProtoSymKernelIdTuningStr = NULL;
    NCCLCHECK(ncclCalloc(&funcAlgoProtoSymKernelIdTuningStr, length + 1));
    tuningFormatMatrix(funcAlgoProtoSymKernelIdTuningStr, length + 1, tuningFuncStr, protoEnable, algoEnable,
                       symKernelIdEnable);
    INFO(NCCL_ENV, "Enabled NCCL Func/Proto/Algo Matrix:%s", funcAlgoProtoSymKernelIdTuningStr);
    free(funcAlgoProtoSymKernelIdTuningStr);
  }

exit:
  return ret;
fail:
  goto exit;
}

/*
  Finalize the cost model for a communicator.
  This will finalize the cost model for all models regardless of
  if the model is enabled.  This is to allow all models to
  reallocate any memory allocations even if something disabled them later.
  If a model fails to finalize, the error will be logged.
*/
ncclResult_t ncclTuningCostModelFinalize(struct ncclComm* comm) {
  ncclResult_t ret = ncclSuccess;
  for (int i = 0; i < NCCL_TUNING_COUNT; i++) {
    struct ncclTuningModelEntry_t* model = nullptr;
    NCCLCHECKGOTO(getModelEntry(comm->minCompCap, i, &model), ret, fail);
    if (model == nullptr) {
      ret = ncclInternalError;
      goto fail;
    }
    if (model->finalize != nullptr) {
      NCCLCHECKGOTO(model->finalize(comm, i), ret, fail);
    }
  }
exit:
  return ncclSuccess;
fail:
  goto exit;
}

static ncclResult_t simulateModel(int id, struct ncclTuningInput_t* const input,
                                  struct ncclTuningResult_t* const result) {
  struct ncclTuningModelEntry_t* model = nullptr;
  ncclResult_t ret = ncclSuccess;
  NCCLCHECKGOTO(getModelEntry(input->comm->minCompCap, id, &model), ret, not_valid);
  if (model == nullptr) {
    ret = ncclInternalError;
    goto not_valid;
  }
  if (model->model != nullptr) {
    NCCLCHECKGOTO(model->model(input, result, &model->internal), ret, not_valid);
    if (result->timeUs <= 0.0) {
      goto not_valid;
    }
  } else {
    goto not_valid;
  }
exit:
  return ret;
not_valid:
  result->timeUs = NCCL_TUNING_IGNORE;
  result->valid = 0;
  goto exit;
}

ncclResult_t ncclTuningCostModelSimModel(int id, struct ncclTuningInput_t* const input,
                                         struct ncclTuningResult_t* const result) {
  if (id < 0 || id >= NCCL_TUNING_COUNT) return ncclInvalidArgument;
  int tuningFunc = ncclTuningFuncIndex(input->func);
  if (tuningFunc < 0 || input->comm->tuningContext.enabled[id][tuningFunc] == 0) {
    result->timeUs = NCCL_TUNING_IGNORE;
    result->valid = 0;
    return ncclSuccess;
  }
  result->forced = input->comm->tuningContext.forced[tuningFunc];
  return simulateModel(id, input, result);
}

ncclResult_t ncclTuningCostModelSimGeneral(struct ncclTuningInput_t* const input,
                                           struct ncclTuningResult_t* const result) {
  if (result->algo < 0 || result->algo >= NCCL_NUM_ALGORITHMS || result->proto < 0 ||
      result->proto >= NCCL_NUM_PROTOCOLS)
    return ncclInvalidArgument;
  result->id = result->algo * NCCL_NUM_PROTOCOLS + result->proto;
  return simulateModel(result->id, input, result);
}
