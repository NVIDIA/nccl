/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_TOPO_H_
#define NCCL_TOPO_H_

#include "graph.h"
#include "core.h"
#include "xml.h"
#include "net.h"
#include "os.h"
#include "nvmlwrap.h"
#include <map>

#define LOC_BW 5000.0
#define MLOPART_LOC_BW 2618.0
#define SM60_NVLINK_BW 18.0
#define SM70_NVLINK_BW 20.0
#define SM80_NVLINK_BW 20.0
#define SM90_NVLINK_BW 20.6
#define SM86_NVLINK_BW 12.0
#define SM100_NVLINK_BW 40.1
#define RUBIN_NVLINK_BW 31.2
#define PCI_BW 12.0           // PCI Gen3 x16
#define AMD_ZEN12_BW 16.0
#define AMD_ZEN34_BW 24.0
#define AMD_ZEN5_BW 32.0
#define BDW_QPI_BW 6.0
#define SKL_QPI_BW 10.0
#define SRP_QPI_BW 22.0
#define ERP_QPI_BW 40.0
#define ZPI_BW 6.0
#define YONGFENG_ZPI_BW 9.0
#define P9_BW 32.0
#define ARM_BW 6.0
#define NET_BW 12.0           // 100Gbit

// Intel CPU convert GPU P2P traffic into 64B PCI TLPs, so GPU
// to GPU traffic consumes more PCI bandwidth.
#define INTEL_P2P_OVERHEAD(bw) (bw * 6 / 5)

#define NCCL_TOPO_NODE_TYPES 10
#define GPU 0
#define PCI 1
#define NVS 2
#define CPU 3 // Actually NUMA domains
#define NIC 4
#define NET 5
#define GIN 6
#define RMA 7
#define DEV 8
#define CXB 9 // C2C Cross-Bridge: shared C2C bus node for GPUs split with mlopart
extern const char* topoNodeTypeStr[];

// We want link types and path types to match as much as possible
#define LINK_LOC 0
#define LINK_NVL 1
// Skipping 2 for PATH_NVB
#define LINK_C2C 3
#define LINK_PCI 4
// Skipping 5 for PATH_PXB
// Skipping 6 for PATH_PXN
// Skipping 7 for PATH_P2C
// Skipping 8 for PATH_PHB
#define LINK_SYS 9
#define LINK_NET 10
extern const char* topoLinkTypeStr[];

extern int64_t ncclParamPxnC2c();

struct ncclTopoNode;
struct ncclTopoLink {
  int type;
  float bw;
  struct ncclTopoNode* remNode;
};
// Allows for up to 32 NICs per node on GB200-NVL72
#define NCCL_TOPO_MAX_LINKS 576
#define NCCL_TOPO_MAX_HOPS (NCCL_TOPO_MAX_NODES * NCCL_TOPO_NODE_TYPES)

struct ncclTopoLinkList {
  struct ncclTopoLink** list;
  int count;     // Number of links stored in list.
  int capacity;  // Number of entries allocated for list.
  float bw;
  int type;
};

#define NCCL_TOPO_UNDEF (-1)

#define NCCL_TOPO_MAX_NET_LOCAL_GPUS 2

#define NCCL_TOPO_ID_LOCAL_ID_MASK 0x00ffffffffffffff
#define NCCL_TOPO_ID_SYSTEM_ID(id) (id >> 56)
#define NCCL_TOPO_ID_LOCAL_ID(id) (id & NCCL_TOPO_ID_LOCAL_ID_MASK)
// Bits 63:56 are reserved for systemId; encode the 8-bit NUMA ID in bits 55:48.
#define NCCL_TOPO_LOCAL_NIC_ID(numaid, busid) ((((int64_t)(numaid) & 0xff) << 48) + (busid))
#define NCCL_TOPO_ID(systemid, localid) (((int64_t)systemid << 56) + (localid & NCCL_TOPO_ID_LOCAL_ID_MASK))
#define NCCL_TOPO_GPU_LOCAL_RANK_SHIFT 40
#define NCCL_TOPO_GPU_LOCAL_ID(busId, localRankOnDev) \
  ((((uint64_t)(localRankOnDev)) << 40) | ((busId) & ((((uint64_t)1) << 40) - 1)))
#define NCCL_TOPO_MLOPART_MASK (0x3) // lower 2 bits: bit[0]=enabled, bit[1]=partition index
#define NCCL_TOPO_MLOPART_DEV_MAX (2) // max DEV nodes per physical GPU (one per uGPU partition)
#define NCCL_TOPO_MLOPART(mloPart) ((((int64_t)(mloPart) << 1) | 0x1) & NCCL_TOPO_MLOPART_MASK)
#define NCCL_TOPO_MLOPART_BUSID(busId, mloPart) \
  ((mloPart) != NCCL_TOPO_UNDEF ? ((busId) | NCCL_TOPO_MLOPART(mloPart)) : (busId))

struct ncclTopoNode {
  int type;
  int64_t id;
  // Type specific data
  union {
    struct {
      int dev; // NVML dev number
      int rank;
      int cudaCompCap;
      int gdrSupport;
      int mloPart; // MLOPart partition index, or NCCL_TOPO_UNDEF if not MLOPart
      struct ncclTopoNode* parent; // parent DEV node
    } gpu;
    struct {
      uint64_t device;  // Same as pci.device, a combination of vendor, device, subsystem_vendor and subsystem_device
      int dev; // NVML dev number
      int cudaCompCap;
      int nGpus; // number of GPU partitions attached to this DEV node
    } dev;
    struct {
      int dev; // Plugin dev number
      uint64_t vendor; // PCI vendor ID
      uint64_t device; // PCI device ID
      uint64_t pciId;
      uint64_t asic;
      int port;
      float bw;
      float latency;
      int gdrSupport;
      int collSupport;
      int maxChannels;
      int localGpus[NCCL_TOPO_MAX_NET_LOCAL_GPUS]; // GPUs whose first NET is this NET, or -1 if none
      int localGpuCount; // number of localGpus
      int railId;
      int planeId;
    } net;
    struct {
      int arch;
      int vendor;
      int model;
      ncclAffinity affinity;
    } cpu;
    struct {
      uint64_t device;
    } pci;
  };
  int nlinks;
  struct ncclTopoLink links[NCCL_TOPO_MAX_LINKS];
  // Pre-computed paths to GPUs and NICs
  struct ncclTopoLinkList* paths[NCCL_TOPO_NODE_TYPES];
  // Used during search
  uint64_t used;
};

struct ncclTopoNodeSet {
  int count;
  struct ncclTopoNode nodes[NCCL_TOPO_MAX_NODES];
};

struct ncclTopoNetRailKeyList {
  std::map<uint64_t, int> keys;
};

struct ncclTopoSystem {
  int systemId;
  uint64_t hostHashes[NCCL_TOPO_MAX_NODES];
  int nHosts;
  struct ncclTopoNodeSet nodes[NCCL_TOPO_NODE_TYPES];
  float maxBw;
  float totalBw;
  int inter;
  // mirrors the comm's values
  bool cuMemGdrSupport;  // global cuMem GDR support
  int minDriverVersion;  // min CUDA driver version across ranks
  // NET selection cache of the graph search. Obtained by ncclTopoCompute for its duration, NULL otherwise.
  struct ncclTopoSelectNetsCache* selectNetsCache;
};

ncclResult_t ncclTopoGetNode(struct ncclTopoSystem* system, struct ncclTopoNode** node, int type, uint64_t id);
ncclResult_t ncclTopoCreateNode(struct ncclTopoSystem* system, struct ncclTopoNode** node, int type, uint64_t id);
// Removing a node invalidates computed paths. Callers must remove any paths before calling this
// function and recompute them before using the topology for path-dependent operations.
ncclResult_t ncclTopoRemoveNode(struct ncclTopoSystem* system, int type, int id);
void ncclTopoRemovePaths(struct ncclTopoSystem* system);
ncclResult_t ncclTopoConnectNodes(struct ncclTopoNode* node, struct ncclTopoNode* remNode, int type, float bw);
ncclResult_t ncclTopoPrintPaths(struct ncclTopoSystem* system);
ncclResult_t ncclTopoLoadSystem(const char* xmlTopoFile, struct ncclTopoSystem* system);
// Select a nearby, same-host, NVLink-reachable PXN GPU by destRank; use the first candidate for destRank == -1.
// Set proxyGpu to -1 if no candidate is available.
ncclResult_t ncclTopoGetPxnGpu(struct ncclTopoSystem* system, int gpuIndex, int netIndex, int destRank, int* proxyGpu);
ncclResult_t ncclTopoGetIntermediateRank(struct ncclTopoSystem* system, int rank, int destRank, int64_t netId,
                                         int* intermediateRank);
ncclResult_t ncclTopoGetLocalGpus(struct ncclTopoSystem* system, int64_t netId, int gpus[NCCL_TOPO_MAX_NET_LOCAL_GPUS],
                                  int* gpuCount);
ncclResult_t ncclTopoGetGpuMinPath(struct ncclTopoSystem* system, int type, int* min);
ncclResult_t ncclTopoGetGpuMaxPath(struct ncclTopoSystem* system, int type, int* max);
ncclResult_t ncclTopoSplitNvLink(struct ncclTopoSystem* system, int* splitNvLink);

enum {
  NCCL_NET_MERGE_POLICY_ALL = 0,
  NCCL_NET_MERGE_POLICY_RAIL = 1
};

struct ncclTopoNetInfo {
  bool coll;
  bool gin;
  bool rma;
  bool net;
  // communicator-specific information
  int netPluginIndex;
  int maxDevsPerNic;
  bool dmaBufSupport;
  // NIC fusion
  int mergeLevel;
  int mergePolicy;
  const char* forceMerge;
  // dev count tracking functions (not part of ncclNet)
  ncclResult_t (*getDevCount)(int, int*, int*);
  ncclResult_t (*setVirtDevCount)(int, int);
  // ncclNet API functions
  const char* name;
  ncclResult_t (*getProperties)(int, ncclNetProperties_t*);
  ncclResult_t (*makeVDevice)(int*, ncclNetVDeviceProps_t*);
  ncclResult_t (*devices)(int*);

  // system-wide list of unique rail keys
  struct ncclTopoNetRailKeyList* railKeyList;
};

ncclResult_t ncclTopoProcessNet(ncclXml* xml, const char* dumpXmlFile, struct ncclTopoNetInfo* net);
ncclResult_t ncclTopoGetXmlCpuArch(ncclXml* xml, int* cpuArch);
ncclResult_t ncclTopoGetFusionEnv(int* mergeLevel, const char** forceMerge, int cudaCompCap, int cpuArch);

// Owned plugin properties for a logical device or physical member.
struct ncclTopoNetPropertiesSnapshot {
  bool propertiesValid;
  ncclNetVDeviceProps_t vProps;
  int speed;
  int port;
  int16_t railId;
  int16_t planeId;
  ncclNetDeviceType netDeviceType;
  int ptrSupport;
  char name[PATH_MAX];
  char pciPath[PATH_MAX];
};

// Caller keeps the initialized plugin alive and owns *snapshots.
// Failed device queries leave propertiesValid false.
ncclResult_t ncclTopoGetPluginPropertiesSnapshot(ncclResult_t (*devices)(int*),
                                                 ncclResult_t (*getProperties)(int, ncclNetProperties_t*),
                                                 struct ncclTopoNetPropertiesSnapshot** snapshots, int* nSnapshots);

#define NCCL_TOPO_XML_MAX_NODES 256
#define NCCL_GRAPH_XML_MAX_NODES 65536
ncclResult_t ncclTopoGetSystemFromXml(struct ncclXml* xml, struct ncclTopoSystem** topoSystem, uint64_t localHostHash);
ncclResult_t ncclTopoGetGraphFromXml(struct ncclXmlNode* xmlGraphs, struct ncclTopoSystem* system,
                                     struct ncclTopoGraph* graph, int* nChannels);
ncclResult_t ncclTopoGetXmlFromGraphs(int ngraphs, struct ncclTopoGraph** graphs, struct ncclTopoSystem* system,
                                      struct ncclXml* xml);

ncclResult_t ncclTopoGetCompCap(struct ncclTopoSystem* system, int* ccMin, int* ccMax);
ncclResult_t ncclTopoGetMinNetBw(struct ncclTopoSystem* system, int rank, float* bw);
ncclResult_t ncclTopoGetMergePolicy(int* mergePolicy, int cudaCompCap, int cpuArch);

static ncclResult_t ncclTopoIdToIndex(struct ncclTopoSystem* system, int type, int64_t id, int* index) {
  *index = -1;
  for (int i = 0; i < system->nodes[type].count; i++) {
    if (system->nodes[type].nodes[i].id == id) {
      *index = i;
      return ncclSuccess;
    }
  }
  return ncclInternalError;
}

static ncclResult_t ncclTopoRankToIndex(struct ncclTopoSystem* system, int rank, int* index, bool showWarn) {
  *index = -1;
  for (int i = 0; i < system->nodes[GPU].count; i++) {
    if (system->nodes[GPU].nodes[i].gpu.rank == rank) {
      *index = i;
      return ncclSuccess;
    }
  }
  if (showWarn) WARN("ncclTopoRankToIndex could not find rank %d", rank);
  return ncclInternalError;
}

static ncclResult_t ncclTopoDevToRank(struct ncclTopoSystem* system, int systemId, int dev, bool warn, int* rank) {
  *rank = -1;
  for (int i = 0; i < system->nodes[GPU].count; i++) {
    // Only consider GPUs on the given node
    if (NCCL_TOPO_ID_SYSTEM_ID(system->nodes[GPU].nodes[i].id) != systemId) continue;
    if (system->nodes[GPU].nodes[i].gpu.dev == dev) {
      *rank = system->nodes[GPU].nodes[i].gpu.rank;
      return ncclSuccess;
    }
  }
  if (warn) WARN("ncclTopoDevToRank could not find rank for nvml dev %d in systemId %d", dev, systemId);
  return ncclInternalError;
}

extern struct kvDict nicPathKvList[];

static ncclResult_t ncclTopoIdToNetDev(struct ncclTopoSystem* system, int64_t id, int* netDev) {
  *netDev = -1;
  for (int i = 0; i < system->nodes[NET].count; i++) {
    if (system->nodes[NET].nodes[i].id == id) {
      *netDev = system->nodes[NET].nodes[i].net.dev;
      return ncclSuccess;
    }
  }
  WARN("Could not find NET with id %lx", id);
  return ncclInternalError;
}

// Returns NVLink bw in GB/s
static float ncclTopoNVLinkBw(int cudaCompCap) {
  return RUBIN_AND_LATER(cudaCompCap) ? RUBIN_NVLINK_BW :
         cudaCompCap >= 100           ? SM100_NVLINK_BW :
         cudaCompCap >= 90            ? SM90_NVLINK_BW :
         cudaCompCap == 86            ? SM86_NVLINK_BW :
         cudaCompCap >= 80            ? SM80_NVLINK_BW :
         cudaCompCap >= 70            ? SM70_NVLINK_BW :
         cudaCompCap >= 60            ? SM60_NVLINK_BW :
                                        SM80_NVLINK_BW;
}

// Mirror bits
static bool isPow2(int val) {
  return (val & (val - 1)) == 0;
}
static int mirrorBits(int val, int pow2) {
  int mirror = 0;
  for (int b = 1, mb = (pow2 >> 1); b < pow2; b <<= 1, mb >>= 1) {
    if (val & b) mirror |= mb;
  }
  return mirror;
}
#endif
