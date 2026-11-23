/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_DIAGNOSTICS_NET_INVENTORY_H_
#define NCCL_DIAGNOSTICS_NET_INVENTORY_H_

#include "alloc.h"
#include "graph/topo.h"

#include <limits.h>
#include <stddef.h>
#include <string>
#include <vector>

enum ncclDiagPluginCategory {
  ncclDiagNet,
  ncclDiagRma,
  ncclDiagGin
};

// Device indices refer to the owning backend's pluginProperties.
struct ncclDiagNetMergedDevTopo {
  int mergedDev;
  int64_t topoId;
  int railId;
  int planeId;
};

enum ncclDiagNetResolveStatus {
  ncclDiagNetResolved,
  ncclDiagNetUnsupportedBackend,
  ncclDiagNetPropertiesUnavailable,
  ncclDiagNetInvalidMembership,
  ncclDiagNetRdmaDeviceUnavailable,
  ncclDiagNetPortsUnavailable,
  ncclDiagNetMultiplePorts
};

enum ncclDiagNetMemoryMode {
  IbBwHost,
  IbBwCuda,
  IbBwCudaDmaBuf,
  IbBwMemoryModeCount
};

struct ncclDiagNetMemoryConfig {
  bool available;
  int sl;
  int tc;
  bool dataDirect;
  bool builtIn;
};

struct ncclDiagNetDev {
  int pluginDev;
  ncclDiagNetResolveStatus status;
  std::string rdmaDevice;
  int rdmaPort = 0;
  bool dataDirect = false;
  ncclDiagNetMemoryConfig options[2][IbBwMemoryModeCount] = {}; // Server/write, then client/read.
};

struct ncclDiagNetMergedDev {
  ncclDiagNetMergedDevTopo topo;
  ncclDiagNetResolveStatus status; // First member failure, or ncclDiagNetResolved.
  // Keep vProps order, including unresolved members.
  std::vector<ncclDiagNetDev> devs;
};

struct ncclDiagNetBackend {
  ncclDiagPluginCategory category;
  std::string name;
  ncclResult_t queryResult;
  int nPluginProperties;
  ncclUniquePtr<ncclTopoNetPropertiesSnapshot> pluginProperties;
  std::vector<ncclDiagNetMergedDev> mergedDevs;
};

struct ncclDiagNetInventory {
  std::vector<ncclDiagNetBackend> backends;
};

bool ncclDiagNetIsIbBackend(const char* name);

const ncclTopoNetPropertiesSnapshot* ncclDiagGetPluginProperties(const ncclDiagNetBackend& backend, int pluginDev);

// Call from the post-graph diagnostics hook.
void ncclDiagCollectNetInventory(struct ncclComm* comm, struct ncclDiagNetInventory* inventory);

void ncclDiagResolvePhysicalNetEndpoints(struct ncclComm* comm, struct ncclDiagNetInventory* inventory);

// NET exchange

// Bootstrap records contain values only; device indices remain local to each rank and backend.
struct ncclDiagNetPeerDev {
  ncclDiagNetResolveStatus status;
  int planeId;
  char rdmaDevice[NAME_MAX + 1];
  int rdmaPort;
  ncclDiagNetMemoryConfig options[2][IbBwMemoryModeCount];
};

struct ncclDiagNetPeerMergedDev {
  ncclDiagNetMergedDevTopo topo;
  ncclDiagNetResolveStatus status;
  int nDevs;
  ncclDiagNetPeerDev devs[NCCL_NET_MAX_DEVS_PER_NIC];
};

struct ncclDiagNetPeerAuxiliaryEndpoint {
  ncclDiagPluginCategory category;
  char rdmaDevice[NAME_MAX + 1];
  int rdmaPort;
};

struct ncclDiagNetPeerRank {
  char name[PATH_MAX];
  ncclResult_t queryResult;
  int nMergedDevs;
  bool auxiliaryPresent[2];
  ncclResult_t auxiliaryQueryResult[2];
  bool auxiliaryUnresolved[2];
  int nAuxiliaryEndpoints;
};

struct ncclDiagNetPeerInventories {
  ncclUniqueArrayPtr<ncclDiagNetPeerRank> ranks;
  // Each rank's block contains NET devices, auxiliary endpoints, and caller data.
  ncclUniqueArrayPtr<char> buffer;
  size_t rankBytes = 0;
  size_t auxiliaryOffset = 0;

  ncclDiagNetPeerMergedDev* mergedDevs(int rank) const {
    if (!buffer) return nullptr;
    return (ncclDiagNetPeerMergedDev*)(buffer.get() + rank * rankBytes);
  }

  ncclDiagNetPeerAuxiliaryEndpoint* auxiliaryEndpoints(int rank) const {
    if (!buffer) return nullptr;
    return (ncclDiagNetPeerAuxiliaryEndpoint*)(buffer.get() + rank * rankBytes + auxiliaryOffset);
  }
};

// rankData holds nRanks fixed-size, trivially copyable records; initialize the local slot before calling.
// If prepared is false, join the readiness vote without allocating or packing local data.
ncclResult_t ncclDiagExchangeNetInventory(struct ncclComm* comm, const ncclDiagNetInventory& local, void* rankData,
                                          size_t rankDataBytes, bool prepared, bool* votes,
                                          ncclDiagNetPeerInventories* peers);

// NET pairing

struct ncclDiagNetMergedDevRef {
  int rank;
  int mergedDevIndex; // Offset in this rank's gathered merged-device array.
};

struct ncclDiagNetMergedDevView {
  // Keep every origin for later rank/GPU configuration selection.
  std::vector<ncclDiagNetMergedDevRef> origins;
};

struct ncclDiagNetMergedDevGroup {
  const ncclDiagNetPeerRank* backend; // Identity only.
  int railId;
  int planeId;
  std::vector<ncclDiagNetMergedDevView> mergedDevs;
};

struct ncclDiagNetHost {
  std::vector<int> ranks;
  std::vector<ncclDiagNetMergedDevGroup> groups;
};

enum ncclDiagNetMergedDevMatch {
  ncclDiagNetNoCompatiblePeerDevices,
  ncclDiagNetNoMatchingPlane,
  ncclDiagNetNoMatchingRail,
  ncclDiagNetMatch
};

ncclDiagNetMergedDevMatch ncclDiagMatchNetMergedDevGroups(const ncclDiagNetMergedDevGroup& a,
                                                          const ncclDiagNetMergedDevGroup& b);

// Pairs distinct merged-device views across the two groups.
struct ncclDiagNetMergedDevGroupPair {
  size_t serverGroup;
  size_t clientGroup;
};

struct ncclDiagNetHostPair {
  int phase;
  size_t serverHost;
  size_t clientHost;
  std::vector<ncclDiagNetMergedDevGroupPair> groupPairs;
};

struct ncclDiagNetMergedDevPlan {
  std::vector<ncclDiagNetHost> hosts;
  std::vector<ncclDiagNetHostPair> hostPairs;
};

// peers must outlive the plan.
ncclResult_t ncclDiagSelectNetMergedDevPairs(const struct ncclComm* comm, const ncclDiagNetPeerInventories& peers,
                                             ncclDiagNetMergedDevPlan* plan);

enum ncclDiagNetMergedDevPairStatus {
  ncclDiagNetPairResolved,
  ncclDiagNetPairUnsupportedBackend,
  ncclDiagNetPairMembershipUnavailable,
  ncclDiagNetPairUnequalMemberCounts
};

struct ncclDiagNetMergedDevPair {
  size_t hostPairIndex;
  const ncclDiagNetMergedDevView* server;
  const ncclDiagNetMergedDevView* client;
  // Resolving the pairing rule does not imply that every endpoint is mapped.
  ncclDiagNetMergedDevPairStatus status;
};

// peers and mergedDevPlan must outlive the merged-device pairs; keep the plan unchanged.
ncclResult_t ncclDiagResolvePhysicalNetPairs(const struct ncclComm* comm, const ncclDiagNetPeerInventories& peers,
                                             const ncclDiagNetMergedDevPlan& mergedDevPlan,
                                             std::vector<ncclDiagNetMergedDevPair>* mergedDevPairs);

struct ncclDiagPhysicalNetEndpoint {
  size_t hostIndex;
  std::string rdmaDevice;
  int rdmaPort;
};

struct ncclDiagPhysicalNetPairOrigin {
  size_t mergedDevPairIndex;
  int devIndex;
};

struct ncclDiagPhysicalNetPair {
  ncclDiagPhysicalNetEndpoint server;
  ncclDiagPhysicalNetEndpoint client;
  bool sameRail;
  std::vector<ncclDiagPhysicalNetPairOrigin> origins;
};

ncclResult_t ncclDiagUnionPhysicalNetPairs(const ncclDiagNetPeerInventories& peers,
                                           const ncclDiagNetMergedDevPlan& mergedDevPlan,
                                           const std::vector<ncclDiagNetMergedDevPair>& mergedDevPairs,
                                           std::vector<ncclDiagPhysicalNetPair>* pairs);

#endif // NCCL_DIAGNOSTICS_NET_INVENTORY_H_
