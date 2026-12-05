/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "net_inventory.h"

#include "bitops.h"
#include "bootstrap.h"
#include "comm.h"
#include "debug.h"
#include "diagnostics.h"
#include "graph.h"
#include "transport.h"

#include <algorithm>
#include <map>
#include <new>
#include <stdexcept>
#include <string.h>
#include <tuple>
#include <type_traits>
#include <utility>

namespace {

template <typename Plugin>
static void ncclDiagCollectNetBackend(struct ncclComm* comm, struct ncclDiagNetInventory* inventory,
                                      ncclDiagPluginCategory category, Plugin* plugin) {
  if (plugin == nullptr) return;
  inventory->backends.emplace_back();
  ncclDiagNetBackend& backend = inventory->backends.back();
  backend.category = category;
  backend.name = plugin->name == nullptr ? "unknown" : plugin->name;

  ncclTopoNetPropertiesSnapshot* pluginProperties = nullptr;
  NOWARN(backend.queryResult = ncclTopoGetPluginPropertiesSnapshot(plugin->devices, plugin->getProperties,
                                                                   &pluginProperties, &backend.nPluginProperties),
         NCCL_DIAG);
  backend.pluginProperties.reset(pluginProperties);

  if (backend.queryResult != ncclSuccess) return;
  if (category != ncclDiagNet) {
    if (comm->topo->nodes[category == ncclDiagRma ? RMA : GIN].count == 0) return;
    int localMergedDevs[NCCL_TOPO_MAX_NODES];
    int nLocalMergedDevs = 0;
    NOWARN(backend.queryResult = category == ncclDiagRma ?
                                   ncclTopoGetLocalRmaDevs(comm, localMergedDevs, &nLocalMergedDevs) :
                                   ncclTopoGetLocalGinDevs(comm, localMergedDevs, &nLocalMergedDevs),
           NCCL_DIAG);
    if (backend.queryResult != ncclSuccess) return;
    for (int d = 0; d < nLocalMergedDevs; d++) {
      if (localMergedDevs[d] < 0 || localMergedDevs[d] >= backend.nPluginProperties) {
        backend.queryResult = ncclInternalError;
        backend.mergedDevs.clear();
        return;
      }
      backend.mergedDevs.push_back(
        {{localMergedDevs[d], -1, NCCL_TOPO_UNDEF, NCCL_TOPO_UNDEF}, ncclDiagNetPropertiesUnavailable, {}});
    }
    return;
  }

  // Processes on a host must have the same ordered plugin inventory.
  const ncclTopoNodeSet& nodes = comm->topo->nodes[NET];
  for (int channel = 0; channel < nodes.count; channel++) {
    int64_t netId;
    int mergedDev, index;
    NOWARN(backend.queryResult = ncclTopoGetLocalNet(comm->topo, comm->rank, channel, &netId, &mergedDev), NCCL_DIAG);
    if (backend.queryResult != ncclSuccess) break;
    if (channel > 0 && netId == backend.mergedDevs.front().topo.topoId) break;
    if (NCCL_TOPO_ID_SYSTEM_ID(netId) != comm->topo->systemId || mergedDev < 0 ||
        mergedDev >= backend.nPluginProperties) {
      backend.queryResult = ncclInternalError;
      break;
    }
    NOWARN(backend.queryResult = ncclTopoIdToIndex(comm->topo, NET, netId, &index), NCCL_DIAG);
    if (backend.queryResult != ncclSuccess) break;
    const ncclTopoNode& node = nodes.nodes[index];
    backend.mergedDevs.push_back(
      {{mergedDev, netId, node.net.railId, node.net.planeId}, ncclDiagNetPropertiesUnavailable, {}});
  }
  if (backend.queryResult != ncclSuccess) backend.mergedDevs.clear();
}

} // namespace

bool ncclDiagNetIsIbBackend(const char* name) {
  return ncclDiagNetIsIbPlugin(name) || ncclDiagPluginNameMatches(name, "RMA_IB_PROXY") ||
         ncclDiagPluginNameMatches(name, "GIN_IB_GDAKI");
}

const ncclTopoNetPropertiesSnapshot* ncclDiagGetPluginProperties(const ncclDiagNetBackend& backend, int pluginDev) {
  if (pluginDev < 0 || pluginDev >= backend.nPluginProperties) return nullptr;
  const ncclTopoNetPropertiesSnapshot* props = backend.pluginProperties.get() + pluginDev;
  return props->propertiesValid ? props : nullptr;
}

void ncclDiagCollectNetInventory(struct ncclComm* comm, struct ncclDiagNetInventory* inventory) {
  inventory->backends.clear();

  // Assume CollNet uses a subset of NET devices with the same physical members.
  ncclDiagCollectNetBackend(comm, inventory, ncclDiagNet, comm->ncclNet);
  ncclDiagCollectNetBackend(comm, inventory, ncclDiagRma, comm->rmaState.rmaProxyState.ncclRma);
  // Assume GIN backends have the same device set and ordering.
  if (comm->ginState.numActiveBackends > 0) {
    ncclDiagCollectNetBackend(comm, inventory, ncclDiagGin, comm->ginState.backends[0].ncclGin);
  }
}

// NET exchange

namespace {

static_assert(std::is_trivially_copyable<ncclDiagNetPeerRank>::value &&
                std::is_trivially_copyable<ncclDiagNetPeerAuxiliaryEndpoint>::value &&
                std::is_trivially_copyable<ncclDiagNetPeerMergedDev>::value,
              "Network inventory bootstrap records must be trivially copyable");

static ncclResult_t ncclDiagNetCheckPreparation(ncclComm* comm, bool* votes, ncclResult_t localResult) {
  if (localResult != ncclSuccess) {
    INFO(NCCL_DIAG, "net bw: inventory exchange preparation failed on rank %d (error %d) in comm 0x%lx", comm->rank,
         (int)localResult, (unsigned long)comm->commHash);
  }
  bool allReady;
  NCCLCHECK(ncclDiagAllRanksReady(comm, votes, localResult == ncclSuccess, &allReady));
  return allReady ? ncclSuccess : ncclSystemError;
}

static ncclResult_t ncclDiagNetPackRank(const ncclDiagNetInventory& local, ncclDiagNetPeerRank* rank) {
  rank->queryResult = ncclInternalError;
  for (const ncclDiagNetBackend& backend : local.backends) {
    if (backend.category != ncclDiagNet) {
      const int auxiliary = backend.category - ncclDiagRma;
      rank->auxiliaryPresent[auxiliary] = true;
      rank->auxiliaryQueryResult[auxiliary] = backend.queryResult;
      for (const auto& mergedDev : backend.mergedDevs) {
        rank->auxiliaryUnresolved[auxiliary] |= mergedDev.status != ncclDiagNetResolved || mergedDev.devs.empty();
        for (const auto& dev : mergedDev.devs) {
          if (dev.status != ncclDiagNetResolved) continue;
          if (rank->nAuxiliaryEndpoints == INT_MAX || dev.rdmaDevice.size() > NAME_MAX) return ncclInternalError;
          rank->nAuxiliaryEndpoints++;
        }
      }
      continue;
    }
    if (backend.mergedDevs.size() > INT_MAX || backend.name.size() >= sizeof(rank->name)) {
      return ncclInternalError;
    }
    memcpy(rank->name, backend.name.c_str(), backend.name.size() + 1);
    rank->queryResult = backend.queryResult;
    rank->nMergedDevs = (int)backend.mergedDevs.size();
  }
  return ncclSuccess;
}

static ncclResult_t ncclDiagNetPackRecords(const ncclDiagNetBackend& backend, ncclDiagNetPeerMergedDev* mergedDevs) {
  for (size_t d = 0; d < backend.mergedDevs.size(); d++) {
    const ncclDiagNetMergedDev& mergedDev = backend.mergedDevs[d];
    ncclDiagNetPeerMergedDev& peerMergedDev = mergedDevs[d];
    peerMergedDev.topo = mergedDev.topo;
    if (mergedDev.devs.size() > NCCL_NET_MAX_DEVS_PER_NIC) return ncclInternalError;
    peerMergedDev.status = mergedDev.status;
    peerMergedDev.nDevs = (int)mergedDev.devs.size();
    for (size_t m = 0; m < mergedDev.devs.size(); m++) {
      const ncclDiagNetDev& dev = mergedDev.devs[m];
      ncclDiagNetPeerDev& peerDev = peerMergedDev.devs[m];
      peerDev.status = dev.status;
      const auto* props = ncclDiagGetPluginProperties(backend, dev.pluginDev);
      peerDev.planeId = props == nullptr ? NCCL_NET_ID_UNDEF : props->planeId;
      if (dev.rdmaDevice.size() >= sizeof(peerDev.rdmaDevice)) return ncclInternalError;
      memcpy(peerDev.rdmaDevice, dev.rdmaDevice.c_str(), dev.rdmaDevice.size() + 1);
      peerDev.rdmaPort = dev.rdmaPort;
      memcpy(peerDev.options, dev.options, sizeof(peerDev.options));
    }
  }
  return ncclSuccess;
}

} // namespace

ncclResult_t ncclDiagExchangeNetInventory(struct ncclComm* comm, const ncclDiagNetInventory& local, void* rankData,
                                          size_t rankDataBytes, bool prepared, bool* votes,
                                          ncclDiagNetPeerInventories* peers) {
  *peers = {};
  const size_t maxRankBytes = INT_MAX / comm->nRanks;
  if (sizeof(ncclDiagNetPeerRank) > maxRankBytes || rankDataBytes > maxRankBytes) return ncclInternalError;
  ncclDiagNetPeerInventories gathered;
  ncclResult_t result = prepared ? ncclCalloc(gathered.ranks, comm->nRanks) : ncclSystemError;
  if (result == ncclSuccess) result = ncclDiagNetPackRank(local, &gathered.ranks[comm->rank]);
  NCCLCHECK(ncclDiagNetCheckPreparation(comm, votes, result));
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, gathered.ranks.get(), sizeof(ncclDiagNetPeerRank)));

  int maxMergedDevs = 0, maxAuxiliaryEndpoints = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    maxMergedDevs = std::max(maxMergedDevs, gathered.ranks[rank].nMergedDevs);
    maxAuxiliaryEndpoints = std::max(maxAuxiliaryEndpoints, gathered.ranks[rank].nAuxiliaryEndpoints);
  }
  const size_t mergedDevBytes = (size_t)maxMergedDevs * sizeof(ncclDiagNetPeerMergedDev);
  gathered.auxiliaryOffset = alignUp(mergedDevBytes, alignof(ncclDiagNetPeerAuxiliaryEndpoint));
  const size_t rankDataOffset =
    gathered.auxiliaryOffset + (size_t)maxAuxiliaryEndpoints * sizeof(ncclDiagNetPeerAuxiliaryEndpoint);
  gathered.rankBytes = alignUp(rankDataOffset + rankDataBytes, alignof(ncclDiagNetPeerMergedDev));
  // Bootstrap's total buffer size must fit in an int.
  if (gathered.rankBytes > maxRankBytes) {
    if (comm->rank == 0) {
      INFO(NCCL_DIAG, "net bw: inventory exchange exceeds the bootstrap size limit in comm 0x%lx",
           (unsigned long)comm->commHash);
    }
    return ncclInternalError;
  }
  result = ncclCalloc(gathered.buffer, comm->nRanks * gathered.rankBytes);
  if (result == ncclSuccess && !local.backends.empty() && local.backends.front().category == ncclDiagNet) {
    result = ncclDiagNetPackRecords(local.backends.front(), gathered.mergedDevs(comm->rank));
  }
  if (result == ncclSuccess) {
    auto* endpoint = gathered.auxiliaryEndpoints(comm->rank);
    for (const auto& backend : local.backends) {
      if (backend.category == ncclDiagNet) continue;
      for (const auto& mergedDev : backend.mergedDevs) {
        for (const auto& dev : mergedDev.devs) {
          if (dev.status != ncclDiagNetResolved) continue;
          endpoint->category = backend.category;
          memcpy(endpoint->rdmaDevice, dev.rdmaDevice.c_str(), dev.rdmaDevice.size() + 1);
          endpoint->rdmaPort = dev.rdmaPort;
          endpoint++;
        }
      }
    }
  }
  // A local allocation or packing failure must stop every rank before the payload collective.
  NCCLCHECK(ncclDiagNetCheckPreparation(comm, votes, result));
  if (gathered.rankBytes != 0) {
    char* rankRecords = static_cast<char*>(rankData);
    memcpy(gathered.buffer.get() + comm->rank * gathered.rankBytes + rankDataOffset,
           rankRecords + comm->rank * rankDataBytes, rankDataBytes);
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, gathered.buffer.get(), (int)gathered.rankBytes));
    for (int rank = 0; rank < comm->nRanks; rank++) {
      memcpy(rankRecords + rank * rankDataBytes, gathered.buffer.get() + rank * gathered.rankBytes + rankDataOffset,
             rankDataBytes);
    }
  }

  *peers = std::move(gathered);
  return ncclSuccess;
}

// NET pairing

namespace {

static bool ncclDiagNetBackendsMatch(const ncclDiagNetPeerRank& a, const ncclDiagNetPeerRank& b) {
  return strcmp(a.name, b.name) == 0;
}

static bool ncclDiagNetMergedDevsEqual(const ncclDiagNetPeerInventories& peers, const ncclDiagNetMergedDevRef& aRef,
                                       const ncclDiagNetMergedDevRef& bRef) {
  if (peers.ranks[aRef.rank].queryResult != ncclSuccess || peers.ranks[bRef.rank].queryResult != ncclSuccess)
    return false;
  const auto& a = peers.mergedDevs(aRef.rank)[aRef.mergedDevIndex];
  const auto& b = peers.mergedDevs(bRef.rank)[bRef.mergedDevIndex];
  // Keep unresolved records separate so a failed rank remains visible.
  if (a.status != ncclDiagNetResolved || b.status != ncclDiagNetResolved || a.nDevs <= 0 || a.nDevs != b.nDevs) {
    return false;
  }
  for (int dev = 0; dev < a.nDevs; dev++) {
    const auto& aDev = a.devs[dev];
    const auto& bDev = b.devs[dev];
    if (aDev.status != ncclDiagNetResolved || bDev.status != ncclDiagNetResolved ||
        strcmp(aDev.rdmaDevice, bDev.rdmaDevice) != 0 || aDev.rdmaPort != bDev.rdmaPort ||
        aDev.planeId != bDev.planeId) {
      return false;
    }
  }
  return true;
}

// Group assigned NET devices by host and topology rail/plane.
static void ncclDiagCollectNetMergedDevGroups(const ncclComm* comm, const ncclDiagNetPeerInventories& peers,
                                              std::vector<ncclDiagNetHost>* hosts) {
  for (int rank = 0; rank < comm->nRanks; rank++) {
    auto host = hosts->begin();
    for (; host != hosts->end(); ++host) {
      if (comm->peerInfo[host->ranks.front()].hostHash == comm->peerInfo[rank].hostHash) break;
    }
    if (host == hosts->end()) {
      hosts->emplace_back();
      host = hosts->end() - 1;
    }
    host->ranks.push_back(rank);

    const ncclDiagNetPeerRank& backend = peers.ranks[rank];
    const ncclDiagNetPeerMergedDev* mergedDevs = peers.mergedDevs(rank);
    for (int d = 0; d < backend.nMergedDevs; d++) {
      const ncclDiagNetMergedDevTopo& topo = mergedDevs[d].topo;
      auto group = host->groups.begin();
      for (; group != host->groups.end(); ++group) {
        if (ncclDiagNetBackendsMatch(*group->backend, backend) && group->railId == topo.railId &&
            group->planeId == topo.planeId)
          break;
      }
      if (group == host->groups.end()) {
        host->groups.push_back({&backend, topo.railId, topo.planeId, {}});
        group = host->groups.end() - 1;
      }
      const ncclDiagNetMergedDevRef origin = {rank, d};
      auto view = group->mergedDevs.begin();
      for (; view != group->mergedDevs.end(); ++view) {
        if (ncclDiagNetMergedDevsEqual(peers, view->origins.front(), origin)) break;
      }
      if (view == group->mergedDevs.end()) group->mergedDevs.push_back({{origin}});
      else view->origins.push_back(origin);
    }
  }
}

static void ncclDiagSelectHostMergedDevPairs(const ncclDiagNetHost& server, const ncclDiagNetHost& client,
                                             bool crossRail, ncclDiagNetHostPair* hostPair) {
  // Assume topology labels (including generated values) are comparable across hosts.
  for (size_t s = 0; s < server.groups.size(); s++) {
    bool useCrossRail = false;
    if (crossRail) {
      // A rail rotation requires a matching client anchor before selecting another rail.
      bool hasAnchor = false;
      bool hasOtherRail = false;
      for (const auto& group : client.groups) {
        ncclDiagNetMergedDevMatch match = ncclDiagMatchNetMergedDevGroups(server.groups[s], group);
        hasAnchor |= match == ncclDiagNetMatch;
        hasOtherRail |= match == ncclDiagNetNoMatchingRail;
      }
      useCrossRail = hasAnchor && hasOtherRail;
    }
    for (size_t c = 0; c < client.groups.size(); c++) {
      ncclDiagNetMergedDevMatch match = ncclDiagMatchNetMergedDevGroups(server.groups[s], client.groups[c]);
      if (match != (useCrossRail ? ncclDiagNetNoMatchingRail : ncclDiagNetMatch)) continue;
      hostPair->groupPairs.push_back({s, c});
    }
  }
}

} // namespace

ncclDiagNetMergedDevMatch ncclDiagMatchNetMergedDevGroups(const ncclDiagNetMergedDevGroup& a,
                                                          const ncclDiagNetMergedDevGroup& b) {
  if (!ncclDiagNetBackendsMatch(*a.backend, *b.backend)) return ncclDiagNetNoCompatiblePeerDevices;
  if (a.planeId != b.planeId) return ncclDiagNetNoMatchingPlane;
  if (a.railId != b.railId) return ncclDiagNetNoMatchingRail;
  return ncclDiagNetMatch;
}

ncclResult_t ncclDiagSelectNetMergedDevPairs(const ncclComm* comm, const ncclDiagNetPeerInventories& peers,
                                             ncclDiagNetMergedDevPlan* plan) {
  *plan = {};
  try {
    ncclDiagNetMergedDevPlan selected;
    ncclDiagCollectNetMergedDevGroups(comm, peers, &selected.hosts);
    bool useCrossNic = false;
    for (int algo = 0; algo < NCCL_NUM_ALGORITHMS; algo++) {
      const auto& graph = comm->graphs[algo];
      useCrossNic |= graph.nChannels > 0 && graph.crossNic != 0;
    }

    const size_t nHosts = selected.hosts.size();
    if (nHosts > 1) {
      for (int phase = 0; phase < 2; phase++) {
        for (size_t server = phase; server < nHosts; server += 2) {
          if (nHosts % 2 != 0 && server == nHosts - 1) continue;
          size_t client = (server + 1) % nHosts;
          selected.hostPairs.emplace_back();
          ncclDiagNetHostPair& pair = selected.hostPairs.back();
          pair.phase = phase;
          pair.serverHost = server;
          pair.clientHost = client;
          ncclDiagSelectHostMergedDevPairs(selected.hosts[server], selected.hosts[client], useCrossNic && phase == 1,
                                           &pair);
        }
      }
    }
    *plan = std::move(selected);
  } catch (const std::bad_alloc&) {
    return ncclSystemError;
  } catch (const std::length_error&) {
    return ncclSystemError;
  }
  return ncclSuccess;
}

namespace {

static ncclDiagNetMergedDevPairStatus ncclDiagResolveOrderedNetDevs(const ncclDiagNetPeerInventories& peers,
                                                                    const ncclDiagNetMergedDevPair& mergedDevPair) {
  const auto& serverRef = mergedDevPair.server->origins.front();
  const auto& clientRef = mergedDevPair.client->origins.front();
  const auto& serverBackend = peers.ranks[serverRef.rank];
  const auto& clientBackend = peers.ranks[clientRef.rank];
  if (!ncclDiagNetIsIbBackend(serverBackend.name) || !ncclDiagNetIsIbBackend(clientBackend.name)) {
    return ncclDiagNetPairUnsupportedBackend;
  }

  const auto& server = peers.mergedDevs(serverRef.rank)[serverRef.mergedDevIndex];
  const auto& client = peers.mergedDevs(clientRef.rank)[clientRef.mergedDevIndex];
  if (serverBackend.queryResult != ncclSuccess || clientBackend.queryResult != ncclSuccess || server.nDevs <= 0 ||
      client.nDevs <= 0)
    return ncclDiagNetPairMembershipUnavailable;
  if (server.nDevs != client.nDevs) return ncclDiagNetPairUnequalMemberCounts;

  return ncclDiagNetPairResolved;
}

} // namespace

ncclResult_t ncclDiagResolvePhysicalNetPairs(const ncclComm* comm, const ncclDiagNetPeerInventories& peers,
                                             const ncclDiagNetMergedDevPlan& mergedDevPlan,
                                             std::vector<ncclDiagNetMergedDevPair>* mergedDevPairs) {
  mergedDevPairs->clear();
  try {
    std::vector<ncclDiagNetMergedDevPair> paired;
    for (size_t h = 0; h < mergedDevPlan.hostPairs.size(); h++) {
      const auto& hostPair = mergedDevPlan.hostPairs[h];
      const auto& server = mergedDevPlan.hosts[hostPair.serverHost];
      const auto& client = mergedDevPlan.hosts[hostPair.clientHost];
      for (const auto& groupPair : hostPair.groupPairs) {
        for (const auto& serverView : server.groups[groupPair.serverGroup].mergedDevs) {
          for (const auto& clientView : client.groups[groupPair.clientGroup].mergedDevs) {
            paired.push_back({h, &serverView, &clientView, ncclDiagNetPairResolved});
            auto& mergedDevPair = paired.back();
            mergedDevPair.status = ncclDiagResolveOrderedNetDevs(peers, mergedDevPair);
          }
        }
      }
    }
    *mergedDevPairs = std::move(paired);
  } catch (const std::bad_alloc&) {
    return ncclSystemError;
  } catch (const std::length_error&) {
    return ncclSystemError;
  }
  return ncclSuccess;
}

ncclResult_t ncclDiagUnionPhysicalNetPairs(const ncclDiagNetPeerInventories& peers,
                                           const ncclDiagNetMergedDevPlan& mergedDevPlan,
                                           const std::vector<ncclDiagNetMergedDevPair>& mergedDevPairs,
                                           std::vector<ncclDiagPhysicalNetPair>* pairs) {
  pairs->clear();
  try {
    using PairKey = std::tuple<size_t, std::string, int, size_t, std::string, int>;
    std::map<PairKey, size_t> pairIndices;
    std::vector<ncclDiagPhysicalNetPair> combined;
    for (size_t p = 0; p < mergedDevPairs.size(); p++) {
      const auto& mergedDevPair = mergedDevPairs[p];
      if (mergedDevPair.status != ncclDiagNetPairResolved) continue;
      const auto& hostPair = mergedDevPlan.hostPairs[mergedDevPair.hostPairIndex];
      const auto& serverRef = mergedDevPair.server->origins.front();
      const auto& clientRef = mergedDevPair.client->origins.front();
      const auto& server = peers.mergedDevs(serverRef.rank)[serverRef.mergedDevIndex];
      const auto& client = peers.mergedDevs(clientRef.rank)[clientRef.mergedDevIndex];
      bool sameRail = server.topo.railId == client.topo.railId;
      // Assume positional pairing (no peer-dependent device substitution).
      for (int m = 0; m < server.nDevs; m++) {
        const auto& a = server.devs[m];
        const auto& b = client.devs[m];
        if (a.status != ncclDiagNetResolved || b.status != ncclDiagNetResolved) continue;

        auto key = std::make_tuple(hostPair.serverHost, std::string(a.rdmaDevice), a.rdmaPort, hostPair.clientHost,
                                   std::string(b.rdmaDevice), b.rdmaPort);
        auto entry = pairIndices.emplace(std::move(key), combined.size());
        if (entry.second) {
          combined.push_back({{hostPair.serverHost, a.rdmaDevice, a.rdmaPort},
                              {hostPair.clientHost, b.rdmaDevice, b.rdmaPort},
                              sameRail,
                              {}});
        }
        auto& pair = combined[entry.first->second]; // fetch the physical pair
        pair.sameRail |= sameRail;
        pair.origins.push_back({p, m});
      }
    }
    *pairs = std::move(combined);
  } catch (const std::bad_alloc&) {
    return ncclSystemError;
  } catch (const std::length_error&) {
    return ncclSystemError;
  }
  return ncclSuccess;
}
