/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "ib_write_bw.h"

#include "os.h"

#if defined(NCCL_OS_LINUX)

#include "alloc.h"
#include "bootstrap.h"
#include "comm.h"
#include "debug.h"
#include "diagnostics.h"
#include "diagnostics_log.h"
#include "graph.h"
#include "net.h"
#include "net_inventory.h"
#include "param.h"
#include "transport.h"
#include "utils.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <set>
#include <system_error>
#include <thread>
#include <vector>
#include <arpa/inet.h>
#include <limits.h>
#include <math.h>
#include <map>
#include <new>
#include <stdexcept>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tuple>
#include <utility>
#include <unistd.h>

USE_NCCL_PARAM(ncclParamIbGidIndex, int32_t);
USE_NCCL_PARAM(ncclParamIbQpsPerConn, int32_t);
USE_NCCL_PARAM(ncclParamIbRoceVersionNum, int32_t);
USE_NCCL_PARAM(ncclParamIbSl, int32_t);
USE_NCCL_PARAM(ncclParamIbTc, int32_t);
extern int64_t ncclParamGinIbTc();
extern int64_t ncclParamIbOooRq();
extern int64_t ncclParamIbPciRelaxedOrdering();

NCCL_PARAM(DiagIbBwTimeout, "DIAGNOSTICS_IB_BW_TIMEOUT", 20);

#define IB_BW_HOSTNAME_SIZE 1024
#define IB_BW_TOOL_OUTPUT_BYTES 32768
#define IB_BW_COMMAND_BYTES 1792
#define IB_BW_ITERS 1000
// Per-tool watchdog, separate from the overall diagnostic budget.
#define IB_BW_TIMEOUT_SEC 10
#define IB_BW_SERVER_READY_TAG 0x1b000002
#define IB_BW_DETAIL_LIMIT 8
#define IB_BW_PORT_BASE 10000
#define IB_BW_PORT_SPAN 20000

namespace {

struct IbBwToolCapabilities {
  bool available;
  bool cuda;
  bool dmabuf;
  bool dataDirect;
  bool strictOrdering;
};

struct LocalInfo {
  IbBwToolCapabilities tool;
  bool dmaBufSupport;
  bool strictOrdering;
  bool inOrderRecv;
  int sl;
  int tc;
  int ginSl;
  int ginTc;
  char hostname[IB_BW_HOSTNAME_SIZE];
};

using IbBwMemoryMode = ncclDiagNetMemoryMode;

struct IbBwEndpointConfig {
  ncclDiagNetMergedDevRef origin;
  int devIndex;
  int sl;
  int tc;
  bool strictOrdering;
  bool dataDirect;
  bool builtIn;
};

struct IbBwPairConfig {
  bool available = false;
  IbBwEndpointConfig server;
  IbBwEndpointConfig client;
  IbBwMemoryMode memory;
  int messageBytes;
  int qps;
  bool inOrderRecv;
};

// Hostnames and device names must be terminated and safe as a single, non-option shell argument.
static bool isSafeShellArgument(const char* name, size_t size) {
  size_t length = strnlen(name, size);
  if (length == 0 || length == size || name[0] == '-') return false;
  return strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == length;
}

enum MemoryMode {
  MEMORY_HOST = 1,
  MEMORY_CUDA = 2,
  MEMORY_CUDA_DMABUF = 4,
  MEMORY_CUDA_DMABUF_DATA_DIRECT = 8,
};

static const char* memoryModeName(int mode) {
  switch (mode) {
  case MEMORY_HOST:
    return "host";
  case MEMORY_CUDA:
    return "cuda";
  case MEMORY_CUDA_DMABUF:
    return "cuda+dmabuf";
  case MEMORY_CUDA_DMABUF_DATA_DIRECT:
    return "cuda+dmabuf+data_direct";
  default:
    return "unknown";
  }
}

static int probeCapabilities(LocalInfo* local) {
  char output[IB_BW_TOOL_OUTPUT_BYTES] = {};
  int exitCode = ncclDiagChildRun("ib_write_bw --help", IB_BW_TIMEOUT_SEC, output, IB_BW_TOOL_OUTPUT_BYTES);
  auto& tool = local->tool;
  tool.available = (exitCode == 0 || exitCode == 1) && strstr(output, "--report_gbits") != nullptr;
  tool.cuda = strstr(output, "--use_cuda") != nullptr;
  tool.dmabuf = tool.cuda && strstr(output, "--use_cuda_dmabuf") != nullptr;
  tool.dataDirect = tool.dmabuf && strstr(output, "--use_data_direct") != nullptr;
  tool.strictOrdering = strstr(output, "--disable_pcie_relaxed") != nullptr;
  local->inOrderRecv = strstr(output, "--no_enhanced_reorder") != nullptr;
  return exitCode;
}

// NCCL takes the service level and the traffic class of its connections from the environment
// first, then from the communicator's traffic class.
static int connectionSetting(int param, int trafficClass) {
  if (param != NCCL_PARAM_VAL_AUTO) return param;
  return trafficClass == NCCL_CONFIG_UNDEF_INT ? NCCL_PARAM_VAL_AUTO : trafficClass;
}

// One entry of a port's GID table.
struct GidEntry {
  struct in6_addr gid;
  int roceVersion; // 1 or 2; -1 when sysfs does not report it
};

// NCCL_IB_ADDR_RANGE as a prefix. An IPv4 address fills the first four bytes; 0 bits is no range.
struct GidRange {
  uint8_t address[16];
  int bits;
};

// Reads entry `index` of one of a port's GID attributes in sysfs. False past the end of the table and
// for an entry without a value; both are expected, so nothing is logged.
static bool readGidAttribute(const char* portPath, const char* attribute, int index, char line[64]) {
  char path[PATH_MAX];
  int length = snprintf(path, sizeof(path), "%s/%s/%d", portPath, attribute, index);
  FILE* file = length > 0 && length < static_cast<int>(sizeof(path)) ? fopen(path, "r") : nullptr;
  if (file == nullptr) return false;
  bool ok = fscanf(file, "%63[^\n]", line) == 1;
  fclose(file);
  return ok;
}

// A port's GID table. Sysfs lists every index of the table and reports the unused ones as empty.
static std::vector<GidEntry> readGidTable(const char* portPath) {
  std::vector<GidEntry> table;
  char line[64];
  for (int index = 0; readGidAttribute(portPath, "gids", index, line); index++) {
    GidEntry entry = {{}, -1};
    if (inet_pton(AF_INET6, line, &entry.gid) != 1) entry.gid = {};
    if (readGidAttribute(portPath, "gid_attrs/types", index, line)) {
      if (strstr(line, "RoCE v1") != nullptr) entry.roceVersion = 1;
      if (strstr(line, "RoCE v2") != nullptr) entry.roceVersion = 2;
    }
    table.push_back(entry);
  }
  return table;
}

// A GID that carries an IPv4 address, unicast (::ffff:a.b.c.d) or multicast (ff0e::ffff:a.b.c.d).
static bool gidIsIpv4(const struct in6_addr& gid) {
  static const uint8_t multicast[12] = {0xff, 0x0e, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  return IN6_IS_ADDR_V4MAPPED(&gid) || memcmp(gid.s6_addr, multicast, sizeof(multicast)) == 0;
}

// A GID that is neither empty nor link-local (fe80::/64).
static bool gidIsValid(const struct in6_addr& gid) {
  static const uint8_t linkLocal[8] = {0xfe, 0x80};
  return !IN6_IS_ADDR_UNSPECIFIED(&gid) && memcmp(gid.s6_addr, linkLocal, sizeof(linkLocal)) != 0;
}

// True when the address of `gid` is within `range`.
static bool gidInRange(const GidRange& range, const struct in6_addr& gid, bool ipv6) {
  if (range.bits < 0) return false; // NCCL selects nothing with a negative prefix length
  const uint8_t* address = ipv6 ? gid.s6_addr : gid.s6_addr + 12; // an IPv4 address is the GID's last four bytes
  for (int byte = 0, bits = range.bits; bits > 0; byte++, bits -= 8) {
    const uint8_t mask = bits >= 8 ? 0xff : static_cast<uint8_t>(0xff << (8 - bits));
    if ((address[byte] ^ range.address[byte]) & mask) return false;
  }
  return true;
}

// Parses NCCL_IB_ADDR_RANGE, an "address/prefix length" of the requested address family. A missing
// or malformed value is no range.
static GidRange parseGidRange(const char* text, bool ipv6) {
  GidRange range = {};
  char address[64];
  if (text == nullptr || sscanf(text, "%63[^/]/%d", address, &range.bits) != 2) return {};
  if (range.bits > (ipv6 ? 128 : 32)) return {};
  if (inet_pton(ipv6 ? AF_INET6 : AF_INET, address, range.address) != 1) return {};
  return range;
}

// The GID index NCCL selects on a RoCE port when NCCL_IB_GID_INDEX is not set. From index 0, it
// moves to the first entry of the requested address family, then to the first valid entry of that
// family with the requested RoCE version. Entries outside `range` are passed over. This is the
// selection of the built-in IB plugin (ncclIbGetGidIndex) and has to stay in step with it.
static int selectGidIndex(const std::vector<GidEntry>& table, bool ipv6, int roceVersion, const GidRange& range) {
  int selected = 0;
  for (int candidate = 1; candidate < static_cast<int>(table.size()); candidate++) {
    const GidEntry& current = table[selected];
    const GidEntry& next = table[candidate];
    if (gidIsIpv4(next.gid) == ipv6 || !gidInRange(range, next.gid, ipv6)) continue;
    const bool currentWanted = gidIsValid(current.gid) && current.roceVersion == roceVersion;
    const bool nextWanted = gidIsValid(next.gid) && next.roceVersion == roceVersion;
    if (gidIsIpv4(current.gid) == ipv6 || (nextWanted && !currentWanted)) selected = candidate;
  }
  return selected;
}

// The GID index NCCL connects with on a RoCE port: NCCL_IB_GID_INDEX, or else, with `selectFromTable`,
// the one selected in the port's GID table. False on InfiniBand ports, which are addressed by LID and
// need no GID index, when there is no index to pass, and when sysfs cannot be read.
static bool roceGidIndex(const char* device, int port, bool selectFromTable, int* gidIndex) {
  char portPath[PATH_MAX];
  char linkLayer[32];
  snprintf(portPath, sizeof(portPath), "/sys/class/infiniband/%s/ports/%d", device, port);
  (void)ncclOsTopoGetStrFromSys(portPath, "link_layer", linkLayer, sizeof(linkLayer));
  if (strcmp(linkLayer, "Ethernet") != 0) return false;
  *gidIndex = ncclParamIbGidIndex();
  if (*gidIndex != NCCL_PARAM_VAL_AUTO) return true;
  if (!selectFromTable) return false;
  const std::vector<GidEntry> table = readGidTable(portPath);
  if (table.empty()) return false;
  const char* family = ncclGetEnv("NCCL_IB_ADDR_FAMILY");
  const bool ipv6 = family != nullptr && strcmp(family, "AF_INET6") == 0;
  const GidRange range = parseGidRange(ncclGetEnv("NCCL_IB_ADDR_RANGE"), ipv6);
  *gidIndex = selectGidIndex(table, ipv6, ncclParamIbRoceVersionNum(), range);
  return true;
}

static void discoverConnection(const ncclComm* comm, LocalInfo* local) {
  const bool builtIn = comm->ncclNet == &ncclNetIb;
  local->sl = connectionSetting(ncclParamIbSl(), comm->config.trafficClass);
  local->tc = connectionSetting(ncclParamIbTc(), comm->config.trafficClass);
  local->ginTc = connectionSetting(ncclParamGinIbTc(), local->tc);
  local->ginSl = connectionSetting(ncclParamIbSl(), local->ginTc);
  local->strictOrdering = local->tool.strictOrdering && ncclParamIbPciRelaxedOrdering() == 0;
  local->inOrderRecv &= (builtIn || ncclGetEnv("NCCL_IB_OOO_RQ") != nullptr) && ncclParamIbOooRq() == 0;
}

static void discoverLocal(ncclComm* comm, LocalInfo* local) {
  memset(local, 0, sizeof(*local));
  if (gethostname(local->hostname, sizeof(local->hostname) - 1) != 0) return;
  int exitCode = probeCapabilities(local);
  if (!local->tool.available) {
    INFO(NCCL_DIAG, "net bw: rank %d (%s): ib_write_bw unavailable or unsupported (probe exit %d) in comm 0x%lx",
         comm->rank, local->hostname, exitCode, (unsigned long)comm->commHash);
  }
  discoverConnection(comm, local);
  local->dmaBufSupport = comm->dmaBufSupport;
}

using IbBwEndpointKey = std::pair<std::string, int>;

static void addMemoryOptions(const ncclComm* comm, const LocalInfo& local, const ncclDiagNetBackend& backend,
                             int ptrSupport, bool dataDirect, const bool gpuAllowed[2], ncclDiagNetDev* dev) {
  ncclDiagNetMemoryConfig option = {};
  option.available = true;
  option.sl = backend.category == ncclDiagGin ? local.ginSl : local.sl;
  option.tc = backend.category == ncclDiagNet ? local.tc : local.ginTc;
  if (option.sl >= 0) option.sl &= 0xf;
  option.dataDirect = dataDirect;
  option.builtIn = backend.name == "IB" || backend.name == "RMA_IB_PROXY" || backend.name == "GIN_IB_GDAKI";
  for (int side = 0; side < 2; side++) {
    bool cuda = gpuAllowed[side] && local.tool.cuda && comm->cudaDev >= 0;
    bool available[IbBwMemoryModeCount] = {
      (ptrSupport & NCCL_PTR_HOST) != 0, cuda && (ptrSupport & NCCL_PTR_CUDA) && comm->peerInfo[comm->rank].gdrSupport,
      cuda && (ptrSupport & NCCL_PTR_DMABUF) && local.tool.dmabuf && local.dmaBufSupport
    };
    for (int mode = 0; mode < IbBwMemoryModeCount; mode++) {
      auto& selected = dev->options[side][mode];
      if (available[mode] && (!selected.available || (mode == IbBwCudaDmaBuf && local.tool.dataDirect && dataDirect &&
                                                      !selected.dataDirect))) {
        selected = option;
      }
    }
  }
}

static void prepareLocalConfigurations(ncclComm* comm, const LocalInfo& local, ncclDiagNetInventory* inventory) {
  if (inventory->backends.empty() || inventory->backends.front().category != ncclDiagNet) return;
  auto& net = inventory->backends.front();
  int gpu = -1;
  ncclResult_t result;
  NOWARN(result = ncclTopoRankToIndex(comm->topo, comm->rank, &gpu, false), NCCL_DIAG);
  if (result != ncclSuccess) gpu = -1;

  for (auto& mergedDev : net.mergedDevs) {
    const auto& topo = mergedDev.topo;
    int device = -1;
    NOWARN(result = ncclTopoIdToIndex(comm->topo, NET, topo.topoId, &device), NCCL_DIAG);
    bool direct = false;
    if (result == ncclSuccess && gpu >= 0 && comm->topo->nodes[GPU].nodes[gpu].paths[NET] != nullptr) {
      int type = comm->topo->nodes[GPU].nodes[gpu].paths[NET][device].type;
      direct = type != PATH_PXN && type != PATH_DIS;
    }
    bool netGpu[2] = {};
    for (int side = 0; side < 2 && direct; side++) {
      ncclTopoGdrMode gdr;
      NOWARN(result = ncclTopoCheckGdr(comm->topo, comm->rank, topo.topoId, side, &gdr), NCCL_DIAG);
      netGpu[side] = result == ncclSuccess && gdr != ncclTopoGdrModeDisable;
    }
    const auto* props = ncclDiagGetPluginProperties(net, mergedDev.topo.mergedDev);
    for (auto& dev : mergedDev.devs) {
      if (dev.status != ncclDiagNetResolved) continue;
      const auto* devProps = ncclDiagGetPluginProperties(net, dev.pluginDev);
      if (props != nullptr && devProps != nullptr) {
        addMemoryOptions(comm, local, net, props->ptrSupport & devProps->ptrSupport, dev.dataDirect, netGpu, &dev);
      }
      // Auxiliary options enrich assigned NET endpoints without introducing additional rank candidates.
      const bool auxiliaryGpu[2] = {direct, direct};
      for (size_t b = 1; b < inventory->backends.size(); b++) {
        const auto& backend = inventory->backends[b];
        for (const auto& source : backend.mergedDevs) {
          const auto* sourceProps = ncclDiagGetPluginProperties(backend, source.topo.mergedDev);
          if (sourceProps == nullptr) continue;
          for (const auto& endpoint : source.devs) {
            if (endpoint.status != ncclDiagNetResolved || endpoint.rdmaDevice != dev.rdmaDevice ||
                endpoint.rdmaPort != dev.rdmaPort)
              continue;
            const auto* endpointProps = ncclDiagGetPluginProperties(backend, endpoint.pluginDev);
            if (endpointProps != nullptr) {
              addMemoryOptions(comm, local, backend, sourceProps->ptrSupport & endpointProps->ptrSupport,
                               endpoint.dataDirect, auxiliaryGpu, &dev);
            }
          }
        }
      }
    }
  }
}

static unsigned int supportedMemoryModes(const LocalInfo& local, const ncclDiagNetPeerDev& dev, bool server) {
  if (!local.tool.available || !isSafeShellArgument(local.hostname, sizeof(local.hostname))) return 0;
  unsigned int modes = 0;
  for (int mode = 0; mode < IbBwMemoryModeCount; mode++) {
    if (dev.options[server ? 0 : 1][mode].available) modes |= 1u << mode;
  }
  return modes;
}

static IbBwEndpointConfig makeEndpointConfig(const LocalInfo& local, const ncclDiagNetPeerInventories& peers,
                                             const ncclDiagNetMergedDevRef& ref, int devIndex, IbBwMemoryMode memory,
                                             bool server) {
  const auto& dev = peers.mergedDevs(ref.rank)[ref.mergedDevIndex].devs[devIndex];
  const auto& option = dev.options[server ? 0 : 1][memory];
  IbBwEndpointConfig config = {};
  config.origin = ref;
  config.devIndex = devIndex;
  config.sl = option.sl;
  config.tc = option.tc;
  config.strictOrdering = local.strictOrdering;
  config.dataDirect = memory == IbBwCudaDmaBuf && local.tool.dataDirect && option.dataDirect;
  config.builtIn = option.builtIn;
  return config;
}

static bool isRailRotation(const ncclDiagNetPeerInventories& peers, const ncclDiagNetMergedDevPlan& mergedDevPlan,
                           const std::vector<ncclDiagNetMergedDevPair>& mergedDevPairs,
                           const ncclDiagPhysicalNetPair& pair) {
  for (const auto& origin : pair.origins) {
    const auto& mergedDevPair = mergedDevPairs[origin.mergedDevPairIndex];
    const auto& serverRef = mergedDevPair.server->origins.front();
    const auto& clientRef = mergedDevPair.client->origins.front();
    const auto& backend = peers.ranks[serverRef.rank];
    const auto& server = peers.mergedDevs(serverRef.rank)[serverRef.mergedDevIndex].topo;
    const auto& client = peers.mergedDevs(clientRef.rank)[clientRef.mergedDevIndex].topo;
    const auto& hostPair = mergedDevPlan.hostPairs[mergedDevPair.hostPairIndex];
    int firstRail = server.railId, nextRail = server.railId;
    bool found = false, hasNext = false, hasAnchor = false;
    for (const auto& group : mergedDevPlan.hosts[hostPair.clientHost].groups) {
      if (strcmp(group.backend->name, backend.name) != 0 || group.planeId != server.planeId) continue;
      if (!found || group.railId < firstRail) firstRail = group.railId;
      found = true;
      hasAnchor |= group.railId == server.railId;
      if (group.railId > server.railId && (!hasNext || group.railId < nextRail)) {
        nextRail = group.railId;
        hasNext = true;
      }
    }
    if (hasAnchor && client.railId != server.railId && client.railId == (hasNext ? nextRail : firstRail)) return true;
  }
  return false;
}

static ncclResult_t selectPairConfigurations(
  const ncclComm* comm, const LocalInfo* rankInfo, const ncclDiagNetPeerInventories& peers,
  const ncclDiagNetMergedDevPlan& mergedDevPlan, const std::vector<ncclDiagNetMergedDevPair>& mergedDevPairs,
  const std::vector<ncclDiagPhysicalNetPair>& pairs, std::vector<IbBwPairConfig>* configurations) {
  const int chunkSize = comm->p2pChunkSize;
  const int qps = ncclParamIbQpsPerConn();
  if (chunkSize < 1 || qps < 1) return ncclInvalidArgument;
  try {
    std::vector<IbBwPairConfig> selected(pairs.size());
    std::map<std::pair<uint64_t, int64_t>, size_t> gpuUses;
    auto gpuKey = [&](int rank) {
      const auto& peer = comm->peerInfo[rank];
      return std::make_pair(peer.hostHash, peer.busId);
    };
    for (size_t p = 0; p < pairs.size(); p++) {
      if (!pairs[p].sameRail && !isRailRotation(peers, mergedDevPlan, mergedDevPairs, pairs[p])) continue;
      auto& best = selected[p];
      std::tuple<int, int, size_t, size_t, int, int> bestScore;
      for (const auto& origin : pairs[p].origins) {
        const auto& mergedDevPair = mergedDevPairs[origin.mergedDevPairIndex];
        for (const auto& serverRef : mergedDevPair.server->origins) {
          const auto& serverInfo = rankInfo[serverRef.rank];
          const auto& server = peers.mergedDevs(serverRef.rank)[serverRef.mergedDevIndex];
          unsigned int serverModes = supportedMemoryModes(serverInfo, server.devs[origin.devIndex], true);
          if (serverModes == 0) continue;
          for (const auto& clientRef : mergedDevPair.client->origins) {
            const auto& clientInfo = rankInfo[clientRef.rank];
            const auto& client = peers.mergedDevs(clientRef.rank)[clientRef.mergedDevIndex];
            unsigned int modes = serverModes & supportedMemoryModes(clientInfo, client.devs[origin.devIndex], false);
            if (modes == 0) continue;
            int nDevs = std::max(server.nDevs, client.nDevs);
            int size = chunkSize / nDevs + (chunkSize % nDevs != 0);

            IbBwPairConfig candidate = {};
            candidate.available = true;
            candidate.memory = (modes & (1u << IbBwCudaDmaBuf)) ? IbBwCudaDmaBuf :
                               (modes & (1u << IbBwCuda))       ? IbBwCuda :
                                                                  IbBwHost;
            candidate.server =
              makeEndpointConfig(serverInfo, peers, serverRef, origin.devIndex, candidate.memory, true);
            candidate.client =
              makeEndpointConfig(clientInfo, peers, clientRef, origin.devIndex, candidate.memory, false);
            candidate.messageBytes = size;
            candidate.qps = qps;
            candidate.inOrderRecv = serverInfo.inOrderRecv && clientInfo.inOrderRecv;
            size_t serverUses = gpuUses[gpuKey(serverRef.rank)];
            size_t clientUses = gpuUses[gpuKey(clientRef.rank)];
            auto score = std::make_tuple(-(int)candidate.memory, // CUDA+DMA-BUF > CUDA > host.
                                         -((int)candidate.server.dataDirect +
                                           (int)candidate.client.dataDirect), // More Data Direct endpoints.
                                         serverUses, // Fewer assignments on the server GPU.
                                         clientUses, // Then fewer assignments on the client GPU.
                                         serverRef.rank, // Lower server rank breaks ties.
                                         clientRef.rank); // Then lower client rank.
            if (!best.available || score < bestScore) {
              best = candidate;
              bestScore = score;
            }
          }
        }
      }
      if (best.available) {
        gpuUses[gpuKey(best.server.origin.rank)]++;
        gpuUses[gpuKey(best.client.origin.rank)]++;
      }
    }
    *configurations = std::move(selected);
  } catch (const std::bad_alloc&) {
    return ncclSystemError;
  } catch (const std::length_error&) {
    return ncclSystemError;
  }
  return ncclSuccess;
}

static bool buildCommand(char* out, int outSize, const ncclComm* comm, const LocalInfo* rankInfo,
                         const ncclDiagPhysicalNetPair& pair, const IbBwPairConfig& config, bool server, int port) {
  const auto& endpoint = server ? pair.server : pair.client;
  const auto& settings = server ? config.server : config.client;
  const char* hostname = rankInfo[config.server.origin.rank].hostname;
  if (!isSafeShellArgument(endpoint.rdmaDevice.c_str(), endpoint.rdmaDevice.size() + 1) ||
      (!server && !isSafeShellArgument(hostname, IB_BW_HOSTNAME_SIZE)))
    return false;
  int gidIndex;
  bool hasGidIndex = roceGidIndex(endpoint.rdmaDevice.c_str(), endpoint.rdmaPort, settings.builtIn, &gidIndex);
  char options[256] = "";
  int used = 0;
  if (hasGidIndex) used += snprintf(options + used, sizeof(options) - used, " -x %d", gidIndex);
  if (settings.sl > 0) used += snprintf(options + used, sizeof(options) - used, " -S %d", settings.sl & 0xf);
  if (settings.tc > 0) used += snprintf(options + used, sizeof(options) - used, " --tclass=%d", settings.tc);
  if (settings.strictOrdering) used += snprintf(options + used, sizeof(options) - used, " --disable_pcie_relaxed");
  if (config.inOrderRecv) used += snprintf(options + used, sizeof(options) - used, " --no_enhanced_reorder");
  if (config.memory != IbBwHost) {
    used += snprintf(options + used, sizeof(options) - used, " --use_cuda=%d%s%s",
                     comm->peerInfo[settings.origin.rank].cudaDev,
                     config.memory == IbBwCudaDmaBuf ? " --use_cuda_dmabuf" : "",
                     settings.dataDirect ? " --use_data_direct" : "");
  }
  int n = snprintf(out, outSize, "ib_write_bw -d %s -i %d -s %d --report_gbits -q %d -p %d -n %d%s%s%s",
                   endpoint.rdmaDevice.c_str(), endpoint.rdmaPort, config.messageBytes, config.qps, port, IB_BW_ITERS,
                   options, server ? "" : " ", server ? "" : hostname);
  return n > 0 && n < outSize;
}

// Finds the "#bytes #iterations peak average" result row and extracts the average bandwidth.
static bool parseBandwidth(const char* output, double& average) {
  for (const char* line = output; line != nullptr && *line != '\0';) {
    double peak;
    if (sscanf(line, "%*u %*u %lf %lf", &peak, &average) == 2 && isfinite(peak) && isfinite(average)) return true;
    line = strchr(line, '\n');
    if (line != nullptr) line++;
  }
  return false;
}

static bool allRanksOk(ncclComm* comm, bool* votes, bool localOk, bool& transportOk) {
  bool ok;
  transportOk = ncclDiagAllRanksReady(comm, votes, localOk, &ok) == ncclSuccess;
  return ok;
}

// A measurement is an outlier when it deviates by more than 20% from the median.
static bool bandwidthOutlier(double value, double median) {
  return value < 0.8 * median || value > 1.2 * median;
}

struct IbBwBatch {
  std::vector<size_t> pairs;
};

static ncclResult_t buildSchedule(const ncclDiagNetMergedDevPlan& mergedDevPlan,
                                  const std::vector<ncclDiagNetMergedDevPair>& mergedDevPairs,
                                  const std::vector<ncclDiagPhysicalNetPair>& pairs,
                                  const std::vector<IbBwPairConfig>& configurations, std::vector<IbBwBatch>* batches) {
  try {
    using EndpointKey = std::tuple<size_t, std::string, int>;
    std::vector<IbBwBatch> scheduled;
    for (int phase = 0; phase < 2; phase++) {
      IbBwBatch batch;
      std::set<EndpointKey> occupied;
      std::vector<size_t> serverCounts(mergedDevPlan.hosts.size(), 0);
      for (size_t p = 0; p < pairs.size(); p++) {
        if (!configurations[p].available) continue;
        const auto& pair = pairs[p];
        size_t h = mergedDevPairs[pair.origins.front().mergedDevPairIndex].hostPairIndex;
        if (mergedDevPlan.hostPairs[h].phase != phase) continue;
        auto server = std::make_tuple(pair.server.hostIndex, pair.server.rdmaDevice, pair.server.rdmaPort);
        auto client = std::make_tuple(pair.client.hostIndex, pair.client.rdmaDevice, pair.client.rdmaPort);
        if (serverCounts[pair.server.hostIndex] >= IB_BW_PORT_SPAN || occupied.count(server) != 0 ||
            occupied.count(client) != 0)
          continue;
        occupied.insert(std::move(server));
        occupied.insert(std::move(client));
        serverCounts[pair.server.hostIndex]++;
        batch.pairs.push_back(p);
      }
      if (!batch.pairs.empty()) scheduled.push_back(std::move(batch));
    }
    *batches = std::move(scheduled);
  } catch (const std::bad_alloc&) {
    return ncclSystemError;
  } catch (const std::length_error&) {
    return ncclSystemError;
  }
  return ncclSuccess;
}

enum IbBwRunStatus {
  IbBwNotRun,
  IbBwPassed,
  IbBwCommandFailed,
  IbBwLaunchFailed,
  IbBwToolFailed,
  IbBwTimedOut,
  IbBwServerUnavailable,
  IbBwNoBandwidth
};

struct IbBwPairResult {
  double bandwidth = -1;
  IbBwRunStatus serverStatus = IbBwNotRun;
  IbBwRunStatus clientStatus = IbBwNotRun;
  int serverExitCode = -1;
  int clientExitCode = -1;
};

struct IbBwEndpointResult {
  size_t pairIndex;
  bool server;
  IbBwRunStatus status = IbBwNotRun;
  double bandwidth = -1;
  int exitCode = -1;
};

struct IbBwTask {
  std::thread worker;
  std::atomic<bool> ready{false};
  std::atomic<bool> done{false};
  bool notified = false;
  IbBwEndpointResult result;
  char command[IB_BW_COMMAND_BYTES];
  char output[IB_BW_TOOL_OUTPUT_BYTES];

  ~IbBwTask() {
    if (worker.joinable()) worker.join();
  }
};

static void serverListenLine(const char* line, void* opaque) {
  if (strstr(line, "Waiting for client") != nullptr) static_cast<IbBwTask*>(opaque)->ready.store(true);
}

static void startTask(IbBwTask* task, const ncclComm* comm, bool sameRail) {
  if (task->result.status != IbBwNotRun) {
    task->done.store(true);
    return;
  }
  try {
    task->worker = std::thread([task, comm] {
      int exitCode = ncclDiagChildRunStream(task->command, IB_BW_TIMEOUT_SEC, task->output, sizeof(task->output),
                                            task->result.server ? serverListenLine : nullptr, task);
      task->result.exitCode = exitCode;
      task->result.status = exitCode == 0 ? IbBwPassed : exitCode == 124 ? IbBwTimedOut : IbBwToolFailed;
      if (task->result.status == IbBwPassed && !task->result.server &&
          (!parseBandwidth(task->output, task->result.bandwidth) || task->result.bandwidth < 0)) {
        task->result.status = IbBwNoBandwidth;
      }
      if (task->result.status != IbBwPassed) {
        char excerpt[512];
        snprintf(excerpt, sizeof(excerpt), "%.*s", (int)sizeof(excerpt) - 1,
                 task->output[0] ? task->output : "<no output>");
        for (char* p = excerpt; *p != '\0'; p++)
          if (*p == '\n' || *p == '\r') *p = ' ';
        INFO(NCCL_DIAG, "net bw: pair=%zu %s rank=%d exit=%d in comm 0x%lx: tool output (beginning): %s",
             task->result.pairIndex, task->result.server ? "server" : "client", comm->rank, exitCode,
             (unsigned long)comm->commHash, excerpt);
      }
      task->done.store(true);
    });
    INFO(NCCL_DIAG, "net bw: [%s] pair=%zu %s rank=%d in comm 0x%lx: %s", sameRail ? "same-rail" : "cross-nic",
         task->result.pairIndex, task->result.server ? "server" : "client", comm->rank, (unsigned long)comm->commHash,
         task->command);
  } catch (const std::system_error&) {
    task->result.status = IbBwLaunchFailed;
    task->done.store(true);
  } catch (const std::bad_alloc&) {
    task->result.status = IbBwLaunchFailed;
    task->done.store(true);
  }
}

static ncclResult_t runSchedule(ncclComm* comm, const LocalInfo* rankInfo, bool* votes,
                                const ncclDiagNetPeerInventories& peers, const ncclDiagNetMergedDevPlan& mergedDevPlan,
                                const std::vector<ncclDiagPhysicalNetPair>& pairs,
                                const std::vector<IbBwPairConfig>& configurations,
                                const std::vector<IbBwBatch>& batches, std::vector<IbBwPairResult>* results,
                                bool* deadlineExpired) {
  std::vector<size_t> counts, hostPorts;
  std::unique_ptr<IbBwTask[]> tasks;
  ncclUniqueArrayPtr<IbBwEndpointResult> gathered;
  size_t stride = 0;
  bool prepared = true, transportOk;
  *deadlineExpired = false;
  try {
    results->resize(pairs.size());
    counts.resize(comm->nRanks);
    hostPorts.resize(mergedDevPlan.hosts.size());
    for (const auto& batch : batches) {
      std::fill(counts.begin(), counts.end(), 0);
      for (size_t p : batch.pairs) {
        stride = std::max(stride, ++counts[configurations[p].server.origin.rank]);
        stride = std::max(stride, ++counts[configurations[p].client.origin.rank]);
      }
    }
    if (stride > (size_t)INT_MAX / comm->nRanks / sizeof(IbBwEndpointResult)) prepared = false;
    if (prepared && stride != 0) {
      tasks.reset(new IbBwTask[stride]);
      prepared = ncclCalloc(gathered, (size_t)comm->nRanks * stride) == ncclSuccess;
    }
  } catch (const std::bad_alloc&) {
    prepared = false;
  } catch (const std::length_error&) {
    prepared = false;
  }
  if (!allRanksOk(comm, votes, prepared, transportOk)) return ncclSystemError;

  int64_t timeout = ncclParamDiagIbBwTimeout();
  if (timeout < 1) timeout = IB_BW_TIMEOUT_SEC;
  const uint64_t deadlineNs = clockNano() + (uint64_t)timeout * 1000000000ULL;
  for (const auto& batch : batches) {
    bool beforeDeadline = allRanksOk(comm, votes, clockNano() < deadlineNs, transportOk);
    if (!transportOk) return ncclSystemError;
    if (!beforeDeadline) {
      *deadlineExpired = true;
      break;
    }
    std::fill(counts.begin(), counts.end(), 0);
    std::fill(hostPorts.begin(), hostPorts.end(), 0);
    size_t nTasks = 0;
    bool haveServer = false, haveClient = false;
    prepared = true;
    try {
      for (size_t p : batch.pairs) {
        const auto& config = configurations[p];
        counts[config.server.origin.rank]++;
        counts[config.client.origin.rank]++;
        size_t slot = hostPorts[pairs[p].server.hostIndex]++;
        if (slot >= IB_BW_PORT_SPAN) prepared = false;
        bool server = comm->rank == config.server.origin.rank;
        bool client = comm->rank == config.client.origin.rank;
        if (!server && !client) continue;
        haveServer |= server;
        haveClient |= client;
        auto& task = tasks[nTasks++];
        task.ready.store(false);
        task.done.store(false);
        task.notified = false;
        task.result = {p, server, IbBwNotRun, -1, -1};
        int port = IB_BW_PORT_BASE + (comm->commHash % IB_BW_PORT_SPAN + slot) % IB_BW_PORT_SPAN;
        if (!buildCommand(task.command, sizeof(task.command), comm, rankInfo, pairs[p], config, server, port)) {
          task.result.status = IbBwCommandFailed;
        }
      }
    } catch (const std::bad_alloc&) {
      prepared = false;
    } catch (const std::length_error&) {
      prepared = false;
    }
    prepared &= !(haveServer && haveClient);
    if (!allRanksOk(comm, votes, prepared, transportOk)) return ncclSystemError;

    struct ReadyMessage {
      size_t pairIndex;
      bool ready;
    };
    // Each host has one role per batch. Receive any ready pair so one stalled server cannot delay the others.
    if (haveServer) {
      for (size_t t = 0; t < nTasks; t++) {
        startTask(&tasks[t], comm, pairs[tasks[t].result.pairIndex].sameRail);
      }
      size_t remaining = nTasks;
      while (remaining != 0) {
        bool progress = false;
        for (size_t t = 0; t < nTasks; t++) {
          auto& task = tasks[t];
          if (task.notified || (!task.ready.load() && !task.done.load())) continue;
          size_t p = task.result.pairIndex;
          ReadyMessage message = {p, task.ready.load() && !task.done.load()};
          NCCLCHECK(bootstrapSend(comm->bootstrap, configurations[p].client.origin.rank, IB_BW_SERVER_READY_TAG,
                                  &message, sizeof(message)));
          task.notified = true;
          remaining--;
          progress = true;
        }
        if (!progress) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    } else if (haveClient) {
      for (size_t received = 0; received < nTasks; received++) {
        ReadyMessage message;
        NCCLCHECK(bootstrapRecv(comm->bootstrap, -1, IB_BW_SERVER_READY_TAG, &message, sizeof(message)));
        size_t t = 0;
        while (t < nTasks && tasks[t].result.pairIndex != message.pairIndex) t++;
        if (t == nTasks || tasks[t].notified) return ncclInternalError;
        auto& task = tasks[t];
        task.notified = true;
        if (!message.ready && task.result.status == IbBwNotRun) task.result.status = IbBwServerUnavailable;
        startTask(&task, comm, pairs[task.result.pairIndex].sameRail);
      }
    }
    for (size_t t = 0; t < nTasks; t++) {
      if (tasks[t].worker.joinable()) tasks[t].worker.join();
      gathered[(size_t)comm->rank * stride + t] = tasks[t].result;
    }
    NCCLCHECK(bootstrapAllGather(comm->bootstrap, gathered.get(), (int)(stride * sizeof(IbBwEndpointResult))));
    for (int rank = 0; rank < comm->nRanks; rank++) {
      for (size_t t = 0; t < counts[rank]; t++) {
        const auto& endpoint = gathered[(size_t)rank * stride + t];
        auto& result = (*results)[endpoint.pairIndex];
        if (endpoint.server) {
          result.serverStatus = endpoint.status;
          result.serverExitCode = endpoint.exitCode;
        } else {
          result.clientStatus = endpoint.status;
          result.clientExitCode = endpoint.exitCode;
          result.bandwidth = endpoint.status == IbBwPassed ? endpoint.bandwidth : -1;
        }
      }
    }
  }
  return ncclSuccess;
}

static const char* runStatusName(IbBwRunStatus status) {
  switch (status) {
  case IbBwNotRun:
    return "not run";
  case IbBwPassed:
    return "completed";
  case IbBwCommandFailed:
    return "cannot prepare command";
  case IbBwLaunchFailed:
    return "cannot start tool worker";
  case IbBwToolFailed:
    return "tool run failed";
  case IbBwTimedOut:
    return "tool run timed out";
  case IbBwServerUnavailable:
    return "server did not start";
  case IbBwNoBandwidth:
    return "no valid bandwidth data";
  }
  return "unknown";
}

static int endpointMemoryMode(IbBwMemoryMode mode, bool dataDirect) {
  return mode == IbBwHost ? MEMORY_HOST :
         mode == IbBwCuda ? MEMORY_CUDA :
         dataDirect       ? MEMORY_CUDA_DMABUF_DATA_DIRECT :
                            MEMORY_CUDA_DMABUF;
}

static ncclDiagNetMergedDevMatch findMergedDevPeerMatch(const ncclDiagNetMergedDevGroup& group,
                                                        const ncclDiagNetHost& peer) {
  ncclDiagNetMergedDevMatch match = ncclDiagNetNoCompatiblePeerDevices;
  for (const auto& other : peer.groups) {
    match = std::max(match, ncclDiagMatchNetMergedDevGroups(group, other));
    if (match == ncclDiagNetMatch) return match;
  }
  return match;
}

static void reportAuxiliaryCoverage(const ncclComm* comm, const LocalInfo& local, const ncclDiagNetInventory& inventory,
                                    const ncclDiagNetPeerInventories& peers) {
  const uint64_t host = comm->peerInfo[comm->rank].hostHash;
  std::set<IbBwEndpointKey> netEndpoints;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    if (comm->peerInfo[rank].hostHash != host) continue;
    for (int d = 0; d < peers.ranks[rank].nMergedDevs; d++) {
      const auto& mergedDev = peers.mergedDevs(rank)[d];
      for (int m = 0; m < mergedDev.nDevs; m++) {
        const auto& dev = mergedDev.devs[m];
        if (dev.status == ncclDiagNetResolved) netEndpoints.emplace(dev.rdmaDevice, dev.rdmaPort);
      }
    }
  }
  for (const auto& backend : inventory.backends) {
    if (backend.category == ncclDiagNet) continue;
    const int index = backend.category == ncclDiagRma ? 0 : 1;
    int reporter = -1;
    for (int rank = 0; rank < comm->nRanks; rank++) {
      if (comm->peerInfo[rank].hostHash != host || !peers.ranks[rank].auxiliaryPresent[index]) continue;
      if (reporter == -1) reporter = rank;
      if (peers.ranks[rank].auxiliaryQueryResult[index] == ncclSuccess) {
        reporter = rank;
        break;
      }
    }
    if (reporter != comm->rank) continue;
    std::set<IbBwEndpointKey> extraEndpoints;
    bool queryFailed = false, unresolved = false;
    for (int rank = 0; rank < comm->nRanks; rank++) {
      if (comm->peerInfo[rank].hostHash != host || !peers.ranks[rank].auxiliaryPresent[index]) continue;
      queryFailed |= peers.ranks[rank].auxiliaryQueryResult[index] != ncclSuccess;
      unresolved |= peers.ranks[rank].auxiliaryUnresolved[index];
      for (int e = 0; e < peers.ranks[rank].nAuxiliaryEndpoints; e++) {
        const auto& dev = peers.auxiliaryEndpoints(rank)[e];
        if (dev.category != backend.category) continue;
        IbBwEndpointKey endpoint(dev.rdmaDevice, dev.rdmaPort);
        if (netEndpoints.count(endpoint) == 0) extraEndpoints.insert(std::move(endpoint));
      }
    }
    const char* category = backend.category == ncclDiagRma ? "RMA" : "GIN";
    if (queryFailed || unresolved) {
      DIAG_PRINT("NCCL DIAG [INFO] net bw: %s backend %s coverage on %s could not be fully checked (%s) "
                 "in comm 0x%lx",
                 category, backend.name.c_str(), local.hostname,
                 queryFailed ? "device query failed" : "endpoint mapping unavailable", (unsigned long)comm->commHash);
    }
    if (!extraEndpoints.empty()) {
      const auto& example = *extraEndpoints.begin();
      DIAG_PRINT(
        "NCCL DIAG [INFO] net bw: %s backend %s has %zu locally assigned endpoints on %s outside NET coverage; "
        "not covered by this check (e.g. %s:%d) in comm 0x%lx",
        category, backend.name.c_str(), extraEndpoints.size(), local.hostname, example.first.c_str(), example.second,
        (unsigned long)comm->commHash);
    }
  }
}

static ncclResult_t reportPairResults(
  const ncclComm* comm, const LocalInfo* rankInfo, const ncclDiagNetPeerInventories& peers,
  const ncclDiagNetMergedDevPlan& mergedDevPlan, const std::vector<ncclDiagNetMergedDevPair>& mergedDevPairs,
  const std::vector<ncclDiagPhysicalNetPair>& pairs, const std::vector<IbBwPairConfig>& configurations,
  const std::vector<IbBwBatch>& batches, const std::vector<IbBwPairResult>& results, bool deadlineExpired) {
  if (comm->rank != 0) return ncclSuccess;
  try {
    const bool detailsVisible = ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_DIAG, ncclDebugMask);
    const char* hint = detailsVisible ? "" : "; for details, rerun with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=DIAG";
    std::string issues;
    auto append = [&](const std::string& reason) {
      if (!issues.empty()) issues += "; ";
      issues += reason;
    };
    auto appendCount = [&](size_t count, const char* reason) {
      if (count != 0) append(std::string(reason) + ": " + std::to_string(count));
    };

    // Summarize missing inventory and unresolved endpoints once per reason.
    bool queryFailed = false, emptyHost = false;
    bool resolveIssues[ncclDiagNetMultiplePorts + 1] = {};
    for (int rank = 0; rank < comm->nRanks; rank++) queryFailed |= peers.ranks[rank].queryResult != ncclSuccess;
    for (const auto& host : mergedDevPlan.hosts) {
      emptyHost |= host.groups.empty();
      for (const auto& group : host.groups) {
        for (const auto& view : group.mergedDevs) {
          const auto& ref = view.origins.front();
          const auto& mergedDev = peers.mergedDevs(ref.rank)[ref.mergedDevIndex];
          resolveIssues[mergedDev.status] = true;
          for (int m = 0; m < mergedDev.nDevs; m++) {
            resolveIssues[mergedDev.devs[m].status] = true;
          }
        }
      }
    }
    if (queryFailed) append("NET device inventory unavailable");
    if (emptyHost) append("no assigned logical devices on some hosts");
    if (resolveIssues[ncclDiagNetUnsupportedBackend]) append("unsupported backend mapping");
    if (!queryFailed && resolveIssues[ncclDiagNetPropertiesUnavailable]) append("device properties unavailable");
    if (resolveIssues[ncclDiagNetInvalidMembership]) append("physical membership unavailable");
    if (resolveIssues[ncclDiagNetRdmaDeviceUnavailable]) append("RDMA devices unavailable");
    if (resolveIssues[ncclDiagNetPortsUnavailable]) append("RDMA ports unavailable");
    if (resolveIssues[ncclDiagNetMultiplePorts]) append("multiple RDMA ports per device (unsupported)");

    // Count missing backend/plane/rail matches; log capped group details through INFO(NCCL_DIAG).
    size_t unmatched[ncclDiagNetMatch] = {};
    size_t matchDetails = 0;
    std::set<std::tuple<size_t, size_t, size_t>> unmatchedGroups;
    const char* matchNames[] = {"matching backend", "matching topology plane", "matching topology rail"};
    for (const auto& hostPair : mergedDevPlan.hostPairs) {
      for (int side = 0; side < 2; side++) {
        size_t hostIndex = side == 0 ? hostPair.serverHost : hostPair.clientHost;
        size_t peerIndex = side == 0 ? hostPair.clientHost : hostPair.serverHost;
        const auto& host = mergedDevPlan.hosts[hostIndex];
        const auto& peer = mergedDevPlan.hosts[peerIndex];
        for (size_t g = 0; g < host.groups.size(); g++) {
          const auto& group = host.groups[g];
          auto match = findMergedDevPeerMatch(group, peer);
          if (match == ncclDiagNetMatch || !unmatchedGroups.emplace(hostIndex, peerIndex, g).second) continue;
          unmatched[match]++;
          if (++matchDetails <= IB_BW_DETAIL_LIMIT) {
            INFO(NCCL_DIAG, "net bw: %s backend=%s rail=%d plane=%d has no %s on %s in comm 0x%lx",
                 rankInfo[host.ranks.front()].hostname, group.backend->name, group.railId, group.planeId,
                 matchNames[match], rankInfo[peer.ranks.front()].hostname, (unsigned long)comm->commHash);
          }
        }
      }
    }
    appendCount(unmatched[ncclDiagNetNoCompatiblePeerDevices], "logical groups without a matching backend");
    appendCount(unmatched[ncclDiagNetNoMatchingPlane], "logical groups without a matching topology plane");
    appendCount(unmatched[ncclDiagNetNoMatchingRail], "logical groups without a matching topology rail");
    if (matchDetails > IB_BW_DETAIL_LIMIT) {
      INFO(NCCL_DIAG, "net bw: %zu additional logical groups have no matching peer in comm 0x%lx",
           matchDetails - IB_BW_DETAIL_LIMIT, (unsigned long)comm->commHash);
    }

    // Credit cross-rail coverage from every scheduled origin, including pairs run in same-rail batches.
    std::vector<bool> scheduled(pairs.size(), false), crossCovered(mergedDevPlan.hostPairs.size(), false);
    for (const auto& batch : batches) {
      for (size_t p : batch.pairs) scheduled[p] = true;
    }
    for (size_t p = 0; p < pairs.size(); p++) {
      if (!scheduled[p]) continue;
      for (const auto& origin : pairs[p].origins) {
        const auto& mergedDevPair = mergedDevPairs[origin.mergedDevPairIndex];
        const auto& aRef = mergedDevPair.server->origins.front();
        const auto& bRef = mergedDevPair.client->origins.front();
        const auto& a = peers.mergedDevs(aRef.rank)[aRef.mergedDevIndex];
        const auto& b = peers.mergedDevs(bRef.rank)[bRef.mergedDevIndex];
        if (a.topo.railId != b.topo.railId) crossCovered[mergedDevPair.hostPairIndex] = true;
      }
    }
    // Summarize pairing failures and host pairs with no scheduled cross-rail test.
    bool unequalCounts = false, pairingUnavailable = false, unsupportedPairing = false;
    std::vector<bool> crossMissing(mergedDevPlan.hostPairs.size(), false);
    for (const auto& mergedDevPair : mergedDevPairs) {
      const auto& aRef = mergedDevPair.server->origins.front();
      const auto& bRef = mergedDevPair.client->origins.front();
      const auto& a = peers.mergedDevs(aRef.rank)[aRef.mergedDevIndex];
      const auto& b = peers.mergedDevs(bRef.rank)[bRef.mergedDevIndex];
      if (a.topo.railId != b.topo.railId) {
        if (crossCovered[mergedDevPair.hostPairIndex]) continue;
        crossMissing[mergedDevPair.hostPairIndex] = true;
      }
      unsupportedPairing |= mergedDevPair.status == ncclDiagNetPairUnsupportedBackend;
      pairingUnavailable |= mergedDevPair.status == ncclDiagNetPairMembershipUnavailable;
      unequalCounts |= mergedDevPair.status == ncclDiagNetPairUnequalMemberCounts;
    }
    if (unsupportedPairing && !resolveIssues[ncclDiagNetUnsupportedBackend]) append("unsupported backend pairing");
    if (pairingUnavailable && !resolveIssues[ncclDiagNetInvalidMembership] && !queryFailed) {
      append("logical-device membership unavailable for pairing");
    }
    if (unequalCounts) append("unequal physical member counts");
    appendCount(std::count(crossMissing.begin(), crossMissing.end(), true),
                "host pairs without a scheduled cross-rail test");
    if (issues.empty()) {
      appendCount(std::count_if(mergedDevPlan.hostPairs.begin(), mergedDevPlan.hostPairs.end(),
                                [](const ncclDiagNetHostPair& pair) { return pair.groupPairs.empty(); }),
                  "host pairs without eligible tests");
    }

    size_t unavailable = 0, failed = 0, timedOut = 0, notRun = 0, planeConflicts = 0, dataDirectFallback = 0;
    size_t unavailableTools = 0, unavailableMemory = 0, invalidHostnames = 0, skipped = 0;
    bool missingDataDirectFlag = false, missingDataDirectMemory = false;
    for (size_t p = 0; p < pairs.size(); p++) {
      const auto& pair = pairs[p];
      const auto& config = configurations[p];
      // Count each physical-plane inconsistency once, without changing pairing.
      bool conflict = false;
      for (const auto& origin : pair.origins) {
        const auto& mergedDevPair = mergedDevPairs[origin.mergedDevPairIndex];
        const auto& aRef = mergedDevPair.server->origins.front();
        const auto& bRef = mergedDevPair.client->origins.front();
        const auto& aMergedDev = peers.mergedDevs(aRef.rank)[aRef.mergedDevIndex];
        const auto& bMergedDev = peers.mergedDevs(bRef.rank)[bRef.mergedDevIndex];
        const auto& a = aMergedDev.devs[origin.devIndex];
        const auto& b = bMergedDev.devs[origin.devIndex];
        if (!conflict && a.planeId != NCCL_NET_ID_UNDEF && b.planeId != NCCL_NET_ID_UNDEF && a.planeId != b.planeId) {
          conflict = true;
        }
      }
      if (conflict) planeConflicts++;
      // Summarize unavailable same-rail configurations by cause; log capped pair details.
      if (!config.available) {
        if (pair.sameRail) {
          bool validHosts = false, usableTools = false;
          for (const auto& origin : pair.origins) {
            const auto& mergedDevPair = mergedDevPairs[origin.mergedDevPairIndex];
            bool hosts[2] = {}, tools[2] = {};
            for (int side = 0; side < 2; side++) {
              const auto& view = side == 0 ? *mergedDevPair.server : *mergedDevPair.client;
              for (const auto& ref : view.origins) {
                const auto& info = rankInfo[ref.rank];
                bool valid = isSafeShellArgument(info.hostname, sizeof(info.hostname));
                hosts[side] |= valid;
                tools[side] |= valid && info.tool.available;
              }
            }
            validHosts |= hosts[0] && hosts[1];
            usableTools |= tools[0] && tools[1];
          }
          const char* reason;
          if (!validHosts) {
            invalidHostnames++;
            reason = "invalid or unavailable hostnames";
          } else if (!usableTools) {
            unavailableTools++;
            reason = "ib_write_bw unavailable or unsupported";
          } else {
            unavailableMemory++;
            reason = "no common usable memory mode";
          }
          if (++unavailable <= IB_BW_DETAIL_LIMIT) {
            INFO(NCCL_DIAG, "net bw: %s/%s:%d - %s/%s:%d: %s in comm 0x%lx",
                 rankInfo[mergedDevPlan.hosts[pair.server.hostIndex].ranks.front()].hostname,
                 pair.server.rdmaDevice.c_str(), pair.server.rdmaPort,
                 rankInfo[mergedDevPlan.hosts[pair.client.hostIndex].ranks.front()].hostname,
                 pair.client.rdmaDevice.c_str(), pair.client.rdmaPort, reason, (unsigned long)comm->commHash);
          }
        }
        continue;
      }
      // Summarize unscheduled same-rail pairs; log capped pair details.
      if (!scheduled[p]) {
        if (pair.sameRail && ++skipped <= IB_BW_DETAIL_LIMIT) {
          INFO(NCCL_DIAG, "net bw: same-rail %s/%s:%d - %s/%s:%d: skipped by the single-batch limit in comm 0x%lx",
               rankInfo[config.server.origin.rank].hostname, pair.server.rdmaDevice.c_str(), pair.server.rdmaPort,
               rankInfo[config.client.origin.rank].hostname, pair.client.rdmaDevice.c_str(), pair.client.rdmaPort,
               (unsigned long)comm->commHash);
        }
        continue;
      }
      // Count failures, timeouts, and tests not run; log capped endpoint failure details.
      const auto& result = results[p];
      if (result.serverStatus != IbBwPassed || result.clientStatus != IbBwPassed) {
        if (result.serverStatus == IbBwNotRun && result.clientStatus == IbBwNotRun) notRun++;
        else {
          failed++;
          if (failed <= IB_BW_DETAIL_LIMIT) {
            INFO(NCCL_DIAG,
                 "net bw: server_rank=%d %s/%s:%d memory=%s (%s, exit=%d), client_rank=%d %s/%s:%d "
                 "memory=%s (%s, exit=%d) in comm 0x%lx",
                 config.server.origin.rank, rankInfo[config.server.origin.rank].hostname,
                 pair.server.rdmaDevice.c_str(), pair.server.rdmaPort,
                 memoryModeName(endpointMemoryMode(config.memory, config.server.dataDirect)),
                 runStatusName(result.serverStatus), result.serverExitCode, config.client.origin.rank,
                 rankInfo[config.client.origin.rank].hostname, pair.client.rdmaDevice.c_str(), pair.client.rdmaPort,
                 memoryModeName(endpointMemoryMode(config.memory, config.client.dataDirect)),
                 runStatusName(result.clientStatus), result.clientExitCode, (unsigned long)comm->commHash);
          }
        }
        if (result.serverStatus == IbBwTimedOut || result.clientStatus == IbBwTimedOut) timedOut++;
      }
      // Summarize Data Direct fallbacks by cause; log the affected endpoint configurations.
      bool fallback = false;
      for (int side = 0; side < 2; side++) {
        const auto& endpoint = side == 0 ? config.server : config.client;
        const auto& ref = endpoint.origin;
        const auto& dev = peers.mergedDevs(ref.rank)[ref.mergedDevIndex].devs[endpoint.devIndex];
        if (!dev.options[side][config.memory].dataDirect || endpoint.dataDirect) continue;
        fallback = true;
        missingDataDirectFlag |= !rankInfo[ref.rank].tool.dataDirect;
        missingDataDirectMemory |= rankInfo[ref.rank].tool.dataDirect;
        if (dataDirectFallback < IB_BW_DETAIL_LIMIT) {
          INFO(NCCL_DIAG, "net bw: rank %d (%s) device=%s:%d: %s; configured memory=%s in comm 0x%lx", ref.rank,
               rankInfo[ref.rank].hostname, dev.rdmaDevice, dev.rdmaPort,
               !rankInfo[ref.rank].tool.dataDirect ? "ib_write_bw does not support --use_data_direct" :
                                                     "Data Direct requires CUDA DMA-BUF on both test endpoints",
               memoryModeName(endpointMemoryMode(config.memory, endpoint.dataDirect)), (unsigned long)comm->commHash);
        }
      }
      if (fallback) dataDirectFallback++;
    }
    // Print one coverage-issue summary, adding a rerun hint when detailed logs are hidden.
    appendCount(invalidHostnames, "same-rail physical pairs with invalid or unavailable hostnames");
    appendCount(unavailableTools, "same-rail physical pairs with ib_write_bw unavailable or unsupported");
    appendCount(unavailableMemory, "same-rail physical pairs without a common usable memory mode");
    if (planeConflicts != 0) {
      DIAG_PRINT("NCCL DIAG [INFO] net bw: %zu physical pairs have conflicting plugin plane IDs despite matching "
                 "topology planes in comm 0x%lx",
                 planeConflicts, (unsigned long)comm->commHash);
    }
    if (dataDirectFallback != 0) {
      std::string reason = std::to_string(dataDirectFallback) + " tests cannot use the selected Data Direct path (";
      if (missingDataDirectFlag) reason += "ib_write_bw lacks --use_data_direct";
      if (missingDataDirectFlag && missingDataDirectMemory) reason += "; ";
      if (missingDataDirectMemory) reason += "CUDA DMA-BUF unavailable for the selected test configuration";
      append(reason + ")");
    }
    appendCount(skipped, "same-rail tests skipped by the single-batch limit");
    appendCount(failed, "physical tests failed");
    appendCount(timedOut, "failed tests timed out");
    appendCount(notRun, deadlineExpired ? "physical tests not run before the deadline" : "physical tests not run");
    if (pairs.empty() && issues.empty()) append("no physical pairs available");
    if (!issues.empty()) {
      DIAG_PRINT("NCCL DIAG [INFO] net bw: incomplete coverage: %s%s in comm 0x%lx", issues.c_str(), hint,
                 (unsigned long)comm->commHash);
    }

    // Summarize valid measurements per category; flag incomplete coverage, mixed memory modes, and outliers.
    for (int cross = 0; cross < 2; cross++) {
      const char* mode = cross ? "cross-rail" : "same-rail";
      size_t expected = 0;
      unsigned int memoryModes = 0;
      std::vector<double> sorted;
      for (size_t p = 0; p < pairs.size(); p++) {
        if (pairs[p].sameRail == (cross != 0) || (cross && !scheduled[p])) continue;
        expected++;
        if (!scheduled[p] || results[p].bandwidth < 0) continue;
        sorted.push_back(results[p].bandwidth);
        const auto& config = configurations[p];
        memoryModes |= endpointMemoryMode(config.memory, config.server.dataDirect);
        memoryModes |= endpointMemoryMode(config.memory, config.client.dataDirect);
      }
      if (expected == 0) continue;
      if (sorted.empty()) {
        DIAG_PRINT("NCCL DIAG [INFO] net bw: no %s bandwidth measurements (%zu physical tests)%s in comm 0x%lx", mode,
                   expected, issues.empty() ? hint : "", (unsigned long)comm->commHash);
        continue;
      }
      std::sort(sorted.begin(), sorted.end());
      size_t middle = sorted.size() / 2;
      double median = sorted.size() % 2 != 0 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
      size_t outliers =
        std::count_if(sorted.begin(), sorted.end(), [&](double value) { return bandwidthOutlier(value, median); });
      std::string memory;
      for (int m = 0; m < 4; m++) {
        if ((memoryModes & (1u << m)) == 0) continue;
        if (!memory.empty()) memory += ",";
        memory += memoryModeName(1u << m);
      }
      const bool mixed = (memoryModes & (memoryModes - 1)) != 0;
      const bool complete = issues.empty() && sorted.size() == expected;
      const std::string outlierText = outliers == 0 ? "no outliers" : std::to_string(outliers) + " outliers";
      DIAG_PRINT("NCCL DIAG [%s] net bw: %.1f/%.1f/%.1f Gbit/s min/median/max %s bw "
                 "(%zu/%zu %sphysical tests, memory=%s%s; %s%s)%s in comm 0x%lx",
                 complete && outliers == 0 && !mixed ? "OK" : "INFO", sorted.front(), median, sorted.back(), mode,
                 sorted.size(), expected, cross ? "sampled " : "", memory.c_str(), mixed ? "; mixed memory modes" : "",
                 complete ? "" : "incomplete coverage; ", outlierText.c_str(), mixed && issues.empty() ? hint : "",
                 (unsigned long)comm->commHash);
      // Print capped outlier pairs by default.
      size_t shown = 0;
      for (size_t p = 0; p < pairs.size() && shown < IB_BW_DETAIL_LIMIT; p++) {
        if (pairs[p].sameRail == (cross != 0) || !scheduled[p] || results[p].bandwidth < 0 ||
            !bandwidthOutlier(results[p].bandwidth, median))
          continue;
        const auto& config = configurations[p];
        DIAG_PRINT("NCCL DIAG [INFO] net bw: %s server_rank=%d %s/%s:%d client_rank=%d %s/%s:%d: "
                   "%.1f Gbit/s, >20%% off median %.1f Gbit/s in comm 0x%lx",
                   mode, config.server.origin.rank, rankInfo[config.server.origin.rank].hostname,
                   pairs[p].server.rdmaDevice.c_str(), pairs[p].server.rdmaPort, config.client.origin.rank,
                   rankInfo[config.client.origin.rank].hostname, pairs[p].client.rdmaDevice.c_str(),
                   pairs[p].client.rdmaPort, results[p].bandwidth, median, (unsigned long)comm->commHash);
        shown++;
      }
      if (outliers > shown) {
        DIAG_PRINT("NCCL DIAG [INFO] net bw: %s: %zu more outlier pairs in comm 0x%lx", mode, outliers - shown,
                   (unsigned long)comm->commHash);
      }
      // Keep mixed-memory examples under INFO(NCCL_DIAG).
      if (mixed) {
        // Show each endpoint-mode combination, preferring an outlier as its example.
        std::map<std::tuple<IbBwMemoryMode, bool, bool>, size_t> examples;
        for (size_t p = 0; p < pairs.size(); p++) {
          if (pairs[p].sameRail == (cross != 0) || !scheduled[p] || results[p].bandwidth < 0) continue;
          const auto& config = configurations[p];
          auto entry =
            examples.emplace(std::make_tuple(config.memory, config.server.dataDirect, config.client.dataDirect), p);
          if (bandwidthOutlier(results[p].bandwidth, median) &&
              !bandwidthOutlier(results[entry.first->second].bandwidth, median))
            entry.first->second = p;
        }
        for (const auto& example : examples) {
          size_t p = example.second;
          bool outlier = bandwidthOutlier(results[p].bandwidth, median);
          const auto& config = configurations[p];
          INFO(NCCL_DIAG,
               "net bw: %s server_rank=%d %s/%s:%d memory=%s client_rank=%d %s/%s:%d memory=%s: "
               "%.1f Gbit/s%s in comm 0x%lx",
               mode, config.server.origin.rank, rankInfo[config.server.origin.rank].hostname,
               pairs[p].server.rdmaDevice.c_str(), pairs[p].server.rdmaPort,
               memoryModeName(endpointMemoryMode(config.memory, config.server.dataDirect)), config.client.origin.rank,
               rankInfo[config.client.origin.rank].hostname, pairs[p].client.rdmaDevice.c_str(),
               pairs[p].client.rdmaPort, memoryModeName(endpointMemoryMode(config.memory, config.client.dataDirect)),
               results[p].bandwidth, outlier ? " (>20% off median)" : "", (unsigned long)comm->commHash);
        }
      }
    }
  } catch (const std::bad_alloc&) {
    return ncclSystemError;
  } catch (const std::length_error&) {
    return ncclSystemError;
  }
  return ncclSuccess;
}

} // namespace

void ncclDiagRunIbWriteBw(ncclComm* comm) {
  if (comm == nullptr || comm->topo == nullptr || comm->peerInfo == nullptr || comm->nRanks <= 0) return;
  ncclUniqueArrayPtr<LocalInfo> rankInfo;
  ncclUniqueArrayPtr<bool> votes;
  if (ncclCalloc(rankInfo, comm->nRanks) != ncclSuccess || ncclCalloc(votes, comm->nRanks) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot allocate diagnostic state in comm 0x%lx",
               (unsigned long)comm->commHash);
    return;
  }
  ncclDiagNetInventory inventory;
  ncclDiagNetPeerInventories peerInventories;
  ncclDiagNetMergedDevPlan mergedDevPlan;
  std::vector<ncclDiagNetMergedDevPair> mergedDevPairs;
  std::vector<ncclDiagPhysicalNetPair> physicalPairs;
  std::vector<IbBwPairConfig> configurations;
  std::vector<IbBwBatch> batches;
  std::vector<IbBwPairResult> results;
  bool prepared = true, transportOk;
  try {
    ncclDiagCollectNetInventory(comm, &inventory);
    ncclDiagResolvePhysicalNetEndpoints(comm, &inventory);
    discoverLocal(comm, &rankInfo[comm->rank]);
    prepareLocalConfigurations(comm, rankInfo[comm->rank], &inventory);
  } catch (const std::bad_alloc&) {
    prepared = false;
  } catch (const std::length_error&) {
    prepared = false;
  }
  ncclResult_t result;
  NOWARN(result = ncclDiagExchangeNetInventory(comm, inventory, rankInfo.get(), sizeof(LocalInfo), prepared,
                                               votes.get(), &peerInventories),
         NCCL_DIAG);
  if (result != ncclSuccess) {
    if (comm->rank == 0) {
      DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot exchange device inventories and tool configuration in comm 0x%lx",
                 (unsigned long)comm->commHash);
    }
    return;
  }
  try {
    reportAuxiliaryCoverage(comm, rankInfo[comm->rank], inventory, peerInventories);
  } catch (const std::bad_alloc&) {
    INFO(NCCL_DIAG, "net bw: auxiliary coverage reporting unavailable on rank %d", comm->rank);
  } catch (const std::length_error&) {
    INFO(NCCL_DIAG, "net bw: auxiliary coverage reporting unavailable on rank %d", comm->rank);
  }
  inventory = {};
  result = ncclDiagSelectNetMergedDevPairs(comm, peerInventories, &mergedDevPlan);
  if (result == ncclSuccess)
    result = ncclDiagResolvePhysicalNetPairs(comm, peerInventories, mergedDevPlan, &mergedDevPairs);
  if (result == ncclSuccess)
    result = ncclDiagUnionPhysicalNetPairs(peerInventories, mergedDevPlan, mergedDevPairs, &physicalPairs);
  if (result == ncclSuccess)
    result = selectPairConfigurations(comm, rankInfo.get(), peerInventories, mergedDevPlan, mergedDevPairs,
                                      physicalPairs, &configurations);
  if (result == ncclSuccess)
    result = buildSchedule(mergedDevPlan, mergedDevPairs, physicalPairs, configurations, &batches);
  if (!allRanksOk(comm, votes.get(), result == ncclSuccess, transportOk)) {
    if (comm->rank == 0)
      DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot prepare network tests in comm 0x%lx", (unsigned long)comm->commHash);
    return;
  }
  bool deadlineExpired;
  NOWARN(result = runSchedule(comm, rankInfo.get(), votes.get(), peerInventories, mergedDevPlan, physicalPairs,
                              configurations, batches, &results, &deadlineExpired),
         NCCL_DIAG);
  if (result != ncclSuccess && comm->rank == 0) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: execution stopped before all tests completed (error %d) in comm 0x%lx",
               (int)result, (unsigned long)comm->commHash);
  }
  if (results.size() == physicalPairs.size()) {
    if (reportPairResults(comm, rankInfo.get(), peerInventories, mergedDevPlan, mergedDevPairs, physicalPairs,
                          configurations, batches, results, deadlineExpired) != ncclSuccess &&
        comm->rank == 0) {
      DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot summarize test results in comm 0x%lx", (unsigned long)comm->commHash);
    }
  }
}

#endif // NCCL_OS_LINUX
