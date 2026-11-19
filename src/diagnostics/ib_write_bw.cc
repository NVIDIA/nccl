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
#include "param.h"
#include "transport.h"
#include "utils.h"

#include <algorithm>
#include <vector>
#include <arpa/inet.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

USE_NCCL_PARAM(ncclParamIbGidIndex, int32_t);
USE_NCCL_PARAM(ncclParamIbQpsPerConn, int32_t);
USE_NCCL_PARAM(ncclParamIbRoceVersionNum, int32_t);
USE_NCCL_PARAM(ncclParamIbSl, int32_t);
USE_NCCL_PARAM(ncclParamIbTc, int32_t);
extern int64_t ncclParamIbOooRq();
extern int64_t ncclParamIbPciRelaxedOrdering();

NCCL_PARAM(DiagIbBwTimeout, "DIAGNOSTICS_IB_BW_TIMEOUT", 5);

#define IB_BW_NAME_SIZE 64
#define IB_BW_HOSTNAME_SIZE 1024
#define IB_BW_TOOL_OUTPUT_BYTES 32768
#define IB_BW_COMMAND_BYTES 512
#define IB_BW_PAYLOAD_BYTES 65536
#define IB_BW_ITERS 1000
// Per-tool watchdog; healthy runs finish well under a second, so it only catches wedged tools.
#define IB_BW_TIMEOUT_SEC 5
#define IB_BW_PAIR_SYNC_TAG 0x1b000001
#define IB_BW_SERVER_READY_TAG 0x1b000002
#define IB_BW_PORT_BASE 10000
#define IB_BW_PORT_SPAN 20000
#define IB_BW_DMA_SUFFIX "_dma"
// Per-rank outlier lines printed per mode before the remainder is reported as one count.
#define IB_BW_OUTLIER_REPORT_MAX 8

namespace {

struct LocalInfo {
  int deviceCount; // physical members of the selected logical device; only `device` is measured
  int port; // physical port of `device`, from the plugin's properties
  int gidIndex; // GID index NCCL connects with on `device`, when `hasGidIndex`
  int sl; // service level and traffic class of NCCL's connections, or AUTO when unset
  int tc;
  bool cuda;
  bool dmabuf;
  bool dataDirect; // selected Data Direct path is usable locally
  bool dataDirectSelected; // NCCL would use Data Direct, regardless of the tool's capabilities
  bool hasGidIndex;
  bool strictOrdering; // NCCL_IB_PCI_RELAXED_ORDERING is off, and the tool can turn relaxed ordering off
  bool inOrderRecv; // NCCL_IB_OOO_RQ is off, and the tool can turn out-of-order receive off
  bool setupFailed;
  char hostname[IB_BW_HOSTNAME_SIZE];
  char device[IB_BW_NAME_SIZE];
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

struct RankBandwidth {
  double direct;
  double cross;
  int directMemory; // union of memory modes used by successful measurements
  int crossMemory;
  bool failed; // at least one pair test involving this rank failed
  bool dataDirectFallback;
};

// One device of a node and the ranks sharing it, in local-rank order.
struct DeviceGroup {
  const char* name;
  std::vector<int> ranks;
};

// Distinct first-device names in first-appearance order (the pairing geometry), each with its ranks.
static std::vector<DeviceGroup> nodeInventory(const ncclComm* comm, const LocalInfo* rankInfo, int node) {
  std::vector<DeviceGroup> inventory;
  for (int localRank = 0; localRank < comm->nodeRanks[node].localRanks; localRank++) {
    int rank = comm->nodeRanks[node].localRankToRank[localRank];
    const char* name = rankInfo[rank].device;
    size_t group = 0;
    while (group < inventory.size() && strcmp(inventory[group].name, name) != 0) group++;
    if (group == inventory.size()) inventory.push_back({name, {rank}});
    else inventory[group].ranks.push_back(rank);
  }
  return inventory;
}

static int findGroup(const std::vector<DeviceGroup>& inventory, const char* name) {
  for (size_t i = 0; i < inventory.size(); i++) {
    if (strcmp(inventory[i].name, name) == 0) return (int)i;
  }
  return -1;
}

// Position of `rank` among the ranks sharing its device: its pairing occurrence.
static int rankPosition(const DeviceGroup& group, int rank) {
  for (size_t i = 0; i < group.ranks.size(); i++) {
    if (group.ranks[i] == rank) return (int)i;
  }
  return -1;
}

// Hosts form a ring; parity-p nodes serve their +1 neighbor in phase p (odd rings skip the wrap).
// Server devices anchor on the same-named client device, rotated by one when cross; ranks sharing
// a device pair k-th with k-th. False when this rank has no check this phase.
static bool findPair(const ncclComm* comm, const LocalInfo* rankInfo, int phase, bool cross, int& serverRank,
                     int& clientRank) {
  int nNodes = comm->nNodes;
  int serverNode, clientNode;
  if (comm->node % 2 == phase) {
    serverNode = comm->node;
    clientNode = (comm->node + 1) % nNodes;
  } else {
    serverNode = (comm->node + nNodes - 1) % nNodes;
    clientNode = comm->node;
  }
  if (nNodes % 2 != 0 && serverNode == nNodes - 1) return false; // odd ring: wrapping pair skipped
  std::vector<DeviceGroup> client = nodeInventory(comm, rankInfo, clientNode);
  int rotation = cross ? 1 : 0;
  if (rotation >= (int)client.size()) return false; // cross-device needs a second client device
  const char* myDevice = rankInfo[comm->rank].device;
  if (comm->node == serverNode) {
    std::vector<DeviceGroup> server = nodeInventory(comm, rankInfo, serverNode);
    int occurrence = rankPosition(server[findGroup(server, myDevice)], comm->rank);
    int anchor = findGroup(client, myDevice);
    if (anchor < 0) return false; // device not in common
    const DeviceGroup& target = client[(anchor + rotation) % client.size()];
    if (occurrence >= (int)target.ranks.size()) return false; // fewer ranks share the client device
    serverRank = comm->rank;
    clientRank = target.ranks[occurrence];
  } else {
    int mine = findGroup(client, myDevice); // my own node's inventory: always present
    int occurrence = rankPosition(client[mine], comm->rank);
    int anchor = (mine + (int)client.size() - rotation) % (int)client.size();
    std::vector<DeviceGroup> server = nodeInventory(comm, rankInfo, serverNode);
    int source = findGroup(server, client[anchor].name);
    if (source < 0) return false; // anchor device missing on the server node
    if (occurrence >= (int)server[source].ranks.size()) return false; // fewer ranks share the server device
    serverRank = server[source].ranks[occurrence];
    clientRank = comm->rank;
  }
  return true;
}

// Keyed on the communicator and the server GPU's host-global index (nvmlDev): distinct per server
// host within a comm, and comms initializing concurrently on the same host land on distinct ports
// with high probability. The band sits above privileged ports, below the ephemeral range (32768+).
static int benchmarkPort(const ncclComm* comm, int gpuIndex) {
  return IB_BW_PORT_BASE + (unsigned int)(comm->commHash + gpuIndex) % IB_BW_PORT_SPAN;
}

// Failure description for a tool exit code; nullptr on success.
static const char* toolFailure(int exitCode) {
  if (exitCode == 0) return nullptr;
  if (exitCode == 124) return "tool run timed out";
  if (exitCode == 127) return "tool missing";
  return "tool run failed";
}

// Matches a known plugin name exactly or followed by a delimiter, rejecting prefix-sharing names.
static bool pluginSupportsIb(const char* name) {
  static const char* const kIbPluginNames[] = {"IB", "IBext", "SPCX", "NCCL RDMA Plugin"};
  if (name == nullptr) return false;
  for (const char* plugin : kIbPluginNames) {
    const size_t len = strlen(plugin);
    if (strncmp(name, plugin, len) == 0 && (name[len] == '\0' || name[len] == '_' || name[len] == ' ')) return true;
  }
  return false;
}

static bool ibDeviceExists(const char* name) {
  char path[PATH_MAX];
  int length = snprintf(path, sizeof(path), "/sys/class/infiniband/%s", name);
  return length > 0 && length < static_cast<int>(sizeof(path)) && access(path, F_OK) == 0;
}

// Resolves one segment of a (possibly merged) device name, cutting a "_dma" suffix that sysfs
// does not know: NCCL's name for the Data Direct variant of a device, reported in `dataDirect`.
// False when the name is malformed or not present in sysfs.
static bool resolveDeviceName(const char* start, size_t length, char out[IB_BW_NAME_SIZE], bool& dataDirect) {
  dataDirect = false;
  if (length == 0 || length >= IB_BW_NAME_SIZE) return false;
  memcpy(out, start, length);
  out[length] = '\0';
  if (ibDeviceExists(out)) return true;
  const size_t suffixLength = sizeof(IB_BW_DMA_SUFFIX) - 1;
  if (length <= suffixLength || strcmp(out + length - suffixLength, IB_BW_DMA_SUFFIX) != 0) return false;
  out[length - suffixLength] = '\0';
  dataDirect = ibDeviceExists(out);
  return dataDirect;
}

// Physical devices in a (possibly merged) device name: its '+'-separated segments.
static int segmentCount(const char* name) {
  if (name == nullptr) return 0;
  int count = 1;
  for (const char* c = name; *c != '\0'; c++) count += *c == '+';
  return count;
}

static int probeCapabilities(LocalInfo* local) {
  char output[IB_BW_TOOL_OUTPUT_BYTES];
  int exitCode = ncclDiagChildRun("ib_write_bw --help", IB_BW_TIMEOUT_SEC, output, IB_BW_TOOL_OUTPUT_BYTES);
  local->cuda = strstr(output, "--use_cuda") != nullptr;
  local->dmabuf = local->cuda && strstr(output, "--use_cuda_dmabuf") != nullptr;
  local->dataDirect = local->dmabuf && strstr(output, "--use_data_direct") != nullptr;
  local->strictOrdering = strstr(output, "--disable_pcie_relaxed") != nullptr;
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

// NCCL's settings for its own connections on the measured device, so that the tool takes the same
// path. Settings the user sets apply with every plugin; the built-in IB plugin's defaults and its GID
// selection apply only with that plugin, and other plugins keep the tool's defaults.
static void discoverConnection(const ncclComm* comm, LocalInfo* local) {
  const bool builtIn = comm->ncclNet == &ncclNetIb;
  local->sl = connectionSetting(ncclParamIbSl(), comm->config.trafficClass);
  local->tc = connectionSetting(ncclParamIbTc(), comm->config.trafficClass);
  local->strictOrdering &= ncclParamIbPciRelaxedOrdering() == 0;
  local->inOrderRecv &= (builtIn || ncclGetEnv("NCCL_IB_OOO_RQ") != nullptr) && ncclParamIbOooRq() == 0;
  local->hasGidIndex = roceGidIndex(local->device, local->port, /*selectFromTable=*/builtIn, &local->gidIndex);
}

static void discoverLocal(ncclComm* comm, LocalInfo* local) {
  memset(local, 0, sizeof(*local));

  if (gethostname(local->hostname, sizeof(local->hostname) - 1) != 0) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot determine local hostname in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  int probeExit = probeCapabilities(local); // also sets the tool's capabilities in `local`
  if (probeExit == 127) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: required external tool missing in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (probeExit == 124) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: capability probe timed out in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  if (comm->ncclNet == nullptr || !pluginSupportsIb(comm->ncclNet->name)) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: selected network plugin does not support IB in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  int count = 0;
  if (comm->ncclNet->devices(&count) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot enumerate network devices in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (count <= 0 || comm->topo == nullptr) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: no usable IB device in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (comm->nChannels <= 0) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: invalid channel count=%d in comm 0x%lx", comm->nChannels,
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  // Only channel 0's device is validated strictly: its name is what reaches ib_write_bw.
  int device = -1;
  int64_t netId = -1;
  if (ncclTopoGetLocalNet(comm->topo, comm->rank, /*channelId=*/0, &netId, &device) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot select a local network device in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  if (device < 0 || device >= count) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: no usable IB device in comm 0x%lx", (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  ncclNetProperties_t properties = {};
  if (comm->ncclNet->getProperties(device, &properties) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot query the selected network device in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }
  const char* segmentEnd = properties.name == nullptr ? nullptr : strchr(properties.name, '+');
  size_t segmentLength = properties.name == nullptr ?
                           0 :
                           (segmentEnd ? static_cast<size_t>(segmentEnd - properties.name) : strlen(properties.name));
  bool dataDirect = false;
  if (!resolveDeviceName(properties.name, segmentLength, local->device, dataDirect)) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: failed: cannot resolve the selected IB device in comm 0x%lx",
               (unsigned long)comm->commHash);
    local->setupFailed = true;
    return;
  }

  // Merged members beyond the first are not measured; the count feeds the untested-devices line.
  local->deviceCount = segmentCount(properties.name);
  local->port = properties.port;

  // Measure the memory path NCCL uses with this device: GPU memory only where it enables GPU Direct
  // RDMA (checked for sends, the stricter direction), Data Direct only on a Data Direct device.
  enum ncclTopoGdrMode gdrMode = ncclTopoGdrModeDisable;
  NOWARN(ncclTopoCheckGdr(comm->topo, comm->rank, netId, /*read=*/1, &gdrMode), NCCL_GRAPH);
  bool useGdr = comm->cudaDev >= 0 && gdrMode != ncclTopoGdrModeDisable;
  // Track NCCL's registration path independently of the tool's capabilities.
  local->dataDirectSelected = dataDirect && useGdr && comm->dmaBufSupport && (properties.ptrSupport & NCCL_PTR_DMABUF);
  local->cuda &= useGdr;
  local->dmabuf &= local->cuda && comm->dmaBufSupport;
  local->dataDirect &= local->dmabuf && dataDirect;
  discoverConnection(comm, local);
}

// Builds the ib_write_bw command line; the client form appends the server hostname (the connect
// target). The message size and receive ordering default to the tool's own. Returns false on
// unsafe names or truncation.
static bool buildCommand(char* out, int outSize, bool server, const LocalInfo& local, const LocalInfo& serverInfo,
                         bool cudaEnabled, bool dmabufEnabled, int cudaDev, int port, int qps,
                         int size = IB_BW_PAYLOAD_BYTES, bool inOrderRecv = false) {
  if (!isSafeShellArgument(local.device, sizeof(local.device)) ||
      (!server && !isSafeShellArgument(serverInfo.hostname, sizeof(serverInfo.hostname))))
    return false;
  char cuda[80] = "";
  if (cudaEnabled) {
    snprintf(cuda, sizeof(cuda), " --use_cuda=%d%s%s", cudaDev, dmabufEnabled ? " --use_cuda_dmabuf" : "",
             dmabufEnabled && local.dataDirect ? " --use_data_direct" : "");
  }
  // NCCL's connection settings; the buffer holds all of them at their longest.
  char settings[128] = "";
  int used = 0;
  if (local.hasGidIndex) used += snprintf(settings + used, sizeof(settings) - used, " -x %d", local.gidIndex);
  // Only the low four bits of a service level reach the hardware, and the tool rejects larger values.
  const int sl = local.sl > 0 ? local.sl & 0xf : 0;
  if (sl > 0) used += snprintf(settings + used, sizeof(settings) - used, " -S %d", sl);
  if (local.tc > 0) used += snprintf(settings + used, sizeof(settings) - used, " --tclass=%d", local.tc);
  if (local.strictOrdering) used += snprintf(settings + used, sizeof(settings) - used, " --disable_pcie_relaxed");
  if (inOrderRecv) used += snprintf(settings + used, sizeof(settings) - used, " --no_enhanced_reorder");
  int n = snprintf(out, outSize, "ib_write_bw -d %s -i %d -s %d --report_gbits -q %d -p %d -n %d%s%s", local.device,
                   local.port, size, qps, port, IB_BW_ITERS, settings, cuda);
  if (!server && n > 0 && n < outSize) {
    n += snprintf(out + n, outSize - n, " %s", serverInfo.hostname);
  }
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

static int computeBandwidthStats(const RankBandwidth* bandwidth, int nRanks, bool cross, double* sorted,
                                 double& minimum, double& median, double& maximum) {
  int measuredRanks = 0;
  for (int rank = 0; rank < nRanks; rank++) {
    double value = cross ? bandwidth[rank].cross : bandwidth[rank].direct;
    if (value >= 0) sorted[measuredRanks++] = value;
  }
  if (measuredRanks == 0) return 0;
  std::sort(sorted, sorted + measuredRanks);
  minimum = sorted[0];
  maximum = sorted[measuredRanks - 1];
  int middle = measuredRanks / 2;
  median = measuredRanks % 2 != 0 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  return measuredRanks;
}

// One-byte allgather vote: true only when `localOk` was true on every rank. Completing the
// allgather is also the lockstep point, so a rank that cannot proceed never strands a pair peer.
// `transportOk` reports the transport; on failure the vote is false.
static bool allRanksOk(ncclComm* comm, bool* votes, bool localOk, bool& transportOk) {
  votes[comm->rank] = localOk;
  transportOk = bootstrapAllGather(comm->bootstrap, votes, sizeof(*votes)) == ncclSuccess;
  if (!transportOk) return false;
  bool ok = true;
  for (int rank = 0; rank < comm->nRanks; rank++) ok = ok && votes[rank];
  return ok;
}

// Echoes the client's measurement to the server, so both endpoints hold the client-measured value.
static bool syncPair(ncclComm* comm, bool isServer, int peer, double& bandwidth) {
  bool ok;
  if (!isServer) {
    ok = bootstrapSend(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &bandwidth, sizeof(bandwidth)) == ncclSuccess;
    ok = ok && bootstrapRecv(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &bandwidth, sizeof(bandwidth)) == ncclSuccess;
  } else {
    ok = bootstrapRecv(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &bandwidth, sizeof(bandwidth)) == ncclSuccess;
    ok = ok && bootstrapSend(comm->bootstrap, peer, IB_BW_PAIR_SYNC_TAG, &bandwidth, sizeof(bandwidth)) == ncclSuccess;
  }
  return ok;
}

// A measurement is an outlier when it deviates by more than 30% from the median.
static bool bandwidthOutlier(double value, double median) {
  return value < 0.7 * median || value > 1.3 * median;
}

static void reportBandwidthStats(const ncclComm* comm, const LocalInfo* rankInfo, const RankBandwidth* bandwidth,
                                 double* sorted, bool cross, bool complete) {
  if (comm->rank != 0) return;
  const char* mode = cross ? "cross-nic" : "same-nic";
  double minimum = 0, median = 0, maximum = 0;
  int measuredRanks = computeBandwidthStats(bandwidth, comm->nRanks, cross, sorted, minimum, median, maximum);
  if (measuredRanks == 0) return;
  int memoryModes = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    if ((cross ? bandwidth[rank].cross : bandwidth[rank].direct) >= 0)
      memoryModes |= cross ? bandwidth[rank].crossMemory : bandwidth[rank].directMemory;
  }
  char memoryNames[64] = ""; // Holds all four names and their separators.
  int used = 0;
  for (int i = 0; i < 4; i++) {
    if (memoryModes & (1 << i))
      used += snprintf(memoryNames + used, sizeof(memoryNames) - used, "%s%s", used ? "," : "", memoryModeName(1 << i));
  }
  bool hasOutliers = bandwidthOutlier(minimum, median) || bandwidthOutlier(maximum, median);
  bool mixedMemory = (memoryModes & (memoryModes - 1)) != 0; // More than one memory-mode bit is set.
  DIAG_PRINT("NCCL DIAG [%s] net bw: %.1f/%.1f/%.1f Gbit/s min/median/max "
             "%s bw (across %d ranks, memory=%s%s) in comm 0x%lx",
             hasOutliers || !complete || mixedMemory ? "INFO" : "OK", minimum, median, maximum, mode, measuredRanks,
             used ? memoryNames : "unknown", mixedMemory ? "; mixed memory modes" : "", (unsigned long)comm->commHash);
  int outliers = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    double value = cross ? bandwidth[rank].cross : bandwidth[rank].direct;
    if (value < 0 || !bandwidthOutlier(value, median)) continue;
    if (++outliers > IB_BW_OUTLIER_REPORT_MAX) continue;
    DIAG_PRINT("NCCL DIAG [INFO] net bw: %s rank %d (%s): %.1f Gbit/s, >30%% off median %.1f Gbit/s in comm 0x%lx",
               mode, rank, rankInfo[rank].hostname, value, median, (unsigned long)comm->commHash);
  }
  if (outliers > IB_BW_OUTLIER_REPORT_MAX)
    DIAG_PRINT("NCCL DIAG [INFO] net bw: %s: %d more ranks >30%% off median in comm 0x%lx", mode,
               outliers - IB_BW_OUTLIER_REPORT_MAX, (unsigned long)comm->commHash);
}

// The server sends its client one status byte: 1 when the tool announces its listen socket, 0 if
// it ends without doing so. A failed send surfaces as the client's recv failure, so it is not
// tracked here.
struct ServerReadyCtx {
  ncclComm* comm;
  int clientRank;
  bool sent;
};

static void serverListenLine(const char* line, void* opaque) {
  ServerReadyCtx* ctx = static_cast<ServerReadyCtx*>(opaque);
  if (ctx->sent || strstr(line, "Waiting for client") == nullptr) return;
  bool ready = true;
  ctx->sent = true;
  (void)bootstrapSend(ctx->comm->bootstrap, ctx->clientRank, IB_BW_SERVER_READY_TAG, &ready, sizeof(ready));
}

// Returns the client-measured bandwidth in Gbit/s (identical on both endpoints, see syncPair),
// or -1 when the pair produced no measurement.
static double runPair(ncclComm* comm, const LocalInfo* rankInfo, int serverRank, int clientRank, bool cross,
                      int& memoryMode, bool& failed, bool& dataDirectFallback) {
  bool isServer = comm->rank == serverRank;
  int peer = isServer ? clientRank : serverRank;
  const LocalInfo& serverInfo = rankInfo[serverRank];
  const LocalInfo& clientInfo = rankInfo[clientRank];

  bool cudaEnabled = serverInfo.cuda && clientInfo.cuda;
  bool dmabufEnabled = cudaEnabled && serverInfo.dmabuf && clientInfo.dmabuf;
  // The tool needs the same receive ordering and message size on both endpoints. NCCL splits a P2P
  // chunk across the devices of a merged device, so the measured device carries only its share.
  bool inOrderRecv = serverInfo.inOrderRecv && clientInfo.inOrderRecv;
  int size = DIVUP(comm->p2pChunkSize, std::max(1, std::max(serverInfo.deviceCount, clientInfo.deviceCount)));
  int serverMemoryMode = cudaEnabled ? MEMORY_CUDA : MEMORY_HOST;
  int clientMemoryMode = serverMemoryMode;
  if (dmabufEnabled) {
    // Data Direct is selected independently by each endpoint; retain both modes if they differ.
    serverMemoryMode = serverInfo.dataDirect ? MEMORY_CUDA_DMABUF_DATA_DIRECT : MEMORY_CUDA_DMABUF;
    clientMemoryMode = clientInfo.dataDirect ? MEMORY_CUDA_DMABUF_DATA_DIRECT : MEMORY_CUDA_DMABUF;
  }
  memoryMode = serverMemoryMode | clientMemoryMode;
  const char* serverMemory = memoryModeName(serverMemoryMode);
  const char* clientMemory = memoryModeName(clientMemoryMode);

  const LocalInfo& local = rankInfo[comm->rank];
  int port = benchmarkPort(comm, comm->peerInfo[serverRank].nvmlDev);
  if (ncclParamIbQpsPerConn() < 1) {
    INFO(NCCL_DIAG, "net bw: invalid qps parameter=%d in comm 0x%lx", ncclParamIbQpsPerConn(),
         (unsigned long)comm->commHash);
    failed = true;
    return -1;
  }
  char command[IB_BW_COMMAND_BYTES] = "";
  const char* detail = nullptr;
  double sample = -1;
  if (!buildCommand(command, sizeof(command), isServer, local, serverInfo, cudaEnabled, dmabufEnabled, comm->cudaDev,
                    port, (int)ncclParamIbQpsPerConn(), size, inOrderRecv)) {
    detail = "cannot build command";
  }

  if (detail == nullptr && local.dataDirectSelected && !(dmabufEnabled && local.dataDirect)) {
    dataDirectFallback = true;
    const char* reason =
      !cudaEnabled   ? "GPU-memory testing unavailable on one or both endpoints" :
      !dmabufEnabled ? "DMA-BUF unavailable on one or both endpoints" :
                       "installed ib_write_bw does not advertise Data Direct support (--use_data_direct)";
    INFO(NCCL_DIAG,
         "net bw: rank %d (%s) device=%s peer_rank=%d: %s; "
         "test configured with memory=%s instead of NCCL's selected Data Direct path in comm 0x%lx",
         comm->rank, local.hostname, local.device, peer, reason, isServer ? serverMemory : clientMemory,
         (unsigned long)comm->commHash);
  }

  if (isServer) {
    ServerReadyCtx ready = {comm, clientRank, false};
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRunStream(command, IB_BW_TIMEOUT_SEC, nullptr, 0, serverListenLine, &ready));
    if (!ready.sent) { // command build failed, or the tool ended without announcing its socket
      bool serverUp = false;
      (void)bootstrapSend(comm->bootstrap, clientRank, IB_BW_SERVER_READY_TAG, &serverUp, sizeof(serverUp));
    }
    if (detail != nullptr) {
      INFO(NCCL_DIAG,
           "net bw: mode=%s server_rank=%d server_host=%s server_device=%s client_rank=%d "
           "client_host=%s client_device=%s server_memory=%s client_memory=%s %s in comm 0x%lx",
           cross ? "cross" : "same", serverRank, serverInfo.hostname, serverInfo.device, clientRank,
           clientInfo.hostname, clientInfo.device, serverMemory, clientMemory, detail, (unsigned long)comm->commHash);
    }
  } else {
    char output[IB_BW_TOOL_OUTPUT_BYTES];
    // Receive the status byte even after a local failure, or it corrupts a later phase.
    bool serverReady = false;
    if (bootstrapRecv(comm->bootstrap, serverRank, IB_BW_SERVER_READY_TAG, &serverReady, sizeof(serverReady)) !=
        ncclSuccess) {
      if (detail == nullptr) detail = "cannot receive the server status";
    } else if (!serverReady && detail == nullptr) {
      detail = "server did not start";
    }
    if (detail == nullptr)
      detail = toolFailure(ncclDiagChildRun(command, IB_BW_TIMEOUT_SEC, output, IB_BW_TOOL_OUTPUT_BYTES));
    double average = 0;
    if (detail == nullptr && !parseBandwidth(output, average)) {
      detail = "no bandwidth data";
    }
    if (detail == nullptr) {
      // Successful measurements only feed the per-rank aggregates reported on rank 0.
      sample = average;
    } else {
      INFO(NCCL_DIAG,
           "net bw: mode=%s server_rank=%d server_host=%s server_device=%s client_rank=%d "
           "client_host=%s client_device=%s "
           "server_memory=%s client_memory=%s %s in comm 0x%lx",
           cross ? "cross" : "same", serverRank, serverInfo.hostname, serverInfo.device, clientRank,
           clientInfo.hostname, clientInfo.device, serverMemory, clientMemory, detail, (unsigned long)comm->commHash);
    }
  }
  failed |= detail != nullptr;
  if (!syncPair(comm, isServer, peer, sample)) {
    INFO(NCCL_DIAG,
         "net bw: cannot exchange the measurement with rank %d in comm "
         "0x%lx",
         peer, (unsigned long)comm->commHash);
    failed = true;
    return -1;
  }
  return sample;
}

// Each phase opens with a vote that keeps phases in lockstep and stops all ranks together when the
// allocated time runs out. Pair failures report locally; the return value is transport health only.
static bool runSchedule(ncclComm* comm, const LocalInfo* rankInfo, bool* votes, bool useCrossNic, RankBandwidth& result,
                        bool& allPairsRan) {
  double directSum = 0, crossSum = 0;
  int directCount = 0, crossCount = 0;
  bool complete = true;
  int64_t timeout = ncclParamDiagIbBwTimeout();
  if (timeout < 1) timeout = IB_BW_TIMEOUT_SEC;
  uint64_t deadlineNs = clockNano() + (uint64_t)timeout * 1000000000ULL;
  result = {};
  result.direct = result.cross = -1;
  for (int phase = 0; phase < 2; phase++) {
    bool transportOk = true;
    bool beforeDeadline = allRanksOk(comm, votes, clockNano() < deadlineNs, transportOk);
    if (!transportOk) return false;
    if (!beforeDeadline) {
      if (comm->rank == 0) {
        DIAG_PRINT("NCCL DIAG [INFO] net bw: test unable to complete in allocated time; ran %d of %d test "
                   "phases in comm 0x%lx",
                   phase, 2, (unsigned long)comm->commHash);
      }
      complete = false;
      break;
    }
    bool cross = useCrossNic && phase == 0; // the cross rotation runs in phase 0, device-aligned in 1
    int serverRank, clientRank;
    if (!findPair(comm, rankInfo, phase, cross, serverRank, clientRank)) continue;
    int memoryMode;
    double sample =
      runPair(comm, rankInfo, serverRank, clientRank, cross, memoryMode, result.failed, result.dataDirectFallback);
    if (sample >= 0) {
      (cross ? crossSum : directSum) += sample;
      (cross ? crossCount : directCount)++;
      (cross ? result.crossMemory : result.directMemory) |= memoryMode;
    } else {
      result.failed = true;
    }
    if (result.failed) complete = false;
  }
  if (directCount > 0) result.direct = directSum / directCount;
  if (crossCount > 0) result.cross = crossSum / crossCount;
  // Closing vote: every rank learns whether all scheduled pairs produced a measurement.
  bool transportOk;
  allPairsRan = allRanksOk(comm, votes, complete, transportOk);
  return transportOk;
}

// Count affected ranks once, even when both phases report the same issue.
static void reportRunIssues(const ncclComm* comm, const RankBandwidth* bandwidth, bool hintPrinted) {
  if (comm->rank != 0) return;
  int failedRanks = 0, fallbackRanks = 0;
  for (int rank = 0; rank < comm->nRanks; rank++) {
    failedRanks += bandwidth[rank].failed;
    fallbackRanks += bandwidth[rank].dataDirectFallback;
  }
  const char* hint = hintPrinted || ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_DIAG, ncclDebugMask) ?
                       "" :
                       "; for details, rerun with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=DIAG";
  if (failedRanks)
    DIAG_PRINT("NCCL DIAG [INFO] net bw: test failures on %d ranks in comm 0x%lx%s", failedRanks,
               (unsigned long)comm->commHash, hint);
  if (fallbackRanks)
    DIAG_PRINT("NCCL DIAG [INFO] net bw: ib_write_bw cannot reproduce NCCL's selected Data Direct path on %d ranks; "
               "test bandwidth may not reflect NCCL performance in comm 0x%lx%s",
               fallbackRanks, (unsigned long)comm->commHash, failedRanks ? "" : hint);
}

static bool commUsesCrossNic(const ncclComm* comm) {
  for (int algo = 0; algo < NCCL_NUM_ALGORITHMS; algo++) {
    if (comm->graphs[algo].nChannels > 0 && comm->graphs[algo].crossNic != 0) return true;
  }
  return false;
}

} // namespace

void ncclDiagRunIbWriteBw(ncclComm* comm) {
  if (comm == nullptr || comm->peerInfo == nullptr || comm->nodeRanks == nullptr || comm->nRanks <= 0) return;
  LocalInfo* rankInfo = nullptr;
  bool* votes = nullptr;
  RankBandwidth* allBandwidth = nullptr;
  double* sortedBandwidth = nullptr;
  bool useCrossNic = false;
  bool allPairsRan = true;
  bool hintPrinted = false;

  // Pre-collective allocations: a rank that cannot allocate its gather buffers cannot join any
  // exchange either way (same exposure as the p2p check's setupResults buffer).
  if (ncclCalloc(&rankInfo, comm->nRanks) != ncclSuccess || ncclCalloc(&votes, comm->nRanks) != ncclSuccess ||
      ncclCalloc(&allBandwidth, comm->nRanks) != ncclSuccess ||
      ncclCalloc(&sortedBandwidth, comm->nRanks) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot allocate diagnostic state in comm 0x%lx",
               (unsigned long)comm->commHash);
    goto cleanup;
  }
  discoverLocal(comm, &rankInfo[comm->rank]);
  if (bootstrapAllGather(comm->bootstrap, rankInfo, sizeof(LocalInfo)) != ncclSuccess) {
    DIAG_PRINT("NCCL DIAG [INFO] net bw: cannot share local configuration in comm 0x%lx",
               (unsigned long)comm->commHash);
    goto cleanup;
  }
  // Gathered data is identical everywhere, so all ranks take this exit together.
  for (int rank = 0; rank < comm->nRanks; rank++) {
    if (rankInfo[rank].setupFailed) {
      if (comm->rank == 0)
        DIAG_PRINT("NCCL DIAG [INFO] net bw: setup failed on rank %d in comm 0x%lx", rank,
                   (unsigned long)comm->commHash);
      goto cleanup;
    }
    // Validate received strings before comparisons, logging, or command construction.
    if (!isSafeShellArgument(rankInfo[rank].hostname, sizeof(rankInfo[rank].hostname)) ||
        !isSafeShellArgument(rankInfo[rank].device, sizeof(rankInfo[rank].device))) {
      if (comm->rank == 0)
        DIAG_PRINT("NCCL DIAG [INFO] net bw: invalid hostname or device on rank %d in comm 0x%lx", rank,
                   (unsigned long)comm->commHash);
      goto cleanup;
    }
  }

  if (comm->rank == 0) {
    // Compare every rank, including ranks with only one member, before summarizing coverage.
    int multipleDeviceRanks = 0;
    bool uniformDeviceCounts = true;
    bool uniformDeviceNames = true;
    for (int rank = 0; rank < comm->nRanks; rank++) {
      multipleDeviceRanks += rankInfo[rank].deviceCount > 1;
      uniformDeviceCounts &= rankInfo[rank].deviceCount == rankInfo[0].deviceCount;
      uniformDeviceNames &= strcmp(rankInfo[rank].device, rankInfo[0].device) == 0;
    }
    if (multipleDeviceRanks) {
      if (uniformDeviceCounts && uniformDeviceNames) {
        DIAG_PRINT("NCCL DIAG [INFO] net bw: detected %d devices per rank; first member %s selected on %d/%d ranks "
                   "in comm 0x%lx",
                   rankInfo[0].deviceCount, rankInfo[0].device, comm->nRanks, comm->nRanks,
                   (unsigned long)comm->commHash);
      } else if (uniformDeviceCounts) {
        DIAG_PRINT("NCCL DIAG [INFO] net bw: detected %d devices per rank; testing only the first member of each "
                   "selected device in comm 0x%lx",
                   rankInfo[0].deviceCount, (unsigned long)comm->commHash);
      } else {
        hintPrinted = !ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_DIAG, ncclDebugMask);
        DIAG_PRINT("NCCL DIAG [INFO] net bw: multiple devices detected; device counts differ across ranks; "
                   "testing only the first member of each selected device in comm 0x%lx%s",
                   (unsigned long)comm->commHash,
                   hintPrinted ? "; for details, rerun with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=DIAG" : "");
      }
      for (int rank = 0; rank < comm->nRanks; rank++) {
        if (rankInfo[rank].deviceCount <= 0) continue;
        INFO(NCCL_DIAG, "net bw: rank %d (%s): %d devices detected, using %s (first device) in comm 0x%lx", rank,
             rankInfo[rank].hostname, rankInfo[rank].deviceCount, rankInfo[rank].device, (unsigned long)comm->commHash);
      }
    }
    // Ranks sharing a device measure it concurrently, splitting its bandwidth.
    bool shared = false;
    for (int node = 0; node < comm->nNodes && !shared; node++) {
      for (const DeviceGroup& group : nodeInventory(comm, rankInfo, node)) {
        if (group.ranks.size() > 1) {
          shared = true;
          break;
        }
      }
    }
    if (shared)
      DIAG_PRINT("NCCL DIAG [INFO] net bw: net devices are shared across ranks, concurrent use can lower the "
                 "bandwidth in comm 0x%lx",
                 (unsigned long)comm->commHash);
  }

  // Pairings are a pure function of the gathered rankInfo, so all ranks stay in lockstep.
  useCrossNic = commUsesCrossNic(comm);
  if (!runSchedule(comm, rankInfo, votes, useCrossNic, allBandwidth[comm->rank], allPairsRan)) goto bootstrapError;

  // The summary allgather is also the closing synchronization point.
  if (bootstrapAllGather(comm->bootstrap, allBandwidth, sizeof(RankBandwidth)) != ncclSuccess) goto bootstrapError;
  reportBandwidthStats(comm, rankInfo, allBandwidth, sortedBandwidth, /*cross=*/false, allPairsRan);
  if (useCrossNic) reportBandwidthStats(comm, rankInfo, allBandwidth, sortedBandwidth, /*cross=*/true, allPairsRan);
  reportRunIssues(comm, allBandwidth, hintPrinted);

cleanup:
  free(sortedBandwidth);
  free(allBandwidth);
  free(votes);
  free(rankInfo);
  // Observational check: findings were already reported via DIAG_PRINT; nothing is returned.
  return;
bootstrapError:
  DIAG_PRINT("NCCL DIAG [INFO] net bw: bootstrap failure, aborting check in comm 0x%lx", (unsigned long)comm->commHash);
  goto cleanup;
}

#endif // NCCL_OS_LINUX
