/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include <dirent.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <mutex>

#include "alloc.h"
#include "checks.h"
#include "comm.h"
#include "compiler.h"
#include "diagnostics_checks.h"
#include "diagnostics_checks_common.h"
#include "graph.h"
#include "graph/topo.h"
#include "net.h"
#include "os.h"
#include "param.h"

// *************************************************************************
// GPU-NIC check.
// *************************************************************************
// Flags network setups that are likely to be slower than the hardware allows, for any network plugin and judged only
// from what the devices and the plugin API report:
//  - the NICs a GPU drives provide clearly less bandwidth than the topology's GPU-to-NIC path (ranks that use the
//    network). Context is added from evidence, not from names: whether the host has RDMA devices at all, and whether
//    the user selected the network;
//  - the NICs' own PCIe links take in clearly less than the NICs' speed. The link bandwidth is the topology's (the
//    link between the NIC and its parent), so no PCIe rates are modelled here. It is a static property: the topology
//    is built from the maximum link width and generation, so it cannot see a link that trained down;
//  - GPUDirect RDMA (GDR) is not used between a GPU and a local NIC (ranks that use the network; a user-chosen
//    network is reported with a hint), with the cause taken from the plugin-reported pointer support, the GPU, or the
//    path distance. For the transport cause a hint says whether the NICs are RDMA-capable hardware (sysfs, by the
//    PCI path of each NIC; the hardware, not the transport in use);
//  - the PCIe link of a NIC is currently trained narrower than its maximum (current and maximum width from sysfs, the
//    maximum being the smaller of the NIC's and its upstream port's). Only the width is judged, and the finding is
//    worded as a current state: a link can also narrow while it is idle and widen again under load.
// Unknown speeds, links or GDR outcomes produce no finding.
//
// The NIC set of a rank is the NICs local to its GPU (the ones NCCL considers closest, asked of the topology channel by
// channel), not the per-algorithm graph selection: graph-driven choices (cross-NIC rings, PXN) are intentionally not
// modelled. Hence it also works on a single host whose ranks reach each other over the network.
//
// A rank "uses the network" when the paths check classifies any peer path as the network (multi-node jobs, and
// single-node jobs where P2P and shared memory are disabled or unavailable); the findings apply only to such ranks.
//
// Like the paths and PCI checks, the per-rank probe reads comm->topo and the network plugin, so the communicator
// fields are copied while ncclCommsMutex is held; sysfs is read after the lock is released, from owned values only.
// The summary is a pure function of the gathered records.

enum rasDiagnosticsGpuNicState : int8_t {
  RAS_DIAG_GPUNIC_AVAILABLE = 0,
  RAS_DIAG_GPUNIC_TOPOLOGY_NOT_READY = 1,
};

// Whether GPUDirect RDMA (GDR) is used between a rank's GPU and a local NIC, as NCCL's topology decides it.
enum rasDiagnosticsGpuNicGdrState : int8_t {
  RAS_DIAG_GPUNIC_GDR_UNKNOWN = 0, // not evaluated, or the topology could not answer
  RAS_DIAG_GPUNIC_GDR_USED = 1,
  RAS_DIAG_GPUNIC_GDR_NOT_USED = 2,
};

// Causes of "GDR not used", the categories of the GDR finding: the network transport reports no GDR support, the GPU
// reports none, or the GPU-to-NIC path is too far. The last one is a base: one category per path type is added to it.
enum rasDiagnosticsGpuNicGdrCause : int {
  RAS_DIAG_GPUNIC_GDR_CAUSE_TRANSPORT = 1,
  RAS_DIAG_GPUNIC_GDR_CAUSE_GPU = 2,
  RAS_DIAG_GPUNIC_GDR_CAUSE_LEVEL_BASE = 3,
};

// Longest network plugin name kept in the wire record; a longer one is cut.
#define RAS_DIAG_GPUNIC_NET_NAME_LEN 16

// Fixed-size wire record (48 bytes, no implicit padding). Unknown values are 0.
struct rasDiagnosticsGpuNicData {
  int32_t nicAggMbps; // sum of the plugin-reported speeds of the NICs this GPU drives
  int32_t gpuToNicMbps; // sum of the topology path bandwidths GPU -> each of those NICs, excluding the network link
  // What those NICs can take in through their own PCIe links, from the topology: per NIC, the smaller of its ports'
  // speeds and the bandwidth the topology assigns to the link between the NIC and its parent (built from the maximum
  // link width and generation the NIC and its upstream port support). 0 when any of it is unknown. Never above
  // nicAggMbps.
  int32_t nicPcieMbps;
  int16_t reserved16; // keeps the record padding-free; always 0
  rasDiagnosticsGpuNicState state;
  int8_t userNetSet; // NCCL_NET, NCCL_NET_PLUGIN, NCCL_IB_DISABLE, or the comms config netName set
  int8_t hasRdmaDevice; // the host has a device in /sys/class/infiniband
  int8_t nNics; // NICs this GPU drives
  // The PCIe link of the first NIC this GPU drives whose current width is below its maximum (the smaller of the
  // device's and its upstream port's); all 0 when there is none.
  int8_t nicCurrGen;
  int8_t nicCurrWidth;
  int8_t nicMaxGen;
  int8_t nicMaxWidth;
  int8_t nicSelectionIncomplete; // some route could not be resolved, so the NIC set may be partial
  rasDiagnosticsGpuNicGdrState gdrState; // for the NIC local to this rank's GPU
  // The inputs below are only meaningful when gdrState is RAS_DIAG_GPUNIC_GDR_NOT_USED.
  int8_t netGdrSupport; // what the active network transport reports for that NIC (not what the hardware could do)
  int8_t gpuGdrSupport; // what the GPU reports
  int8_t gdrPathType; // topology path type GPU -> NIC (PATH_*)
  int8_t userGdrSet; // NCCL_NET_GDR_LEVEL or NCCL_NET_GDR_READ set by the user
  // 1 when this rank reaches some peer over the network (a PATH_NET path, see rasDiagnosticsPathsUsesNet): multi-node
  // jobs, and single-node jobs where P2P and shared memory are disabled or unavailable. All findings apply only to
  // such ranks.
  int8_t usesNet;
  // Whether the NICs are RDMA-capable hardware (their PCI function has an infiniband/ directory in sysfs; this says
  // nothing about the transport in use): 0 unknown (no NICs, or any unknown), 1 every NIC is, 2 not every NIC is.
  int8_t rdmaKind;
  // 1 when some NIC this GPU drives has no readable PCIe link of its own (a virtual function in a VM), so nicPcieMbps is
  // 0 although the NICs are known.
  int8_t nicLinkUnreal;
  // Name of the network plugin in use (empty when unknown). Quoted by the transport GDR finding, so that the user can
  // tell a fallback to a non-RDMA transport from RDMA that merely lacks GDR.
  char netName[RAS_DIAG_GPUNIC_NET_NAME_LEN];
  int8_t reserved[1];
};
static_assert(sizeof(struct rasDiagnosticsGpuNicData) == 48, "rasDiagnosticsGpuNicData must be 48 bytes");
static_assert(offsetof(struct rasDiagnosticsGpuNicData, reserved) + 1 == sizeof(struct rasDiagnosticsGpuNicData),
              "rasDiagnosticsGpuNicData must have no padding");

// A NIC aggregate below this percentage of the topology's GPU-to-NIC path bandwidth is reported. 400G NICs behind a
// Gen5 x16 path (79%) are the common healthy pairing, so the threshold sits below that.
#define RAS_DIAG_GPUNIC_MIN_NIC_PCT 70

// PCIe link as trained now and as supported. Generation and width are 0 when unknown.
struct rasDiagnosticsGpuNicPcieLink {
  int currGen, currWidth, maxGen, maxWidth;
};

// The NICs local to one GPU (those NCCL considers closest), in order. `incomplete` is set when the topology could not
// answer or more than RAS_DIAG_GPUNIC_MAX_NICS distinct NICs exist.
#define RAS_DIAG_GPUNIC_MAX_NICS 16
struct rasDiagnosticsGpuNicLocalNics {
  int64_t netIds[RAS_DIAG_GPUNIC_MAX_NICS];
  int devs[RAS_DIAG_GPUNIC_MAX_NICS];
  int n;
  bool incomplete;
};

// The NICs one GPU drives, as the collector accumulates them.
#define RAS_DIAG_GPUNIC_NAME_LEN 64
struct rasDiagnosticsGpuNicPort {
  char name[RAS_DIAG_GPUNIC_NAME_LEN];
  int port;
  int speed; // Mbps; <= 0 when unknown
  char pciPath[256]; // sysfs directory of the NIC's PCI function; empty when unknown
};
struct rasDiagnosticsGpuNicSet {
  struct rasDiagnosticsGpuNicPort nics[RAS_DIAG_GPUNIC_MAX_NICS];
  int nNics;
  // Per distinct local network device (not each port), so at most RAS_DIAG_GPUNIC_MAX_NICS of them.
  int64_t pathMbps; // sum of the GPU -> NIC path bottleneck bandwidths
  // The GPU's physical uplink of each path, deduplicated by the neighbor it leads to: NICs behind the same link share
  // that link's bandwidth, which each path's bottleneck already contains once.
  int64_t uplinkKeys[RAS_DIAG_GPUNIC_MAX_NICS];
  int nUplinks;
  int64_t uplinkMbps; // sum over distinct uplinks
  // The NIC's own PCIe link of each path (rasDiagnosticsGpuNicPathNicLink), deduplicated by the NIC's PCI device (the
  // functions of one card are separate NIC nodes when not merged, but share one slot): the bandwidth of the link, and
  // the plugin-reported speeds of the devices behind it.
  int64_t nicLinkKeys[RAS_DIAG_GPUNIC_MAX_NICS];
  int64_t nicLinkMbps[RAS_DIAG_GPUNIC_MAX_NICS];
  int64_t nicLinkSpeedMbps[RAS_DIAG_GPUNIC_MAX_NICS];
  int nNicLinks;
  bool nicLinkUnknown; // some device's NIC link or speed could not be determined
  bool pathUnknown; // some device's path bandwidth could not be determined
  bool incomplete; // a NIC or device did not fit
};

// Everything the collector copies out of one communicator while holding the lock.
struct rasDiagnosticsGpuNicLocal {
  struct rasDiagnosticsRankHeader rank;
  struct rasDiagnosticsGpuNicData data;
  struct rasDiagnosticsGpuNicSet nics;
};

// *************************************************************************
// Pure helpers.
// *************************************************************************

// 8.0 -> 3; 0 when not a PCIe generation.
static int rasDiagnosticsGpuNicGenFromGTs(double gts) {
  static const double kGenGTs[] = {2.5, 5.0, 8.0, 16.0, 32.0, 64.0, 128.0};
  for (int i = 0; i < (int)(sizeof(kGenGTs) / sizeof(kGenGTs[0])); i++) {
    if (fabs(gts - kGenGTs[i]) < 0.5) return i + 1;
  }
  return 0;
}

// GB/s -> Mbps as the net bandwidth figures are expressed (the topology uses mbps / 8000 for GB/s); 0 when <= 0.
static int64_t rasDiagnosticsGpuNicGBpsToMbps(float gbps) {
  return gbps > 0 ? (int64_t)(gbps * 8000.0f + 0.5f) : 0;
}

// The physical first link of a GPU -> NIC path. Paths start with synthetic LINK_LOC links that are no hardware: GPU ->
// its DEV node (5000 GB/s) and, for GPUs split in partitions, DEV -> sibling DEV. Those leading LINK_LOC links are
// skipped; the first remaining link is the GPU's physical uplink. `*key` is the id of the neighbor node it leads to
// (NICs behind the same neighbor share that one link) and `*mbps` its bandwidth.
static bool rasDiagnosticsGpuNicPathGpuLink(const struct ncclTopoLinkList* path, int64_t* key, int64_t* mbps) {
  *key = 0;
  *mbps = 0;
  int i = 0;
  // path->list[0] is the link leaving the GPU (paths are built from the NIC outwards, each node storing the reverse
  // link first), but that is a synthetic LINK_LOC link to the GPU's DEV node, as may be the next one.
  while (i < path->count && path->list[i] != nullptr && path->list[i]->type == LINK_LOC) i++;
  if (i >= path->count) return false;
  const struct ncclTopoLink* link = path->list[i];
  if (link == nullptr || link->remNode == nullptr || link->type == LINK_NET) return false;
  *key = link->remNode->id;
  *mbps = rasDiagnosticsGpuNicGBpsToMbps(link->bw);
  return true;
}

// The NIC's own link in a GPU -> NIC path: the link just before the final network link (LINK_NET, into the NET node),
// i.e. the link between the NIC and its parent in the topology, whose bandwidth the topology builds from the NIC's own
// maximum link width and generation. `*key` identifies the slot: the id of the NIC node without its PCI function, so
// that functions of one card that are not merged into one NIC node share it while separate cards do not. `*mbps` is
// the link's bandwidth.
static bool rasDiagnosticsGpuNicPathNicLink(const struct ncclTopoLinkList* path, int64_t* key, int64_t* mbps) {
  *key = 0;
  *mbps = 0;
  if (path->count < 2) return false;
  // A path to a NET node ends with the link into it (LINK_NET); the link before it is the NIC's own link to its parent.
  // Anything else is not a path to a network device and is not interpreted.
  const struct ncclTopoLink* net = path->list[path->count - 1];
  const struct ncclTopoLink* link = path->list[path->count - 2];
  if (net == nullptr || net->type != LINK_NET) return false;
  if (link == nullptr || link->remNode == nullptr || link->type == LINK_NET) return false;
  *key = link->remNode->id & ~(int64_t)0xf; // the NIC node id without the PCI function (its lowest hex digit)
  *mbps = rasDiagnosticsGpuNicGBpsToMbps(link->bw);
  return *mbps > 0;
}

// Adds a port once however many routes use it; sets `incomplete` when the set is full. `pciPath` is the sysfs path of
// the NIC's PCI function; one that does not fit stays empty (unknown).
static void rasDiagnosticsGpuNicSetAddPort(struct rasDiagnosticsGpuNicSet* set, const char* name, int port, int speed,
                                           const char* pciPath) {
  for (int i = 0; i < set->nNics; i++) {
    // Stored names are cut to the record size, so compare only that much: a longer name must still match its own copy.
    if (set->nics[i].port == port && strncmp(set->nics[i].name, name, RAS_DIAG_GPUNIC_NAME_LEN - 1) == 0) return;
  }
  if (set->nNics == RAS_DIAG_GPUNIC_MAX_NICS) {
    set->incomplete = true;
    return;
  }
  const size_t nameLen = strnlen(name, RAS_DIAG_GPUNIC_NAME_LEN - 1); // longer names are cut on purpose
  memcpy(set->nics[set->nNics].name, name, nameLen);
  set->nics[set->nNics].name[nameLen] = '\0';
  set->nics[set->nNics].port = port;
  // A path that does not fit stays empty (unknown).
  const size_t pciPathLen = strlen(pciPath);
  if (pciPathLen < sizeof(set->nics[set->nNics].pciPath))
    memcpy(set->nics[set->nNics].pciPath, pciPath, pciPathLen + 1);
  set->nics[set->nNics].speed = speed;
  set->nNics++;
}

// Records the NIC link of the device's `path` (null when unknown) and the plugin-reported speed `speedMbps` of the
// device. Devices behind the same NIC share that link, so their speeds add up.
static void rasDiagnosticsGpuNicSetAddNicLink(struct rasDiagnosticsGpuNicSet* set, const struct ncclTopoLinkList* path,
                                              int64_t speedMbps) {
  int64_t key, linkMbps;

  if (path == nullptr || !rasDiagnosticsGpuNicPathNicLink(path, &key, &linkMbps) || speedMbps <= 0) {
    set->nicLinkUnknown = true;
    return;
  }
  for (int i = 0; i < set->nNicLinks; i++) {
    if (set->nicLinkKeys[i] == key) {
      set->nicLinkSpeedMbps[i] += speedMbps;
      return;
    }
  }
  set->nicLinkKeys[set->nNicLinks] = key;
  set->nicLinkMbps[set->nNicLinks] = linkMbps;
  set->nicLinkSpeedMbps[set->nNicLinks] = speedMbps;
  set->nNicLinks++;
}

// Records the GPU -> NIC `path` (null when unknown): the path bandwidth is the bottleneck over all its links but the
// network link, and the GPU uplink is its physical first link (rasDiagnosticsGpuNicPathGpuLink).
static void rasDiagnosticsGpuNicSetAddPath(struct rasDiagnosticsGpuNicSet* set, const struct ncclTopoLinkList* path) {
  int64_t uplinkKey, uplinkMbps;
  if (path == nullptr || !rasDiagnosticsGpuNicPathGpuLink(path, &uplinkKey, &uplinkMbps) || uplinkMbps <= 0) {
    set->pathUnknown = true;
    return;
  }
  float minBw = -1; // negative: nothing yet
  for (int i = 0; i < path->count; i++) {
    if (path->list[i] == nullptr) {
      set->pathUnknown = true;
      return;
    }
    if (path->list[i]->type == LINK_NET) continue;
    if (minBw < 0 || path->list[i]->bw < minBw) minBw = path->list[i]->bw;
  }
  const int64_t pathMbps = rasDiagnosticsGpuNicGBpsToMbps(minBw);
  if (pathMbps <= 0) {
    set->pathUnknown = true;
    return;
  }
  set->pathMbps += pathMbps;
  for (int i = 0; i < set->nUplinks; i++) {
    if (set->uplinkKeys[i] == uplinkKey) return;
  }
  set->uplinkKeys[set->nUplinks++] = uplinkKey;
  set->uplinkMbps += uplinkMbps;
}

// True when the throughput of the NICs this GPU drives could be judged: the rank uses the network, a plugin, a known
// aggregate speed over a complete NIC set, and a known topology path bandwidth.
static bool rasDiagnosticsGpuNicEvaluable(const struct rasDiagnosticsGpuNicData* rank) {
  if (rank->state != RAS_DIAG_GPUNIC_AVAILABLE || !rank->usesNet) return false;
  return rank->nNics > 0 && rank->nicAggMbps > 0 && rank->gpuToNicMbps > 0 && !rank->nicSelectionIncomplete;
}

// *************************************************************************
// sysfs / NVML readers.
// *************************************************************************

// Reads the PCIe link of the device at `<deviceDir>` (a sysfs PCI device directory) into `link`
static bool rasDiagnosticsGpuNicReadSysfsLink(const char* deviceDir, struct rasDiagnosticsGpuNicPcieLink* link) {
  char value[64];

  memset(link, 0, sizeof(*link));
  (void)ncclOsTopoGetStrFromSys(deviceDir, "current_link_speed", value, sizeof(value));
  link->currGen = rasDiagnosticsGpuNicGenFromGTs(strtod(value, nullptr));
  (void)ncclOsTopoGetStrFromSys(deviceDir, "max_link_speed", value, sizeof(value));
  link->maxGen = rasDiagnosticsGpuNicGenFromGTs(strtod(value, nullptr));
  (void)ncclOsTopoGetStrFromSys(deviceDir, "current_link_width", value, sizeof(value));
  link->currWidth = (int)strtol(value, nullptr, 10);
  (void)ncclOsTopoGetStrFromSys(deviceDir, "max_link_width", value, sizeof(value));
  link->maxWidth = (int)strtol(value, nullptr, 10);
  if (link->currWidth < 0 || link->currWidth > 64) link->currWidth = 0;
  if (link->maxWidth < 0 || link->maxWidth > 64) link->maxWidth = 0;
  return link->currGen > 0 || link->maxGen > 0 || link->currWidth > 0 || link->maxWidth > 0;
}

// The PCIe link of the NIC whose PCI function is the sysfs directory `pciPath`: the current width and generation of
// the device, and as maximum the smaller of the device's and its upstream port's (`<pciPath>/..`) maximum width and
// generation, since the slot limits what the device can train to. Only the widths are judged (see
// rasDiagnosticsGpuNicFinishLocal); the generations are for the message.
static bool rasDiagnosticsGpuNicReadNicPcieLink(const char* pciPath, struct rasDiagnosticsGpuNicPcieLink* link) {
  struct rasDiagnosticsGpuNicPcieLink dev, port;
  char parent[PATH_MAX];

  memset(link, 0, sizeof(*link));
  if (pciPath == nullptr || pciPath[0] == '\0') return false;
  if (!rasDiagnosticsGpuNicReadSysfsLink(pciPath, &dev)) return false;
  // The slot limits the device: the NIC cannot train beyond what the port it hangs off supports. A parent without link
  // attributes (a host bridge) does not limit anything.
  if (snprintf(parent, sizeof(parent), "%s/..", pciPath) < (int)sizeof(parent) &&
      rasDiagnosticsGpuNicReadSysfsLink(parent, &port)) {
    if (port.maxGen > 0 && (dev.maxGen == 0 || port.maxGen < dev.maxGen)) dev.maxGen = port.maxGen;
    if (port.maxWidth > 0 && (dev.maxWidth == 0 || port.maxWidth < dev.maxWidth)) dev.maxWidth = port.maxWidth;
  }
  *link = dev;
  return link->currWidth > 0 && link->maxWidth > 0;
}

// True when directory `path` has an entry other than dot entries; false when it cannot be opened.
static bool rasDiagnosticsGpuNicHasEntries(const char* path) {
  bool found = false;
  DIR* dir = opendir(path);

  if (dir == nullptr) return false;
  for (struct dirent* entry = readdir(dir); entry != nullptr && !found; entry = readdir(dir))
    found = entry->d_name[0] != '.';
  closedir(dir);
  return found;
}

// *************************************************************************
// Collector.
// *************************************************************************

// The topology path from this rank's GPU to the NIC behind plugin device `netDev`, or null when there is none. `topo`
// and `gpuIdx` must come from a successful rasDiagnosticsGpuNicTopoCanAnswer. Must run under ncclCommsMutex: paths
// belong to the topology, which stays alive while the lock is held.
static const struct ncclTopoLinkList* rasDiagnosticsGpuNicTopoPath(struct ncclTopoSystem* topo, int gpuIdx,
                                                                   int netDev) {
  const struct ncclTopoNode* gpu = topo->nodes[GPU].nodes + gpuIdx;
  if (gpu->paths[NET] == nullptr) return nullptr;
  const int64_t systemId = NCCL_TOPO_ID_SYSTEM_ID(gpu->id);

  for (int n = 0; n < topo->nodes[NET].count; n++) {
    const struct ncclTopoNode* net = topo->nodes[NET].nodes + n;
    if (net->net.dev != netDev || NCCL_TOPO_ID_SYSTEM_ID(net->id) != systemId) continue;
    const struct ncclTopoLinkList* path = gpu->paths[NET] + n;
    if (path->type == PATH_DIS || path->count <= 0 || path->list == nullptr) return nullptr;
    return path;
  }
  return nullptr;
}

// Adds plugin device `netDev`, a NIC local to this rank's GPU (reached by the GPU itself, never through a proxy).
static void rasDiagnosticsGpuNicAddDevice(struct rasDiagnosticsGpuNicLocal* local, struct ncclTopoSystem* topo,
                                          int gpuIdx, const struct ncclTopoNetPropertiesSnapshot* props, int nProps,
                                          int netDev) {
  if (netDev < 0 || netDev >= nProps || !props[netDev].propertiesValid) {
    local->data.nicSelectionIncomplete = 1;
    return;
  }
  const struct ncclTopoNetPropertiesSnapshot* dev = props + netDev;
  if (dev->vProps.ndevs < 0 || dev->vProps.ndevs > NCCL_NET_MAX_DEVS_PER_NIC) {
    local->nics.nicLinkUnknown = true;
    local->data.nicSelectionIncomplete = 1;
    return;
  }

  const struct ncclTopoLinkList* path = rasDiagnosticsGpuNicTopoPath(topo, gpuIdx, netDev);
  rasDiagnosticsGpuNicSetAddPath(&local->nics, path);
  // A merged device has the summed speed of its members, and the topology gives its PCI link the summed link width of
  // the members (ncclTopoGetVNicParent), so the same comparison applies.
  rasDiagnosticsGpuNicSetAddNicLink(&local->nics, path, dev->speed);
  // A merged device stands for its physical members; any other device is its own single NIC.
  const int nMembers = dev->vProps.ndevs <= 1 ? 1 : dev->vProps.ndevs;
  for (int m = 0; m < nMembers; m++) {
    const struct ncclTopoNetPropertiesSnapshot* nic = dev;
    if (dev->vProps.ndevs > 1) {
      const int physicalDev = dev->vProps.devs[m];
      if (physicalDev < 0 || physicalDev >= nProps) {
        local->data.nicSelectionIncomplete = 1;
        continue;
      }
      nic = props + physicalDev;
    }
    if (!nic->propertiesValid || nic->name[0] == '\0') {
      local->data.nicSelectionIncomplete = 1;
      continue;
    }
    rasDiagnosticsGpuNicSetAddPort(&local->nics, nic->name, nic->port, nic->speed, nic->pciPath);
  }
}

// The topology lookups below warn when they fail. This checks cheaply that they can succeed, so that no warning is
// reachable from a passive check: the GPU is in the topology and has a computed path to at least one NIC. Returns this
// rank's GPU index in `*gpuIdx`. The one guard shared by the NIC walk and the GDR collection.
static bool rasDiagnosticsGpuNicTopoCanAnswer(struct ncclTopoSystem* topo, int rank, int* gpuIdx) {
  *gpuIdx = -1;
  if (topo == nullptr || topo->nodes[NET].count <= 0) return false;
  if (ncclTopoRankToIndex(topo, rank, gpuIdx, /*showWarn=*/false) != ncclSuccess) return false;
  const struct ncclTopoNode* gpu = topo->nodes[GPU].nodes + *gpuIdx;
  if (gpu->paths[NET] == nullptr) return false;
  for (int i = 0; i < topo->nodes[NET].count; i++) {
    if (gpu->paths[NET][i].type != PATH_DIS) return true;
  }
  return false;
}

// Finds the NICs local to this rank's GPU by asking the topology for the local NIC of channel 0, 1, ...: the answer
// repeats once every local NIC has been seen.
static void rasDiagnosticsGpuNicWalkLocalNics(struct ncclTopoSystem* topo, int rank,
                                              struct rasDiagnosticsGpuNicLocalNics* out) {
  memset(out, 0, sizeof(*out));
  for (int channel = 0; channel < MAXCHANNELS; channel++) {
    int64_t netId;
    int dev;

    if (ncclTopoGetLocalNet(topo, rank, channel, &netId, &dev) != ncclSuccess) {
      out->incomplete = true;
      return;
    }
    // The local NICs are handed out round-robin: the first one coming back means all of them have been seen.
    if (channel > 0 && netId == out->netIds[0]) return;
    bool seen = false;
    for (int i = 0; i < out->n; i++) seen = seen || out->netIds[i] == netId;
    if (seen) continue;
    if (out->n == RAS_DIAG_GPUNIC_MAX_NICS) {
      out->incomplete = true;
      return;
    }
    out->netIds[out->n] = netId;
    out->devs[out->n++] = dev;
  }
}

// The only place that asks the topology about GPUDirect RDMA (not unit-testable without a built topology; the decision
// on the copied values is). Fills the gdr fields of `data` over the NICs `nics` local to this rank's GPU `gpuIdx`, the
// same set the speed finding uses, and leaves them "unknown" when any lookup fails. Reads topology state only and
// calls no plugin. `gpuIdx` and `nics` come from rasDiagnosticsGpuNicTopoCanAnswer and
// rasDiagnosticsGpuNicWalkLocalNics. Must run under ncclCommsMutex, and only for a communicator that is initialized or
// initializing (not in an error state).
static void rasDiagnosticsGpuNicCollectGdr(struct ncclComm* comm, int gpuIdx,
                                           const struct rasDiagnosticsGpuNicLocalNics& nics,
                                           struct rasDiagnosticsGpuNicData* data) {
  struct ncclTopoSystem* topo = comm->topo;
  int n;
  enum ncclTopoGdrMode mode;

  const struct ncclTopoNode* gpu = topo->nodes[GPU].nodes + gpuIdx;
  bool allUsed = !nics.incomplete;
  for (int i = 0; i < nics.n; i++) {
    if (ncclTopoIdToIndex(topo, NET, nics.netIds[i], &n) != ncclSuccess) {
      allUsed = false;
      continue;
    }
    // Receive direction (read=0) on purpose: the send direction adds NCCL_NET_GDR_READ and the pre-Ampere rules, which
    // are about when GDR reads pay off, not about whether GDR works between this GPU and this NIC.
    // ncclTopoCheckGdr reads the environment on first use and writes the global ncclTopoUserGdrLevel with the value
    // initialization computes from the same environment, so a race with a communicator that is initializing is benign.
    if (ncclTopoCheckGdr(topo, comm->rank, nics.netIds[i], /*read=*/0, &mode) != ncclSuccess) {
      allUsed = false;
      continue;
    }
    if (mode != ncclTopoGdrModeDisable) continue;
    // Only the first NIC that is not used is described: a cause that is not reported there (user-set level, proxied
    // path) can hide a later reportable one, which is a missed line, never a wrong one.
    data->gdrState = RAS_DIAG_GPUNIC_GDR_NOT_USED;
    data->netGdrSupport = topo->nodes[NET].nodes[n].net.gdrSupport != 0; // what the active transport reported
    data->gpuGdrSupport = gpu->gpu.gdrSupport != 0;
    data->gdrPathType = (int8_t)gpu->paths[NET][n].type; // a small enum (PATH_LOC .. PATH_DIS)
    return;
  }
  if (allUsed && nics.n > 0) data->gdrState = RAS_DIAG_GPUNIC_GDR_USED;
}

// Fills `local` from one communicator. Must run under ncclCommsMutex.
static void rasDiagnosticsGpuNicSnapshotComm(struct ncclComm* comm, bool requireCommInitialized, bool userNetEnv,
                                             struct rasDiagnosticsGpuNicLocal* local) {
  struct rasDiagnosticsCommSnapshot base;
  struct ncclTopoNetPropertiesSnapshot* rawProps = nullptr;
  int nProps = 0;
  const ncclResult_t initState = COMPILER_ATOMIC_LOAD(&comm->initState, std::memory_order_acquire);

  memset(local, 0, sizeof(*local));
  rasDiagnosticsCommSnapshotInit(&base, comm);
  local->rank = base.rank;
  // The user chose the network: by the environment (read by the caller before the lock), or by this communicator's
  // config netName, which after initialization is the user's choice (ncclCommInitRankConfig or NCCL_NET) or NULL.
  local->data.userNetSet = userNetEnv || (comm->config.netName != nullptr && comm->config.netName[0] != '\0');

  if (initState == ncclInProgress && (requireCommInitialized || comm->topo == nullptr)) {
    local->data.state = RAS_DIAG_GPUNIC_TOPOLOGY_NOT_READY;
    return;
  }
  // Without a network plugin there is nothing to evaluate; usesNet stays 0.
  if (comm->topo == nullptr || comm->ncclNet == nullptr) return;
  // Only ranks that reach a peer over the network use NICs; this is the paths check's own determination (multi-node
  // jobs, and single-node jobs where P2P and shared memory are disabled or unavailable).
  local->data.usesNet = rasDiagnosticsPathsUsesNet(comm->topo, comm->rank, comm->nRanks);
  if (!local->data.usesNet) return;
  if (comm->ncclNet != nullptr && comm->ncclNet->name != nullptr)
    snprintf(local->data.netName, sizeof(local->data.netName), "%s", comm->ncclNet->name); // cut on purpose

  // The NICs local to this rank's GPU, shared by the NIC walk and the GDR collection.
  int gpuIdx = -1;
  struct rasDiagnosticsGpuNicLocalNics nics = {};
  const bool topoCanAnswer = rasDiagnosticsGpuNicTopoCanAnswer(comm->topo, comm->rank, &gpuIdx);
  if (topoCanAnswer) rasDiagnosticsGpuNicWalkLocalNics(comm->topo, comm->rank, &nics);

  ncclResult_t ret = rasDiagnosticsGetNetPropertiesSnapshot(comm, requireCommInitialized, &rawProps, &nProps);
  if (ret == ncclInProgress) {
    local->data.state = RAS_DIAG_GPUNIC_TOPOLOGY_NOT_READY;
  } else if (ret != ncclSuccess || !topoCanAnswer) {
    local->data.nicSelectionIncomplete = 1;
  } else if (nProps > 0) {
    if (comm->ncclNet == &ncclNetIb) rasDiagnosticsNetApplyLiveSpeed(rawProps, nProps);
    if (nics.incomplete) local->data.nicSelectionIncomplete = 1;
    for (int i = 0; i < nics.n; i++)
      rasDiagnosticsGpuNicAddDevice(local, comm->topo, gpuIdx, rawProps, nProps, nics.devs[i]);
  }
  free(rawProps);
  // Not for a communicator in an error state: its topology may be incomplete or torn down. The init-time trigger runs
  // while initState is still ncclInProgress with the paths already computed; an in-progress communicator without a
  // usable topology was already reported as not ready above.
  if (topoCanAnswer && local->data.state == RAS_DIAG_GPUNIC_AVAILABLE &&
      (initState == ncclSuccess || initState == ncclInProgress))
    rasDiagnosticsGpuNicCollectGdr(comm, gpuIdx, nics, &local->data);
}

// Reads what needs no communicator, from owned values only; runs after the lock is released.
static void rasDiagnosticsGpuNicFinishLocal(struct rasDiagnosticsGpuNicLocal* local, bool userGdrSet) {
  struct rasDiagnosticsGpuNicData* data = &local->data;
  const struct rasDiagnosticsGpuNicSet* set = &local->nics;
  int64_t aggMbps = 0;
  bool speedKnown = true, pciPathKnown = true, allRdma = true, nicLinksReal = true;

  data->userGdrSet = userGdrSet;
  data->hasRdmaDevice = rasDiagnosticsGpuNicHasEntries("/sys/class/infiniband");
  data->nNics = (int8_t)set->nNics;
  if (set->incomplete) data->nicSelectionIncomplete = 1;
  for (int i = 0; i < set->nNics; i++) {
    const struct rasDiagnosticsGpuNicPort* nic = set->nics + i;
    struct rasDiagnosticsGpuNicPcieLink link;

    if (nic->speed <= 0) speedKnown = false;
    aggMbps += nic->speed;
    // RDMA-capable hardware: the NIC's PCI function has an infiniband/ directory.
    if (nic->pciPath[0] == '\0') {
      pciPathKnown = false;
    } else {
      char rdmaDir[sizeof(nic->pciPath) + 16];
      snprintf(rdmaDir, sizeof(rdmaDir), "%s/infiniband", nic->pciPath);
      if (!rasDiagnosticsGpuNicHasEntries(rdmaDir)) allRdma = false;
    }
    // The first NIC whose link is currently narrower than its maximum. Width only: the generation of a link can drop
    // while it is idle.
    const bool linkRead = rasDiagnosticsGpuNicReadNicPcieLink(nic->pciPath, &link);
    // A NIC without a real PCIe link of its own (a virtual function in a VM reads "Unknown x0") has a topology
    // bandwidth made up by the hypervisor, which says nothing about what it can carry.
    if (!linkRead) nicLinksReal = false;
    if (data->nicMaxWidth == 0 && linkRead && link.currWidth < link.maxWidth) {
      data->nicCurrGen = (int8_t)link.currGen;
      data->nicCurrWidth = (int8_t)link.currWidth;
      data->nicMaxGen = (int8_t)link.maxGen;
      data->nicMaxWidth = (int8_t)link.maxWidth;
    }
  }
  // 1: every NIC is RDMA-capable hardware, 2: at least one is not, 0: unknown (no NIC, or a NIC without a PCI path).
  data->rdmaKind = set->nNics == 0 || !pciPathKnown ? 0 : (allRdma ? 1 : 2);
  // The speeds are unknown when any is; a partial sum would understate the bandwidth. Sums that do not fit are unknown.
  data->nicAggMbps = speedKnown && aggMbps <= INT32_MAX ? (int32_t)aggMbps : 0;
  // The sum of the path bandwidths, capped at the sum of the distinct GPU uplinks (several NICs behind one link cannot
  // exceed that link).
  const int64_t pathMbps = std::min(set->pathMbps, set->uplinkMbps);
  data->gpuToNicMbps = !set->pathUnknown && pathMbps > 0 && pathMbps <= INT32_MAX ? (int32_t)pathMbps : 0;
  // What the NICs can take in through their PCIe links: per NIC link the smaller of its devices' speeds and its
  // bandwidth.
  int64_t nicLinkMbps = 0;
  for (int i = 0; i < set->nNicLinks; i++) nicLinkMbps += std::min(set->nicLinkMbps[i], set->nicLinkSpeedMbps[i]);
  data->nicLinkUnreal = !nicLinksReal;
  data->nicPcieMbps =
    nicLinksReal && !set->nicLinkUnknown && nicLinkMbps > 0 && nicLinkMbps <= INT32_MAX ? (int32_t)nicLinkMbps : 0;
}

ncclResult_t rasDiagnosticsGpuNicCollectLocal(const struct rasDiagnosticsContext* ctx,
                                              struct rasDiagnosticsLocalData* data) {
  ncclUniquePtr<char> records;
  ncclUniquePtr<struct rasDiagnosticsGpuNicLocal> locals;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsGpuNicData));
  int nRecords = 0;

  if (data == nullptr) {
    WARN("RAS diagnostics GPU-NIC check local data output is null");
    return ncclInternalError;
  }
  memset(data, 0, sizeof(*data));
  if (ctx == nullptr) {
    WARN("RAS diagnostics GPU-NIC check local collection requested with null context");
    return ncclInternalError;
  }
  if (recordStride > (size_t)INT_MAX) {
    WARN("RAS diagnostics GPU-NIC check local record stride %zu is invalid", recordStride);
    return ncclInternalError;
  }

  // Filtered requests originate from the initialization-time trigger; unfiltered ones can arrive at any moment.
  const bool requireCommInitialized = !ctx->hasCommFilter;
  // Environment reads stay outside the lock. The user chose the network when NCCL_NET or NCCL_NET_PLUGIN is set to
  // anything non-empty, or NCCL_IB_DISABLE=1 (NCCL_SOCKET_IFNAME does not count: it is often exported only to pick the
  // bootstrap interface).
  const char* net = ncclGetEnv("NCCL_NET");
  const char* netPlugin = ncclGetEnv("NCCL_NET_PLUGIN");
  const char* ibDisable = ncclGetEnv("NCCL_IB_DISABLE");
  const bool userNetEnv = (ibDisable != nullptr && strcmp(ibDisable, "1") == 0) || (net != nullptr && net[0] != '\0') ||
                          (netPlugin != nullptr && netPlugin[0] != '\0');

  {
    std::lock_guard<std::mutex> lock(ncclCommsMutex);
    int nComms = 0;

    for (int i = 0; i < nNcclComms; i++) {
      struct ncclComm* comm = ncclComms[i];
      if (comm == nullptr || !COMPILER_ATOMIC_LOAD(&comm->peerInfoValid, std::memory_order_acquire)) continue;
      if (!rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
      nComms++;
    }
    if (nComms == 0) return ncclSuccess;
    if ((size_t)nComms > (size_t)INT_MAX / recordStride) {
      WARN("RAS diagnostics GPU-NIC check local data too large");
      return ncclInternalError;
    }
    NCCLCHECK(ncclCalloc(locals, nComms));
    for (int i = 0; i < nNcclComms && nRecords < nComms; i++) {
      struct ncclComm* comm = ncclComms[i];
      if (comm == nullptr || !COMPILER_ATOMIC_LOAD(&comm->peerInfoValid, std::memory_order_acquire)) continue;
      if (!rasDiagnosticsCommMatchesContext(ctx, comm)) continue;
      rasDiagnosticsGpuNicSnapshotComm(comm, requireCommInitialized, userNetEnv, locals.get() + nRecords++);
    }
  }
  if (nRecords == 0) return ncclSuccess;

  // An explicit NCCL_NET_GDR_LEVEL or NCCL_NET_GDR_READ is the user's choice: the GDR outcome is not reported.
  const char* gdrLevel = ncclGetEnv("NCCL_NET_GDR_LEVEL");
  const char* gdrRead = ncclGetEnv("NCCL_NET_GDR_READ");
  const bool userGdrSet = (gdrLevel != nullptr && gdrLevel[0] != '\0') || (gdrRead != nullptr && gdrRead[0] != '\0');

  NCCLCHECK(ncclCalloc(records, (size_t)nRecords * recordStride));
  for (int i = 0; i < nRecords; i++) {
    struct rasDiagnosticsGpuNicLocal* local = locals.get() + i;
    char* record = records.get() + (size_t)i * recordStride;

    if (local->data.state == RAS_DIAG_GPUNIC_AVAILABLE) rasDiagnosticsGpuNicFinishLocal(local, userGdrSet);
    memcpy(record, &local->rank, sizeof(local->rank));
    memcpy(record + sizeof(struct rasDiagnosticsRankHeader), &local->data, sizeof(local->data));
  }

  data->records = records.release();
  data->recordsBytes = (int)((size_t)nRecords * recordStride);
  data->recordStride = (int)recordStride;
  data->nRecords = nRecords;
  return ncclSuccess;
}

// *************************************************************************
// Summary.
// *************************************************************************

static const struct rasDiagnosticsGpuNicData* rasDiagnosticsGpuNicDataFromRecord(const char* record) {
  return (const struct rasDiagnosticsGpuNicData*)(record + sizeof(struct rasDiagnosticsRankHeader));
}

// Only what indexes a table; the other fields are compared and printed as they are.
static bool rasDiagnosticsGpuNicDataValid(const struct rasDiagnosticsGpuNicData* d) {
  return d->state >= RAS_DIAG_GPUNIC_AVAILABLE && d->state <= RAS_DIAG_GPUNIC_TOPOLOGY_NOT_READY &&
         d->gdrPathType >= 0 && d->gdrPathType <= PATH_DIS;
}

static void rasDiagnosticsGpuNicFormatLink(char* buf, size_t len, int gen, int width) {
  char w[16], g[16];

  if (width > 0) snprintf(w, sizeof(w), "x%d", width);
  else snprintf(w, sizeof(w), "x?");
  if (gen > 0) snprintf(g, sizeof(g), "Gen%d", gen);
  else snprintf(g, sizeof(g), "Gen?");
  snprintf(buf, len, "%s %s", w, g);
}

// One finding. A message quotes values (and a category) of the ranks it names, so ranks are grouped by exactly those
// values and each group gets its own line; every number in a line is true for every rank listed.
struct rasDiagnosticsGpuNicFinding {
  // 0 when the rank is not affected, otherwise a positive category that is part of the grouping key.
  int (*select)(const struct rasDiagnosticsGpuNicData* d);
  // Orders (and, at 0, groups) ranks of the same category by the values the message quotes.
  int (*compare)(const struct rasDiagnosticsGpuNicData* a, const struct rasDiagnosticsGpuNicData* b, int category);
  ncclResult_t (*emit)(const struct rasDiagnosticsReporter* reporter, const char* rankSet,
                       const struct rasDiagnosticsGpuNicData* example, int category, unsigned long commHash);
};

struct rasDiagnosticsGpuNicHit {
  int rank;
  int category;
  const struct rasDiagnosticsGpuNicData* data;
};

#define RAS_DIAG_GPUNIC_CMP(a, b) \
  do { \
    if ((a) != (b)) return (a) < (b) ? -1 : 1; \
  } while (0)

// Reports `finding` for the records [start, end) of one communicator; `*nAffected` counts the affected ranks.
static ncclResult_t rasDiagnosticsGpuNicReportFinding(const struct rasDiagnosticsReporter* reporter,
                                                      const struct rasDiagnosticsGpuNicFinding* finding,
                                                      const char* records, size_t stride, int start, int end,
                                                      unsigned long commHash, int* nAffected) {
  ncclUniquePtr<struct rasDiagnosticsGpuNicHit> hits;
  int n = 0;

  *nAffected = 0;
  NCCLCHECK(ncclCalloc(hits, end - start));
  for (int i = start; i < end; i++) {
    const char* record = records + (size_t)i * stride;
    const struct rasDiagnosticsGpuNicData* d = rasDiagnosticsGpuNicDataFromRecord(record);
    const int category = finding->select(d);
    if (category > 0) hits.get()[n++] = {rasDiagnosticsRankHeaderFromRecord(record)->commRank, category, d};
  }
  *nAffected = n;
  // Stable: ranks stay in ascending order within a group.
  std::stable_sort(hits.get(), hits.get() + n,
                   [&](const struct rasDiagnosticsGpuNicHit& a, const struct rasDiagnosticsGpuNicHit& b) {
                     if (a.category != b.category) return a.category < b.category;
                     return finding->compare(a.data, b.data, a.category) < 0;
                   });
  for (int first = 0; first < n;) {
    // The ranks sharing this finding; only the first RAS_DIAG_RANK_SET_MAX are listed, all are counted.
    int ranks[RAS_DIAG_RANK_SET_MAX];
    int nStored = 0;
    char rankSet[128];
    int last = first;

    for (; last < n && hits.get()[last].category == hits.get()[first].category &&
           finding->compare(hits.get()[first].data, hits.get()[last].data, hits.get()[first].category) == 0;
         last++) {
      if (nStored < RAS_DIAG_RANK_SET_MAX) ranks[nStored++] = hits.get()[last].rank;
    }
    rasDiagnosticsFormatRankSet(rankSet, sizeof(rankSet), ranks, nStored, last - first);
    NCCLCHECK(finding->emit(reporter, rankSet, hits.get()[first].data, hits.get()[first].category, commHash));
    first = last;
  }
  return ncclSuccess;
}

// Link finding: the PCIe link of a NIC is currently trained narrower than its maximum. Said as a current state: a
// link can narrow while idle and widen under load, and a slot wired narrower than the port's maximum looks the same.
static int rasDiagnosticsGpuNicSelectLink(const struct rasDiagnosticsGpuNicData* d) {
  if (d->state != RAS_DIAG_GPUNIC_AVAILABLE || !d->usesNet) return 0;
  // Width only: the generation of a link can drop while it is idle. Both widths are 0 when no link was recorded.
  return d->nicCurrWidth > 0 && d->nicMaxWidth > 0 && d->nicCurrWidth < d->nicMaxWidth ? 1 : 0;
}

static int rasDiagnosticsGpuNicCompareLink(const struct rasDiagnosticsGpuNicData* a,
                                           const struct rasDiagnosticsGpuNicData* b, int) {
  RAS_DIAG_GPUNIC_CMP(a->nicCurrGen, b->nicCurrGen);
  RAS_DIAG_GPUNIC_CMP(a->nicCurrWidth, b->nicCurrWidth);
  RAS_DIAG_GPUNIC_CMP(a->nicMaxGen, b->nicMaxGen);
  RAS_DIAG_GPUNIC_CMP(a->nicMaxWidth, b->nicMaxWidth);
  return 0;
}

static ncclResult_t rasDiagnosticsGpuNicEmitLink(const struct rasDiagnosticsReporter* reporter, const char* rankSet,
                                                 const struct rasDiagnosticsGpuNicData* e, int,
                                                 unsigned long commHash) {
  char curr[32], max[32];

  rasDiagnosticsGpuNicFormatLink(curr, sizeof(curr), e->nicCurrGen, e->nicCurrWidth);
  rasDiagnosticsGpuNicFormatLink(max, sizeof(max), e->nicMaxGen, e->nicMaxWidth);
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "GPU-NIC: NIC PCIe link is currently trained narrower than its maximum (%s, maximum %s) "
                              "on rank(s) %s in comm 0x%lx; the width can drop while the link is idle",
                              curr, max, rankSet, commHash);
}

// PCIe-limited finding: the NICs' own links, at their maximum, take in clearly less than the NICs' speed.
static int rasDiagnosticsGpuNicSelectPcieLimited(const struct rasDiagnosticsGpuNicData* d) {
  // The NICs' PCIe links must be known besides the rest.
  if (!rasDiagnosticsGpuNicEvaluable(d) || d->nicPcieMbps <= 0) return 0;
  // Same threshold as the speed comparison: the topology bandwidths are conservative estimates.
  return (int64_t)d->nicPcieMbps * 100 < (int64_t)d->nicAggMbps * RAS_DIAG_GPUNIC_MIN_NIC_PCT ? 1 : 0;
}

static int rasDiagnosticsGpuNicComparePcieLimited(const struct rasDiagnosticsGpuNicData* a,
                                                  const struct rasDiagnosticsGpuNicData* b, int) {
  RAS_DIAG_GPUNIC_CMP(a->nicPcieMbps, b->nicPcieMbps);
  RAS_DIAG_GPUNIC_CMP(a->nicAggMbps, b->nicAggMbps);
  RAS_DIAG_GPUNIC_CMP(a->nNics, b->nNics);
  return 0;
}

static ncclResult_t rasDiagnosticsGpuNicEmitPcieLimited(const struct rasDiagnosticsReporter* reporter,
                                                        const char* rankSet, const struct rasDiagnosticsGpuNicData* e,
                                                        int, unsigned long commHash) {
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "GPU-NIC: the PCIe link(s) of the NIC(s) can take in ~%d Gbit/s, below %d%% of the NIC "
                              "speed of %d Gbit/s (%d NIC(s)), on rank(s) %s in comm 0x%lx",
                              (int)(e->nicPcieMbps / 1000), RAS_DIAG_GPUNIC_MIN_NIC_PCT, (int)(e->nicAggMbps / 1000),
                              (int)e->nNics, rankSet, commHash);
}

// Not judged: the NICs have no real PCIe link of their own, so the check cannot say whether it limits them.
static int rasDiagnosticsGpuNicSelectLinkUnreal(const struct rasDiagnosticsGpuNicData* d) {
  return rasDiagnosticsGpuNicEvaluable(d) && d->nicLinkUnreal ? 1 : 0;
}

static int rasDiagnosticsGpuNicCompareLinkUnreal(const struct rasDiagnosticsGpuNicData*,
                                                 const struct rasDiagnosticsGpuNicData*, int) {
  return 0;
}

static ncclResult_t rasDiagnosticsGpuNicEmitLinkUnreal(const struct rasDiagnosticsReporter* reporter,
                                                       const char* rankSet, const struct rasDiagnosticsGpuNicData*, int,
                                                       unsigned long commHash) {
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "GPU-NIC: a NIC has no readable PCIe link of its own (for example a virtual function "
                              "or VLAN interface), so the PCIe bandwidth of the NICs was not judged, on rank(s) %s in "
                              "comm 0x%lx",
                              rankSet, commHash);
}

// GDR finding. Categories: rasDiagnosticsGpuNicGdrCause (the message names the path type for the distance cause).
static int rasDiagnosticsGpuNicSelectGdr(const struct rasDiagnosticsGpuNicData* d) {
  // Evaluated only for a rank that uses the network; a user-chosen network is still evaluated (the finding then
  // carries a hint). The first matching cause wins.
  if (d->state != RAS_DIAG_GPUNIC_AVAILABLE || !d->usesNet || d->gdrState != RAS_DIAG_GPUNIC_GDR_NOT_USED) return 0;
  // The active network transport reports no GDR support for the device.
  if (d->netGdrSupport == 0) return RAS_DIAG_GPUNIC_GDR_CAUSE_TRANSPORT;
  // The GPU reports no GDR support.
  if (d->gpuGdrSupport == 0) return RAS_DIAG_GPUNIC_GDR_CAUSE_GPU;
  // Both are capable, so the GPU-to-NIC path is farther than the GDR level limit. An explicit NCCL_NET_GDR_LEVEL /
  // NCCL_NET_GDR_READ is the user's choice. A proxied (PXN) route is judged on the proxy GPU's distance, which is not
  // recorded here, and a disconnected path has no distance to name; neither is reported.
  if (d->userGdrSet || d->gdrPathType == PATH_PXN || d->gdrPathType == PATH_DIS) return 0;
  return RAS_DIAG_GPUNIC_GDR_CAUSE_LEVEL_BASE + d->gdrPathType;
}

// Only the transport message quotes per-rank values (whether the NICs are RDMA-capable hardware, the plugin name).
static int rasDiagnosticsGpuNicCompareGdr(const struct rasDiagnosticsGpuNicData* a,
                                          const struct rasDiagnosticsGpuNicData* b, int category) {
  RAS_DIAG_GPUNIC_CMP(a->userNetSet, b->userNetSet); // the hint is quoted
  if (category == RAS_DIAG_GPUNIC_GDR_CAUSE_TRANSPORT) {
    RAS_DIAG_GPUNIC_CMP(a->rdmaKind, b->rdmaKind);
    return strncmp(a->netName, b->netName, sizeof(a->netName)); // the plugin is quoted
  }
  return 0;
}

static ncclResult_t rasDiagnosticsGpuNicEmitGdr(const struct rasDiagnosticsReporter* reporter, const char* rankSet,
                                                const struct rasDiagnosticsGpuNicData* e, int category,
                                                unsigned long commHash) {
  static const char* kPrefix = "GPU-NIC: GPUDirect RDMA is not used on rank(s)";
  static const char* kStaged = "so traffic over that NIC is staged through host memory";
  const char* userHint = e->userNetSet ? "; the network was selected by the user" : "";

  if (category == RAS_DIAG_GPUNIC_GDR_CAUSE_TRANSPORT) {
    // What the NICs' hardware is, not which transport runs on it.
    const char* hostHint = "";
    if (e->rdmaKind == 1)
      hostHint = "; the NIC(s) are RDMA-capable, so either RDMA is used through host memory (GDR support such as "
                 "nvidia-peermem or dmabuf is missing) or the network fell back to a non-RDMA transport";
    else if (e->rdmaKind == 2) hostHint = "; not every NIC is an RDMA device";
    return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                "%s %s, %s: the network transport (plugin '%s') reports no GPUDirect RDMA "
                                "support%s%s in comm 0x%lx",
                                kPrefix, rankSet, kStaged, e->netName[0] != '\0' ? e->netName : "unknown", hostHint,
                                userHint, commHash);
  }
  if (category == RAS_DIAG_GPUNIC_GDR_CAUSE_GPU) {
    return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                                "%s %s, %s: the GPU reports no GPUDirect RDMA support%s in comm 0x%lx", kPrefix,
                                rankSet, kStaged, userHint, commHash);
  }
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "%s %s, %s: the GPU-to-NIC path (%s) is beyond the GPUDirect RDMA distance limit "
                              "(NCCL_NET_GDR_LEVEL)%s in comm 0x%lx",
                              kPrefix, rankSet, kStaged,
                              topoPathTypeStr[category - RAS_DIAG_GPUNIC_GDR_CAUSE_LEVEL_BASE], userHint, commHash);
}

// Speed finding: not gated on the GPU generation by design. Quotes the speeds and a hint.
static int rasDiagnosticsGpuNicSelectSpeedLow(const struct rasDiagnosticsGpuNicData* d) {
  if (!rasDiagnosticsGpuNicEvaluable(d)) return 0;
  // The NICs provide less than RAS_DIAG_GPUNIC_MIN_NIC_PCT percent of the GPU-to-NIC path bandwidth.
  return (int64_t)d->nicAggMbps * 100 < (int64_t)d->gpuToNicMbps * RAS_DIAG_GPUNIC_MIN_NIC_PCT ? 1 : 0;
}

static int rasDiagnosticsGpuNicCompareSpeedLow(const struct rasDiagnosticsGpuNicData* a,
                                               const struct rasDiagnosticsGpuNicData* b, int) {
  RAS_DIAG_GPUNIC_CMP(a->nicAggMbps, b->nicAggMbps);
  RAS_DIAG_GPUNIC_CMP(a->nNics, b->nNics);
  RAS_DIAG_GPUNIC_CMP(a->gpuToNicMbps, b->gpuToNicMbps);
  // The hint: the user chose the network, else the host has no RDMA device.
  RAS_DIAG_GPUNIC_CMP(a->userNetSet, b->userNetSet);
  if (!a->userNetSet) RAS_DIAG_GPUNIC_CMP(a->hasRdmaDevice, b->hasRdmaDevice);
  return 0;
}

static ncclResult_t rasDiagnosticsGpuNicEmitSpeedLow(const struct rasDiagnosticsReporter* reporter, const char* rankSet,
                                                     const struct rasDiagnosticsGpuNicData* e, int,
                                                     unsigned long commHash) {
  // Facts that help to see why: a user-selected network, or a host without any RDMA device.
  const char* hint = e->userNetSet ? "; the network was selected by the user" :
                                     (e->hasRdmaDevice ? "" : "; the host has no RDMA device");
  return rasDiagnosticsReport(reporter, RAS_DIAG_TAG_INFO,
                              "GPU-NIC: NIC bandwidth of %d Gbit/s (%d NIC(s)) is below %d%% of what the "
                              "GPU-to-NIC path can carry (~%d Gbit/s) on rank(s) %s%s in comm 0x%lx",
                              (int)(e->nicAggMbps / 1000), (int)e->nNics, RAS_DIAG_GPUNIC_MIN_NIC_PCT,
                              (int)(e->gpuToNicMbps / 1000), rankSet, hint, commHash);
}

static const struct rasDiagnosticsGpuNicFinding kRasDiagnosticsGpuNicLinkFinding = {
  rasDiagnosticsGpuNicSelectLink, rasDiagnosticsGpuNicCompareLink, rasDiagnosticsGpuNicEmitLink
};
static const struct rasDiagnosticsGpuNicFinding kRasDiagnosticsGpuNicPcieLimitedFinding = {
  rasDiagnosticsGpuNicSelectPcieLimited, rasDiagnosticsGpuNicComparePcieLimited, rasDiagnosticsGpuNicEmitPcieLimited
};
static const struct rasDiagnosticsGpuNicFinding kRasDiagnosticsGpuNicLinkUnrealFinding = {
  rasDiagnosticsGpuNicSelectLinkUnreal, rasDiagnosticsGpuNicCompareLinkUnreal, rasDiagnosticsGpuNicEmitLinkUnreal
};
static const struct rasDiagnosticsGpuNicFinding kRasDiagnosticsGpuNicGdrFinding = {
  rasDiagnosticsGpuNicSelectGdr, rasDiagnosticsGpuNicCompareGdr, rasDiagnosticsGpuNicEmitGdr
};
static const struct rasDiagnosticsGpuNicFinding kRasDiagnosticsGpuNicSpeedLowFinding = {
  rasDiagnosticsGpuNicSelectSpeedLow, rasDiagnosticsGpuNicCompareSpeedLow, rasDiagnosticsGpuNicEmitSpeedLow
};

ncclResult_t rasDiagnosticsGpuNicSummarize(const struct rasDiagnosticsContext* ctx,
                                           const struct rasDiagnosticsReporter* reporter, const char* data, int nData) {
  ncclResult_t ret = ncclSuccess;
  char* records = nullptr;
  const size_t recordStride = rasDiagnosticsLocalRecordStride(sizeof(struct rasDiagnosticsGpuNicData));
  int nRecords;

  (void)ctx;

  if (reporter == nullptr || reporter->emit == nullptr) {
    WARN("RAS diagnostics GPU-NIC check received invalid reporter");
    return ncclInternalError;
  }
  if (nData == 0) return ncclSuccess;
  if (data == nullptr) {
    WARN("RAS diagnostics GPU-NIC check received null data with size %d", nData);
    return ncclInternalError;
  }
  if (nData < 0 || nData % (int)recordStride != 0) {
    WARN("RAS diagnostics GPU-NIC check received malformed data size %d", nData);
    return ncclInternalError;
  }

  nRecords = nData / (int)recordStride;
  NCCLCHECK(ncclCalloc(&records, nData));
  memcpy(records, data, nData);
  qsort(records, nRecords, recordStride, rasDiagnosticsRankHeaderCompare);

  for (int start = 0; start < nRecords;) {
    const struct rasDiagnosticsRankHeader* startRank =
      rasDiagnosticsRankHeaderFromRecord(records + (size_t)start * recordStride);
    const unsigned long commHash = startRank->commId.commHash;
    int nEvaluated = 0, nGdrUsed = 0, nNotReady = 0;
    int end = start;

    while (end < nRecords) {
      const char* record = records + (size_t)end * recordStride;
      const struct rasDiagnosticsRankHeader* rank = rasDiagnosticsRankHeaderFromRecord(record);
      if (end > start && rasDiagnosticsCommIdCompare(&startRank->commId, &rank->commId) != 0) break;
      if (!rasDiagnosticsGpuNicDataValid(rasDiagnosticsGpuNicDataFromRecord(record))) {
        WARN("RAS diagnostics GPU-NIC check received an invalid record");
        ret = ncclInternalError;
        goto exit;
      }
      end++;
    }

    if (end - start != startRank->commNRanks) {
      NCCLCHECKGOTO(rasDiagnosticsReportIncomplete(reporter, "GPU-NIC", startRank, end - start), ret, exit);
      start = end;
      continue;
    }

    for (int i = start; i < end; i++) {
      if (rasDiagnosticsGpuNicDataFromRecord(records + (size_t)i * recordStride)->state ==
          RAS_DIAG_GPUNIC_TOPOLOGY_NOT_READY)
        nNotReady++;
    }
    if (nNotReady > 0) {
      NCCLCHECKGOTO(rasDiagnosticsReportTopologyNotReady(reporter, "GPU-NIC", startRank, nNotReady), ret, exit);
      start = end;
      continue;
    }

    int nLink = 0, nPcie = 0, nUnreal = 0, nGdr = 0, nNicLow = 0;

    for (int i = start; i < end; i++) {
      const char* record = records + (size_t)i * recordStride;
      const struct rasDiagnosticsGpuNicData* d = rasDiagnosticsGpuNicDataFromRecord(record);
      if (rasDiagnosticsGpuNicEvaluable(d) && d->nicPcieMbps > 0) {
        nEvaluated++;
        if (d->gdrState == RAS_DIAG_GPUNIC_GDR_USED) nGdrUsed++;
      }
    }
    NCCLCHECKGOTO(rasDiagnosticsGpuNicReportFinding(reporter, &kRasDiagnosticsGpuNicLinkFinding, records, recordStride,
                                                    start, end, commHash, &nLink),
                  ret, exit);
    NCCLCHECKGOTO(rasDiagnosticsGpuNicReportFinding(reporter, &kRasDiagnosticsGpuNicPcieLimitedFinding, records,
                                                    recordStride, start, end, commHash, &nPcie),
                  ret, exit);
    NCCLCHECKGOTO(rasDiagnosticsGpuNicReportFinding(reporter, &kRasDiagnosticsGpuNicLinkUnrealFinding, records,
                                                    recordStride, start, end, commHash, &nUnreal),
                  ret, exit);
    NCCLCHECKGOTO(rasDiagnosticsGpuNicReportFinding(reporter, &kRasDiagnosticsGpuNicGdrFinding, records, recordStride,
                                                    start, end, commHash, &nGdr),
                  ret, exit);
    NCCLCHECKGOTO(rasDiagnosticsGpuNicReportFinding(reporter, &kRasDiagnosticsGpuNicSpeedLowFinding, records,
                                                    recordStride, start, end, commHash, &nNicLow),
                  ret, exit);
    if (nEvaluated > 0 && nLink == 0 && nPcie == 0 && nGdr == 0 && nNicLow == 0) {
      NCCLCHECKGOTO(rasDiagnosticsReport(reporter, RAS_DIAG_TAG_OK,
                                         "GPU-NIC: %sNIC PCIe at full width and adequate for GPU across %d "
                                         "ranks in comm 0x%lx",
                                         nGdrUsed == nEvaluated ? "GDR used, " : "", nEvaluated, commHash),
                    ret, exit);
    }

    start = end;
  }

exit:
  free(records);
  return ret;
}
