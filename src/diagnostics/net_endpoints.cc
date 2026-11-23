/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "os.h"

#if defined(NCCL_OS_LINUX)

#include "net_inventory.h"

#include "comm.h"
#include "debug.h"

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

namespace {

static const char* ncclDiagNetResolveStatusName(ncclDiagNetResolveStatus status) {
  switch (status) {
  case ncclDiagNetResolved:
    return "resolved";
  case ncclDiagNetUnsupportedBackend:
    return "unsupported backend mapping";
  case ncclDiagNetPropertiesUnavailable:
    return "properties unavailable";
  case ncclDiagNetInvalidMembership:
    return "cannot resolve physical members";
  case ncclDiagNetRdmaDeviceUnavailable:
    return "RDMA device unavailable";
  case ncclDiagNetPortsUnavailable:
    return "RDMA ports unavailable";
  case ncclDiagNetMultiplePorts:
    return "multiple RDMA ports (unsupported)";
  }
  return "unknown";
}

static ncclDiagNetResolveStatus ncclDiagResolveIbPort(const char* portsPath, int* rdmaPort) {
  DIR* dir = opendir(portsPath);
  if (dir == nullptr) return ncclDiagNetPortsUnavailable;

  int port = 0;
  ncclDiagNetResolveStatus status = ncclDiagNetPortsUnavailable;
  while (true) {
    errno = 0;
    struct dirent* entry = readdir(dir);
    if (entry == nullptr) {
      if (errno != 0) status = ncclDiagNetPortsUnavailable;
      break;
    }
    char* end;
    long value = strtol(entry->d_name, &end, 10);
    if (errno != 0 || *end != '\0' || value <= 0 || value > INT_MAX) continue;
    struct stat st;
    if (fstatat(dirfd(dir), entry->d_name, &st, 0) != 0) {
      status = ncclDiagNetPortsUnavailable;
      break;
    }
    if (!S_ISDIR(st.st_mode)) continue;
    if (port != 0) {
      status = ncclDiagNetMultiplePorts;
      break;
    }
    port = (int)value;
    status = ncclDiagNetResolved;
  }
  closedir(dir);
  if (status == ncclDiagNetResolved) *rdmaPort = port;
  return status;
}

static ncclDiagNetResolveStatus ncclDiagResolvePhysicalIbEndpoint(const char* name, ncclDiagNetDev* dev) {
  // The name is used in sysfs paths and ib_write_bw arguments.
  const size_t length = strlen(name);
  if (length == 0 || length > NAME_MAX || name[0] == '-' || strcmp(name, ".") == 0 || strcmp(name, "..") == 0 ||
      strspn(name, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != length)
    return ncclDiagNetRdmaDeviceUnavailable;

  std::string rdmaDevice(name);
  std::string path = "/sys/class/infiniband/" + rdmaDevice;
  struct stat st;
  if (stat(path.c_str(), &st) != 0) {
    if (errno != ENOENT || length <= 4 || rdmaDevice.compare(length - 4, 4, "_dma") != 0)
      return ncclDiagNetRdmaDeviceUnavailable;
    rdmaDevice.resize(length - 4);
    if (rdmaDevice == "." || rdmaDevice == "..") return ncclDiagNetRdmaDeviceUnavailable;
    path = "/sys/class/infiniband/" + rdmaDevice;
    if (stat(path.c_str(), &st) != 0) return ncclDiagNetRdmaDeviceUnavailable;
    dev->dataDirect = true;
  }
  if (!S_ISDIR(st.st_mode)) return ncclDiagNetRdmaDeviceUnavailable;
  dev->rdmaDevice = rdmaDevice;

  // Resolve the sole exposed verbs port from sysfs; plugin port values may include topology offsets.
  return ncclDiagResolveIbPort((path + "/ports").c_str(), &dev->rdmaPort);
}

static void ncclDiagResolveNetMergedDev(const ncclDiagNetBackend& backend, ncclDiagNetMergedDev& mergedDev) {
  mergedDev.devs.clear();
  mergedDev.status = ncclDiagNetPropertiesUnavailable;
  const ncclTopoNetPropertiesSnapshot* mergedProps = ncclDiagGetPluginProperties(backend, mergedDev.topo.mergedDev);
  if (mergedProps == nullptr) return;
  const int nDevs = mergedProps->vProps.ndevs;
  if (nDevs <= 0 || nDevs > NCCL_NET_MAX_DEVS_PER_NIC) {
    mergedDev.status = ncclDiagNetInvalidMembership;
    return;
  }

  const bool supported = ncclDiagNetIsIbBackend(backend.name.c_str());
  mergedDev.status = ncclDiagNetResolved;
  for (int devIndex = 0; devIndex < nDevs; devIndex++) {
    mergedDev.devs.emplace_back();
    ncclDiagNetDev& dev = mergedDev.devs.back();
    dev.pluginDev = mergedProps->vProps.devs[devIndex];
    const ncclTopoNetPropertiesSnapshot* devProps = ncclDiagGetPluginProperties(backend, dev.pluginDev);
    if (dev.pluginDev < 0 || dev.pluginDev >= backend.nPluginProperties) {
      dev.status = ncclDiagNetInvalidMembership;
    } else if (devProps == nullptr) {
      dev.status = ncclDiagNetPropertiesUnavailable;
    } else if (devProps->vProps.ndevs != 1 || devProps->vProps.devs[0] != dev.pluginDev) {
      // Nested virtual devices are unsupported.
      dev.status = ncclDiagNetInvalidMembership;
    } else if (!supported) {
      dev.status = ncclDiagNetUnsupportedBackend;
    } else {
      dev.status = ncclDiagResolvePhysicalIbEndpoint(devProps->name, &dev);
    }
    if (mergedDev.status == ncclDiagNetResolved) mergedDev.status = dev.status;
  }
}

} // namespace

void ncclDiagResolvePhysicalNetEndpoints(struct ncclComm* comm, struct ncclDiagNetInventory* inventory) {
  for (ncclDiagNetBackend& backend : inventory->backends) {
    for (auto& mergedDev : backend.mergedDevs) ncclDiagResolveNetMergedDev(backend, mergedDev);

    if (!ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_DIAG, ncclDebugMask)) continue;
    const char* categoryName = "unknown";
    switch (backend.category) {
    case ncclDiagNet:
      categoryName = "NET";
      break;
    case ncclDiagRma:
      categoryName = "RMA";
      break;
    case ncclDiagGin:
      categoryName = "GIN";
      break;
    }
    const std::string queryError =
      backend.queryResult == ncclSuccess ? "" : " query_error=" + std::to_string((int)backend.queryResult);
    INFO(NCCL_DIAG, "net bw: rank=%d %s/%s plugin_devices=%d logical_devices=%zu%s in comm 0x%lx", comm->rank,
         categoryName, backend.name.c_str(), backend.nPluginProperties, backend.mergedDevs.size(), queryError.c_str(),
         (unsigned long)comm->commHash);
    if (backend.category != ncclDiagNet) continue;

    for (const ncclDiagNetMergedDev& mergedDev : backend.mergedDevs) {
      if (mergedDev.devs.empty()) {
        INFO(NCCL_DIAG, "net bw: rank=%d %s/%s logical=%d: %s in comm 0x%lx", comm->rank, categoryName,
             backend.name.c_str(), mergedDev.topo.mergedDev, ncclDiagNetResolveStatusName(mergedDev.status),
             (unsigned long)comm->commHash);
        continue;
      }
      std::string members;
      for (const ncclDiagNetDev& dev : mergedDev.devs) {
        if (!members.empty()) members += ", ";
        members += "dev" + std::to_string(dev.pluginDev) + "=";
        if (dev.status == ncclDiagNetResolved) {
          members += dev.rdmaDevice + ":" + std::to_string(dev.rdmaPort);
        } else {
          const ncclTopoNetPropertiesSnapshot* props = ncclDiagGetPluginProperties(backend, dev.pluginDev);
          members += props != nullptr && props->name[0] != '\0' ? props->name : "?";
          members += " (";
          members += ncclDiagNetResolveStatusName(dev.status);
          members += ")";
        }
        if (dev.dataDirect) members += " (data_direct)";
      }
      INFO(NCCL_DIAG, "net bw: rank=%d %s/%s logical=%d ordered_members=[%s] in comm 0x%lx", comm->rank, categoryName,
           backend.name.c_str(), mergedDev.topo.mergedDev, members.c_str(), (unsigned long)comm->commHash);
    }
  }
}

#endif // NCCL_OS_LINUX
