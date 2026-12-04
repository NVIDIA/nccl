/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_RAS_DIAGNOSTICS_CHECKS_H_
#define NCCL_RAS_DIAGNOSTICS_CHECKS_H_

#include "diagnostics.h"

ncclResult_t rasDiagnosticsGpuModelCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsGpuModelSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsCudaDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                         struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsCudaDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsNvidiaDriverVersionCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                           struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsNvidiaDriverVersionSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsEccCollectLocal(const struct rasDiagnosticsContext* ctx,
                                           struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsEccSummarize(const struct rasDiagnosticsContext* ctx,
                                        const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsNvLinkCollectLocal(const struct rasDiagnosticsContext* ctx,
                                              struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsNvLinkSummarize(const struct rasDiagnosticsContext* ctx,
                                           const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsNcclEnvCollectLocal(const struct rasDiagnosticsContext* ctx,
                                               struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsNcclEnvSummarize(const struct rasDiagnosticsContext* ctx,
                                            const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsRdmaTopoCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsRdmaTopoSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsIommuCollectLocal(const struct rasDiagnosticsContext* ctx,
                                             struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsIommuSummarize(const struct rasDiagnosticsContext* ctx,
                                          const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsAtsCollectLocal(const struct rasDiagnosticsContext* ctx,
                                           struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsAtsSummarize(const struct rasDiagnosticsContext* ctx,
                                        const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
void rasDiagnosticsInit();
ncclResult_t rasDiagnosticsXidCollectLocal(const struct rasDiagnosticsContext* ctx,
                                           struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsXidSummarize(const struct rasDiagnosticsContext* ctx,
                                        const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsPathsCollectLocal(const struct rasDiagnosticsContext* ctx,
                                             struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsPathsSummarize(const struct rasDiagnosticsContext* ctx,
                                          const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

ncclResult_t rasDiagnosticsNetDeviceCollectLocal(const struct rasDiagnosticsContext* ctx,
                                                 struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsNetDeviceSummarize(
  const struct rasDiagnosticsContext* ctx, const struct rasDiagnosticsReporter* reporter, const char* data, int nData);
ncclResult_t rasDiagnosticsGpuNicCollectLocal(const struct rasDiagnosticsContext* ctx,
                                              struct rasDiagnosticsLocalData* data);
ncclResult_t rasDiagnosticsGpuNicSummarize(const struct rasDiagnosticsContext* ctx,
                                           const struct rasDiagnosticsReporter* reporter, const char* data, int nData);

// The NVLink check's wire record is declared here, rather than kept private to diagnostics_gpu.cc, so that the unit
// test can build payloads and drive the summary directly.
struct rasDiagnosticsNvLinkData {
  uint8_t nLinks;
  uint8_t nInactive;
  uint32_t minSpeedMBps;
  uint32_t maxSpeedMBps;
  // NVLink fabric registration of the device, as NVML reports it. A device without one has state
  // NVML_GPU_FABRIC_STATE_NOT_SUPPORTED (0), and the status is meaningful once the state is COMPLETED.
  uint8_t fabricState;
  int32_t fabricStatus;
  uint32_t fabricHealthMask;
};

// The NET-device check's wire record and the helpers producing it are declared here, rather than kept
// private to diagnostics_net.cc, so that the unit test can build payloads and drive them directly.
#define RAS_DIAG_NET_DEVICE_NAME_LEN 64

// Link layer of a NET device's port. The plugin interface does not report it, so it is read from
// sysfs and stored as a small value of our own rather than the provider's encoding.
#define RAS_DIAG_NET_LINK_UNKNOWN 0
#define RAS_DIAG_NET_LINK_INFINIBAND 1
#define RAS_DIAG_NET_LINK_ETHERNET 2

// Wire record of the NET-device diagnostic, finalized at snapshot capture and gathered as-is. The
// port's own attributes are read from sysfs and are 0 when unavailable, which still compares equal
// across ranks that all failed to read them.
struct rasDiagnosticsNetDeviceData {
  uint64_t hostHash; // reporting rank's node identity, for counting nodes per device group
  int speed;         // Mbps, from the network plugin
  int port;
  int16_t railId; // from the network plugin, NCCL_NET_ID_UNDEF when it assigned none
  int16_t planeId;
  int16_t order; // index in the network plugin's device list, the order NCCL pairs the devices of two nodes by
  int8_t netDeviceType;
  int8_t linkLayer; // RAS_DIAG_NET_LINK_*
  int8_t portState; // IB port state, e.g. 4 for ACTIVE
  int8_t physState; // IB physical port state, e.g. 5 for LinkUp
  // The plugin exposed this port as its "<device>_dma" data-direct variant. The record is grouped
  // under the underlying device name, so this is what keeps a node using a different DMA path
  // from comparing equal to its peers.
  int8_t dataDirect;
  // Marker records only: the rank used a recognized IB verbs plugin, so it was expected to report a
  // device and its NICs went uninspected, as opposed to a plugin this check does not inspect at all.
  int8_t ibVerbsWithoutDevice;
  int8_t railMissing; // NCCL merges devices by rail on this rank, yet none has a rail and none is merged
  char name[RAS_DIAG_NET_DEVICE_NAME_LEN];
  char netPlugin[RAS_DIAG_NET_PLUGIN_NAME_LEN]; // network plugin the rank uses, on marker records too
};

int rasDiagnosticsNetDevicePrepare(const struct ncclTopoNetPropertiesSnapshot* netProps, int nNetProps,
                                   uint64_t hostHash, char* out, size_t outStride, int capacity);
bool rasDiagnosticsNetRailMissing(const struct ncclTopoNetPropertiesSnapshot* netProps, int nNetProps);
// The root exists so that the test can point the reader at a tree it built; callers use the default.
void rasDiagnosticsNetReadPortAttrs(struct rasDiagnosticsNetDeviceData* netData,
                                    const char* sysfsRoot = "/sys/class/infiniband");

// True when the rank reaches some peer of its communicator over the network: the PATH_NET bit of the path usage the
// paths check computes (one implementation, in diagnostics_paths.cc). False when the rank's own GPU is not in `topo`.
// Reads `topo`: the caller must hold ncclCommsMutex.
struct ncclTopoSystem;
bool rasDiagnosticsPathsUsesNet(struct ncclTopoSystem* topo, int rank, int nRanks);

#endif // NCCL_RAS_DIAGNOSTICS_CHECKS_H_
