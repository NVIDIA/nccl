/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_GIN_SESSION__FUNCS_H_
#define _NCCL_DEVICE_GIN_SESSION__FUNCS_H_
#include "gin__types.h"
#include "ptr__types.h"
#ifdef __CUDACC__
#include "nccl_device/gin/gin_device_api.h"

namespace nccl {
namespace gin {
namespace internal {
NCCL_DEVICE_INLINE size_t windowOffsetToGinOffset(ncclWindow_t window, size_t offset) {
  using nccl::utility::loadConst;
  return 4096 * size_t(loadConst(&window->ginOffset4K)) + offset;
}

NCCL_DEVICE_INLINE ncclGinWindow_t getGinWindow(ncclWindow_t win, int backendIndex, int connectionId) {
  using nccl::utility::loadConst;
  if (backendIndex == 0) {
    return loadConst(&win->ginWinsDefaultBackend[connectionId]);
  }
  size_t idx = (size_t)backendIndex * loadConst(&win->numSegments);
  return loadConst(&win->ginMultiSegmentWins[idx].ginWins[connectionId]);
}

NCCL_DEVICE_INLINE ncclGinWindow_t getSegmentGinWindow(
  ncclWindow_t win, int seg, struct ncclSegmentWindow const& segWin, int backendIndex, int connectionId) {
  using nccl::utility::loadConst;
  if (backendIndex == 0) {
    return loadConst(&segWin.ginWins[connectionId]);
  }
  size_t idx = (size_t)backendIndex * loadConst(&win->numSegments) + seg;
  return loadConst(&win->ginMultiSegmentWins[idx].ginWins[connectionId]);
}

NCCL_DEVICE_INLINE int teamRankToGinRank(ncclDevComm const& comm, ncclTeam team, int teamRank) {
  int worldRank = ncclTeamRankToWorld(comm, team, teamRank);
  if (comm.ginConnectionStride == 1) {
    return worldRank;
  }
  return nccl::utility::idivFast32(worldRank, comm.ginConnectionStride, comm.ginConnectionStride_rcp32);
}

// Multi-segment put/get helpers
NCCL_DEVICE_INLINE void findSegmentFromWindow(ncclWindow_t win, size_t offset, int* outSeg, size_t* outSegOffset) {
  int seg = 0;
  size_t segOffset = offset;
  size_t cumulative = 0;
  for (int i = 0; i < win->numSegments; i++) {
    struct ncclSegmentWindow const& w = win->ginMultiSegmentWins[i];
    if (cumulative + w.segmentSize > offset) {
      seg = i;
      segOffset = offset - cumulative;
      break;
    }
    cumulative += w.segmentSize;
  }
  *outSeg = seg;
  *outSegOffset = segOffset;
}

NCCL_DEVICE_INLINE size_t getSegmentChunkSize(size_t srcRemaining, size_t dstRemaining, size_t remaining) {
  size_t chunk = srcRemaining;
  if (dstRemaining < chunk) chunk = dstRemaining;
  if (remaining < chunk) chunk = remaining;
  return chunk;
}

NCCL_DEVICE_INLINE void advanceSegmentCursor(int* seg, size_t* segOffset, size_t chunkSize, size_t segmentSize) {
  *segOffset += chunkSize;
  if (*segOffset >= segmentSize) {
    (*seg)++;
    *segOffset = 0;
  }
}

// ctx is passed to ncclGinApi_Progress on every spin, so a backend whose device code must run to
// advance the value (see ncclGinApi_Progress) makes progress while waiting.
template <bool EnableTimeout, typename CtxT>
NCCL_DEVICE_INLINE ncclResult_t waitRollingLessEq(CtxT ctx, ncclGinOffsetPtr ref, uint64_t least, int bits,
                                                  cuda::memory_order ord, uint32_t* abortFlag, uint64_t timeoutCycles) {
  using nccl::utility::testAbort;
  uint32_t steps = 0;
  uint64_t startCycle;
  if NCCL_IF_CONSTEXPR (EnableTimeout) {
    startCycle = clock64();
  }
  least += ref.offset;
  NVCC_PRAGMA_UNROLL_DISABLED
  while (true) {
    ncclGinCall<ncclGinApi_Progress>(ctx);
    uint64_t got = cuda::atomic_ref<uint64_t>{*ref.ptr}.load(ord);
    if (nccl::utility::rollingLessEq(least, got, bits)) return ncclSuccess;
    if NCCL_IF_CONSTEXPR (EnableTimeout) {
      if (clock64() - startCycle >= timeoutCycles) return ncclTimeout;
    }
    if (testAbort(abortFlag, steps)) return ncclSuccess;
  }
}

} // namespace internal
} // namespace gin
} // namespace nccl
#endif // __CUDACC__

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGin_BackendMask<beMask>::ncclGin_BackendMask(ncclDevComm const& comm, int contextIndex,
                                                                    ncclGinResourceSharingMode resourceSharingMode_)
  : comm(comm), resourceSharingMode(resourceSharingMode_) {
  this->nConnections = comm.ginConnectionCount;

  static_assert(NCCL_GIN_MAX_CONNECTIONS == 4, "Required for following modulo hack to work.");
  // this->connectionId = contextIndex % comm.ginConnectionCount;
  this->connectionId = comm.ginConnectionCount == 3 ? uint32_t(contextIndex) % 3 // 3 is only non power of 2
                                                      :
                                                      contextIndex & (comm.ginConnectionCount - 1); // powers of 2
  // this->contextId = contextIndex / comm.ginConnectionCount;
  this->contextId = comm.ginConnectionCount == 3 ?
                      uint32_t(contextIndex) / 3 // 3 is only non power of 2
                      :
                      contextIndex >> (comm.ginConnectionCount == 4 ? 2 : comm.ginConnectionCount - 1); // powers of 2

  this->_ginBackend = comm.ginNetDeviceTypes[this->connectionId];
  this->_ginHandle = comm.ginHandles[this->connectionId];
  this->_signalShadows = comm.ginSignalShadows + contextIndex * comm.ginSignalCount;
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinCtx_M<beMask> ncclGin_BackendMask<beMask>::_makeCtx() const {
  using nccl::utility::idivFast32;
  ncclGinCtx_M<beMask> ans;
  ans.backend = (ncclNetDeviceType)_ginBackend;
  if (comm.ginConnectionStride == 1) {
    ans.rank = comm.rank;
    ans.nRanks = comm.nRanks;
  } else {
    ans.rank = idivFast32(comm.rank, comm.ginConnectionStride, comm.ginConnectionStride_rcp32);
    ans.nRanks = idivFast32(comm.nRanks, comm.ginConnectionStride, comm.ginConnectionStride_rcp32);
  }
  ans.handle = _ginHandle;
  ans.contextId = contextId;
  ans.resourceSharingMode = (uint8_t)this->resourceSharingMode;
  ans.abortFlag = comm.abortFlag;
  return ans;
}

#endif

////////////////////////////////////////////////////////////////////////////////
// ncclGin descriptor helpers:

#ifdef __CUDACC__
template <typename Descriptor>
NCCL_DEVICE_INLINE constexpr bool ncclGin_isDescriptor(Descriptor) {
  return false;
}
template <typename Descriptor>
NCCL_DEVICE_INLINE constexpr ncclGinDescriptorSmem* ncclGin_getDescriptor(Descriptor) {
  return nullptr;
}

NCCL_DEVICE_INLINE constexpr bool ncclGin_isDescriptor(ncclGin_DescriptorSmem) {
  return true;
}
NCCL_DEVICE_INLINE constexpr ncclGinDescriptorSmem* ncclGin_getDescriptor(ncclGin_DescriptorSmem arg) {
  return arg.descriptor;
}
#endif

////////////////////////////////////////////////////////////////////////////////
// ncclGin signal helpers:

#ifdef __CUDACC__
template <typename RemoteAction>
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(RemoteAction) {
  return (ncclGinSignalOp_t)0;
}
template <typename RemoteAction>
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(RemoteAction) {
  return 0;
}
template <unsigned beMask, typename RemoteAction>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const&,
                                                                                 RemoteAction) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_NONE;
  return desc;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_SignalInc arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_SignalInc) {
  return ncclGinSignalInc;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_SignalInc) {
  return 1;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                                 ncclGin_StrongSignalInc arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = true;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_StrongSignalInc) {
  return ncclGinSignalInc;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_StrongSignalInc) {
  return 1;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                                 ncclGin_WeakSignalInc arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = false;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_WeakSignalInc) {
  return ncclGinSignalInc;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_WeakSignalInc) {
  return 1;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_SignalAdd arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_SignalAdd) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_SignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                                 ncclGin_StrongSignalAdd arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = true;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_StrongSignalAdd) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_StrongSignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                                 ncclGin_WeakSignalAdd arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = false;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_WeakSignalAdd) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_WeakSignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                                 ncclGin_StrongSignalAddSmall arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = true;
  desc.isSmall = true;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_StrongSignalAddSmall) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_StrongSignalAddSmall arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                                 ncclGin_WeakSignalAddSmall arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  desc.indexedSignal.signalId = arg.signal;
  desc.isStrong = false;
  desc.isSmall = true;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_WeakSignalAddSmall) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_WeakSignalAddSmall arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_VASignalInc arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_VA;
  desc.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(arg.signalWindow, net.comm.backendIndex, net.connectionId);
  desc.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(arg.signalWindow, arg.signalOffset);
  desc.vaSignal.ncclWindow = arg.signalWindow;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_VASignalInc) {
  return ncclGinSignalInc;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_VASignalInc) {
  return 1;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_StrongVASignalInc arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_VA;
  desc.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(arg.signalWindow, net.comm.backendIndex, net.connectionId);
  desc.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(arg.signalWindow, arg.signalOffset);
  desc.vaSignal.ncclWindow = arg.signalWindow;
  desc.isStrong = true;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_StrongVASignalInc) {
  return ncclGinSignalInc;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_StrongVASignalInc) {
  return 1;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_WeakVASignalInc arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_VA;
  desc.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(arg.signalWindow, net.comm.backendIndex, net.connectionId);
  desc.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(arg.signalWindow, arg.signalOffset);
  desc.vaSignal.ncclWindow = arg.signalWindow;
  desc.isStrong = false;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_WeakVASignalInc) {
  return ncclGinSignalInc;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_WeakVASignalInc) {
  return 1;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_VASignalAdd arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_VA;
  desc.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(arg.signalWindow, net.comm.backendIndex, net.connectionId);
  desc.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(arg.signalWindow, arg.signalOffset);
  desc.vaSignal.ncclWindow = arg.signalWindow;
  desc.isStrong = net.comm.ginStrongLegacySignals;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_VASignalAdd) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_VASignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_StrongVASignalAdd arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_VA;
  desc.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(arg.signalWindow, net.comm.backendIndex, net.connectionId);
  desc.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(arg.signalWindow, arg.signalOffset);
  desc.vaSignal.ncclWindow = arg.signalWindow;
  desc.isStrong = true;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_StrongVASignalAdd) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_StrongVASignalAdd arg) {
  return arg.value;
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinSignalDescriptor ncclGin_getSignalDescriptor(ncclGin_BackendMask<beMask> const& net,
                                                                       ncclGin_WeakVASignalAdd arg) {
  ncclGinSignalDescriptor desc{};
  desc.type = NCCL_GIN_SIGNAL_TYPE_VA;
  desc.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(arg.signalWindow, net.comm.backendIndex, net.connectionId);
  desc.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(arg.signalWindow, arg.signalOffset);
  desc.vaSignal.ncclWindow = arg.signalWindow;
  desc.isStrong = false;
  return desc;
}
NCCL_DEVICE_INLINE constexpr ncclGinSignalOp_t ncclGin_getSignalOp(ncclGin_WeakVASignalAdd) {
  return ncclGinSignalAdd;
}
NCCL_DEVICE_INLINE constexpr uint64_t ncclGin_getSignalOpArg(ncclGin_WeakVASignalAdd arg) {
  return arg.value;
}
#endif

////////////////////////////////////////////////////////////////////////////////
// ncclGin counter helpers:

#ifdef __CUDACC__
template <typename LocalAction>
NCCL_DEVICE_INLINE constexpr bool ncclGin_isCounter(LocalAction) {
  return false;
}
template <unsigned beMask, typename LocalAction>
NCCL_DEVICE_INLINE constexpr ncclGinCounter_t ncclGin_getCounterId(ncclGin_BackendMask<beMask> const&, LocalAction) {
  return -1u;
}
#endif

#ifdef __CUDACC__
NCCL_DEVICE_INLINE constexpr bool ncclGin_isCounter(ncclGin_CounterInc) {
  return true;
}
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinCounter_t ncclGin_getCounterId(ncclGin_BackendMask<beMask> const& net,
                                                                   ncclGin_CounterInc arg) {
  return arg.counter;
}
#endif

#ifdef __CUDACC__
NCCL_DEVICE_INLINE constexpr bool ncclGin_isCounter(ncclGin_WeakCounterInc) {
  return true;
}
template <unsigned beMask>
NCCL_DEVICE_INLINE constexpr ncclGinCounter_t ncclGin_getCounterId(ncclGin_BackendMask<beMask> const& net,
                                                                   ncclGin_WeakCounterInc arg) {
  return arg.counter;
}
#endif

////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
// ncclGin bufType helpers:

#ifdef __CUDACC__
NCCL_DEVICE_INLINE constexpr bool ncclGin_isDeviceOnly(ncclGin_SegmentDevice) {
  return true;
}
NCCL_DEVICE_INLINE constexpr bool ncclGin_isDeviceOnly(ncclGin_SegmentMixed) {
  return false;
}
NCCL_DEVICE_INLINE constexpr bool ncclGin_isDeviceOnly(ncclGin_SegmentHostNuma) {
  return false;
}

NCCL_DEVICE_INLINE bool ncclGin_fitsOneSegment(ncclWindow_t win, size_t offset, size_t bytes) {
  int seg;
  size_t segOffset;
  nccl::gin::internal::findSegmentFromWindow(win, offset, &seg, &segOffset);
  return segOffset + bytes <= win->ginMultiSegmentWins[seg].segmentSize;
}

template <typename Coop, typename SegmentType>
NCCL_DEVICE_INLINE uint32_t ncclGin_resolveWarpFlag(uint32_t optFlags, SegmentType bufType, ncclWindow_t win0,
                                                    size_t off0, ncclWindow_t win1, size_t off1, size_t bytes) {
  if (!(optFlags & ncclGinOptFlagWarp)) return optFlags;
  if NCCL_IF_CONSTEXPR (!std::is_same<Coop, ncclCoopThread>::value) {
    return optFlags & ~uint32_t(ncclGinOptFlagWarp);
  } else {
    if (ncclGin_isDeviceOnly(bufType)) return optFlags;
    const bool multi = win0->numSegments != 1 || win1->numSegments != 1;
    const bool fits =
      !multi || (ncclGin_fitsOneSegment(win0, off0, bytes) && ncclGin_fitsOneSegment(win1, off1, bytes));
    const bool samePath = __all_sync(~0u, multi) || !__any_sync(~0u, multi);
    if (!__all_sync(~0u, fits) || !samePath) return optFlags & ~uint32_t(ncclGinOptFlagWarp);
    return optFlags;
  }
}
#endif
////////////////////////////////////////////////////////////////////////////////

#ifdef __CUDACC__

template <unsigned beMask>
template <typename RemoteAction, // one of ncclGin_{None|SignalInc}
          typename LocalAction, // one of ncclGin_{None|CounterInc}
          typename Coop, typename DescriptorSmem,
          typename SegmentType // one of ncclGin_{SegmentDevice|SegmentMixed|SegmentHostNuma}
          >
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::put(
  ncclTeam team, int peer, ncclWindow_t dstWin, size_t dstOffset, ncclWindow_t srcWin, size_t srcOffset, size_t bytes,
  RemoteAction remoteAction, LocalAction localAction, Coop coop, DescriptorSmem descriptor,
  cuda::thread_scope givenRelease, cuda::thread_scope requiredRelease, uint32_t optFlags, SegmentType bufType) const {
  using nccl::utility::loadConst;
  using nccl::gin::internal::teamRankToGinRank;
  ncclGinCtx_M<beMask> ctx = this->_makeCtx();
  if (ncclGin_isCounter(localAction) ||
      ncclGin_getSignalDescriptor(*this, remoteAction).type != NCCL_GIN_SIGNAL_TYPE_NONE) {
    optFlags &= ~uint32_t(ncclGinOptFlagWarp);
  }
  optFlags = ncclGin_resolveWarpFlag<Coop>(optFlags, bufType, dstWin, dstOffset, srcWin, srcOffset, bytes);
  coop.sync();
  if (coop.thread_rank() == 0) {
    if (ncclGin_isDeviceOnly(bufType)) {
      ncclGinCall<ncclGinApi_Put>(
        ctx, ncclCoopThread(), teamRankToGinRank(this->comm, team, peer), /*hasWins=*/true,
        nccl::gin::internal::getGinWindow(dstWin, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
        nccl::gin::internal::getGinWindow(srcWin, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
        ncclGin_getSignalDescriptor(*this, remoteAction), ncclGin_getSignalOp(remoteAction),
        ncclGin_getSignalOpArg(remoteAction), ncclGin_isCounter(localAction), ncclGin_getCounterId(*this, localAction),
        ncclGin_isDescriptor(descriptor), ncclGin_getDescriptor(descriptor), requiredRelease, givenRelease, optFlags);
    } else {
      if (srcWin->numSegments == 1 && dstWin->numSegments == 1) {
        ncclGinCall<ncclGinApi_Put>(
          ctx, ncclCoopThread(), teamRankToGinRank(this->comm, team, peer), /*hasWins=*/true,
          nccl::gin::internal::getGinWindow(dstWin, this->comm.backendIndex, this->connectionId),
          4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
          nccl::gin::internal::getGinWindow(srcWin, this->comm.backendIndex, this->connectionId),
          4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
          ncclGin_getSignalDescriptor(*this, remoteAction), ncclGin_getSignalOp(remoteAction),
          ncclGin_getSignalOpArg(remoteAction), ncclGin_isCounter(localAction),
          ncclGin_getCounterId(*this, localAction), ncclGin_isDescriptor(descriptor), ncclGin_getDescriptor(descriptor),
          cuda::thread_scope_system, // for safety, escalate to system regardless of what the user requested
          givenRelease, optFlags);
      } else {
        // Multi-segment case. The puts are chunked to handle multiple registration entries and src/dst windows that
        // potentially have a different number of segments
        int srcSeg;
        size_t srcSegOffset;
        nccl::gin::internal::findSegmentFromWindow(srcWin, srcOffset, &srcSeg, &srcSegOffset);
        int dstSeg;
        size_t dstSegOffset;
        nccl::gin::internal::findSegmentFromWindow(dstWin, dstOffset, &dstSeg, &dstSegOffset);
        bool doneSysmemFence = false;
        size_t remaining = bytes;
        cuda::thread_scope localRequiredRelease = requiredRelease;
        const bool oneCall = optFlags & ncclGinOptFlagWarp;

        while (remaining > 0 || oneCall) {
          struct ncclSegmentWindow const& dstSegmentWindow = dstWin->ginMultiSegmentWins[dstSeg];
          struct ncclSegmentWindow const& srcSegmentWindow = srcWin->ginMultiSegmentWins[srcSeg];
          if (!doneSysmemFence && srcSegmentWindow.memType == CU_MEM_LOCATION_TYPE_HOST_NUMA) {
            // for safety, escalate to system regardless of what the user requested
            localRequiredRelease = cuda::thread_scope_system;
            doneSysmemFence = true;
          }
          const size_t srcRemaining = srcSegmentWindow.segmentSize - srcSegOffset;
          const size_t dstRemaining = dstSegmentWindow.segmentSize - dstSegOffset;
          const size_t putSize = nccl::gin::internal::getSegmentChunkSize(srcRemaining, dstRemaining, remaining);
          const bool isLastPut = (remaining == putSize);
          ncclGinCall<ncclGinApi_Put>(ctx, ncclCoopThread(), teamRankToGinRank(this->comm, team, peer),
                                      /*hasWins=*/true,
                                      nccl::gin::internal::getSegmentGinWindow(
                                        dstWin, dstSeg, dstSegmentWindow, this->comm.backendIndex, this->connectionId),
                                      dstSegOffset,
                                      nccl::gin::internal::getSegmentGinWindow(
                                        srcWin, srcSeg, srcSegmentWindow, this->comm.backendIndex, this->connectionId),
                                      srcSegOffset, putSize,
                                      isLastPut ? ncclGin_getSignalDescriptor(*this, remoteAction) :
                                                  ncclGin_getSignalDescriptor(*this, ncclGin_None{}),
                                      ncclGin_getSignalOp(remoteAction), ncclGin_getSignalOpArg(remoteAction),
                                      isLastPut ? ncclGin_isCounter(localAction) : false,
                                      ncclGin_getCounterId(*this, localAction), ncclGin_isDescriptor(descriptor),
                                      ncclGin_getDescriptor(descriptor), localRequiredRelease, givenRelease, optFlags);
          remaining -= putSize;
          nccl::gin::internal::advanceSegmentCursor(&srcSeg, &srcSegOffset, putSize, srcSegmentWindow.segmentSize);
          nccl::gin::internal::advanceSegmentCursor(&dstSeg, &dstSegOffset, putSize, dstSegmentWindow.segmentSize);
          localRequiredRelease = cuda::thread_scope_thread;
          if (oneCall) break;
        }
      }
    }
  }
  coop.sync();
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE bool ncclGin_BackendMask<beMask>::_supportsStrongSignal() const {
  return ncclGinCall<ncclGinApi_SupportsStrongSignal>(this->_makeCtx());
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename T,
          typename RemoteAction, // one of ncclGin_{None|SignalInc}
          typename LocalAction, // one of ncclGin_{None|CounterInc}
          typename Coop, typename DescriptorSmem, typename SegmentType>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::put(
  ncclTeam team, int peer, ncclSymPtr<T> dstElts, ncclSymPtr<T> srcElts, size_t nElts, RemoteAction remoteAction,
  LocalAction localAction, Coop coop, DescriptorSmem descriptor, cuda::thread_scope givenRelease,
  cuda::thread_scope requiredRelease, uint32_t optFlags, SegmentType bufType) const {
  this->put(team, peer, dstElts.window, dstElts.offset, srcElts.window, srcElts.offset, nElts * sizeof(T), remoteAction,
            localAction, coop, descriptor, givenRelease, requiredRelease, optFlags, bufType);
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename Coop, typename RemoteAction, typename LocalAction>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::multicast(
  Coop coop, bool valid, ncclTeam team, int peer, ncclWindow_t dstWin, size_t dstOffset, ncclWindow_t srcWin,
  size_t srcOffset, size_t bytes, RemoteAction remoteAction, LocalAction localAction, cuda::thread_scope givenRelease,
  cuda::thread_scope requiredRelease, uint32_t optFlags) const {
  using nccl::utility::loadConst;
  using nccl::gin::internal::teamRankToGinRank;
  // Only the valid threads post, so the backend must not assume the whole warp does. Each posts to its own peer, so a
  // deferred doorbell would need a later unaggregated request to every one of those peers.
  optFlags &= ~uint32_t(ncclGinOptFlagWarp | ncclGinOptFlagsAggregateRequests);
  coop.sync();
  ncclGinCall<ncclGinApi_Multicast>(
    this->_makeCtx(), coop, valid, valid ? teamRankToGinRank(this->comm, team, peer) : 0,
    nccl::gin::internal::getGinWindow(dstWin, this->comm.backendIndex, this->connectionId),
    4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset,
    nccl::gin::internal::getGinWindow(srcWin, this->comm.backendIndex, this->connectionId),
    4096 * size_t(loadConst(&srcWin->ginOffset4K)) + srcOffset, bytes,
    // A thread without a destination may pass a VA signal with an unset window, so only valid threads convert theirs.
    valid ? ncclGin_getSignalDescriptor(*this, remoteAction) : ncclGin_getSignalDescriptor(*this, ncclGin_None{}),
    ncclGin_getSignalOp(remoteAction), ncclGin_getSignalOpArg(remoteAction), ncclGin_isCounter(localAction),
    ncclGin_getCounterId(*this, localAction), requiredRelease, givenRelease, optFlags);
  coop.sync();
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename T, typename Coop, typename RemoteAction, typename LocalAction>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::multicast(
  Coop coop, bool valid, ncclTeam team, int peer, ncclSymPtr<T> dstElts, ncclSymPtr<T> srcElts, size_t nElts,
  RemoteAction remoteAction, LocalAction localAction, cuda::thread_scope givenRelease,
  cuda::thread_scope requiredRelease, uint32_t optFlags) const {
  this->multicast(coop, valid, team, peer, dstElts.window, dstElts.offset, srcElts.window, srcElts.offset,
                  nElts * sizeof(T), remoteAction, localAction, givenRelease, requiredRelease, optFlags);
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename T,
          typename RemoteAction, // one of ncclGin_{None|SignalInc}
          typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::putValue(
  ncclTeam team, int peer, ncclWindow_t dstWin, size_t dstOffset, T value, RemoteAction remoteAction, Coop coop,
  DescriptorSmem descriptor, cuda::thread_scope givenRelease, cuda::thread_scope requiredRelease,
  uint32_t optFlags) const {
  static_assert(sizeof(T) <= 8, "Required: sizeof(T) <= 8");
  using nccl::utility::loadConst;
  using nccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinCall<ncclGinApi_PutValue>(
      this->_makeCtx(), ncclCoopThread(), teamRankToGinRank(this->comm, team, peer),
      nccl::gin::internal::getGinWindow(dstWin, this->comm.backendIndex, this->connectionId),
      4096 * size_t(loadConst(&dstWin->ginOffset4K)) + dstOffset, value,
      ncclGin_getSignalDescriptor(*this, remoteAction), ncclGin_getSignalOp(remoteAction),
      ncclGin_getSignalOpArg(remoteAction), ncclGin_isDescriptor(descriptor), ncclGin_getDescriptor(descriptor),
      requiredRelease, givenRelease, optFlags);
  }
  coop.sync();
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename T,
          typename RemoteAction, // one of ncclGin_{None|SignalInc}
          typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::putValue(
  ncclTeam team, int peer, ncclSymPtr<T> dst, T value, RemoteAction remoteAction, Coop coop, DescriptorSmem descriptor,
  cuda::thread_scope givenRelease, cuda::thread_scope requiredRelease, uint32_t optFlags) const {
  static_assert(sizeof(T) <= sizeof(uint64_t), "Required: T must fit into 64 bits");
  this->putValue(team, peer, dst.window, dst.offset, value, remoteAction, coop, descriptor, givenRelease,
                 requiredRelease, optFlags);
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename RemoteAction, typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::signal(ncclTeam team, int peer, RemoteAction action, Coop coop,
                                                            DescriptorSmem descriptor, cuda::thread_scope givenRelease,
                                                            cuda::thread_scope requiredRelease,
                                                            uint32_t optFlags) const {
  using nccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinCall<ncclGinApi_Put>(this->_makeCtx(), ncclCoopThread(), teamRankToGinRank(this->comm, team, peer),
                                /*hasWins=*/false, nullptr, 0, nullptr, 0, 0,
                                ncclGin_getSignalDescriptor(*this, action), ncclGin_getSignalOp(action),
                                ncclGin_getSignalOpArg(action),
                                /*hasCounter=*/false, 0, ncclGin_isDescriptor(descriptor),
                                ncclGin_getDescriptor(descriptor), requiredRelease, givenRelease, optFlags);
  }
  coop.sync();
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::flush(Coop coop, cuda::memory_order ord,
                                                           DescriptorSmem descriptor) const {
  coop.sync();
  ncclGinCall<ncclGinApi_Flush>(this->_makeCtx(), coop, ncclGin_isDescriptor(descriptor),
                                ncclGin_getDescriptor(descriptor), ord, this->comm.abortFlag);
  coop.sync();
}

template <unsigned beMask>
template <typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE ncclResult_t ncclGin_BackendMask<beMask>::flush(
  Coop coop, cuda::memory_order ord, DescriptorSmem descriptor, uint64_t timeoutCycles) const {
  coop.sync();
  ncclResult_t ret =
    ncclGinCall<ncclGinApi_Flush>(this->_makeCtx(), coop, ncclGin_isDescriptor(descriptor),
                                  ncclGin_getDescriptor(descriptor), ord, this->comm.abortFlag, timeoutCycles);
  coop.sync();
  return ret;
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE bool ncclGin_BackendMask<beMask>::_flushesAllPutsOnAnySignal() const {
  return ncclGinCall<ncclGinApi_FlushesAllPutsOnAnySignal>(this->_makeCtx());
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE ncclGinBarrierOptions_t ncclGin_BackendMask<beMask>::_barrierOptions() const {
  return ncclGinCall<ncclGinApi_BarrierOptions>(this->_makeCtx());
}
#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::waitCounter(Coop coop, ncclGinCounter_t counter, uint64_t least,
                                                                 int bits, cuda::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctx = this->_makeCtx();
    auto ctr = ncclGinCall<ncclGinApi_GetCounterPtr>(ctx, counter);
    (void)nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(ctx, ctr, least, bits, ord,
                                                                          this->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE ncclResult_t ncclGin_BackendMask<beMask>::waitCounter(
  Coop coop, ncclGinCounter_t counter, uint64_t least, int bits, cuda::memory_order ord, uint64_t timeoutCycles) const {
  ncclResult_t ret = ncclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctx = this->_makeCtx();
    auto ctr = ncclGinCall<ncclGinApi_GetCounterPtr>(ctx, counter);
    ret = nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(ctx, ctr, least, bits, ord,
                                                                         this->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE uint64_t ncclGin_BackendMask<beMask>::readCounter(ncclGinCounter_t counter, int bits,
                                                                     cuda::memory_order ord) const {
  auto ctx = this->_makeCtx();
  auto ctr = ncclGinCall<ncclGinApi_GetCounterPtr>(ctx, counter);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  ncclGinCall<ncclGinApi_Progress>(ctx);
  uint64_t raw = cuda::atomic_ref<uint64_t>{*ctr.ptr}.load(ord);
  return (raw - ctr.offset) & mask;
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE uint64_t* ncclGin_BackendMask<beMask>::getSignalShadowPtr(ncclGinSignal_t signal) const {
  return &this->_signalShadows[signal];
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::increaseSignalShadow(ncclGinSignal_t signal,
                                                                          uint64_t delta) const {
  asm volatile("red.relaxed.cta.add.u64 [%0],%1;" ::"l"(this->_signalShadows + signal), "l"(delta) : "memory");
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE uint64_t ncclGin_BackendMask<beMask>::readSignal(ncclGinSignal_t signal, int bits,
                                                                    cuda::memory_order ord) const {
  auto ctx = this->_makeCtx();
  auto sig = ncclGinCall<ncclGinApi_GetSignalPtr>(ctx, signal);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  ncclGinCall<ncclGinApi_Progress>(ctx);
  uint64_t raw = cuda::atomic_ref<uint64_t>{*sig.ptr}.load(ord);
  return (raw - sig.offset) & mask;
}

template <unsigned beMask>
NCCL_DEVICE_INLINE uint64_t ncclGin_BackendMask<beMask>::readSignal(ncclWindow_t signalWindow, size_t signalOffset,
                                                                    int bits, cuda::memory_order ord) const {
  uint64_t* ptr = (uint64_t*)ncclGetLocalPointer(signalWindow, signalOffset);
  uint64_t mask = uint64_t(-1) >> (64 - bits);
  return mask & cuda::atomic_ref<uint64_t>{*ptr}.load(ord);
}

#endif

#ifdef __CUDACC__

template <unsigned beMask>
template <typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::wait(ncclGinRequest_t& request, Coop coop,
                                                          DescriptorSmem descriptor, cuda::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinCall<ncclGinApi_Wait>(this->_makeCtx(), request, ncclGin_isDescriptor(descriptor),
                                 ncclGin_getDescriptor(descriptor), ord, this->comm.abortFlag);
  }
  coop.sync();
}

template <unsigned beMask>
template <typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE ncclResult_t ncclGin_BackendMask<beMask>::wait(ncclGinRequest_t& request, Coop coop,
                                                                  DescriptorSmem descriptor, cuda::memory_order ord,
                                                                  uint64_t timeoutCycles) const {
  ncclResult_t ret = ncclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ret = ncclGinCall<ncclGinApi_Wait>(this->_makeCtx(), request, ncclGin_isDescriptor(descriptor),
                                       ncclGin_getDescriptor(descriptor), ord, this->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

template <unsigned beMask>
template <typename Coop, typename DescriptorSmem>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::flushAsync(ncclTeam team, uint32_t peer,
                                                                ncclGinRequest_t* outRequest, Coop coop,
                                                                uint32_t optFlags, DescriptorSmem descriptor) const {
  using nccl::gin::internal::teamRankToGinRank;
  coop.sync();
  if (coop.thread_rank() == 0) {
    ncclGinCall<ncclGinApi_FlushAsync>(this->_makeCtx(), teamRankToGinRank(this->comm, team, peer), outRequest,
                                       ncclGin_isDescriptor(descriptor), ncclGin_getDescriptor(descriptor), optFlags);
  }
  coop.sync();
}

template <unsigned beMask>
template <typename Coop, typename DescriptorSmem, typename SegmentType>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::get(ncclTeam team, int peer, ncclWindow_t remoteWnd,
                                                         size_t remoteOffset, ncclWindow_t localWnd, size_t localOffset,
                                                         size_t bytes, Coop coop, DescriptorSmem descriptor,
                                                         uint32_t optFlags, SegmentType bufType) const {
  using nccl::utility::loadConst;
  using nccl::gin::internal::teamRankToGinRank;
  ncclGinCtx_M<beMask> ctx = this->_makeCtx();
  optFlags = ncclGin_resolveWarpFlag<Coop>(optFlags, bufType, remoteWnd, remoteOffset, localWnd, localOffset, bytes);
  coop.sync();
  if (ncclGin_isDeviceOnly(bufType)) {
    ncclGinCall<ncclGinApi_Get>(
      ctx, coop, teamRankToGinRank(this->comm, team, peer),
      nccl::gin::internal::getGinWindow(remoteWnd, this->comm.backendIndex, this->connectionId),
      4096 * size_t(loadConst(&remoteWnd->ginOffset4K)) + remoteOffset,
      nccl::gin::internal::getGinWindow(localWnd, this->comm.backendIndex, this->connectionId),
      4096 * size_t(loadConst(&localWnd->ginOffset4K)) + localOffset, bytes, ncclGin_isDescriptor(descriptor),
      ncclGin_getDescriptor(descriptor), optFlags);
  } else {
    if (remoteWnd->numSegments == 1 && localWnd->numSegments == 1) {
      ncclGinCall<ncclGinApi_Get>(
        ctx, coop, teamRankToGinRank(this->comm, team, peer),
        nccl::gin::internal::getGinWindow(remoteWnd, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&remoteWnd->ginOffset4K)) + remoteOffset,
        nccl::gin::internal::getGinWindow(localWnd, this->comm.backendIndex, this->connectionId),
        4096 * size_t(loadConst(&localWnd->ginOffset4K)) + localOffset, bytes, ncclGin_isDescriptor(descriptor),
        ncclGin_getDescriptor(descriptor), optFlags);
    } else {
      // Multi-segment case: chunk the get across separate per-segment registrations
      int remoteSeg, localSeg;
      size_t remoteSegOffset, localSegOffset;
      nccl::gin::internal::findSegmentFromWindow(remoteWnd, remoteOffset, &remoteSeg, &remoteSegOffset);
      nccl::gin::internal::findSegmentFromWindow(localWnd, localOffset, &localSeg, &localSegOffset);
      const bool oneCall = optFlags & ncclGinOptFlagWarp;
      size_t remaining = bytes;
      while (remaining > 0 || oneCall) {
        struct ncclSegmentWindow const& remoteSegmentWindow = remoteWnd->ginMultiSegmentWins[remoteSeg];
        struct ncclSegmentWindow const& localSegmentWindow = localWnd->ginMultiSegmentWins[localSeg];
        const size_t remoteRemaining = remoteSegmentWindow.segmentSize - remoteSegOffset;
        const size_t localRemaining = localSegmentWindow.segmentSize - localSegOffset;
        const size_t getSize = nccl::gin::internal::getSegmentChunkSize(remoteRemaining, localRemaining, remaining);
        ncclGinCall<ncclGinApi_Get>(
          ctx, coop, teamRankToGinRank(this->comm, team, peer),
          nccl::gin::internal::getSegmentGinWindow(remoteWnd, remoteSeg, remoteSegmentWindow, this->comm.backendIndex,
                                                   this->connectionId),
          remoteSegOffset,
          nccl::gin::internal::getSegmentGinWindow(localWnd, localSeg, localSegmentWindow, this->comm.backendIndex,
                                                   this->connectionId),
          localSegOffset, getSize, ncclGin_isDescriptor(descriptor), ncclGin_getDescriptor(descriptor), optFlags);
        remaining -= getSize;
        nccl::gin::internal::advanceSegmentCursor(&remoteSeg, &remoteSegOffset, getSize,
                                                  remoteSegmentWindow.segmentSize);
        nccl::gin::internal::advanceSegmentCursor(&localSeg, &localSegOffset, getSize, localSegmentWindow.segmentSize);
        if (oneCall) break;
      }
    }
  }
  coop.sync();
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::waitSignal(Coop coop, ncclGinSignal_t signal, uint64_t least,
                                                                int bits, cuda::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctx = this->_makeCtx();
    auto sig = ncclGinCall<ncclGinApi_GetSignalPtr>(ctx, signal);
    (void)nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(ctx, sig, least, bits, ord,
                                                                          this->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE ncclResult_t ncclGin_BackendMask<beMask>::waitSignal(
  Coop coop, ncclGinSignal_t signal, uint64_t least, int bits, cuda::memory_order ord, uint64_t timeoutCycles) const {
  ncclResult_t ret = ncclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctx = this->_makeCtx();
    auto sig = ncclGinCall<ncclGinApi_GetSignalPtr>(ctx, signal);
    ret = nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(ctx, sig, least, bits, ord,
                                                                         this->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::waitSignal(
  Coop coop, ncclWindow_t signalWindow, size_t signalOffset, uint64_t least, int bits, cuda::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = (uint64_t*)ncclGetLocalPointer(signalWindow, signalOffset);
    (void)nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(this->_makeCtx(), {ptr, 0}, least, bits, ord,
                                                                          this->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE ncclResult_t ncclGin_BackendMask<beMask>::waitSignal(Coop coop, ncclWindow_t signalWindow,
                                                                        size_t signalOffset, uint64_t least, int bits,
                                                                        cuda::memory_order ord,
                                                                        uint64_t timeoutCycles) const {
  ncclResult_t ret = ncclSuccess;
  coop.sync();
  if (coop.thread_rank() == 0) {
    uint64_t* ptr = (uint64_t*)ncclGetLocalPointer(signalWindow, signalOffset);
    ret = nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/true>(this->_makeCtx(), {ptr, 0}, least, bits, ord,
                                                                         this->comm.abortFlag, timeoutCycles);
  }
  coop.sync();
  return ret;
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename Coop>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::waitSignalMeetShadow(Coop coop, ncclGinSignal_t signal, int bits,
                                                                          cuda::memory_order ord) const {
  coop.sync();
  if (coop.thread_rank() == 0) {
    auto ctx = this->_makeCtx();
    auto sig = ncclGinCall<ncclGinApi_GetSignalPtr>(ctx, signal);
    (void)nccl::gin::internal::waitRollingLessEq</*EnableTimeout=*/false>(ctx, sig, this->_signalShadows[signal], bits,
                                                                          ord, this->comm.abortFlag, 0ULL);
  }
  coop.sync();
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
template <typename Coop, typename Uint>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::waitSignalFollowShadow(Coop coop, ncclGinSignal_t signal,
                                                                            Uint leastDelta, Uint* before, Uint* delta,
                                                                            int bits, cuda::memory_order ord) const {
  using nccl::utility::testAbort;
  uint32_t steps = 0;
  coop.sync();
  uint64_t before64 = this->_signalShadows[signal];
  uint64_t after64;
  if (coop.thread_rank() == 0) {
    auto ctx = this->_makeCtx();
    auto sig = ncclGinCall<ncclGinApi_GetSignalPtr>(ctx, signal);
    uint64_t offset = sig.offset;
    uint64_t least = before64 + leastDelta + offset;
    NVCC_PRAGMA_UNROLL_DISABLED
    do {
      ncclGinCall<ncclGinApi_Progress>(ctx);
      after64 = cuda::atomic_ref<uint64_t>{*sig.ptr}.load(ord);
    } while (!nccl::utility::rollingLessEq(least, after64, bits) && !testAbort(this->comm.abortFlag, steps));
    // Convert NIC value back to logical space for shadow
    after64 = after64 - offset;
    this->_signalShadows[signal] = after64;
  }
  if (ncclCoopWithinWarp(coop) && bits <= 32) {
    // do a single __shfl_sync instead of 2
    uint32_t mask = uint32_t(-1) >> (32 - bits);
    after64 = ncclCoopBcast(coop, (uint32_t)after64, 0, /*entrySync=*/false);
    *before = (Uint)(mask & before64);
    *delta = (Uint)(mask & (after64 - before64));
  } else {
    uint64_t mask = uint64_t(-1) >> (64 - bits);
    after64 = ncclCoopBcast(coop, after64, 0, /*entrySync=*/false);
    *before = (Uint)(mask & before64);
    *delta = (Uint)(mask & (after64 - before64));
  }
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::resetCounter(ncclGinCounter_t counter) const {
  ncclGinCall<ncclGinApi_ResetCounter>(this->_makeCtx(), counter);
}

#endif

#ifdef __CUDACC__
template <unsigned beMask>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::resetSignal(ncclGinSignal_t signal) const {
  ncclGinSignalDescriptor signalDesc;
  signalDesc.type = NCCL_GIN_SIGNAL_TYPE_INDEXED;
  signalDesc.indexedSignal.signalId = signal;
  ncclGinCall<ncclGinApi_ResetSignal>(this->_makeCtx(), signalDesc);
  this->_signalShadows[signal] = 0;
}

template <unsigned beMask>
NCCL_DEVICE_INLINE void ncclGin_BackendMask<beMask>::resetSignal(ncclWindow_t signalWindow, size_t signalOffset) const {
  ncclGinSignalDescriptor signal;
  signal.type = NCCL_GIN_SIGNAL_TYPE_VA;
  signal.vaSignal.signalWindow =
    nccl::gin::internal::getGinWindow(signalWindow, this->comm.backendIndex, this->connectionId);
  signal.vaSignal.signalOffset = nccl::gin::internal::windowOffsetToGinOffset(signalWindow, signalOffset);
  signal.vaSignal.ncclWindow = signalWindow;
  ncclGinCall<ncclGinApi_ResetSignal>(this->_makeCtx(), signal);
}

#endif

#endif // _NCCL_DEVICE_GIN_SESSION__FUNCS_H_
