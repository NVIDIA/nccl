/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

// Kernel for devapi_cft.cu: exercises the ncclIrCft* / ncclIrMemFence /
// ncclIrCftBarrierSession* C ABI. CFT team rank 0 initiates, rank 1 is the
// target; every rank joins the barriers. One CTA of one warp.

#include "nccl_device_ir.h"
#include "devapi_cft.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define CFT_IR_TEST 1
#else
#define CFT_IR_TEST 0
#endif

using namespace cftTest;

#if CFT_IR_TEST
namespace {

__device__ void expect(uint32_t* errors, int step, bool ok) {
  if (!ok) atomicAdd(&errors[step], 1u);
}

// Thread 0 owns the barrier session (thread coop); the rest of the CTA waits.
__device__ void barrier(ncclIrCftBarrierSession* session, ncclIrCoop* threadCoop, ncclMemProxyType producer,
                        ncclMemProxyType consumer) {
  if (threadIdx.x == 0) {
    ncclIrCftBarrierSessionSync(session, threadCoop, cuda::memory_order_acq_rel, producer, consumer);
  }
  __syncthreads();
}

__device__ void releaseToFabric(ncclIrCoop const* coop) {
  ncclIrMemFence(coop, cuda::memory_order_release, ncclMemProxyType::Generic, ncclMemProxyType::Fabric,
                 ncclMemFenceScope::Cta);
}

// Small integers are exact in bf16: the value is the upper half of the float.
__device__ uint16_t bf16FromInt(int v) {
  return (uint16_t)(__float_as_uint((float)v) >> 16);
}
__device__ float bf16ToFloat(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
}

}  // namespace
#endif

extern "C" __global__ void runDevice(ncclIrDevComm comm, ncclWindow_t win, ncclWindow_t countedWin, uint32_t* abortFlag,
                                     int caps, uint32_t* errors) {
#if CFT_IR_TEST
  __shared__ alignas(16) uint32_t smem[kWords];
  __shared__ alignas(16) uint16_t pullSmem[kBytes / sizeof(uint16_t)];
  __shared__ ncclIrCftSmem cftSmem;

  ncclTeam cft;
  ncclIrTeamCft(&comm, &cft);
  const bool initiator = cft.rank == 0;
  const bool target = cft.rank == 1;
  const bool leader = threadIdx.x == 0;
  if (blockIdx.x == 0 && leader) errors[kRanSlot] = 1;

  ncclIrCoop threadCoop;
  ncclIrCoopInitThread(&threadCoop);
  ncclIrCftBarrierSession session;
  if (leader) ncclIrCftBarrierSessionInit(&session, &threadCoop, &comm, /*index=*/0, /*multimem=*/false);
  __syncthreads();

  // put: initiator writes its smem into the target's window.
  if (leader && initiator) {
    ncclIrCft obj;
    ncclIrCftInit(&obj, &threadCoop, &cftSmem);
    for (int i = 0; i < kWords; i++) smem[i] = 0x0100u + i;
    releaseToFabric(&threadCoop);
    ncclCftLeId leId;
    size_t leOffset;
    ncclIrGetCftLeInfo(win, kPutOffset, /*peerCft=*/1, &cft, &comm, &leId, &leOffset);
    ncclIrCftPut(&obj, &threadCoop, leId, leOffset, smem, kBytes);
    ncclIrCftSubmit(&obj, &threadCoop);
    ncclIrCftFlush(&obj, &threadCoop, nullptr, nullptr);
    ncclIrCftDestroy(&obj);
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Fabric, ncclMemProxyType::Generic);
  if (leader && target) {
    uint32_t const* dst = (uint32_t const*)ncclIrGetLocalPointer(win, kPutOffset);
    for (int i = 0; i < kWords; i++) expect(errors, kStepPut, dst[i] == 0x0100u + i);
  }

  // get: initiator reads the target's window into its smem.
  if (leader && target) {
    uint32_t* src = (uint32_t*)ncclIrGetLocalPointer(win, kGetOffset);
    for (int i = 0; i < kWords; i++) src[i] = 0x1001u + i;
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Fabric);
  if (leader && initiator) {
    ncclIrCft obj;
    ncclIrCftInit(&obj, &threadCoop, &cftSmem);
    for (int i = 0; i < kWords; i++) smem[i] = 0;
    ncclCftLeId leId;
    size_t leOffset;
    ncclIrGetCftLeInfo(win, kGetOffset, /*peerCft=*/1, &cft, &comm, &leId, &leOffset);
    ncclIrCftGet(&obj, &threadCoop, leId, leOffset, smem, kBytes);
    ncclIrCftSubmit(&obj, &threadCoop);
    bool hasReport = false;
    uint32_t report = 0;
    ncclIrCftFlush(&obj, &threadCoop, &hasReport, &report);  // Non-null report pointers.
    ncclIrCftDestroy(&obj);
    for (int i = 0; i < kWords; i++) expect(errors, kStepGet, smem[i] == 0x1001u + i);
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Generic);

  // red_F32 sum: target holds a, initiator adds b.
  if (leader && target) {
    float* a = (float*)ncclIrGetLocalPointer(win, kRedF32Offset);
    for (int i = 0; i < kWords; i++) a[i] = 1.5f + i;
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Fabric);
  if (leader && initiator) {
    ncclIrCft obj;
    ncclIrCftInit(&obj, &threadCoop, &cftSmem);
    float* b = (float*)smem;
    for (int i = 0; i < kWords; i++) b[i] = 0.25f * (i + 1);
    releaseToFabric(&threadCoop);
    ncclCftLeId leId;
    size_t leOffset;
    ncclIrGetCftLeInfo(win, kRedF32Offset, /*peerCft=*/1, &cft, &comm, &leId, &leOffset);
    ncclIrCftRed_F32(&obj, &threadCoop, leId, leOffset, ncclIrCftRedOpSum, smem, kBytes);
    ncclIrCftSubmit(&obj, &threadCoop);
    ncclIrCftFlush(&obj, &threadCoop, nullptr, nullptr);
    ncclIrCftDestroy(&obj);
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Fabric, ncclMemProxyType::Generic);
  if (leader && target) {
    float const* a = (float const*)ncclIrGetLocalPointer(win, kRedF32Offset);
    for (int i = 0; i < kWords; i++) expect(errors, kStepRedF32Sum, a[i] == 1.5f + i + 0.25f * (i + 1));
  }

  // red_U32 max: the result tells max from sum (sum would give 150 / 55).
  if (leader && target) {
    uint32_t* a = (uint32_t*)ncclIrGetLocalPointer(win, kRedU32Offset);
    for (int i = 0; i < kWords; i++) a[i] = (i & 1) ? 100u : 5u;
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Fabric);
  if (leader && initiator) {
    ncclIrCft obj;
    ncclIrCftInit(&obj, &threadCoop, &cftSmem);
    for (int i = 0; i < kWords; i++) smem[i] = 50u;
    releaseToFabric(&threadCoop);
    ncclCftLeId leId;
    size_t leOffset;
    ncclIrGetCftLeInfo(win, kRedU32Offset, /*peerCft=*/1, &cft, &comm, &leId, &leOffset);
    ncclIrCftRed_U32(&obj, &threadCoop, leId, leOffset, ncclIrCftRedOpMax, smem, kBytes);
    ncclIrCftSubmit(&obj, &threadCoop);
    ncclIrCftFlush(&obj, &threadCoop, nullptr, nullptr);
    ncclIrCftDestroy(&obj);
  }
  barrier(&session, &threadCoop, ncclMemProxyType::Fabric, ncclMemProxyType::Generic);
  if (leader && target) {
    uint32_t const* a = (uint32_t const*)ncclIrGetLocalPointer(win, kRedU32Offset);
    for (int i = 0; i < kWords; i++) expect(errors, kStepRedU32Max, a[i] == ((i & 1) ? 100u : 50u));
  }

  // putCounted + waitCounted: the target waits on the counter, no barrier.
  if (caps & kCapCounted) {
    if (leader && initiator) {
      ncclIrCft obj;
      ncclIrCftInit(&obj, &threadCoop, &cftSmem);
      for (int i = 0; i < kWords; i++) smem[i] = 0x0500u + i;
      releaseToFabric(&threadCoop);
      ncclCftLeId leId;
      size_t leOffset, counterOffset;
      ncclIrGetCftLeInfo(countedWin, kCountedDataOffset, /*peerCft=*/1, &cft, &comm, &leId, &leOffset);
      ncclIrGetCftLeInfo(countedWin, kCountedCounterOffset, /*peerCft=*/1, &cft, &comm, &leId, &counterOffset);
      ncclIrCftPutCounted(&obj, &threadCoop, leId, leOffset, counterOffset, smem, kBytes);
      ncclIrCftSubmit(&obj, &threadCoop);
      ncclIrCftFlush(&obj, &threadCoop, nullptr, nullptr);
      ncclIrCftDestroy(&obj);
    } else if (leader && target) {
      ncclIrCft obj;
      ncclIrCftInit(&obj, &threadCoop, &cftSmem);
      uint64_t* counter = (uint64_t*)ncclIrGetLocalPointer(countedWin, kCountedCounterOffset);
      ncclIrCftWaitCounted(&obj, &threadCoop, cuda::memory_order_acquire, ncclMemProxyType::Generic, counter, kBytes,
                           abortFlag);
      ncclIrCftDestroy(&obj);
      uint32_t const* dst = (uint32_t const*)ncclIrGetLocalPointer(countedWin, kCountedDataOffset);
      for (int i = 0; i < kWords; i++) expect(errors, kStepPutCounted, dst[i] == 0x0500u + i);
    }
    barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Generic);
  }

  // pullRed_BF16 sum over each multimem team through the multimem LE; warp coop.
  if (caps & kCapMultimem) {
    constexpr int kHalves = kBytes / sizeof(uint16_t);
    ncclTeam mc;
    ncclIrTeamCftMultimem(&comm, &mc);
    if (leader) {
      uint16_t* v = (uint16_t*)ncclIrGetLocalPointer(win, kPullRedOffset);
      for (int i = 0; i < kHalves; i++) v[i] = bf16FromInt((mc.rank + 1) * (i + 1));
    }
    barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Fabric);
    if (mc.rank == 0) {
      ncclIrCoop warpCoop;
      ncclIrCoopInitWarp(&warpCoop);
      ncclIrCft obj;
      ncclIrCftInit(&obj, &warpCoop, &cftSmem);
      ncclCftLeId leId;
      size_t leOffset;
      ncclIrGetMultimemLeInfo(win, kPullRedOffset, &comm, &leId, &leOffset);
      ncclIrCftPullRed_BF16(&obj, &warpCoop, leId, leOffset, ncclIrCftRedOpSum, pullSmem, kBytes);
      ncclIrCftSubmit(&obj, &warpCoop);
      ncclIrCftFlush(&obj, &warpCoop, nullptr, nullptr);
      ncclIrCftDestroy(&obj);
      __syncwarp();
      if (leader) {
        const int rankSum = mc.nRanks * (mc.nRanks + 1) / 2;
        for (int i = 0; i < kHalves; i++) {
          expect(errors, kStepPullRedBF16Sum, bf16ToFloat(pullSmem[i]) == (float)(rankSum * (i + 1)));
        }
      }
    }
    barrier(&session, &threadCoop, ncclMemProxyType::Generic, ncclMemProxyType::Generic);
  }

  // Remaining barrier entry points: split arrive/wait and the timeout variant.
  if (leader) {
    ncclIrCftBarrierSessionArrive(&session, &threadCoop, cuda::memory_order_release, ncclMemProxyType::Generic,
                                  ncclMemProxyType::Generic);
    ncclIrCftBarrierSessionWait(&session, &threadCoop, cuda::memory_order_acquire, ncclMemProxyType::Generic,
                                ncclMemProxyType::Generic);
    ncclResult_t res = ncclIrCftBarrierSessionSyncTimeout(&session, &threadCoop, cuda::memory_order_acq_rel,
                                                          ncclMemProxyType::Generic, ncclMemProxyType::Generic,
                                                          /*timeoutCycles=*/1ull << 40);
    expect(errors, kStepBarrier, res == ncclSuccess);
    ncclIrCftBarrierSessionDestroy(&session);
  }
#endif
}
