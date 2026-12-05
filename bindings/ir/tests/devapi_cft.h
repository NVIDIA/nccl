/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

// Layout and step ids shared by devapi_cft.cu (host) and devapi_cft_ir.cu (kernel).

#ifndef DEVAPI_CFT_H
#define DEVAPI_CFT_H

#include <stddef.h>
#include <stdint.h>

namespace cftTest {

constexpr int kThreads = 32;  // One warp: the pullRed step needs a warp coop.
constexpr int kWords = 4;
constexpr uint32_t kBytes = kWords * sizeof(uint32_t);  // CFT transfers are multiples of 16 bytes.

// Offsets in the regular window (16-byte aligned slots).
constexpr size_t kPutOffset = 0;
constexpr size_t kGetOffset = 32;
constexpr size_t kRedF32Offset = 64;
constexpr size_t kRedU32Offset = 96;
constexpr size_t kPullRedOffset = 128;
constexpr size_t kWindowBytes = 256;

// Offsets in the counted window (NCCL_WIN_CFT_COUNTED).
constexpr size_t kCountedDataOffset = 0;
constexpr size_t kCountedCounterOffset = 64;
constexpr size_t kCountedWindowBytes = 128;

// Capabilities passed to the kernel; steps that need a missing one are skipped.
enum Cap { kCapCounted = 1, kCapMultimem = 2 };

enum Step {
  kStepPut,
  kStepGet,
  kStepRedF32Sum,
  kStepRedU32Max,
  kStepPutCounted,
  kStepPullRedBF16Sum,
  kStepBarrier,
  kStepCount
};

// errors[kStepCount] is set to 1 by the kernel when the CFT body was compiled
// in (sm_100+), so a build for an older ARCH cannot pass silently.
constexpr int kRanSlot = kStepCount;
constexpr int kErrorSlots = kStepCount + 1;

inline const char* stepName(int step) {
  switch (step) {
    case kStepPut: return "put";
    case kStepGet: return "get";
    case kStepRedF32Sum: return "red_F32 sum";
    case kStepRedU32Max: return "red_U32 max";
    case kStepPutCounted: return "putCounted + waitCounted";
    case kStepPullRedBF16Sum: return "pullRed_BF16 sum (warp)";
    case kStepBarrier: return "barrier arrive/wait/syncTimeout";
    default: return "?";
  }
}

inline bool stepNeedsCap(int step, int caps) {
  if (step == kStepPutCounted) return caps & kCapCounted;
  if (step == kStepPullRedBF16Sum) return caps & kCapMultimem;
  return true;
}

}  // namespace cftTest

#endif  // DEVAPI_CFT_H
