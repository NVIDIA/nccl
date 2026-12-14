#pragma once

#include <cstddef>
#include <cstdint>
#include <nccl.h>
#include <nccl_device.h>
#include <nccl_device/coop.h>
#include <nccl_device/core.h>
#include <nccl_device/gin.h>

extern "C" __global__ void pace_first_sync_kernel(
    size_t counts, uint32_t nctxs, ncclDevComm devComm) {
    // Allow nctxs > blockDim.x (e.g. per-SM exclusive contexts on H100/B300).
    for (uint32_t ctx = threadIdx.x; ctx < nctxs; ctx += blockDim.x) {
        ncclGin gin{devComm, static_cast<int>(ctx)};
        for (size_t i = 0; i < counts; ++i) {
            gin.resetSignal(i);
        }
    }
}
