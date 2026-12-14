#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "device/sync.cuh"
#include "jit/pace_jit.hpp"

namespace pace {

void first_sync_func(size_t counts, uint32_t nctxs, struct ncclDevComm devComm, cudaStream_t stream) {
    auto& rt = pace::jit::get_runtime();
    const auto kernel = rt.compile(
        "pace_first_sync",
        "#include <pace_jit/sync_kernel.cuh>\n");
    rt.launch(
        kernel,
        deep_jit::cuda::LaunchOptions{
            .stream = static_cast<CUstream>(stream),
            .grid_dim = dim3(1, 1, 1),
            .block_dim = dim3(256, 1, 1),
        },
        counts,
        nctxs,
        devComm);
}

}  // namespace pace
