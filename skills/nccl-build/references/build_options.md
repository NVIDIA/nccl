# Build options

Read only when the user asks for a non-default build.

## Make

Common additions: `DEBUG=1`, `TRACE=1`, `NVTX=0`, `RDMA_CORE=1`, `MLX5DV=1`,
`ASAN=1`, `UBSAN=1`, `TSAN=1`, `WERROR=1`, `VERBOSE=1`. Targets:
`src.build`, `src.install PREFIX=<dir>`, `src.staticlib`.

`src.staticlib` builds only `<dir>/lib/libnccl_static.a`. For a usable
static-only build, run `make -j<N> src.headers src.staticlib ...` so
`<dir>/include/nccl.h` is exported too.

## CMake (3.25+), on request

```bash
cmake -S . -B <dir> -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=<cuda> \
  -DCMAKE_CUDA_COMPILER=<cuda>/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="<validated-archs>"
cmake --build <dir> --parallel <N>
```

`<validated-archs>` is a semicolon-separated list of the targets validated
against `nvcc --list-gpu-code`, for example `90` or `80;90`.

CMake uses `CUDAToolkit_ROOT` and `CMAKE_CUDA_ARCHITECTURES`, not `CUDA_HOME`
or `NVCC_GENCODE`. Use Make for packaging and uncommon options.
