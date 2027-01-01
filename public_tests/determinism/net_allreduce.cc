// SPDX-License-Identifier: Apache-2.0
// Two-node regression for #2776. Run one rank per host with the same NCCL_COMM_ID.
#include <cuda_runtime_api.h>
#include <nccl.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
    std::exit(2);
  }
}

static void check(ncclResult_t status, const char* call) {
  if (status != ncclSuccess) {
    std::fprintf(stderr, "%s: %s\n", call, ncclGetErrorString(status));
    std::exit(2);
  }
}

#define CHECK(call) check((call), #call)

int main(int argc, char** argv) {
  constexpr int count = 1 << 18;
  constexpr int maxSteps = 3072;
  constexpr size_t bytes = count * sizeof(float);
  const char* id = std::getenv("NCCL_COMM_ID");
  if (!id || !*id || (argc != 2 && argc != 3) || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) {
    std::fprintf(stderr, "Usage: NCCL_COMM_ID=<rank0-host>:<port> %s <0|1> [steps]\n", argv[0]);
    return 2;
  }
  const int rank = argv[1][0] - '0';
  int steps = maxSteps;
  if (argc == 3) {
    char* end = nullptr;
    const long value = std::strtol(argv[2], &end, 10);
    if (*end || value < 1 || value > maxSteps) {
      std::fprintf(stderr, "steps must be in [1, %d]\n", maxSteps);
      return 2;
    }
    steps = static_cast<int>(value);
  }

  CHECK(cudaSetDevice(0));
  ncclUniqueId uniqueId;
  CHECK(ncclGetUniqueId(&uniqueId));
  ncclComm_t comm;
  CHECK(ncclCommInitRank(&comm, 2, uniqueId, rank));
  cudaStream_t stream;
  CHECK(cudaStreamCreate(&stream));
  float* buffer = nullptr;
  CHECK(cudaMalloc(reinterpret_cast<void**>(&buffer), bytes));
  std::vector<float> input(count), expected(count), output(count);
  int failures = 0;
  for (int step = 1; step <= steps; ++step) {
    // Both operands change at every step. The sum is a positive integer exactly representable in FP32.
    static_assert((maxSteps + 250) * 4097 < (1 << 24));
    for (int i = 0; i < count; ++i) {
      const int a = step * 4096 + i % 251;
      const int b = step + (i * 17 % 251) * 4096;
      input[i] = static_cast<float>(rank == 0 ? a : b);
      expected[i] = static_cast<float>(a + b);
    }
    CHECK(cudaMemcpy(buffer, input.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(output.data(), buffer, bytes, cudaMemcpyDeviceToHost));
    if (input != output) {
      std::fprintf(stderr, "Input copy failed on rank %d at step %d\n", rank, step);
      return 2;
    }
    CHECK(ncclAllReduce(buffer, buffer, count, ncclFloat32, ncclSum, comm, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(output.data(), buffer, bytes, cudaMemcpyDeviceToHost));

    // Both ranks can agree on an incorrect value. Check against the reference independently.
    int first = -1, wrong = 0;
    for (int i = 0; i < count; ++i) {
      if (output[i] == expected[i]) continue;
      if (first == -1) first = i;
      ++wrong;
    }
    if (wrong) {
      std::printf("MISMATCH rank=%d step=%d wrong=%d index=%d expected=%.9g actual=%.9g\n", rank, step, wrong, first,
                  expected[first], output[first]);
      ++failures;
    }
  }
  CHECK(ncclCommDestroy(comm));
  CHECK(cudaStreamDestroy(stream));
  CHECK(cudaFree(buffer));
  std::printf("RESULT rank=%d steps=%d failures=%d\n", rank, steps, failures);
  return failures ? 1 : 0;
}
