/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more information
 *************************************************************************/

// Host driver for devapi_cft_ir.cu. Needs two or more ranks in one CFT team on
// sm_100+ GPUs with a CFT-capable driver; build with ARCH=sm_100 (or newer).
// Prints SKIP and exits 0 when CFT is not supported.

#include <cuda.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <nccl_device.h>

#include "common.h"
#include "cumod_common.h"
#include "devapi_cft.h"

#include <cstdio>
#include <cstdlib>

using namespace cftTest;

namespace {

int allMin(int value) {
  int result = 0;
  MPICHECK(MPI_Allreduce(&value, &result, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
  return result;
}

int run(int rank, int nRanks) {
  uint64_t* hosts = new uint64_t[nRanks];
  char hostname[1024];
  getHostName(hostname, 1024);
  hosts[rank] = getHostHash(hostname);
  MPICHECK(MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, hosts, sizeof(uint64_t), MPI_BYTE, MPI_COMM_WORLD));
  int dev = 0;
  for (int r = 0; r < rank; r++) {
    if (hosts[r] == hosts[rank]) dev++;
  }
  delete[] hosts;
  CUDACHECK(cudaSetDevice(dev));

  ncclUniqueId id{};
  if (rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
  MPICHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

  ncclComm_t comm = nullptr;
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  config.blocking = 1;
  NCCLCHECK(ncclCommInitRankConfig(&comm, nRanks, id, rank, &config));

  // Every rank must agree on the capabilities: window registration and
  // ncclDevCommCreate are collective.
  int major = 0;
  CUDACHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCLCHECK(ncclCommQueryProperties(comm, &props));
  const int cftOk = allMin(major >= 10 && props.deviceApiSupport && props.cftSupport);
  const int cftTeamSize = allMin(ncclTeamCft(comm).nRanks);
  if (!cftOk || cftTeamSize < 2) {
    if (rank == 0) std::printf("SKIP: CFT IR test requires sm_100+, CFT support and two ranks per CFT team\n");
    NCCLCHECK(ncclCommFinalize(comm));
    NCCLCHECK(ncclCommDestroy(comm));
    return EXIT_SUCCESS;
  }
  const int caps = (allMin(props.cftCountedSupport) ? kCapCounted : 0) |
                   (allMin(props.cftMulticastSupport && props.multimemSupport) ? kCapMultimem : 0);

  void* buf = nullptr;
  ncclWindow_t win = nullptr;
  NCCLCHECK(ncclMemAlloc(&buf, kWindowBytes));
  CUDACHECK(cudaMemset(buf, 0, kWindowBytes));
  NCCLCHECK(ncclCommWindowRegister(comm, buf, kWindowBytes, &win, NCCL_WIN_COLL_SYMMETRIC));

  void* countedBuf = nullptr;
  ncclWindow_t countedWin = nullptr;
  if (caps & kCapCounted) {
    NCCLCHECK(ncclMemAlloc(&countedBuf, kCountedWindowBytes));
    CUDACHECK(cudaMemset(countedBuf, 0, kCountedWindowBytes));
    NCCLCHECK(ncclCommWindowRegister(comm, countedBuf, kCountedWindowBytes, &countedWin,
                                     NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_CFT_COUNTED));
  }

  ncclDevComm dcomm;
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.cftCaps = NCCL_CFT | ((caps & kCapMultimem) ? NCCL_CFT_MULTIMEM : 0);
  reqs.cftBarrierCount = 1;
  NCCLCHECK(ncclDevCommCreate(comm, &reqs, &dcomm));

  uint32_t* errors = nullptr;
  CUDACHECK(cudaMalloc(&errors, kErrorSlots * sizeof(uint32_t)));
  CUDACHECK(cudaMemset(errors, 0, kErrorSlots * sizeof(uint32_t)));

  CUstream stream = nullptr;
  CU_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  CUmodule module = nullptr;
#ifdef USE_LTO_IR
  initCumoduleFromLtoir(&module, "devapi_cft.ltoir");
#else
  initCumodule(&module, "devapi_cft_ir.cubin");
#endif
  CUfunction kernel = nullptr;
  initTestCaseKernel(module, &kernel, "runDevice");

  MPICHECK(MPI_Barrier(MPI_COMM_WORLD));
  uint32_t* abortFlag = dcomm.abortFlag;
  int kernelCaps = caps;
  void* args[] = {&dcomm, &win, &countedWin, &abortFlag, &kernelCaps, &errors};
  CU_CHECK(cuLaunchKernel(kernel, 1, 1, 1, kThreads, 1, 1, 0, stream, args, nullptr));
  CU_CHECK(cuStreamSynchronize(stream));

  uint32_t local[kErrorSlots] = {};
  CUDACHECK(cudaMemcpy(local, errors, sizeof(local), cudaMemcpyDeviceToHost));
  uint32_t global[kErrorSlots] = {};
  MPICHECK(MPI_Allreduce(local, global, kErrorSlots, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD));
  const bool ran = allMin(local[kRanSlot] == 1);

  bool passed = ran;
  if (rank == 0) {
    if (!ran) std::printf("FAIL: kernel body not compiled in; build with ARCH=sm_100 or newer\n");
    for (int step = 0; step < kStepCount; step++) {
      const char* result = !stepNeedsCap(step, caps) ? "SKIP" : global[step] ? "FAIL" : "PASS";
      std::printf("%-34s %s\n", stepName(step), result);
    }
  }
  for (int step = 0; step < kStepCount; step++) passed = passed && global[step] == 0;

  finiCumodule(&module);
  CU_CHECK(cuStreamDestroy(stream));
  CUDACHECK(cudaFree(errors));
  NCCLCHECK(ncclDevCommDestroy(comm, &dcomm));
  if (countedWin) NCCLCHECK(ncclCommWindowDeregister(comm, countedWin));
  if (countedBuf) NCCLCHECK(ncclMemFree(countedBuf));
  NCCLCHECK(ncclCommWindowDeregister(comm, win));
  NCCLCHECK(ncclMemFree(buf));
  NCCLCHECK(ncclCommFinalize(comm));
  NCCLCHECK(ncclCommDestroy(comm));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
  int rank, nRanks;
  MPICHECK(MPI_Init(&argc, &argv));
  MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &nRanks));
  int result = run(rank, nRanks);
  int globalResult = 0;
  MPICHECK(MPI_Allreduce(&result, &globalResult, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
  MPICHECK(MPI_Finalize());
  return globalResult;
}
