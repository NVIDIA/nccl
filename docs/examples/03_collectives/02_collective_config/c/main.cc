/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "cuda_runtime.h"
#include "nccl.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>

// Check every defined output element after the GPU has finished writing it.
// AllGather expects rank-ordered segments; Reduce defines an output only on root.
static void verify(const char* label, float* device_result, float* host_result,
                   size_t count, float expected, int my_rank, cudaStream_t stream,
                   size_t segment_count = 0, int root = -1) {
  CUDACHECK(cudaStreamSynchronize(stream));
  if (root == -1 || my_rank == root) {
    CUDACHECK(cudaMemcpy(host_result, device_result, count * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < count; i++) {
      float expected_value = segment_count == 0 ? expected : (float)(i / segment_count + 1);
      if (host_result[i] != expected_value) {
        fprintf(stderr, "Rank %d: %s failed at %zu: got %.0f, expected %.0f\n",
                my_rank, label, i, host_result[i], expected_value);
        // The shared launcher does not collect callback return values in pthread mode.
        // Terminate on failure so a failed verification cannot report success.
#ifdef MPI_SUPPORT
        MPICHECK(MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE));
#endif
        exit(EXIT_FAILURE);
      }
    }
  }
  util_barrier();
  if (my_rank == 0) {
    if (root == -1) printf("%s: verified on all ranks\n", label);
    else printf("%s: verified on root %d\n", label, root);
  }
}

static void runAllReduce(const char* label, const ncclCollConfig_t* config,
                         float* sendbuff, float* recvbuff, float* host_result,
                         size_t count, float expected, int my_rank,
                         ncclComm_t comm, cudaStream_t stream) {
  // A host barrier aligns the cases across ranks; stream synchronization below
  // separately waits for device completion. All ranks use the same config.
  util_barrier();
  if (my_rank == 0) {
    printf("Running %s\n", label);
    fflush(stdout);
  }
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, count * sizeof(float), stream));
  NCCLCHECK(ncclAllReduceConfig(sendbuff, recvbuff, count, ncclFloat, ncclSum, comm, stream, config));
  verify(label, recvbuff, host_result, count, expected, my_rank, stream);
}

// run_example supplies one GPU per pthread (default) or MPI process (MPI=1).
static void* collectiveConfig(int my_rank, int total_ranks, int local_device, int devices_per_rank) {
  (void)devices_per_rank;

  // STEP 1: Bootstrap using the common launcher and unique-ID broadcast.
  ncclUniqueId id;
  if (my_rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
  util_broadcast(0, my_rank, &id);
  CUDACHECK(cudaSetDevice(local_device));

  ncclConfig_t comm_config = NCCL_CONFIG_INITIALIZER;
  comm_config.blocking = 1; // Expected selection errors are returned synchronously.
  comm_config.minCTAs = 4;
  comm_config.maxCTAs = 8;
  comm_config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  ncclComm_t comm;
  NCCLCHECK(ncclCommInitRankConfig(&comm, total_ranks, id, my_rank, &comm_config));

  if (my_rank == 0) {
    printf("Collective config example with %d ranks\n", total_ranks);
    printf("Communicator requests: minCTAs=4, maxCTAs=8, CTAPolicy=DEFAULT\n");
    printf("Per-call requests below may be overridden by the environment.\n");
    const char* names[] = {"NCCL_MIN_CTAS", "NCCL_MAX_CTAS", "NCCL_CTA_POLICY", "NCCL_ALGO", "NCCL_PROTO"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
      const char* value = getenv(names[i]);
      printf("  %s=%s\n", names[i], value ? value : "<unset>");
    }
  }

  // STEP 2: Allocate ordinary buffers for the collective examples.
  const size_t count = 1024 * 1024;
  const size_t segment_count = 1024; // Elements per rank for AllGather/ReduceScatter.
  const size_t gathered_count = segment_count * (size_t)total_ranks;
  const size_t buffer_count = count > gathered_count ? count : gathered_count;
  const size_t bytes = buffer_count * sizeof(float);
  float* host_result = (float*)malloc(bytes);
  if (host_result == NULL) {
    fprintf(stderr, "Failed to allocate host buffer\n");
#ifdef MPI_SUPPORT
    MPICHECK(MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE));
#endif
    exit(EXIT_FAILURE);
  }
  for (size_t i = 0; i < buffer_count; i++) host_result[i] = (float)(my_rank + 1);
  float *sendbuff, *recvbuff, *group_recvbuff;
  CUDACHECK(cudaMalloc((void**)&sendbuff, bytes));
  CUDACHECK(cudaMalloc((void**)&recvbuff, bytes));
  CUDACHECK(cudaMalloc((void**)&group_recvbuff, bytes));
  CUDACHECK(cudaMemcpy(sendbuff, host_result, bytes, cudaMemcpyHostToDevice));
  cudaStream_t stream;
  CUDACHECK(cudaStreamCreate(&stream));
  const float expected = (float)((double)total_ranks * (total_ranks + 1) / 2);

  // STEP 3: NULL and an initialized, otherwise unset config inherit defaults.
  // Always use the initializer; do not zero-initialize or modify size/magic/version.
  runAllReduce("NULL config (inherit)", NULL, sendbuff, recvbuff, host_result,
               count, expected, my_rank, comm, stream);
  ncclCollConfig_t defaults = NCCL_COLLCONFIG_INITIALIZER;
  runAllReduce("initialized config (inherit)", &defaults, sendbuff, recvbuff, host_result,
               count, expected, my_rank, comm, stream);

  // STEP 4: Per-call resource limits override communicator defaults. Valid ENV
  // overrides win over both. maxCTAs cannot exceed the communicator's limit.
  ncclCollConfig_t limited = NCCL_COLLCONFIG_INITIALIZER;
  limited.minCTAs = 2;
  limited.maxCTAs = 2;
  limited.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  limited.userProfilerTag = 42; // Delivered to an attached profiler plugin.
  runAllReduce("per-call minCTAs=maxCTAs=2, tag=42", &limited, sendbuff, recvbuff, host_result,
               count, expected, my_rank, comm, stream);

  // STEP 5: Select an algorithm/protocol pair for just this call. The default
  // forceAlgSelection=1 rejects an unavailable selection, unless ENV forces the
  // algorithm/protocol for this collective (see the separate launch recipes).
  ncclCollConfig_t ring = NCCL_COLLCONFIG_INITIALIZER;
  ring.algSelection = "RING_SIMPLE";
  runAllReduce("per-call RING_SIMPLE", &ring, sendbuff, recvbuff, host_result,
               count, expected, my_rank, comm, stream);

  // STEP 6: Each call in a group keeps its own configuration. Keep configs and
  // their referenced storage alive through ncclGroupEnd. Use separate outputs.
  // If setting cgaClusterSize, use the same value throughout the group.
  util_barrier();
  if (my_rank == 0) printf("Running grouped calls with different configs\n");
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
  CUDACHECK(cudaMemsetAsync(group_recvbuff, 0, bytes, stream));
  NCCLCHECK(ncclGroupStart());
  NCCLCHECK(ncclAllReduceConfig(sendbuff, recvbuff, count, ncclFloat, ncclSum, comm, stream, &limited));
  NCCLCHECK(ncclAllReduceConfig(sendbuff, group_recvbuff, count, ncclFloat, ncclSum, comm, stream, &ring));
  NCCLCHECK(ncclGroupEnd());
  verify("grouped CTA-limited call", recvbuff, host_result, count, expected, my_rank, stream);
  verify("grouped RING_SIMPLE call", group_recvbuff, host_result, count, expected, my_rank, stream);

  // STEP 7: Reuse the same per-call config API with other collectives.
  // Broadcast: only the root's send buffer is read; all ranks receive root+1.
  const int root = total_ranks - 1;
  ncclCollConfig_t broadcast_config = NCCL_COLLCONFIG_INITIALIZER;
  broadcast_config.cgaClusterSize = 1; // A launch attribute on Hopper and newer GPUs.
  cudaEvent_t launch_event;
  CUDACHECK(cudaEventCreateWithFlags(&launch_event, cudaEventDisableTiming));
  broadcast_config.launchCompletionEvent = launch_event; // Each rank supplies its own event.
  util_barrier();
  if (my_rank == 0) printf("Running Broadcast with cluster size and launch event\n");
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
  NCCLCHECK(ncclBroadcastConfig(sendbuff, recvbuff, count, ncclFloat, root, comm, stream, &broadcast_config));
  // This event signals launch completion, not completion of the collective's
  // data transfers. verify() still waits for the CUDA stream before reading data.
  CUDACHECK(cudaEventSynchronize(launch_event));
  verify("Broadcast with cluster size and launch event", recvbuff, host_result,
         count, (float)(root + 1), my_rank, stream);

  // AllGather: send segment_count elements, receive total_ranks such segments
  // in rank order. Ring/Simple supports this collective as well as AllReduce.
  util_barrier();
  if (my_rank == 0) printf("Running AllGather with RING_SIMPLE\n");
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
  NCCLCHECK(ncclAllGatherConfig(sendbuff, recvbuff, segment_count, ncclFloat, comm, stream, &ring));
  verify("AllGather with RING_SIMPLE", recvbuff, host_result, gathered_count, 0, my_rank, stream, segment_count);

  // ReduceScatter: send total_ranks * segment_count elements, receive just
  // segment_count reduced elements. Every input element holds this rank+1.
  util_barrier();
  if (my_rank == 0) printf("Running ReduceScatter with RING_SIMPLE\n");
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
  NCCLCHECK(ncclReduceScatterConfig(sendbuff, recvbuff, segment_count, ncclFloat, ncclSum, comm, stream, &ring));
  verify("ReduceScatter with RING_SIMPLE", recvbuff, host_result, segment_count, expected, my_rank, stream);

  // Reduce: all ranks participate with identical settings, but only root has
  // a defined result. Other ranks still synchronize before the host barrier.
  // ext illustrates the vendor-extension mechanism. This sample ID is only a
  // demonstration; official NCCL ignores extensions and gives this no behavior.
  ncclConfigExt_t extension = {};
  extension.key.vendorId = 0x7c32d9;
  extension.key.optionId = 1;
  extension.val.i = 7;
  ncclCollConfig_t reduce_config = NCCL_COLLCONFIG_INITIALIZER;
  reduce_config.minCTAs = 1;
  reduce_config.maxCTAs = 2;
  reduce_config.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  reduce_config.userProfilerTag = 43;
  reduce_config.ext = &extension;
  util_barrier();
  if (my_rank == 0) printf("Running Reduce with efficiency policy, CTA limits, tag, and extension\n");
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
  NCCLCHECK(ncclReduceConfig(sendbuff, recvbuff, count, ncclFloat, ncclSum, root, comm, stream, &reduce_config));
  verify("Reduce with efficiency policy, CTA limits, tag, and extension", recvbuff, host_result,
         count, expected, my_rank, stream, 0, root);

  // STEP 8: Tree/Ring with LL, LL128, and Simple. LL tags match prefixes,
  // so exclude LL128 when requesting LL specifically. Every choice allows
  // automatic fallback if it is unavailable on this platform, including LL128.
  const char* selections[] = {
    "TREE_LL+^TREE_LL128", "TREE_LL128", "TREE_SIMPLE",
    "RING_LL+^RING_LL128", "RING_LL128", "RING_SIMPLE"
  };
  for (size_t i = 0; i < sizeof(selections) / sizeof(selections[0]); i++) {
    ncclCollConfig_t choice = NCCL_COLLCONFIG_INITIALIZER;
    choice.algSelection = selections[i];
    choice.forceAlgSelection = 0;
    char label[128];
    snprintf(label, sizeof(label), "AllReduce requesting %s (fallback allowed)", choice.algSelection);
    runAllReduce(label, &choice, sendbuff, recvbuff, host_result, count, expected, my_rank, comm, stream);
  }

  // Tree is unsupported for AllGather on every platform. Unlike the LL128
  // cases, this always demonstrates an unsupported selection and its fallback.
  // With the default forceAlgSelection=1 this would return ncclInvalidArgument.
  ncclCollConfig_t fallback = NCCL_COLLCONFIG_INITIALIZER;
  fallback.algSelection = "TREE_SIMPLE";
  fallback.forceAlgSelection = 0;
  util_barrier();
  if (my_rank == 0) printf("Requesting TREE_SIMPLE for AllGather: unsupported; allowing automatic fallback\n");
  CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
  NCCLCHECK(ncclAllGatherConfig(sendbuff, recvbuff, segment_count, ncclFloat, comm, stream, &fallback));
  verify("AllGather after unsupported Tree selection", recvbuff, host_result,
         gathered_count, 0, my_rank, stream, segment_count);

  // STEP 9: NVLS supports AllReduce, AllGather, and ReduceScatter on eligible
  // systems. Compare fallback with forced selection for each collective.
  if (total_ranks > 1) {
    const char* names[] = {"AllReduce", "AllGather", "ReduceScatter"};
    ncclCollConfig_t nvls = NCCL_COLLCONFIG_INITIALIZER;
    nvls.algSelection = "NVLS_SIMPLE";
    nvls.nvlsCTAs = 2;
    for (int force = 0; force <= 1; force++) {
      nvls.forceAlgSelection = force;
      for (int collective = 0; collective < 3; collective++) {
        // A forced selection can fail during scheduling. Use a fresh blocking
        // communicator for each such probe, and abort it on rejection instead
        // of relying on its state for any subsequent collective.
        ncclComm_t trial_comm = comm;
        if (force) {
          if (my_rank == 0) NCCLCHECK(ncclGetUniqueId(&id));
          util_broadcast(0, my_rank, &id);
          NCCLCHECK(ncclCommInitRankConfig(&trial_comm, total_ranks, id, my_rank, &comm_config));
        }
        char label[128];
        snprintf(label, sizeof(label), "NVLS %s (forceAlgSelection=%d)", names[collective], force);
        util_barrier();
        if (my_rank == 0) printf("Running %s\n", label);
        CUDACHECK(cudaMemsetAsync(recvbuff, 0, bytes, stream));
        CUDACHECK(cudaStreamSynchronize(stream));
        ncclResult_t result;
        if (collective == 0) {
          result = ncclAllReduceConfig(sendbuff, recvbuff, count, ncclFloat, ncclSum, trial_comm, stream, &nvls);
        } else if (collective == 1) {
          result = ncclAllGatherConfig(sendbuff, recvbuff, segment_count, ncclFloat, trial_comm, stream, &nvls);
        } else {
          result = ncclReduceScatterConfig(sendbuff, recvbuff, segment_count, ncclFloat,
                                          ncclSum, trial_comm, stream, &nvls);
        }
        if (force && result == ncclInvalidArgument) {
          printf("Rank %d: %s: selection unavailable; caught ncclInvalidArgument, skipping\n", my_rank, label);
          NCCLCHECK(ncclCommAbort(trial_comm));
        } else {
          NCCLCHECK(result); // Unexpected failures remain fatal, including errors in fallback mode.
          size_t result_count = collective == 0 ? count : (collective == 1 ? gathered_count : segment_count);
          verify(label, recvbuff, host_result, result_count, expected, my_rank, stream,
                 collective == 1 ? segment_count : 0);
          if (force) {
            NCCLCHECK(ncclCommFinalize(trial_comm));
            NCCLCHECK(ncclCommDestroy(trial_comm));
          }
        }
        util_barrier();
      }
    }
  } else if (my_rank == 0) {
    printf("NVLS cases require at least two ranks; skipping\n");
  }

  // STEP 10: Release resources only after all device work has completed.
  NCCLCHECK(ncclCommFinalize(comm));
  NCCLCHECK(ncclCommDestroy(comm));
  CUDACHECK(cudaFree(group_recvbuff));
  CUDACHECK(cudaFree(recvbuff));
  CUDACHECK(cudaFree(sendbuff));
  CUDACHECK(cudaEventDestroy(launch_event));
  CUDACHECK(cudaStreamDestroy(stream));
  free(host_result);
  util_barrier();
  if (my_rank == 0) printf("Collective config example completed successfully!\n");
  return NULL;
}

int main(int argc, char* argv[]) {
  return run_example(argc, argv, collectiveConfig);
}
