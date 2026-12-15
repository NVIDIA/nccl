<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# NCCL Example: Per-Collective Configuration

This example demonstrates per-collective configuration with AllReduce,
Broadcast, AllGather, ReduceScatter, and Reduce using `ncclCollConfig_t`.

## Runtime Requirements

- Matching NCCL headers and library exposing the per-collective Config APIs.
- CUDA and at least two GPUs to exercise algorithm selection.
- The shared pthread launcher, or MPI for one process per GPU across nodes.

## What This Example Does

- Uses the common launcher, bootstrap broadcast, and host barriers.
- Shows inherited defaults and per-call CTA limits, profiler tags, cluster size,
  a launch-completion event, CTA policy, and vendor extensions across collectives.
- Requests Tree and Ring with LL, LL128, and Simple, allowing automatic fallback
  when the requested implementation is unavailable.
- Requests Tree for AllGather, where Tree is unsupported, to demonstrate fallback
  independently of hardware capabilities.
- Compares NVLS fallback and forced selection for AllReduce, AllGather, and
  ReduceScatter, catching unavailable forced selections and continuing.
- Shows different configs within a group and verifies every defined output.
- Shows how to assign profiler tags to individual configurations.

## Variants

- **C**: [Build, launch, profiler tags, fallback, and environment precedence](c/README.md).
