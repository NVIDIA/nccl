<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0

  See LICENSE.txt for more license information
-->

# NCCL Collective Communication Examples

## Overview
This directory contains minimal examples that demonstrate NCCL collective
communication operations and per-call configuration. Examples use either a
single process managing all GPUs or the shared pthread/MPI launcher. The focus
is clarity, correct resource management, and result verification.

## Examples

### [01_allreduce](01_allreduce/)
**AllReduce Collective Operation**
- **Pattern**: All participants reduce and distribute the result
- **API**: `ncclCommInitAll`, `ncclAllReduce`
- **Use case**: Global reductions in ML and HPC (e.g., gradient averaging)
- **Key features**:
  - Initializes all GPUs in a single process
  - Each GPU contributes its rank value
  - Executes AllReduce sum across all GPUs
  - Verifies the expected global sum

### [02_collective_config](02_collective_config/)
**Per-Collective Configuration**
- **API**: `ncclCollConfig_t`, `ncclCommInitRankConfig`, and the Config APIs for
  AllReduce, Broadcast, AllGather, ReduceScatter, and Reduce
- **Key features**:
  - Shared pthread/MPI launcher, bootstrap broadcast, and host barriers
  - Per-call options across AllReduce, Broadcast, AllGather, ReduceScatter, and Reduce
  - Tree/Ring with LL, LL128, and Simple, including unsupported-selection fallback
  - Strict selection, automatic fallback, and different configs within a group
  - Separate launch recipes demonstrating environment precedence
  - Verification of every defined output element, including root-only Reduce output

## Choosing the Right Pattern

*Scenario* : Parallel training needs efficient global communication
*Addresses* : Most commonly used collective algorithms
*Dependencies* : A functional NCCL library and its dependencies

### Communicator initialization
For single-node examples, communicators for all GPUs are created in one call:
- **C**: `ncclCommInitAll(comms, num_gpus, NULL)`
- **Python**: `nccl.Communicator.init_all()`

A more advanced setup using MPI to initialize communicators across multiple
nodes is shown in
[01_communicators/03_one_device_per_process_mpi](../01_communicators/03_one_device_per_process_mpi)

## Building

### **Quick Start**
```shell
# Build example by directory name
make 01_allreduce
make 02_collective_config [MPI=1]
```

### **Individual Examples**
```shell
# Build and run AllReduce
cd 01_allreduce/c && make
./allreduce
```

### **Python**
See the `python/README.md` in each example directory.

## References
- [NCCL User Guide:
  Examples](https://docs.nvidia.com/deeplearning/nccl/user-guide/examples.html)
- [NCCL API
  Reference](https://docs.nvidia.com/deeplearning/nccl/user-guide/api.html)
- [CUDA Programming
  Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
