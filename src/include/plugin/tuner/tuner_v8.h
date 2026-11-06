/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef TUNER_V8_H_
#define TUNER_V8_H_

#include "tuner_v7.h"

typedef ncclTunerConstants_v7_t ncclTunerConstants_v8_t;
typedef ncclNvlDomainInfo_v7_t ncclNvlDomainInfo_v8_t;

// Out-of-band (OOB) operations among the ranks of the communicator a tuner instance was initialized for.
// They let the tuner instances of a communicator exchange rank-local data so that all ranks make the same tuning
// decisions.
//
// - All operations are blocking and work on host memory. They return ncclSuccess, or an error when an argument is
//   invalid, a peer fails, or the communicator is being aborted or destroyed.
// - Collective operations (allgather, barrier, broadcast) run among a group of ranks: `ranks` lists the
//   communicator ranks of the group, `nranks` is the group size and `rank` is the index of the caller in `ranks`.
//   With ranks == NULL the group is the whole communicator, and rank/nranks must be the caller's communicator rank
//   and size. Every rank of the group must make the same sequence of collective operations, with the same `size`.
// - allgather works in place: the caller's `size` bytes are at allData + rank * size, and on return allData holds
//   the nranks * size bytes of the group in group order.
// - broadcast: `root` is an index in `ranks`.
// - send/recv: `peer` is a communicator rank and `tag` must be in [0, 2^24). A recv matches a send from `peer` with
//   the same tag and size.
// - Operations on one context are executed one at a time, except send, which may run concurrently with the others.
//   When several tuner threads use the context, every rank must issue its blocking operations in the same order to
//   avoid deadlocks.
#define NCCL_OOB_OPS_VERSION_V8 1

typedef struct {
  // Size of this struct and version of the operation table. Operations may be appended in later versions: check
  // `size` before using a field past the ones known when the tuner was built.
  size_t size;
  unsigned int version;
  // Always provided, never NULL.
  ncclResult_t (*allgather)(void* context, const int* ranks, int rank, int nranks, void* allData, int size);
  ncclResult_t (*send)(void* context, int peer, int tag, const void* data, int size);
  ncclResult_t (*recv)(void* context, int peer, int tag, void* data, int size);
  ncclResult_t (*barrier)(void* context, const int* ranks, int rank, int nranks, int tag);
  ncclResult_t (*broadcast)(void* context, const int* ranks, int rank, int nranks, int root, void* data, int size);
} ncclOobOps_v8_t;

typedef struct {
  const ncclOobOps_v8_t* ops;
  // Opaque, passed as first argument to every operation. May be NULL.
  void* context;
} ncclOob_v8_t;

// API to be implemented by external tuner
typedef struct {
  // Name of the tuner
  const char* name;

  // Initializes tuner states.
  // Inputs:
  //   - commId: communicator identifier
  //   - rank: rank of this tuner instance in the communicator.
  //   - nRanks: number of ranks in current communicator. Each communicator initialize its own tuner.
  //   - nNodes: number of NVLink domains in current communicator: nodes, or MNNVL cliques when MNNVL is enabled.
  //   - logFunction: a logFunction can be useful to integrate logging together with NCCL core.
  //   - oob: OOB operations among the ranks of this communicator. They stay valid until finalize returns. The tuner
  //          may invoke OOB operations:
  //            - from init;
  //            - from getCollInfo, when oobAllowed is nonzero;
  //            - from threads it creates, between init and finalize. Before calling finalize, NCCL makes pending
  //              and future OOB operations fail, so that such threads can be joined in finalize.
  //          It must not invoke OOB operations from getChunkSize or finalize.
  //          When one thread manages several ranks of a communicator, NCCL calls init, and getCollInfo with
  //          oobAllowed set, concurrently for those ranks, so the blocking OOB collectives can complete.
  //   - nvlDomainInfo: NVL domain information struct
  // Outputs:
  //   - context: tuner context object
  // Input/Output:
  //   - constants: tuner constants
  ncclResult_t (*init)(void** ctx, uint64_t commId, size_t rank, size_t nRanks, size_t nNodes,
                       ncclDebugLogger_t logFunction, const ncclOob_v8_t* oob, ncclNvlDomainInfo_v8_t* nvlDomainInfo,
                       ncclTunerConstants_v8_t* constants);

  // Gets info (algo, protocol, number of ctas and threads) for a given collective.
  // Inputs:
  //   - context: tuner context object
  //   - collType: collective type , e.g., allreduce, allgather…
  //   - nBytes: collective size in bytes
  //   - numPipeOps: number of operations in the group
  //   - numAlgo: number of algorithms in collCostTable
  //   - numProto: number of protocols in collCostTable
  //   - regBuff: can register user buffer
  //   - oobAllowed: nonzero when every rank of the communicator makes this call, for the same operation and in
  //                 the same order, so the tuner may invoke OOB collectives to agree on its decision. Zero
  //                 otherwise, for example under ncclGroupSimulateEnd or when NCCL re-evaluates a decision
  //                 locally.
  //
  // Outputs:
  //   - nChannels: number of channels (hence SMs) to be used.
  //
  // InOut:
  //   - collCostTable: collective cost table, generated by NCCL core, containing algo|proto|time entries for collType.
  //                    NCCL core sets ignored algo/proto cost table entries to -1.0 (NCCL_ALGO_PROTO_IGNORE).
  //
  // If getCollInfo() does not return ncclSuccess, NCCL will fall back to the
  // default tuning for the given collective.
  // Also, the plugin is allowed to not set any output.
  // Unset fields will be set automatically by NCCL.
  ncclResult_t (*getCollInfo)(void* context, ncclFunc_t collType, size_t nBytes, int numPipeOps, float** collCostTable,
                              int numAlgo, int numProto, int regBuff, int oobAllowed, int* nChannels);

  // Terminates the plugin and cleans up any resources that the plugin allocated.
  // context: tuner context object
  ncclResult_t (*finalize)(void* context);

  // Allows the tuner plugin to override the chunk size computed by NCCL.
  // This function is optional - if NULL, NCCL's computed chunk size is used.
  // NCCL may call it several times for one collective, so it must not invoke OOB operations.
  // Inputs:
  //   - context: tuner context object
  //   - collType: collective type, e.g., allreduce, allgather...
  //   - nBytes: collective size in bytes
  //   - algo: selected algorithm (NCCL_ALGO_*)
  //   - proto: selected protocol (NCCL_PROTO_*)
  //   - nChannels: number of channels being used
  // InOut:
  //   - chunkSize: pointer to the chunk size computed by NCCL. The plugin can
  //                read and modify this value. NCCL will clamp the result to
  //                the maximum allowed chunk size based on buffer constraints.
  ncclResult_t (*getChunkSize)(void* context, ncclFunc_t collType, size_t nBytes, int algo, int proto, int nChannels,
                               size_t* chunkSize);
} ncclTuner_v8_t;

#endif
