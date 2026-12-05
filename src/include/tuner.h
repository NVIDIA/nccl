/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2023, Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: Apache-2.0 and BSD-3
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_INT_TUNER_H_
#define NCCL_INT_TUNER_H_

#include "nccl_tuner.h"
#include "comm.h"

// Tuning plugin to override NCCL's default algorithm/protocol tuning.

// Attempts to load NCCL tuner from environmental variable.
// Returns ncclSuccess if the correct tuner symbol has been found and
// successully loaded.  Otherwise returns an error and also logs the error.
ncclResult_t ncclTunerPluginLoad(struct ncclComm* comm);

// Cleans up NCCL tuner plugin.
ncclResult_t ncclTunerPluginUnload(struct ncclComm* comm);

// Out-of-band collectives offered to the tuner plugin. They run on a bootstrap state private to the tuner, so they
// can be used concurrently with NCCL's own bootstrap traffic. Operations on one context are serialized, except send.
// Collective call: creates comm->tunerOob, using comm->bootstrap to exchange the connection information.
ncclResult_t ncclTunerOobCreate(struct ncclComm* comm);
// The OOB view handed to the tuner, or NULL if comm->tunerOob was not created.
const ncclOob_t* ncclTunerOobGet(struct ncclComm* comm);
// Makes every pending and future operation on comm->tunerOob fail. Idempotent and safe from any thread.
void ncclTunerOobAbort(struct ncclComm* comm);
// Releases comm->tunerOob. The tuner must not use it anymore.
ncclResult_t ncclTunerOobDestroy(struct ncclComm* comm);

ncclResult_t ncclTunerOobAllGather(void* context, const int* ranks, int rank, int nranks, void* allData, int size);
ncclResult_t ncclTunerOobSend(void* context, int peer, int tag, const void* data, int size);
ncclResult_t ncclTunerOobRecv(void* context, int peer, int tag, void* data, int size);
ncclResult_t ncclTunerOobBarrier(void* context, const int* ranks, int rank, int nranks, int tag);
ncclResult_t ncclTunerOobBroadcast(void* context, const int* ranks, int rank, int nranks, int root, void* data,
                                   int size);
#endif
