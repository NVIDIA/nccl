/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_ENQUEUE_TASK_PRETUNING_H_
#define NCCL_ENQUEUE_TASK_PRETUNING_H_

#include "raw_task.h"
#include "tuning.h"

struct ncclTaskTuningInfo {
  struct ncclTaskTuningInfo* next;
  struct ncclRawTask* raw;
  ncclTuningInput_t tuningIn;
  ncclTuningResult_t tuningOut;
};

struct ncclTaskTuningInfoQueue {
  struct ncclIntruQueue<struct ncclTaskTuningInfo, &ncclTaskTuningInfo::next> queue;
};

ncclResult_t ncclTaskPreTuning(struct ncclComm* comm, struct ncclRawTaskQueue* rtq,
                               struct ncclTaskTuningInfoQueue* tiq);

// Whether the collective has per-call CTA bounds, an algorithm selection or a non-default CTA
// policy. Such a task shares no launch, so that its configuration applies to it only.
bool ncclTaskTuningIsolated(const struct ncclComm* comm, const struct ncclTaskTuningInfo* tInfo);

// Order in which the collectives of a group are aggregated for tuning: by function, reduction and
// datatype, then by ascending size.
bool ncclTaskTuningAggregateCompLess(const struct ncclTaskTuningInfo* a, const struct ncclTaskTuningInfo* b);

// Takes collectives in that order. Returns how many of the leading ones form one aggregate, and sets
// `aggregate` to the tuning input of one collective of their summed size, limited to the tunings
// that all of them allow, and with registered buffers and CollNet support only when all of them
// have them. An aggregate holds the collectives of one function, reduction and datatype that are
// smaller than 4x the smallest of them.
size_t ncclTaskTuningAggregate(const struct ncclTaskTuningInfo* const* tasks, size_t nTasks,
                               ncclTuningInput_t* aggregate);

#endif // NCCL_ENQUEUE_TASK_PRETUNING_H_
