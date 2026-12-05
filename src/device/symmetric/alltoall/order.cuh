/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEVICE_SYMMETRIC_ALLTOALL_ORDER_H_
#define NCCL_DEVICE_SYMMETRIC_ALLTOALL_ORDER_H_

#include "sym_kernels.h"
#include "../symk.cuh"

// The order in which a rank visits its peers (index arithmetic only). The domain is the CFT team: a
// contiguous block of world ranks made of one or more LSA teams. At each step every rank targets a different peer, steps
// alternate between LSA teams, and the ranks of a team start on different teams, so every team-to-team path carries the
// same load.
struct ncclSymkA2AOrdering {
  ncclTeam world, nvlDomainTeam, lsa; // the LSA teams are the consecutive blocks of lsa.nRanks ranks of the domain

  // The domain rank of the peer at `step`. LSA teams vary fastest, then LSA ranks.
  NCCL_DEVICE_INLINE int peerNvlDomainRank(int step) const {
    int const nLsaTeams = nvlDomainTeam.nRanks / lsa.nRanks;
    int const myLsaTeam = nvlDomainTeam.rank / lsa.nRanks;
    int const lsaTeam = (myLsaTeam + (step + lsa.rank) % nLsaTeams) % nLsaTeams;
    int const lsaRank = (lsa.rank + step / nLsaTeams) % lsa.nRanks;
    return lsaTeam * lsa.nRanks + lsaRank;
  }
  // The step at which the peer is ourselves, within the first nLsaTeams steps.
  NCCL_DEVICE_INLINE int selfStep() const {
    int const nLsaTeams = nvlDomainTeam.nRanks / lsa.nRanks;
    return (nLsaTeams - lsa.rank % nLsaTeams) % nLsaTeams;
  }
  // The world rank of the peer at `step`.
  NCCL_DEVICE_INLINE int peerWorldRank(int step) const {
    return world.rank - nvlDomainTeam.rank + peerNvlDomainRank(step);
  }
};

#endif // NCCL_DEVICE_SYMMETRIC_ALLTOALL_ORDER_H_
