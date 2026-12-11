/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) Microsoft Corporation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *
 * MRC GIN device handle structs, shared between NCCL device code and the
 * out-of-tree host plugin (libnccl-gin-mrc.so), which populates them in GPU
 * memory from createContext().
 *
 * The plugin includes this header from the NCCL install, so both sides share one definition. On
 * any layout change, bump NCCL_GIN_MRC_VERSION and add its entry to mrcBackendMinVersions[] in
 * src/gin/gin_host.cc.
 *
 * Deliberately free of DOCA/CUDA/verbs dependencies so the plugin can include
 * it next to the real DOCA headers without type clashes; opaque pointers are
 * cast to their DOCA types in the device backend.
 *************************************************************************/

#ifndef _NCCL_DEVICE_GIN_MRC_DEV_H_
#define _NCCL_DEVICE_GIN_MRC_DEV_H_

#include <stdint.h>

// MRC QPs have no atomics: a signal is the immediate of an RDMA Write-with-Immediate, so every QP
// has a receive queue. The receive queues are managed by the CPU: device code posts
// Write-with-Immediates with the open-source GPUNetIO device code NCCL bundles, and the plugin
// drains the receive queues into per-context signal maps.
// NCCL passes this version to the plugin's createContext as the backend version; it is the layout
// of the structs below that the device code reads, and the signal immediate format.
#define NCCL_GIN_MRC_VERSION 1

// Signal immediate of a Write-with-Immediate, as the plugin decodes it:
//   bit 0      more: further immediates of the same ncclGin_SignalAdd follow on this QP
//   bits 1-23  signal id (8M ids per context)
//   bits 24-31 value to add
// This is MRC's own format, independent of the GPUNetIO DOCA_GPUNETIO_VERBS_SIGNAL_IMM_* layout,
// which the GDAKI backend shares with a 16-bit value. An add larger than 255 is split into several
// immediates, all but the last flagged "more". They are posted in one contiguous reservation, so
// they complete back to back on one receive queue, and the plugin publishes their sum to the signal
// at once: device code never observes part of an add.
#define NCCL_GIN_MRC_SIGNAL_IMM_MORE UINT32_C(1)
#define NCCL_GIN_MRC_SIGNAL_IMM_ID_SHIFT 1
#define NCCL_GIN_MRC_SIGNAL_IMM_VAL_SHIFT 24
#define NCCL_GIN_MRC_SIGNAL_IMM_ID_MASK \
  ((UINT32_C(1) << (NCCL_GIN_MRC_SIGNAL_IMM_VAL_SHIFT - NCCL_GIN_MRC_SIGNAL_IMM_ID_SHIFT)) - UINT32_C(1))
#define NCCL_GIN_MRC_SIGNAL_IMM_VAL_MASK (UINT32_MAX >> NCCL_GIN_MRC_SIGNAL_IMM_VAL_SHIFT)
#define NCCL_GIN_MRC_SIGNAL_MAX_IDS (NCCL_GIN_MRC_SIGNAL_IMM_ID_MASK + UINT32_C(1))
#define NCCL_GIN_MRC_SIGNAL_IMM(id, val, more)                                                    \
  ((((uint32_t)(id) & NCCL_GIN_MRC_SIGNAL_IMM_ID_MASK) << NCCL_GIN_MRC_SIGNAL_IMM_ID_SHIFT) |      \
   (((uint32_t)(val) & NCCL_GIN_MRC_SIGNAL_IMM_VAL_MASK) << NCCL_GIN_MRC_SIGNAL_IMM_VAL_SHIFT) |   \
   ((more) ? NCCL_GIN_MRC_SIGNAL_IMM_MORE : UINT32_C(0)))

// Signal ids of a context. The signal map adds each immediate's value to the GPU slot
// registered for its id. Each context owns one signal table, indexed by id:
//   [0, nSignals)                 NCCL indexed signals
//   rdw_signal_base + p           RDW get requests received from rank p
//   rdw_signal_base + nRanks + p  RDW get responses from rank p (OK)
//   rdw_signal_base + 2*nRanks+p  RDW get responses from rank p (error)
// with rdw_signal_base = nSignals. Every rank uses the same layout, so a sender addresses the
// receiver's slot by id alone.
//
// An RDW response is not an add: its value field carries the low bits of the request id
// (NCCL_GIN_MRC_RDW_SEQ_MASK). A request can be answered by the data owner's GPU on the context QP
// or by its plugin's CPU fallback on another QP, so responses can arrive out of request order; the
// plugin publishes the OK and error slots as counts of the requests answered in order, so the data
// of every request a count covers has landed.
#define NCCL_GIN_MRC_RDW_SEQ_MASK UINT32_C(0xff) // the get window is at most 256
// The NIC writes no slot (a bare signal is a zero-length Write-with-Immediate), so the table has no
// MR: it is written only by the signal map.
#define NCCL_GIN_MRC_SIGNAL_TABLE_SIZE(nSignals, nRanks) ((nSignals) + 3 * (nRanks))

// Per-peer device state.
//
// Counters have no atomic path, so they are advanced on the send side by draining the
// local send CQ: a put-with-counter records counterId+1, tagged with its last WQE index, in
// counter_slots keyed by that index, and the SQ-CQ drainer bumps counters[counterId] once that WQE
// completes. A poster reusing the slot retires a record the drainer has not reached yet.
struct ncclGinMrcPeerState {
  // Send-CQ counter drain state.
  uint64_t sq_cons_index;       // SQ-CQ walk position for counter draining
  uint64_t* counter_slots;      // [sq_wqe_mask+1] ring of (wqeIdx low 32 bits) << 32 | counterId+1
                                // (0 = no counter); at least as many slots as the SQ has WQEs
  uint32_t sq_wqe_mask;         // counter_slots capacity minus one (power of two)
  int32_t sq_status;            // latched SQ-CQ error (0 = healthy)
  unsigned int counter_pending; // outstanding recorded counter ops (drain gate)
  // Serializes the progress work on this peer (counter drain, RDW serving): many CTAs share one GIN
  // context, and both walk per-peer positions that must advance from one thread at a time.
  int drain_lock; // 0=free, 1=held
  // RDW get, requester side: requests posted to this peer. Ids are allocated under get_lock in
  // wire order.
  uint64_t get_issued;
  int get_lock; // 0=free, 1=held

  // RDW get, server side: requests from this peer served so far. Requests are served in order, and
  // the peer's request counter (signal rdw_signal_base + peer) says how many arrived. With the CPU
  // fallback (ncclGinMrcGPUContext::rdw_serve) the authoritative count is in rdw_serve, and this is
  // the GPU's last view of it, which only gates the cheap pending check.
  uint64_t rdw_served;
};

// RDW get serve state of one (context, requester) pair, in host memory mapped to the GPU, shared by
// device progress and the plugin's CPU fallback. Either side serves requests [served, arrived) in
// order while holding the lock; the CPU only takes it for requests left unserved past a threshold.
#define NCCL_GIN_MRC_RDW_SERVE_FREE 0
#define NCCL_GIN_MRC_RDW_SERVE_GPU 1
#define NCCL_GIN_MRC_RDW_SERVE_CPU 2
struct ncclGinMrcRdwServe {
  uint64_t served; // requests served, by either side
  int32_t lock;    // NCCL_GIN_MRC_RDW_SERVE_*
  uint32_t reserved[13];
};

// Registered windows of this rank, used by the RDW server to validate a get request's source
// key and bounds and to translate the requester-supplied rkey into the local lkey.
#define NCCL_GIN_MRC_MR_TABLE_CAPACITY 1024
// RDW get wire constants shared with the host plugin (which sizes the RDW buffer and serves requests
// from the CPU when the GPU does not).
#define NCCL_GIN_MRC_RDW_DESC_BYTES 128 // request descriptor and request-ring slot size
#define NCCL_GIN_MRC_RDW_MAX_SUBS 4
#define NCCL_GIN_MRC_RDW_MAX_SUB_BYTES (UINT32_C(8) << 20)
struct ncclGinMrcGetSub {
  uint32_t src_lo, src_hi; // offset in the server's window (zero-based MR)
  uint32_t dst_lo, dst_hi; // offset in the requester's window (zero-based MR)
  uint32_t len;
  uint32_t src_key; // big-endian server rkey, translated to an lkey through the server's MR table
  uint32_t dst_key; // big-endian requester rkey
};
struct ncclGinMrcGetDesc {
  uint32_t tag;  // request id + 1, so a stale or overwritten slot is detectable
  uint32_t nsub; // 1..NCCL_GIN_MRC_RDW_MAX_SUBS
  uint32_t reserved[2];
  struct ncclGinMrcGetSub sub[NCCL_GIN_MRC_RDW_MAX_SUBS];
};
struct ncclGinMrcMrEntry {
  uint32_t rkey; // big-endian
  uint32_t lkey; // big-endian
  uint64_t size; // registered bytes (MRs are zero-based, so offsets must stay below this)
};
struct ncclGinMrcMrTable {
  uint32_t count;
  uint32_t reserved;
  struct ncclGinMrcMrEntry entries[NCCL_GIN_MRC_MR_TABLE_CAPACITY];
};

struct ncclGinMrcGPUContext {
  // The QP to each peer: an array of the open-source GPUNetIO doca_gpu_dev_verbs_qp, one per peer.
  void* qps;
  struct ncclGinMrcPeerState* peers; // [nRanks]

  // This context's signal table (id layout above), indexed by signal id.
  uint64_t* signals;
  // [nSignals] reset baselines. The host signal map is the only writer of signal slots and adds to
  // a host-side shadow of each, so a device-side store would be overwritten; a reset records the
  // slot here instead, and the logical value of signal i is signals[i] - signal_base[i].
  uint64_t* signal_base;
  uint32_t rdw_signal_base; // see the id layout above
  // Nonzero when the plugin was asked not to build the self loop (NCCL_GIN_MRC_SELF_LOOP=0): the QP
  // to the local rank is left unconnected and there is no loopback responder, so a put, signal or
  // get to the local rank traps instead of hanging.
  uint32_t self_loop_off;

  uint64_t* counters; // local indexed counters, maintained by the send-CQ drain

  // Receiver-Driven Write (RDW) get. MRC has no RDMA Read, so a get is a request descriptor
  // sent by Write-with-Immediate into the data owner's request ring; the owner's device progress
  // serves it with RDMA Writes plus a Write-with-Immediate response on the same QP.
  //
  // RDW MR layout, one region per context (identical on every rank):
  //   [0, R)        request ring  [nRanks requester][rdw_window] x 128 B (written by peers)
  //   [R, 2R)       staging       [nRanks peer][rdw_window] x 128 B (local descriptors)
  // where R = nRanks * rdw_window * 128. A response is a zero-length Write-with-Immediate.
  struct ncclGinMrcMrTable* mr_table; // this rank's registered windows
  uint8_t* rdw_region;     // device pointer to this context's region of the local RDW MR
  uint32_t* rdw_rkeys;     // [nRanks] big-endian rkeys of the peers' RDW MRs
  uint64_t rdw_ctx_offset; // offset of this context's region within the (zero-based) RDW MR
  uint32_t rdw_lkey;       // big-endian
  uint32_t rdw_window;     // in-flight requests per peer (power of two)

  // [nRanks] serve state per requester, in host memory, when the plugin serves stalled gets from the
  // CPU (NCCL_GIN_MRC_GET_CPU_FALLBACK); nullptr when only device progress serves them.
  struct ncclGinMrcRdwServe* rdw_serve;
};

struct ncclGinMrcMemHandle {
  uint32_t* rkeys; // [nRanks], big-endian
  uint32_t lkey;   // big-endian
};

#endif /* _NCCL_DEVICE_GIN_MRC_DEV_H_ */
