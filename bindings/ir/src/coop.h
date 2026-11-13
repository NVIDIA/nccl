/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/
// Internal implementation fragment; include only from nccl_device_ir.cu
// after its prerequisite headers.

struct ncclCoopAny {
  struct Storage {
    alignas(alignof(void*)) char space[16];
  };
  struct VTable {
    int (*thread_rank)(void const*);
    int (*size)(void const*);
    void (*sync)(void*);
    bool (*cft_elected)(void const*);
  };

  template <typename Impl>
  __device__ static int thread_rank(void const* o) {
    return static_cast<Impl const*>(o)->thread_rank();
  }
  template <typename Impl>
  __device__ static int size(void const* o) {
    return static_cast<Impl const*>(o)->size();
  }
  template <typename Impl>
  __device__ static void sync(void* o) {
    static_cast<Impl*>(o)->sync();
  }
  // The thread the CFT functions elect for Impl. ncclCoopWarp elects with elect.sync (sm_90+), and CFT
  // instructions exist only when NCCL_IR_CFT_ENABLE, so other builds use thread_rank() == 0.
  template <typename Impl>
  __device__ static bool cft_elected(void const* o) {
#if NCCL_IR_CFT_ENABLE
    return nccl::cft::internal::elected(*static_cast<Impl const*>(o));
#else
    return static_cast<Impl const*>(o)->thread_rank() == 0;
#endif
  }

  template <typename Impl>
  __device__ static VTable const* get_vtable() {
    static_assert(sizeof(Impl) <= sizeof(Storage), "Incompatible coop type size");
    static_assert(alignof(Impl) <= alignof(Storage), "Incompatible coop type alignment");
    static constexpr VTable v = {&thread_rank<Impl>, &size<Impl>, &sync<Impl>, &cft_elected<Impl>};
    return &v;
  }

  Storage storage;
  VTable const* vtable;

  ncclCoopAny(ncclCoopAny const&) = default;
  ncclCoopAny(ncclCoopAny&&) = default;
  ncclCoopAny() = default;

  template <typename Impl>
  __device__ ncclCoopAny(Impl impl) {
    ::new (&this->storage) Impl(impl);
    this->vtable = get_vtable<Impl>();
  }

  __device__ int thread_rank() const {
    return vtable->thread_rank(&storage);
  }
  __device__ int size() const {
    return vtable->size(&storage);
  }
  __device__ int num_threads() const {
    return vtable->size(&storage);
  }
  __device__ void sync() {
    vtable->sync(&storage);
  }
  __device__ bool cft_elected() const {
    return vtable->cft_elected(&storage);
  }
};

// Let ncclCft<ncclCoopAny> elect the same thread as the wrapped coop, e.g. elect.sync for a warp, as
// ncclCft::pullRed does with ncclCoopWarp. Declared before any ncclCft<ncclCoopAny> use instantiates elected.
namespace nccl {
namespace cft {
namespace internal {
template <>
NCCL_DEVICE_INLINE bool elected(ncclCoopAny coop) {
  return coop.cft_elected();
}
} // namespace internal
} // namespace cft
} // namespace nccl

static_assert(sizeof(ncclIrCoop) == sizeof(ncclCoopAny), "Coop storage size mismatch");
static_assert(alignof(ncclIrCoop) == alignof(ncclCoopAny), "Coop storage alignment mismatch");

NCCL_IR_DEVICE_INLINE void ncclIrCoopInitThread(ncclIrCoop* coop) {
  ::new (coop) ncclCoopAny(ncclCoopThread());
}
NCCL_IR_DEVICE_INLINE void ncclIrCoopInitWarp(ncclIrCoop* coop) {
  ::new (coop) ncclCoopAny(ncclCoopWarp());
}
NCCL_IR_DEVICE_INLINE void ncclIrCoopInitLanes(ncclIrCoop* coop, uint32_t lane_mask) {
  ::new (coop) ncclCoopAny(ncclCoopLanes(lane_mask));
}
NCCL_IR_DEVICE_INLINE void ncclIrCoopInitWarpSpan(ncclIrCoop* coop, int warp0, int nWarps, int id) {
  ::new (coop) ncclCoopAny(ncclCoopWarpSpan(warp0, nWarps, id));
}
NCCL_IR_DEVICE_INLINE void ncclIrCoopInitCta(ncclIrCoop* coop) {
  ::new (coop) ncclCoopAny(ncclCoopCta());
}

NCCL_IR_DEVICE_INLINE int ncclIrCoopThreadRank(ncclIrCoop const* coop) {
  return reinterpret_cast<ncclCoopAny const*>(coop)->thread_rank();
}
NCCL_IR_DEVICE_INLINE int ncclIrCoopSize(ncclIrCoop const* coop) {
  return reinterpret_cast<ncclCoopAny const*>(coop)->size();
}
NCCL_IR_DEVICE_INLINE int ncclIrCoopNumThreads(ncclIrCoop const* coop) {
  return reinterpret_cast<ncclCoopAny const*>(coop)->num_threads();
}
NCCL_IR_DEVICE_INLINE void ncclIrCoopSync(ncclIrCoop* coop) {
  reinterpret_cast<ncclCoopAny*>(coop)->sync();
}
