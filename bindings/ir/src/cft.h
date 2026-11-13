/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 ************************************************************************/
// Internal implementation fragment; include only from nccl_device_ir.cu
// after its prerequisite headers.

using ncclIrCftImpl = ncclCft<ncclCoopAny>;

static_assert(sizeof(ncclIrCftSmem) == sizeof(ncclCftSmem), "ncclIrCftSmem size must match ncclCftSmem");
static_assert(alignof(ncclIrCftSmem) == alignof(ncclCftSmem), "ncclIrCftSmem alignment must match ncclCftSmem");
static_assert(sizeof(ncclIrCft) == sizeof(ncclIrCftImpl), "ncclIrCft size must match ncclCft<ncclCoopAny>");
static_assert(alignof(ncclIrCft) == alignof(ncclIrCftImpl), "ncclIrCft alignment must match ncclCft<ncclCoopAny>");

namespace {
NCCL_IR_DEVICE_INLINE ncclIrCftImpl& ncclIrCftRef(ncclIrCft* cft) {
  return *reinterpret_cast<ncclIrCftImpl*>(cft);
}
NCCL_IR_DEVICE_INLINE ncclCoopAny const& ncclIrCoopRef(ncclIrCoop const* coop) {
  return *reinterpret_cast<ncclCoopAny const*>(coop);
}

// ncclCft::pullRed is only defined for ncclCoopWarp. opCoop is a public API input, so trap on anything else.
NCCL_IR_DEVICE_INLINE void ncclIrCftCheckPullRedCoop(ncclIrCoop const* opCoop) {
  if (ncclIrCoopRef(opCoop).vtable != ncclCoopAny::get_vtable<ncclCoopWarp>()) {
    __trap();
  }
}

} // namespace

/* Memory fence */
NCCL_IR_DEVICE_INLINE void ncclIrMemFence(ncclIrCoop const* coop, cuda::memory_order order, ncclMemProxyType producer,
                                          ncclMemProxyType consumer, ncclMemFenceScope scope) {
  ncclMemFence(ncclIrCoopRef(coop), order, producer, consumer, scope);
}

/* Object lifecycle */
NCCL_IR_DEVICE_INLINE void ncclIrCftInit(ncclIrCft* cft, ncclIrCoop const* coop, ncclIrCftSmem* cftSmem) {
  ::new (cft) ncclIrCftImpl(ncclIrCoopRef(coop), *reinterpret_cast<ncclCftSmem*>(cftSmem));
}
NCCL_IR_DEVICE_INLINE void ncclIrCftDestroy(ncclIrCft* cft) {
  ncclIrCftRef(cft).~ncclIrCftImpl();
}

/* Submit and wait */
NCCL_IR_DEVICE_INLINE void ncclIrCftSubmit(ncclIrCft* cft, ncclIrCoop const* opCoop) {
  ncclIrCftRef(cft).submit(ncclIrCoopRef(opCoop));
}
NCCL_IR_DEVICE_INLINE void ncclIrCftFlushSmem(ncclIrCft* cft, ncclIrCoop const* opCoop) {
  ncclIrCftRef(cft).flushSmem(ncclIrCoopRef(opCoop));
}
NCCL_IR_DEVICE_INLINE void ncclIrCftFlush(ncclIrCft* cft, ncclIrCoop const* opCoop, bool* hasReport, uint32_t* report) {
  ncclIrCftRef(cft).flush(ncclIrCoopRef(opCoop), hasReport, report);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftWaitCounted(ncclIrCft* cft, ncclIrCoop const* opCoop, cuda::memory_order order,
                                                ncclMemProxyType consumer, uint64_t* counter, size_t expected,
                                                uint32_t* abortFlag) {
  ncclIrCftRef(cft).waitCounted(ncclIrCoopRef(opCoop), order, consumer, counter, expected, abortFlag);
}
NCCL_IR_DEVICE_INLINE ncclResult_t ncclIrCftWaitCountedTimeout(ncclIrCft* cft, ncclIrCoop const* opCoop,
                                                               cuda::memory_order order, ncclMemProxyType consumer,
                                                               uint64_t* counter, size_t expected,
                                                               uint64_t timeoutCycles) {
  return ncclIrCftRef(cft).waitCounted(ncclIrCoopRef(opCoop), order, consumer, counter, expected, timeoutCycles);
}

/* Data movement */
NCCL_IR_DEVICE_INLINE void ncclIrCftPut(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId, size_t leOffset,
                                        void* smemSource, uint32_t bytes) {
  ncclIrCftRef(cft).put(ncclIrCoopRef(opCoop), leId, leOffset, smemSource, bytes);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftPutCounted(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId,
                                               size_t leOffset, size_t counterOffset, void* smemSource,
                                               uint32_t bytes) {
  ncclIrCftRef(cft).putCounted(ncclIrCoopRef(opCoop), leId, leOffset, counterOffset, smemSource, bytes);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftPutCpMask(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId,
                                              size_t leOffset, void* smemSource, uint32_t bytes, uint16_t cpMask) {
  ncclIrCftRef(cft).putCpMask(ncclIrCoopRef(opCoop), leId, leOffset, smemSource, bytes, cpMask);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftPutMultimem(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId,
                                                size_t leOffset, void* smemSource, uint32_t bytes) {
  ncclIrCftRef(cft).putMultimem(ncclIrCoopRef(opCoop), leId, leOffset, smemSource, bytes);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftPutMultimemCounted(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId,
                                                       size_t leOffset, size_t counterOffset, void* smemSource,
                                                       uint32_t bytes) {
  ncclIrCftRef(cft).putMultimemCounted(ncclIrCoopRef(opCoop), leId, leOffset, counterOffset, smemSource, bytes);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftPutMultimemCpMask(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId,
                                                      size_t leOffset, void* smemSource, uint32_t bytes,
                                                      uint16_t cpMask) {
  ncclIrCftRef(cft).putMultimemCpMask(ncclIrCoopRef(opCoop), leId, leOffset, smemSource, bytes, cpMask);
}
NCCL_IR_DEVICE_INLINE void ncclIrCftGet(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId, size_t leOffset,
                                        void* smemDestination, uint32_t bytes) {
  ncclIrCftRef(cft).get(ncclIrCoopRef(opCoop), leId, leOffset, smemDestination, bytes);
}

/* Reductions */
// Each function dispatches on op. An (op, type) pair without a native nccl::cft::internal::Red specialization
// (keep in sync with "CFT reductions" in nccl_device_ir.h) is a public API input error, so it traps.
namespace {
template <typename Op, typename = void>
struct ncclIrCftHasRed : std::false_type {};
template <typename Op, typename = void>
struct ncclIrCftHasPullRed : std::false_type {};

// The native header declares Red only in CFT-enabled builds.
#if NCCL_IR_CFT_ENABLE
template <typename Op>
struct ncclIrCftHasRed<Op, std::void_t<decltype(&nccl::cft::internal::Red<Op>::red)>> : std::true_type {};
template <typename Op>
struct ncclIrCftHasPullRed<Op, std::void_t<decltype(&nccl::cft::internal::Red<Op>::pullred)>> : std::true_type {};

static_assert(ncclIrCftHasRed<ncclCftOpSum<float>>::value);
static_assert(!ncclIrCftHasRed<ncclCftOpSum<int32_t>>::value);
static_assert(ncclIrCftHasRed<ncclCftOpSum<double>>::value);
static_assert(!ncclIrCftHasPullRed<ncclCftOpSum<double>>::value);
#endif

template <typename T, template <typename, typename> class Supports, typename F>
NCCL_IR_DEVICE_INLINE void ncclIrCftDispatchRedOp(ncclIrCftRedOp_t op, F&& f) {
  auto invoke = [&](auto tag) {
    using Op = decltype(tag);
    if constexpr (Supports<Op, void>::value) {
      f(tag);
    } else {
      __trap();
    }
  };
  switch (op) {
  case ncclIrCftRedOpSum:
    return invoke(ncclCftOpSum<T>{});
  case ncclIrCftRedOpAnd:
    return invoke(ncclCftOpAnd<T>{});
  case ncclIrCftRedOpOr:
    return invoke(ncclCftOpOr<T>{});
  case ncclIrCftRedOpXor:
    return invoke(ncclCftOpXor<T>{});
  case ncclIrCftRedOpMin:
    return invoke(ncclCftOpMin<T>{});
  case ncclIrCftRedOpMax:
    return invoke(ncclCftOpMax<T>{});
  default:
    __trap();
  }
}
} // namespace

#define NCCL_IR_DEFINE_CFT_RED(name, method, suffix, type) \
  NCCL_IR_DEVICE_INLINE void ncclIrCft##name##_##suffix(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId, \
                                                        size_t leOffset, ncclIrCftRedOp_t op, void* smemSource, \
                                                        uint32_t bytes) { \
    auto& cftImpl = ncclIrCftRef(cft); \
    auto const& coopImpl = ncclIrCoopRef(opCoop); \
    ncclIrCftDispatchRedOp<type, ncclIrCftHasRed>(op, [&](auto red) { \
      cftImpl.method(coopImpl, leId, leOffset, red, smemSource, bytes); \
    }); \
  }

#define NCCL_IR_DEFINE_CFT_RED_COUNTED(name, method, suffix, type) \
  NCCL_IR_DEVICE_INLINE void ncclIrCft##name##_##suffix(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId, \
                                                        size_t leOffset, size_t counterOffset, ncclIrCftRedOp_t op, \
                                                        void* smemSource, uint32_t bytes) { \
    auto& cftImpl = ncclIrCftRef(cft); \
    auto const& coopImpl = ncclIrCoopRef(opCoop); \
    ncclIrCftDispatchRedOp<type, ncclIrCftHasRed>(op, [&](auto red) { \
      cftImpl.method(coopImpl, leId, leOffset, counterOffset, red, smemSource, bytes); \
    }); \
  }

#define NCCL_IR_DEFINE_CFT_PULLRED(suffix, type) \
  NCCL_IR_DEVICE_INLINE void ncclIrCftPullRed_##suffix(ncclIrCft* cft, ncclIrCoop const* opCoop, ncclCftLeId leId, \
                                                       size_t leOffset, ncclIrCftRedOp_t op, void* smemDestination, \
                                                       uint32_t bytes) { \
    ncclIrCftCheckPullRedCoop(opCoop); \
    auto& cftImpl = ncclIrCftRef(cft); \
    ncclIrCftDispatchRedOp<type, ncclIrCftHasPullRed>(op, [&](auto red) { \
      cftImpl.pullRed(ncclCoopWarp{}, leId, leOffset, red, smemDestination, bytes); \
    }); \
  }

#define NCCL_IR_DEFINE_CFT_REDS(suffix, type) \
  NCCL_IR_DEFINE_CFT_RED(Red, red, suffix, type) \
  NCCL_IR_DEFINE_CFT_RED(RedMultimem, redMultimem, suffix, type) \
  NCCL_IR_DEFINE_CFT_RED_COUNTED(RedCounted, redCounted, suffix, type) \
  NCCL_IR_DEFINE_CFT_RED_COUNTED(RedMultimemCounted, redMultimemCounted, suffix, type)

NCCL_IR_DEFINE_CFT_REDS(I32, int32_t)
NCCL_IR_DEFINE_CFT_REDS(U32, uint32_t)
NCCL_IR_DEFINE_CFT_REDS(I64, int64_t)
NCCL_IR_DEFINE_CFT_REDS(U64, uint64_t)
NCCL_IR_DEFINE_CFT_REDS(F16, half)
NCCL_IR_DEFINE_CFT_REDS(BF16, __nv_bfloat16)
NCCL_IR_DEFINE_CFT_REDS(F32, float)
NCCL_IR_DEFINE_CFT_REDS(F64, double)

// No F64: there is no f64 fabric.try_pullred.
NCCL_IR_DEFINE_CFT_PULLRED(I32, int32_t)
NCCL_IR_DEFINE_CFT_PULLRED(U32, uint32_t)
NCCL_IR_DEFINE_CFT_PULLRED(I64, int64_t)
NCCL_IR_DEFINE_CFT_PULLRED(U64, uint64_t)
NCCL_IR_DEFINE_CFT_PULLRED(F16, half)
NCCL_IR_DEFINE_CFT_PULLRED(BF16, __nv_bfloat16)
NCCL_IR_DEFINE_CFT_PULLRED(F32, float)

#undef NCCL_IR_DEFINE_CFT_REDS
#undef NCCL_IR_DEFINE_CFT_PULLRED
#undef NCCL_IR_DEFINE_CFT_RED_COUNTED
#undef NCCL_IR_DEFINE_CFT_RED
