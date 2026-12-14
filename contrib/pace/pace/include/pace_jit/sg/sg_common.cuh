#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include <pace_jit/comm.cuh>
#include <pace_jit/common.cuh>
#include <pace_jit/configs.cuh>
#include <pace_jit/math.cuh>
#include <pace_jit/mem.cuh>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define SG_F8_ARCH_SUPPORTED 1
#else
#define SG_F8_ARCH_SUPPORTED 0
#endif

#define SG_MAX_TENSORS 64

#define SG_DEBUG_RECORD_TS_AND_BATCH(batch) \
    do { \
        if (debug_buf != nullptr && blockIdx.x == 0 && threadIdx.x < 2) { \
            debug_buf[threadIdx.x] = threadIdx.x == 0 ? static_cast<uint64_t>(batch) : clock64(); \
        } \
    } while (0)

#define SG_DEBUG_RECORD_TS(index) \
    do { \
        if (debug_buf != nullptr && blockIdx.x == 0 && threadIdx.x == 0) { \
            debug_buf[index] = clock64(); \
        } \
    } while (0)

#define WG_BAR_SYNC(BAR_ID, N_THREADS) \
    do { \
        asm volatile("bar.sync %0, %1;" :: "r"(BAR_ID), "r"(N_THREADS) : "memory"); \
    } while (0)

namespace pace_sg {

__host__ __device__ __forceinline__ size_t sg_sig_base_offset(int num_local_ranks) {
    const size_t p2p_bytes = align_up(static_cast<size_t>(num_local_ranks) * sizeof(void*), static_cast<size_t>(128));
    return (p2p_bytes > 1024) ? p2p_bytes : 1024;
}

template <int kWords>
struct SgBitset {
    static_assert(kWords >= 1, "SgBitset requires at least 1 word");
    uint64_t words[kWords];

    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            words[i] = 0ULL;
        }
    }

    __device__ __forceinline__ bool test(int idx) const {
        return (words[idx >> 6] & (1ULL << (idx & 63))) != 0ULL;
    }

    __device__ __forceinline__ void set(int idx) {
        words[idx >> 6] |= (1ULL << (idx & 63));
    }

    __device__ __forceinline__ bool any() const {
        uint64_t acc = 0ULL;
        #pragma unroll
        for (int i = 0; i < kWords; ++i) {
            acc |= words[i];
        }
        return acc != 0ULL;
    }

    __device__ __forceinline__ uint64_t low64() const {
        return words[0];
    }
};

__device__ __forceinline__ void sg_gin_lock(int* lock_ptr) {
    while (atomicCAS_block(lock_ptr, 0, 1) != 0) {}
    __threadfence_block();
}

__device__ __forceinline__ void sg_gin_unlock(int* lock_ptr) {
    __threadfence_block();
    atomicExch_block(lock_ptr, 0);
}

__device__ __forceinline__ uint64_t sg_strided_s0g1_offset(
    const uint64_t dst_rank, const uint64_t chunk_bytes, const uint64_t row_bytes,
    const uint64_t off, const uint64_t row_stride) {
    const uint64_t rb_mask = row_bytes - 1;
    if ((row_bytes & rb_mask) == 0) {
        const uint64_t rb_log2 = static_cast<uint64_t>(__ffsll(row_bytes) - 1);
        const uint64_t row = dst_rank * (chunk_bytes >> rb_log2) + (off >> rb_log2);
        return row * row_stride + (off & rb_mask);
    }
    const uint64_t row = dst_rank * (chunk_bytes / row_bytes) + off / row_bytes;
    return row * row_stride + off % row_bytes;
}

template <int kScatterDim = -1>
__device__ __forceinline__ uint64_t sg_general_3d_offset(
    const uint64_t dst_rank,
    const uint64_t in_Z,
    const uint64_t out_Z,
    const uint64_t local_byte,
    const uint64_t stride_s_bytes,
    const uint64_t stride_h_bytes,
    const uint64_t d_bytes,
    const int scatter_dim) {
    const int sdim = (kScatterDim >= 0) ? kScatterDim : scatter_dim;
    uint64_t s, h, d_byte;
    if (sdim == 0) {
        const uint64_t s_sub = in_Z / out_Z;
        const uint64_t s_local = local_byte / out_Z;
        const uint64_t rem_hd = local_byte - s_local * out_Z;
        s = dst_rank * s_sub + s_local;
        h = rem_hd / d_bytes;
        d_byte = rem_hd - h * d_bytes;
    } else {
        const uint64_t h_sub = in_Z / d_bytes;
        s = local_byte / in_Z;
        const uint64_t rem_hd = local_byte - s * in_Z;
        const uint64_t h_local = rem_hd / d_bytes;
        h = dst_rank * h_sub + h_local;
        d_byte = rem_hd - h_local * d_bytes;
    }
    return s * stride_s_bytes + h * stride_h_bytes + d_byte;
}

template <bool kFlat = false, bool kLogZ = false, int kScatterDim = -1, typename T = float4, bool kGeneralStridedH = false>
__device__ __forceinline__ T sg_unified_ld(
    const size_t& nargs,
    const uint64_t* cached_args,
    const int* prefix_f4,
    const int* tensor_f4,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    int& t,
    int& cache_bound,
    int& cache_lowerbound,
    uint64_t& cache_Z,
    uint64_t& cache_Z_log2,
    uint64_t& cache_Z_mask,
    uint64_t& cache_ptr,
    uint64_t& cache_row_stride,
    uint64_t& cache_row_bytes,
    const int scatter_dim,
    uint64_t& cache_h_stride,
    const uint64_t d_bytes) {
    (void)tensor_f4;
    if (t == -1) {
        t = nargs == 1 ? 0 : bound<false>(prefix_f4, static_cast<int>(nargs), f4idx) + 1;
        cache_bound = prefix_f4[t];
        cache_lowerbound = (t > 0) ? prefix_f4[t - 1] : 0;
        cache_Z = cached_args[t * 8 + 3];
        if constexpr (kLogZ) {
            cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
            cache_Z_mask = cache_Z - 1;
        }
        cache_ptr = cached_args[t * 8];
        cache_row_stride = cached_args[t * 8 + 2];
        cache_row_bytes = cached_args[t * 8 + 7];
        if constexpr (kGeneralStridedH) {
            cache_h_stride = cached_args[t * 8 + 6];
        }
    } else {
        while (f4idx >= cache_bound) {
            t += 1;
            cache_lowerbound = cache_bound;
            cache_bound = prefix_f4[t];
            cache_Z = cached_args[t * 8 + 3];
            if constexpr (kLogZ) {
                cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
                cache_Z_mask = cache_Z - 1;
            }
            cache_ptr = cached_args[t * 8];
            cache_row_stride = cached_args[t * 8 + 2];
            cache_row_bytes = cached_args[t * 8 + 7];
            if constexpr (kGeneralStridedH) {
                cache_h_stride = cached_args[t * 8 + 6];
            }
        }
    }
    const int sdim = (kScatterDim >= 0) ? kScatterDim : scatter_dim;
    const int local_f4 = f4idx - cache_lowerbound;
    const float4* f4_base;
    if constexpr (kGeneralStridedH) {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                  sg_general_3d_offset<kScatterDim>(
                      dst_rank, cache_Z, cache_row_bytes, local_byte,
                      cache_row_stride, cache_h_stride, d_bytes, scatter_dim) /
                      sizeof(float4);
    } else if constexpr (kFlat) {
        if (sdim == 0 && cache_row_stride != cache_row_bytes) {
            const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, cache_row_bytes, local_byte, cache_row_stride) /
                          sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
        }
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        if (sdim == 1) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (x_coord * cache_row_stride + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                          sizeof(float4);
        } else if (cache_row_stride == cache_row_bytes) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) / sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, cache_row_bytes, z_byte, cache_row_stride) /
                          sizeof(float4);
        }
    }
    if constexpr (std::is_same_v<T, float8>) {
        return ld_nc_global(reinterpret_cast<const float8*>(f4_base));
    } else {
        return ld_nc_global(f4_base);
    }
}

template <bool kFlat = false, bool kLogZ = false, typename T = float4>
__device__ __forceinline__ void sg_unified_st(
    const size_t& nargs,
    const uint64_t* cached_args,
    const int* prefix_f4,
    const int* tensor_f4,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    int& t,
    int& cache_bound,
    int& cache_lowerbound,
    uint64_t& cache_Z,
    uint64_t& cache_Z_log2,
    uint64_t& cache_Z_mask,
    uint64_t& cache_ptr,
    const T& f4_value) {
    (void)tensor_f4;
    if (t == -1) {
        t = nargs == 1 ? 0 : (bound<false>(prefix_f4, static_cast<int>(nargs), f4idx) + 1);
        cache_bound = prefix_f4[t];
        cache_lowerbound = (t > 0) ? prefix_f4[t - 1] : 0;
        cache_Z = cached_args[t * 8 + 7];
        if constexpr (kLogZ) {
            cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
            cache_Z_mask = cache_Z - 1;
        }
        cache_ptr = cached_args[t * 8 + 4];
    } else {
        while (f4idx >= cache_bound) {
            t += 1;
            cache_lowerbound = cache_bound;
            cache_bound = prefix_f4[t];
            cache_Z = cached_args[t * 8 + 7];
            if constexpr (kLogZ) {
                cache_Z_log2 = static_cast<uint64_t>(__ffsll(cache_Z) - 1);
                cache_Z_mask = cache_Z - 1;
            }
            cache_ptr = cached_args[t * 8 + 4];
        }
    }
    const int local_f4 = f4idx - cache_lowerbound;
    float4* f4_base;
    if constexpr (kFlat) {
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  (x_coord * num_ranks * cache_Z + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                      sizeof(float4);
    }
    if constexpr (std::is_same_v<T, float8>) {
        st_na_global(reinterpret_cast<float8*>(f4_base), f4_value);
    } else {
        st_na_global(f4_base, f4_value);
    }
}

template <bool kFlat = false, bool kLogZ = false, int kScatterDim = -1, typename T = float4, bool kGeneralStridedH = false>
__device__ __forceinline__ T sg_direct_ld(
    const uint64_t cache_ptr,
    const uint64_t cache_Z,
    const uint64_t cache_Z_log2,
    const uint64_t cache_Z_mask,
    const int tensor_lb,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    const uint64_t row_stride,
    const uint64_t row_bytes,
    const int scatter_dim,
    const uint64_t h_stride = 0,
    const uint64_t d_bytes = 0) {
    (void)num_ranks;
    const int sdim = (kScatterDim >= 0) ? kScatterDim : scatter_dim;
    const int local_f4 = f4idx - tensor_lb;
    const float4* f4_base;
    if constexpr (kGeneralStridedH) {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                  sg_general_3d_offset<kScatterDim>(
                      dst_rank, cache_Z, row_bytes, local_byte,
                      row_stride, h_stride, d_bytes, scatter_dim) /
                      sizeof(float4);
    } else if constexpr (kFlat) {
        if (sdim == 0 && row_stride != row_bytes) {
            const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, row_bytes, local_byte, row_stride) /
                          sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
        }
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        if (sdim == 1) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (x_coord * row_stride + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                          sizeof(float4);
        } else if (row_stride == row_bytes) {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      (static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) / sizeof(float4);
        } else {
            f4_base = reinterpret_cast<const float4*>(cache_ptr) +
                      sg_strided_s0g1_offset(dst_rank, cache_Z, row_bytes, z_byte, row_stride) /
                          sizeof(float4);
        }
    }
    if constexpr (std::is_same_v<T, float8>) {
        return ld_nc_global(reinterpret_cast<const float8*>(f4_base));
    } else {
        return ld_nc_global(f4_base);
    }
}

template <bool kFlat = false, bool kLogZ = false, typename T = float4>
__device__ __forceinline__ void sg_direct_st(
    const uint64_t cache_ptr,
    const uint64_t cache_Z,
    const uint64_t cache_Z_log2,
    const uint64_t cache_Z_mask,
    const int tensor_lb,
    const int& dst_rank,
    const int& num_ranks,
    const int& f4idx,
    const T& f4_value) {
    const int local_f4 = f4idx - tensor_lb;
    float4* f4_base;
    if constexpr (kFlat) {
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  dst_rank * static_cast<uint64_t>(cache_Z) / sizeof(float4) + local_f4;
    } else {
        const uint64_t local_byte = static_cast<uint64_t>(local_f4) * sizeof(float4);
        uint64_t x_coord, z_byte;
        if constexpr (kLogZ) {
            x_coord = local_byte >> cache_Z_log2;
            z_byte = local_byte & cache_Z_mask;
        } else {
            x_coord = local_byte / cache_Z;
            z_byte = local_byte - x_coord * cache_Z;
        }
        f4_base = reinterpret_cast<float4*>(cache_ptr) +
                  (x_coord * num_ranks * cache_Z + static_cast<uint64_t>(dst_rank) * cache_Z + z_byte) /
                      sizeof(float4);
    }
    if constexpr (std::is_same_v<T, float8>) {
        st_na_global(reinterpret_cast<float8*>(f4_base), f4_value);
    } else {
        st_na_global(f4_base, f4_value);
    }
}

}  // namespace pace_sg
