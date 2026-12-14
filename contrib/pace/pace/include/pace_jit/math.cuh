#pragma once

#include <cuda_runtime.h>

template <typename dtype_t>
__host__ __device__ constexpr dtype_t ceil_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

template <typename dtype_t>
__host__ __device__ constexpr dtype_t align_up(dtype_t a, dtype_t b) {
    return ceil_div<dtype_t>(a, b) * b;
}

template <typename T>
__host__ __device__ __forceinline__ void get_work_range(
    T works, int workers, int worker_id, T& start, T& end) {
    const T basic_tokens = works / workers;
    const T remain_tokens = works - basic_tokens * workers;
    start = basic_tokens * worker_id + (worker_id > remain_tokens ? remain_tokens : worker_id);
    end = start + basic_tokens + (worker_id < remain_tokens ? 1 : 0);
}

template <typename T>
__host__ __device__ __forceinline__ void get_range_index(
    T members, T ranges, T member_id, T& range_id) {
    const T basic_range_len = members / ranges;
    const T remain_members = members - basic_range_len * ranges;
    const T long_part = remain_members * (basic_range_len + 1);
    if (member_id < long_part) {
        range_id = member_id / (basic_range_len + 1);
    } else {
        range_id = remain_members + (member_id - long_part) / basic_range_len;
    }
}

template <typename T>
__host__ __device__ __forceinline__ void div_and_remain(
    T main, T div, T& multiple, T& remain) {
    multiple = main / div;
    remain = main - multiple * div;
}
