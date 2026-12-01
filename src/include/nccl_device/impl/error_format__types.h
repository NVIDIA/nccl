/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef _NCCL_DEVICE_ERROR_FORMAT__TYPES_H_
#define _NCCL_DEVICE_ERROR_FORMAT__TYPES_H_
#include <stdint.h>
#include <stddef.h>
#include <type_traits>

#ifdef __CUDACC__
#define NCCL_ERROR_FORMAT_HD __host__ __device__ inline
#else
#define NCCL_ERROR_FORMAT_HD inline
#endif

namespace nccl {
namespace utility {

enum class DevErrorArg : unsigned char {
  End,
  Literal,
  Format,
  Signed,
  Unsigned,
  Pointer,
  String
};

// Literal tag and text terminator.
constexpr unsigned DevErrorLiteralOverhead = 2;

template <typename T, bool IsEnum = std::is_enum<T>::value>
struct DevErrorValueType {
  using type = T;
};
template <typename T>
struct DevErrorValueType<T, true> {
  using type = typename std::underlying_type<T>::type;
};

// Literal + text, or Format + format + tagged values + End. Strings are copied, never dereferenced by host.
struct DevErrorWriter {
  char* data;
  unsigned capacity, pos;
  bool isOk;

  template <typename T>
  NCCL_ERROR_FORMAT_HD void write(T src) {
    constexpr unsigned n = sizeof(T);
    if (!isOk || n > capacity - pos) {
      isOk = false;
      return;
    }
    const char* p = reinterpret_cast<const char*>(&src);
    for (unsigned i = 0; i < n; i++) data[pos++] = p[i];
  }
  NCCL_ERROR_FORMAT_HD void string(const char* s) {
    if (!isOk) return;
    if (pos >= capacity) {
      isOk = false;
      return;
    }
    if (s == nullptr) s = "(null)";
    while (pos + 1 < capacity && *s != '\0') data[pos++] = *s++;
    data[pos++] = '\0';
  }
  NCCL_ERROR_FORMAT_HD void tag(DevErrorArg t) {
    write(t);
  }
  NCCL_ERROR_FORMAT_HD void format(const char* fmt) {
    tag(DevErrorArg::Format);
    string(fmt);
  }

  template <typename T>
  NCCL_ERROR_FORMAT_HD typename std::enable_if<std::is_integral<T>::value || std::is_enum<T>::value>::type arg(T v) {
    using Value = typename DevErrorValueType<T>::type;
    if (std::is_signed<Value>::value) {
      tag(DevErrorArg::Signed);
      write(static_cast<int64_t>(v));
    } else {
      tag(DevErrorArg::Unsigned);
      write(static_cast<uint64_t>(v));
    }
  }
  template <typename T>
  NCCL_ERROR_FORMAT_HD typename std::enable_if<std::is_floating_point<T>::value>::type arg(T) {
    static_assert(!std::is_floating_point<T>::value, "floating-point arguments are not supported");
  }
  NCCL_ERROR_FORMAT_HD void arg(const char* s) {
    tag(DevErrorArg::String);
    string(s);
  }
  NCCL_ERROR_FORMAT_HD void arg(char* s) {
    arg(static_cast<const char*>(s));
  }
  template <typename T>
  NCCL_ERROR_FORMAT_HD void arg(T* p) {
    tag(DevErrorArg::Pointer);
    write(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)));
  }
  NCCL_ERROR_FORMAT_HD void arg(decltype(nullptr)) {
    arg(static_cast<void*>(nullptr));
  }
  NCCL_ERROR_FORMAT_HD void args() {
    if (pos < capacity) tag(DevErrorArg::End);
  }
  template <typename T, typename... Rest>
  NCCL_ERROR_FORMAT_HD void args(T v, Rest... rest) {
    arg(v);
    args(rest...);
  }

  NCCL_ERROR_FORMAT_HD void literal(const char* text) {
    pos = 0;
    isOk = capacity >= DevErrorLiteralOverhead;
    tag(DevErrorArg::Literal);
    string(text != nullptr ? text : "");
  }
};

} // namespace utility
} // namespace nccl

#undef NCCL_ERROR_FORMAT_HD
#endif // _NCCL_DEVICE_ERROR_FORMAT__TYPES_H_
