/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_DEV_ERROR_FORMAT_H_
#define NCCL_DEV_ERROR_FORMAT_H_
#include "nccl_device/impl/error_format__types.h"
#include <stdio.h>
#include <string.h>

namespace nccl {
namespace utility {

struct DevErrorReader {
  const char* data;
  unsigned size, pos;
  bool isOk;

  DevErrorArg tag() {
    if (pos >= size) {
      isOk = false;
      return DevErrorArg::End;
    }
    return static_cast<DevErrorArg>(static_cast<unsigned char>(data[pos++]));
  }
  const char* string() {
    unsigned begin = pos;
    while (pos < size)
      if (data[pos++] == '\0') return data + begin;
    isOk = false;
    return "";
  }
  uint64_t value(DevErrorArg& t) {
    uint64_t v = 0;
    t = tag();
    if (!isOk) return 0;
    if (t == DevErrorArg::String) return reinterpret_cast<uintptr_t>(string());
    if ((t != DevErrorArg::Signed && t != DevErrorArg::Unsigned && t != DevErrorArg::Pointer) ||
        size - pos < sizeof(v)) {
      isOk = false;
      return 0;
    }
    memcpy(&v, data + pos, sizeof(v));
    pos += sizeof(v);
    return v;
  }
};

// Supports %d %i %u %o %x %X %s %p %% with flags and up to 3-digit width/precision. Length modifiers are accepted
// and only select 64-bit (l, ll, j, z, t) or 32-bit integers. Only validated, single-conversion formats reach snprintf.
inline bool devErrorFormat(const char* payload, unsigned bytes, char* out, unsigned capacity) {
  if (capacity == 0) return false;
  out[0] = '\0';
  DevErrorReader reader{payload, bytes, /*pos=*/0, /*isOk=*/true};
  DevErrorArg kind = reader.tag();
  if (reader.isOk && kind == DevErrorArg::Literal) {
    const char* text = reader.string();
    if (reader.isOk) snprintf(out, capacity, "%s", text);
  } else if (reader.isOk && kind == DevErrorArg::Format) {
    const char* p = reader.string();
    unsigned used = 0;
    while (reader.isOk && *p) {
      if (*p != '%' || p[1] == '%') {
        if (*p == '%') p++;
        if (used + 1 < capacity) out[used++] = *p;
        p++;
        continue;
      }
      p++;
      char fmt[20] = "%";
      unsigned n = 1;
      while (*p && strchr("-+ #0", *p) && n < 6) fmt[n++] = *p++;
      for (int d = 0; d < 3 && *p >= '0' && *p <= '9'; d++) fmt[n++] = *p++;
      if (*p == '.') {
        fmt[n++] = *p++;
        for (int d = 0; d < 3 && *p >= '0' && *p <= '9'; d++) fmt[n++] = *p++;
      }
      const char* length = p;
      bool wide = false;
      while (*p && strchr("hljzt", *p)) wide |= *p++ != 'h';
      char conversion = *p;
      if (conversion == '\0') {
        reader.isOk = false;
        break;
      }
      p++;
      DevErrorArg tag;
      uint64_t v = reader.value(tag);
      if (!reader.isOk) break;
      bool isSigned = conversion == 'd' || conversion == 'i';
      int written = -1;
      if (strchr("diouxX", conversion) && (tag == DevErrorArg::Signed || tag == DevErrorArg::Unsigned)) {
        if (!wide) v = isSigned ? static_cast<uint64_t>(static_cast<int32_t>(v)) : static_cast<uint32_t>(v);
        fmt[n++] = 'l';
        fmt[n++] = 'l';
        fmt[n++] = conversion;
        if (isSigned) written = snprintf(out + used, capacity - used, fmt, static_cast<long long>(v));
        else written = snprintf(out + used, capacity - used, fmt, static_cast<unsigned long long>(v));
      } else if (length == p - 1) {
        fmt[n++] = conversion;
        if (conversion == 's' && tag == DevErrorArg::String) {
          written = snprintf(out + used, capacity - used, fmt, reinterpret_cast<const char*>(v));
        } else if (conversion == 'p' && tag == DevErrorArg::Pointer) {
          written = snprintf(out + used, capacity - used, fmt, reinterpret_cast<void*>(v));
        }
      }
      if (written < 0) {
        reader.isOk = false;
        break;
      }
      unsigned available = capacity - 1 - used;
      used += static_cast<unsigned>(written) < available ? static_cast<unsigned>(written) : available;
    }
    out[used] = '\0';
  } else {
    reader.isOk = false;
  }
  if (!reader.isOk) snprintf(out, capacity, "[invalid or oversized device error format/arguments]");
  return reader.isOk;
}

} // namespace utility
} // namespace nccl
#endif // NCCL_DEV_ERROR_FORMAT_H_
