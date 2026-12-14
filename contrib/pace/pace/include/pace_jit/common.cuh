#pragma once

#include <cstddef>
#include <cstdint>
#include <nccl.h>
#include <nccl_device.h>

#define GIN_PHASE_SEND 1
#define GIN_PHASE_RECV 2
#define GIN_PHASE_ALL (GIN_PHASE_SEND | GIN_PHASE_RECV)

#define GIN_CTA_THREADS 1024

#ifndef GIN_MAX_SMS
#define GIN_MAX_SMS 160
#endif
