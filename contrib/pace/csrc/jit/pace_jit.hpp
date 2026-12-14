#pragma once

#include <memory>
#include <string>
#include <utility>

#include <deep_jit/backend/cuda/backend.hpp>

namespace pace::jit {

enum class KernelBackend : int {
    Auto = 0,
    TMA = 1,
    ThreadCopy = 2,
};

// Initialize PACE's DeepJIT runtime configuration.
// Must be called once (e.g., on `import pace`) before any JIT compilation.
// Idempotent if called again with the same `library_root`.
void init(const std::string& library_root,
          const std::string& nccl_include_dir = "",
          const std::string& extra_sig = "");

// Return the DeepJIT CUDA runtime for the current CUDA device (`cudaGetDevice()`),
// lazily constructing and caching one runtime per device.
deep_jit::Runtime<deep_jit::CUDA>& get_runtime();
std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>> get_runtime_shared();

// Resolve the effective kernel backend:
//   1. `PACE_KERNEL_BACKEND` env var ("tma", "thread", "auto") takes precedence.
//   2. Otherwise `requested_backend` (0=Auto, 1=TMA, 2=ThreadCopy).
//   3. In Auto mode, sm_90/sm_100/sm_103/sm_107/sm_110/sm_130+ (major >= 9 && major != 12)
//      selects TMA; sm_120/sm_121 and < sm_90 select ThreadCopy.
KernelBackend resolve_kernel_backend(int requested_backend = 0);

std::pair<int, int> get_device_arch();
int get_device_smem_bytes();
int get_device_num_sms();
const char* kernel_backend_name(KernelBackend b);

}  // namespace pace::jit
