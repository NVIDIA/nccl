#include "jit/pace_jit.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>
#include <nccl.h>

namespace pace::jit {

namespace {

namespace fs = std::filesystem;

struct JitConfigState {
    bool initialized = false;
    fs::path library_root;
    std::string nccl_include_dir;
    std::string extra_signature;
    std::unordered_map<int, std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>>> runtimes;
};

std::mutex& state_mutex() {
    static std::mutex m;
    return m;
}

JitConfigState& state() {
    static JitConfigState s;
    return s;
}

std::string to_lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

#define PACE_JIT_STRINGIFY_IMPL(x) #x
#define PACE_JIT_STRINGIFY(x) PACE_JIT_STRINGIFY_IMPL(x)

std::string strip_surrounding_quotes(std::string s) {
    while (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

fs::path resolve_nccl_include_dir(const std::string& requested) {
    std::vector<fs::path> candidates;
    if (!requested.empty()) {
        candidates.emplace_back(requested);
    } else {
        if (const char* env_nccl_dir = std::getenv("NCCL_DIR");
            env_nccl_dir != nullptr && env_nccl_dir[0] != '\0') {
            candidates.emplace_back(fs::path(env_nccl_dir) / "include");
        }
#ifdef PACE_BUILD_NCCL_INCLUDE_DIR
        if (std::string build_dir = strip_surrounding_quotes(PACE_JIT_STRINGIFY(PACE_BUILD_NCCL_INCLUDE_DIR));
            !build_dir.empty()) {
            candidates.emplace_back(std::move(build_dir));
        }
#endif
        candidates.emplace_back("/usr/include");
    }

    fs::path first_existing_dir;
    for (const auto& candidate : candidates) {
        std::error_code ec;
        if (!fs::is_directory(candidate, ec))
            continue;
        const auto norm = fs::absolute(candidate, ec).lexically_normal();
        if (ec)
            continue;
        if (first_existing_dir.empty())
            first_existing_dir = norm;
        if (fs::is_regular_file(norm / "nccl.h", ec))
            return norm;
    }
    return first_existing_dir;
}

std::string build_extra_signature(const std::string& extra_sig) {
    std::string sig = "nccl-" + std::to_string(NCCL_VERSION_CODE);
#ifdef PACE_TIMEOUT_DEBUG
    sig += ";timeout_debug=1";
#else
    sig += ";timeout_debug=0";
#endif
#ifdef PACE_FAST_DEBUG
    sig += ";fast_debug=1";
#else
    sig += ";fast_debug=0";
#endif
    if (!extra_sig.empty()) {
        sig += ";";
        sig += extra_sig;
    }
    return sig;
}

deep_jit::Config build_deep_jit_config(const JitConfigState& cfg) {
    const fs::path pace_include_dir = (cfg.library_root / "include").lexically_normal();
    DJ_HOST_ASSERT(fs::is_directory(pace_include_dir),
                   "PACE JIT include directory does not exist: {}",
                   pace_include_dir.string());

    std::vector<fs::path> include_dirs;
    include_dirs.push_back(pace_include_dir);

    const fs::path nccl_dir = resolve_nccl_include_dir(cfg.nccl_include_dir);
    if (!nccl_dir.empty() && fs::is_directory(nccl_dir)) {
        bool duplicate = false;
        for (const auto& existing : include_dirs) {
            std::error_code ec;
            if (existing == nccl_dir || fs::equivalent(existing, nccl_dir, ec)) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
            include_dirs.push_back(nccl_dir);
    }

    return deep_jit::Config(
        cfg.library_root,
        "PACE",
        cfg.extra_signature,
        std::move(include_dirs),
        {"pace_jit/"});
}

}  // namespace

void init(const std::string& library_root,
          const std::string& nccl_include_dir,
          const std::string& extra_sig) {
    DJ_HOST_ASSERT(!library_root.empty(), "PACE JIT library_root must not be empty");
    const fs::path norm_root = fs::absolute(fs::path(library_root)).lexically_normal();
    const std::string full_sig = build_extra_signature(extra_sig);

    std::lock_guard<std::mutex> guard(state_mutex());
    auto& s = state();
    if (s.initialized && s.library_root == norm_root &&
        (nccl_include_dir.empty() || s.nccl_include_dir == nccl_include_dir) &&
        (extra_sig.empty() || s.extra_signature == full_sig)) {
        return;
    }

    s.library_root = norm_root;
    s.nccl_include_dir = nccl_include_dir;
    s.extra_signature = full_sig;
    s.runtimes.clear();
    s.initialized = true;
}

std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>> get_runtime_shared() {
    int device_id = 0;
    DJ_CUDA_RUNTIME_CHECK(cudaGetDevice(&device_id));

    std::lock_guard<std::mutex> guard(state_mutex());
    auto& s = state();
    DJ_HOST_ASSERT(s.initialized,
                   "PACE JIT runtime is not initialized; call pace_cpp.init_jit(...) first");

    if (const auto it = s.runtimes.find(device_id); it != s.runtimes.end()) {
        return it->second;
    }

    auto rt = std::make_shared<deep_jit::Runtime<deep_jit::CUDA>>(build_deep_jit_config(s));
    // Request concrete architecture (e.g. 90a, 100a, 103a, 120a) rather than
    // arch-family ("f") so NVCC 12.4+ / 12.8+ / 13.x all work uniformly.
    rt->default_compiler_options.arch = rt->device.get_arch(/*use_arch_family=*/false);

    if (!rt->default_compiler_options.nvcc_flags.has_value()) {
        rt->default_compiler_options.nvcc_flags.emplace();
    }
#ifdef PACE_TIMEOUT_DEBUG
    rt->default_compiler_options.nvcc_flags->emplace_back("-DPACE_TIMEOUT_DEBUG");
#endif
#ifdef PACE_ARRIVAL_DEBUG
    rt->default_compiler_options.nvcc_flags->emplace_back("-DPACE_ARRIVAL_DEBUG");
#endif
#ifdef PACE_FAST_DEBUG
    rt->default_compiler_options.nvcc_flags->emplace_back("-DPACE_FAST_DEBUG");
#endif

    s.runtimes.emplace(device_id, rt);
    return rt;
}

deep_jit::Runtime<deep_jit::CUDA>& get_runtime() {
    return *get_runtime_shared();
}

KernelBackend resolve_kernel_backend(int requested_backend) {
    KernelBackend effective = KernelBackend::Auto;

    if (const char* env_val = std::getenv("PACE_KERNEL_BACKEND");
        env_val != nullptr && env_val[0] != '\0') {
        const std::string lower = to_lower_ascii(env_val);
        if (lower == "tma") {
            effective = KernelBackend::TMA;
        } else if (lower == "thread") {
            effective = KernelBackend::ThreadCopy;
        } else if (lower == "auto") {
            effective = KernelBackend::Auto;
        } else {
            DJ_PANIC("invalid PACE_KERNEL_BACKEND='{}' (expected 'auto', 'tma', or 'thread')", env_val);
        }
    } else {
        switch (requested_backend) {
            case static_cast<int>(KernelBackend::Auto):
                effective = KernelBackend::Auto;
                break;
            case static_cast<int>(KernelBackend::TMA):
                effective = KernelBackend::TMA;
                break;
            case static_cast<int>(KernelBackend::ThreadCopy):
                effective = KernelBackend::ThreadCopy;
                break;
            default:
                DJ_PANIC("invalid requested kernel_backend={} (expected 0=auto, 1=tma, 2=thread)",
                         requested_backend);
        }
    }

    if (effective == KernelBackend::Auto) {
        const auto [major, minor] = get_runtime().device.get_arch_pair();
        (void)minor;
        if (major >= 9 && major != 12) {
            return KernelBackend::TMA;
        }
        return KernelBackend::ThreadCopy;
    }

    return effective;
}

std::pair<int, int> get_device_arch() {
    return get_runtime().device.get_arch_pair();
}

int get_device_smem_bytes() {
    return get_runtime().device.get_num_smem_bytes();
}

int get_device_num_sms() {
    return get_runtime().device.get_num_sms();
}

const char* kernel_backend_name(KernelBackend b) {
    switch (b) {
        case KernelBackend::Auto:
            return "auto";
        case KernelBackend::TMA:
            return "tma";
        case KernelBackend::ThreadCopy:
            return "thread";
    }
    return "unknown";
}

}  // namespace pace::jit
