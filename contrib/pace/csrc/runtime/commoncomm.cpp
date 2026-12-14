
#include <cassert>
#include <cstddef>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDADataType.h>
#include <nccl.h>
#include <optional>
#include <pybind11/functional.h>
#include <torch/python.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>
#include "runtime/gincomm.hpp"
#include "runtime/ib_verbs_transport.hpp"
#include "runtime/zero_sm_host_cord.hpp"
#include "util/error.hpp"
#include "device/sync.cuh"
#include "device/configs.cuh"
#include "services/nccl_comm_cache.hpp"
#include "services/event.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstring>
#include <cctype>
#include <cerrno>
#include <climits>
#include <string>
#include <stdexcept>
#include <atomic>
#include <sched.h>

namespace pace {

namespace {

// Process-wide monotonic sequence so multiple Comms in one process that share
// the same topo_key hash don't collide on the same /pace_ipc_<hash> shm
// segment.
std::atomic<uint64_t> g_ipc_seq{0};

int resolve_p2p_domain_size_override(int requested) {
    if (requested < 0) {
        throw std::invalid_argument(
            "Invalid p2p_domain_size=" + std::to_string(requested) +
            "; expected integer >= 0 (0 = auto-detect)");
    }
    if (requested > 0) {
        return requested;
    }
    const char* env = std::getenv("PACE_P2P_DOMAIN_SIZE");
    if (env == nullptr) {
        return 0;
    }
    std::string raw(env);
    size_t start = 0;
    while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
        --end;
    }
    if (start == end) {
        return 0;
    }
    const std::string trimmed = raw.substr(start, end - start);
    errno = 0;
    char* endptr = nullptr;
    const long long val = std::strtoll(trimmed.c_str(), &endptr, 10);
    if (errno != 0 || endptr != trimmed.c_str() + trimmed.size() || val < 0 || val > INT_MAX) {
        throw std::invalid_argument(
            "Invalid PACE_P2P_DOMAIN_SIZE='" + raw +
            "'; expected integer >= 0 (0 = auto-detect)");
    }
    return static_cast<int>(val);
}

template <typename PropsT, typename ReqsT>
void configure_gin_connection(
    const PropsT& props, ReqsT& reqs, int nvl_local_ranks, int nccl_lsa_team_size, bool force_full = false) {
    if (force_full) {
#if defined(NCCL_VERSION_CODE) && defined(NCCL_VERSION)
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
        if constexpr (requires { props.ginMinStride; }) {
            if (props.ginMinStride == 1) {
                reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
                return;
            }
            throw std::runtime_error(
                "requested NCCL_GIN_CONNECTION_FULL but nccl ginMinStride=" +
                std::to_string(props.ginMinStride));
        } else {
            reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
            return;
        }
#endif
#endif
        throw std::runtime_error("NCCL build lacks NCCL_GIN_CONNECTION_FULL");
    }
    if (nvl_local_ranks == nccl_lsa_team_size) {
        reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
        return;
    }
#if defined(NCCL_VERSION_CODE) && defined(NCCL_VERSION)
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    if constexpr (requires { props.ginMinStride; reqs.ginCustomStride; }) {
        if (props.ginMinStride > 0 &&
            nvl_local_ranks >= props.ginMinStride &&
            (nvl_local_ranks % props.ginMinStride == 0)) {
            reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
            reqs.ginCustomStride = nvl_local_ranks;
            return;
        }
        throw std::runtime_error(
            "requested p2p_domain_size=" + std::to_string(nvl_local_ranks) +
            " < nccl ginMinStride=" + std::to_string(props.ginMinStride) +
            " (or not a multiple; nccl_lsa_team_size=" + std::to_string(nccl_lsa_team_size) +
            "); set NCCL_LSA_TEAM_SIZE=" + std::to_string(nvl_local_ranks) +
            " or NCCL_CROSS_NIC=1, or use 0SM ib_verbs backend");
    }
#endif
#endif
    (void)props;
    (void)reqs;
    throw std::runtime_error(
        "requested p2p_domain_size=" + std::to_string(nvl_local_ranks) +
        " < nccl_lsa_team_size=" + std::to_string(nccl_lsa_team_size) +
        ", but this NCCL build lacks NCCL_GIN_CONNECTION_CUSTOM_STRIDE; "
        "set NCCL_LSA_TEAM_SIZE=" + std::to_string(nvl_local_ranks) +
        " or use 0SM ib_verbs backend");
}

template <typename PropsT>
bool props_supports_multimem(const PropsT& props) {
    if constexpr (requires { props.multimemSupport; }) {
        return props.multimemSupport;
    }
    return false;
}

template <typename ReqsT>
void reqs_enable_lsa_multimem(ReqsT& reqs) {
    if constexpr (requires { reqs.lsaMultimem; }) {
        reqs.lsaMultimem = true;
    }
}

template <typename WinT>
ncclResult_t try_get_lsa_multimem_ptr(WinT win, size_t offset, void** out_ptr) {
    *out_ptr = nullptr;
    if constexpr (requires { ncclGetLsaMultimemDevicePointer(win, offset, out_ptr); }) {
        return ncclGetLsaMultimemDevicePointer(win, offset, out_ptr);
    }
    return ncclSuccess;
}

bool multimem_disabled_by_env() {
    const char* env = std::getenv("PACE_DISABLE_MULTIMEM");
    return env != nullptr && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0);
}

bool nccl_nvls_disabled_by_env() {
    const char* env = std::getenv("NCCL_NVLS_ENABLE");
    return env != nullptr && std::strcmp(env, "0") == 0;
}

bool single_node_policy_wants_multimem(const char* env_name, int num_ranks) {
    const char* env = (env_name != nullptr) ? std::getenv(env_name) : nullptr;
    if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return num_ranks >= 8;
    }
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0 ||
        std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0) {
        return true;
    }
    return false;
}

bool device_supports_multicast(int cuda_device_id) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12010
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, cuda_device_id) != CUDA_SUCCESS) {
        return false;
    }
    int supported = 0;
    if (cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, cu_dev) != CUDA_SUCCESS) {
        return false;
    }
    return supported != 0;
#else
    (void)cuda_device_id;
    return false;
#endif
}

// The LSA team scope at construction time. NCCL is the source of truth for
// the natural scope (queried via ncclCommQueryProperties().nLsaTeams in
// Connect()), but the child *Comm ctor bodies run BEFORE Connect() and size
// buffers based on topo.nvl_local_ranks — so we need a value here. Use
// num_local_ranks as a conservative placeholder (works for single-physical-
// box; over-allocates buffer for the hypernode case — waste, not bug, and
// Connect() overwrites it with NCCL's authoritative LSA team size before
// post_connect_fn sizes the buffer).
//
// We do NOT read NCCL_LSA_TEAM_SIZE env var ourselves — that's NCCL's job
// (NCCL's computeLsaSize honors it end-to-end, and we get the result via
// ncclCommQueryProperties).

std::string ipc_shm_name_from_topo_key(const std::vector<int>& topo_key) {
    size_t h = 0;
    for (int r : topo_key) h = h * 31 + static_cast<size_t>(r);
    uint64_t seq = g_ipc_seq.fetch_add(1, std::memory_order_relaxed);
    return "/pace_ipc_" + std::to_string(h) + "_" + std::to_string(seq);
}

void ipc_shm_barrier(void* shm_ptr, int num_ranks, size_t barrier_offset) {
    auto* barrier = reinterpret_cast<std::atomic<int>*>(
        reinterpret_cast<uint8_t*>(shm_ptr) + barrier_offset);
    barrier->fetch_add(1, std::memory_order_release);
    while (barrier->load(std::memory_order_acquire) < num_ranks) {
        sched_yield();
    }
}

bool comm_debug_enabled() {
    const char* v = std::getenv("PACE_DEBUG");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

ZeroSmRdmaBackend resolve_zero_sm_rdma_backend(ZeroSmRdmaBackend req) {
    const char* env = std::getenv("PACE_ZERO_SM_RDMA_BACKEND");
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "auto") == 0) return ZeroSmRdmaBackend::Auto;
        if (std::strcmp(env, "ib_verbs") == 0) return ZeroSmRdmaBackend::IbVerbs;
        if (std::strcmp(env, "gin_cord") == 0) return ZeroSmRdmaBackend::GinCord;
        throw std::invalid_argument(
            std::string("Invalid PACE_ZERO_SM_RDMA_BACKEND='") + env +
            "'; expected 'auto', 'ib_verbs', or 'gin_cord'");
    }
    return req;
}

bool comm_allreduce_min_int(ncclComm_t nccl_comm, cudaStream_t stream, int local_val, int* out_val) {
    int* d_buf = nullptr;
    if (cudaMalloc(&d_buf, 2 * sizeof(int)) != cudaSuccess) return false;
    bool ok = (cudaMemcpyAsync(d_buf, &local_val, sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess) &&
              (ncclAllReduce(d_buf, d_buf + 1, 1, ncclInt, ncclMin, nccl_comm, stream) == ncclSuccess) &&
              (cudaMemcpyAsync(out_val, d_buf + 1, sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess) &&
              (cudaStreamSynchronize(stream) == cudaSuccess);
    cudaFree(d_buf);
    return ok;
}

void destroy_aux_streams(LaunchContext& launch) {
    if (launch.host_sync_stream != nullptr) {
        cudaStreamDestroy(launch.host_sync_stream);
        launch.host_sync_stream = nullptr;
    }
    if (launch.ack_relay_stream != nullptr) {
        cudaStreamDestroy(launch.ack_relay_stream);
        launch.ack_relay_stream = nullptr;
    }
    if (launch.c2_ack_relay_stream != nullptr) {
        cudaStreamDestroy(launch.c2_ack_relay_stream);
        launch.c2_ack_relay_stream = nullptr;
    }
}

} // anonymous namespace

Transport::Transport() = default;
Transport::~Transport() = default;

LaunchContext::LaunchContext()
    : kstream(at::cuda::getStreamFromPool(true)),
      c1_stream(at::cuda::getStreamFromPool(true)),
      c2_stream(at::cuda::getStreamFromPool(true)),
      c3_stream(at::cuda::getStreamFromPool(true)) {}

Comm::Comm(int rank, int num_ranks, int num_local_ranks, int unroll, int nvl_ring, int rdma_ring, int num_sms, std::vector<int> topo_key, bool marshals_args, int kernel_backend, int p2p_domain_size) {
    // Topology / launch scalars (the remaining fields keep their in-struct
    // defaults: round_n=0, active=false, use_ipc_path=false,
    // buffer_bytes/gin_sigs/gin_qps/send_slots=0 — the latter
    // three "must be set in child class"). Streams are grabbed by LaunchContext().
    topo.rank = rank;
    topo.num_ranks = num_ranks;
    topo.num_local_ranks = num_local_ranks;
    topo.p2p_domain_size_override = resolve_p2p_domain_size_override(p2p_domain_size);
    if (topo.p2p_domain_size_override > 0 && (num_ranks % topo.p2p_domain_size_override != 0)) {
        throw std::invalid_argument(
            "Invalid p2p_domain_size=" + std::to_string(topo.p2p_domain_size_override) +
            ": must evenly divide num_ranks=" + std::to_string(num_ranks));
    }
    // nvl_local_ranks at ctor time = override (if set) else num_local_ranks
    // (conservative; Connect() overwrites with NCCL's authoritative value or
    // validates the override against nccl_lsa_team_size).
    topo.nvl_local_ranks = (topo.p2p_domain_size_override > 0)
        ? topo.p2p_domain_size_override
        : num_local_ranks;
    HOST_ASSERT(topo.nvl_local_ranks > 0);
    topo.topo_key = std::move(topo_key);
    launch.unroll = unroll;
    launch.nvl_ring = nvl_ring;
    launch.rdma_ring = rdma_ring;
    launch.num_sms = num_sms;
    launch.marshals_args = marshals_args;
    launch.kernel_backend = kernel_backend;
    CUDACHECK(cudaGetDevice(&topo.cuda_device_id));
    if (!marshals_args) {
        // EP drives kernels directly; no batched-memop arg marshaling.
        launch.mparam = nullptr;
    } else if (num_sms == 0) {
        // Size the batched-memop arg buffer for the whole group. SG's
        // num_sms==0 path (scattergatherfunc) builds batches of
        // num_nodes * num_local_ranks entries (pre_c1/post_c1); num_local_ranks
        // alone overflows on multi-node (num_nodes>1), corrupting the heap.
        // num_nodes * num_local_ranks == num_ranks, so max(num_ranks, 4) covers it.
        launch.mparam = (CUstreamBatchMemOpParams*)malloc(sizeof(CUstreamBatchMemOpParams) * std::max(num_ranks, 4));
    } else {
        launch.mparam = (CUstreamBatchMemOpParams*)malloc(sizeof(CUstreamBatchMemOpParams) * kMaxArgs * 8);
    }
}

pybind11::bytearray Comm::GenHeadInfo() {
    ncclUniqueId global_nccl_id;
    NCCLCHECK(ncclGetUniqueId(&global_nccl_id));
    return {reinterpret_cast<const char*>(&global_nccl_id), sizeof(global_nccl_id)};
}

std::tuple<int64_t, int64_t, int64_t> Comm::GetStream() const {
    c10::Stream s = launch.kstream.unwrap();
    return {static_cast<int64_t>(s.id()),
            static_cast<int64_t>(s.device_index()),
            static_cast<int64_t>(s.device_type())};
}

int Comm::Connect(pybind11::bytearray head_info) {
    // buffer.buffer_bytes is sized by post_connect_fn (called below, after
    // the NCCL query in the non-IPC path, or with conservative nvl_local_ranks
    // in the IPC path). Don't assert > 0 here — it's still 0 at this point.
    const int num_nodes = topo.num_ranks / topo.num_local_ranks;
    const int local_rank = topo.rank % topo.num_local_ranks;
    constexpr size_t signal_bytes = SIGNAL_BYTES;

    // Buffer allocation policy: use the cheap cudaMalloc + cudaIpc path ONLY on
    // a single physical node with no sub-node p2p_domain_size override AND when
    // NVLS multicast is not wanted/available for this Comm. Otherwise use the
    // VMM (ncclMemAlloc + ncclCommWindowRegister) path so NVLS multicast can be
    // bound; at collective launch time, any Comm with multimem_ptr == nullptr
    // automatically falls back to Direct-Push TMA / Ring TMA / ThreadCopy.
    const bool single_node_no_override = (num_nodes == 1 &&
        (topo.p2p_domain_size_override == 0 || topo.p2p_domain_size_override == topo.num_ranks));
    const bool single_node_wants_nvls =
        single_node_no_override &&
        transport.request_multimem &&
        (topo.num_ranks >= 2) &&
        !multimem_disabled_by_env() &&
        !nccl_nvls_disabled_by_env() &&
        single_node_policy_wants_multimem(transport.multimem_env_name, topo.num_ranks) &&
        device_supports_multicast(topo.cuda_device_id);
    buffer.use_ipc_path = single_node_no_override && !single_node_wants_nvls;

    if (buffer.use_ipc_path) {
        // Pure intranode without multicast: use cudaMalloc + cudaIpc, no ncclComm needed.
        transport.global_comm = nullptr;
        buffer.gin_win = nullptr;

        // IPC path = single physical box, default (no smaller override).
        // Authoritative LSA team size and effective P2P domain size both equal
        // num_ranks with a single domain.
        topo.nccl_lsa_team_size = topo.num_ranks;
        topo.nvl_local_ranks = topo.num_ranks;
        topo.n_lsa_teams = 1;
        if (post_connect_fn) post_connect_fn();

        CUDACHECK(cudaMalloc(&buffer.data_buffer, GetSharedMemoryBytes()));
        buffer.signal_buffer = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(buffer.data_buffer) + buffer.buffer_bytes);
        if (topo.rank == 0) {
            printf("[rank %d]: Pace Communicator (IPC path) allocates %lu bytes at %p\n", topo.rank, buffer.buffer_bytes, buffer.data_buffer);
        }

        // Exchange IPC handles via POSIX shared memory
        cudaIpcMemHandle_t my_handle;
        CUDACHECK(cudaIpcGetMemHandle(&my_handle, buffer.data_buffer));

        const std::string shm_name = ipc_shm_name_from_topo_key(topo.topo_key);
        const size_t handles_size = sizeof(cudaIpcMemHandle_t) * topo.num_ranks;
        const size_t barrier_offset = handles_size;
        const size_t shm_size = barrier_offset + sizeof(std::atomic<int>);

        int shm_fd;
        void* shm_ptr;
        if (local_rank == 0) {
            shm_unlink(shm_name.c_str());
            shm_fd = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
            HOST_ASSERT(shm_fd >= 0);
            HOST_ASSERT(ftruncate(shm_fd, shm_size) == 0);
            shm_ptr = mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            HOST_ASSERT(shm_ptr != MAP_FAILED);
        } else {
            // Wait for rank 0 to create and size the shm
            while ((shm_fd = shm_open(shm_name.c_str(), O_RDWR, 0666)) < 0) {
                sched_yield();
            }
            struct stat st;
            do { fstat(shm_fd, &st); sched_yield(); } while (st.st_size < (ssize_t)shm_size);
            shm_ptr = mmap(nullptr, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            HOST_ASSERT(shm_ptr != MAP_FAILED);
        }

        // Write own handle
        auto* all_handles = reinterpret_cast<cudaIpcMemHandle_t*>(shm_ptr);
        memcpy(&all_handles[local_rank], &my_handle, sizeof(cudaIpcMemHandle_t));

        // Barrier: wait for all ranks to write their handles
        ipc_shm_barrier(shm_ptr, topo.num_ranks, barrier_offset);

        // Import IPC handles to get p2p pointers. Same effective-group
        // indexing as the non-IPC path: p2p_ptrs[i] points to the i-th peer
        // in THIS rank's effective NVL group [(rank / nvl_local_ranks) *
        // nvl_local_ranks, ...]. Iterate the effective group (never
        // num_local_ranks, which would write past the nvl_local_ranks-sized
        // array on hypernode where the group spans more than num_local_ranks).
        buffer.p2p_ptrs = (void**)malloc(sizeof(void*) * topo.nvl_local_ranks);
        memset(buffer.p2p_ptrs, 0, sizeof(void*) * topo.nvl_local_ranks);
        const int ipc_effective_group_base = (topo.rank / topo.nvl_local_ranks) * topo.nvl_local_ranks;
        const int ipc_effective_local_rank = topo.rank - ipc_effective_group_base;
        for (int i = 0; i < topo.nvl_local_ranks; ++i) {
            if (i == ipc_effective_local_rank) {
                buffer.p2p_ptrs[i] = buffer.data_buffer;
            } else {
                CUDACHECK(cudaIpcOpenMemHandle(&buffer.p2p_ptrs[i], all_handles[ipc_effective_group_base + i], cudaIpcMemLazyEnablePeerAccess));
            }
        }

        // Clean up shared memory
        munmap(shm_ptr, shm_size);
        close(shm_fd);
        if (local_rank == 0) {
            shm_unlink(shm_name.c_str());
        }

    } else {
        // Original path: ncclComm + ncclMemAlloc + window registration
        if (NcclCommRegistry::instance().try_acquire(topo.topo_key, &transport.global_comm)) {
            // Reusing a previously-built ncclComm for this exact topology.
        } else {
            ncclUniqueId global_nccl_id;
            std::string head_str = std::string(head_info);
            HOST_ASSERT(head_str.size() == sizeof(global_nccl_id));
            std::memcpy(&global_nccl_id, head_str.c_str(), sizeof(global_nccl_id));
            ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
            config.maxCTAs = 1;
            config.minCTAs = 1;
            NCCLCHECK(ncclCommInitRankConfig(&transport.global_comm, topo.num_ranks, global_nccl_id, topo.rank, &config));
            NcclCommRegistry::instance().install(topo.topo_key, transport.global_comm);
        }

        // NCCL is authoritative for the natural LSA team scope. Query BEFORE
        // ncclMemAlloc so post_connect_fn can size buffer_bytes against the
        // authoritative nvl_local_ranks (matters for the hypernode case where
        // NCCL's lsaSize > num_local_ranks — the conservative placeholder
        // would under-size gin_sigs / over-allocate buffer in ways the kernel
        // doesn't expect, and for the override case, the override value was
        // already set in Comm::Comm but post_connect_fn reads topo.* fields).
        ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
        NCCLCHECK(ncclCommQueryProperties(transport.global_comm, &props));
        const int nccl_lsa_team_size = topo.num_ranks / props.nLsaTeams;
        HOST_ASSERT(nccl_lsa_team_size > 0);
        HOST_ASSERT(topo.num_ranks % nccl_lsa_team_size == 0);
        topo.nccl_lsa_team_size = nccl_lsa_team_size;

        if (topo.p2p_domain_size_override == 0) {
            // Accept NCCL's natural LSA team scope (hypernode auto-detect — e.g.
            // NVL72 spanning multiple physical boxes).
            topo.nvl_local_ranks = nccl_lsa_team_size;
        } else {
            const int ov = topo.p2p_domain_size_override;
            if (ov < 1 || ov > nccl_lsa_team_size ||
                (topo.num_ranks % ov != 0) ||
                (nccl_lsa_team_size % ov != 0)) {
                NcclCommRegistry::instance().release(topo.topo_key);
                transport.global_comm = nullptr;
                throw std::invalid_argument(
                    "Invalid p2p_domain_size=" + std::to_string(ov) +
                    " for num_ranks=" + std::to_string(topo.num_ranks) +
                    ", nccl_lsa_team_size=" + std::to_string(nccl_lsa_team_size) +
                    ": must satisfy 1 <= p2p_domain_size <= nccl_lsa_team_size, "
                    "num_ranks % p2p_domain_size == 0, and "
                    "nccl_lsa_team_size % p2p_domain_size == 0");
            }
            topo.nvl_local_ranks = ov;
        }
        HOST_ASSERT(topo.num_ranks % topo.nvl_local_ranks == 0);
        // Effective number of logical P2P domains ("nodes"): num_ranks / nvl_local_ranks.
        // Gates the GIN / ncclDevComm setup below.
        topo.n_lsa_teams = topo.num_ranks / topo.nvl_local_ranks;

        // Run post_connect_fn now that topo.nvl_local_ranks + n_lsa_teams
        // are authoritative. Sizes buffer_bytes + gin_sigs + host_cord_mode
        // based on the real values.
        if (post_connect_fn) post_connect_fn();

        const ZeroSmRdmaBackend eff_backend =
            resolve_zero_sm_rdma_backend(transport.zero_sm_rdma_backend_req);
        const bool try_ib_verbs =
            (topo.n_lsa_teams > 1) &&
            (launch.num_sms == 0) &&
            (transport.host_cord_mode != ZeroSmHostCordMode::None) &&
            (eff_backend == ZeroSmRdmaBackend::Auto || eff_backend == ZeroSmRdmaBackend::IbVerbs);
        bool wants_gin =
            (topo.n_lsa_teams > 1) &&
            (transport.gin_sigs > 0 || transport.gin_qps > 0);
        const bool wants_multimem =
            transport.request_multimem &&
            props_supports_multimem(props) &&
            (topo.nvl_local_ranks == topo.nccl_lsa_team_size) &&
            (topo.nvl_local_ranks >= 2) &&
            !multimem_disabled_by_env();

        // Pre-validate GIN stride compatibility before allocating / registering
        // memory when GIN is definitely going to be used (not skipped by
        // ib_verbs or gin-less comms).
        if (wants_gin && !try_ib_verbs) {
            ncclDevCommRequirements gin_reqs_probe = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
            try {
                configure_gin_connection(
                    props, gin_reqs_probe, topo.nvl_local_ranks, topo.nccl_lsa_team_size,
                    transport.gin_connection_full);
            } catch (...) {
                if (transport.gin_optional) {
                    wants_gin = false;
                } else {
                    NcclCommRegistry::instance().release(topo.topo_key);
                    transport.global_comm = nullptr;
                    throw;
                }
            }
        }
        NCCLCHECK(ncclMemAlloc(&buffer.data_buffer, GetSharedMemoryBytes()));
        buffer.signal_buffer = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(buffer.data_buffer) + buffer.buffer_bytes);
        if (topo.rank == 0) {
            printf("[rank %d]: Pace Communicator allocates %lu bytes at %p (nvl_local_ranks=%d, n_lsa_teams=%d, nccl_lsa_team_size=%d, nccl_n_lsa_teams=%d)\n",
                   topo.rank, buffer.buffer_bytes, buffer.data_buffer, topo.nvl_local_ranks, topo.n_lsa_teams, topo.nccl_lsa_team_size, props.nLsaTeams);
        }
        NCCLCHECK(ncclCommWindowRegister(transport.global_comm, buffer.data_buffer, GetSharedMemoryBytes(), &buffer.gin_win, NCCL_WIN_COLL_SYMMETRIC));

        // Per-peer pointers within this rank's effective P2P domain
        // [(rank / nvl_local_ranks) * nvl_local_ranks, ...]. When
        // nvl_local_ranks < nccl_lsa_team_size, this rank's P2P domain starts
        // at lsa_group_base = my_lsa_rank - effective_local_rank inside the
        // hardware NCCL LSA team, so ncclGetLsaDevicePointer must be indexed
        // by (lsa_group_base + i), not bare i.
        buffer.p2p_ptrs = (void**)malloc(sizeof(void*) * topo.nvl_local_ranks);
        const int my_lsa_rank = topo.rank % topo.nccl_lsa_team_size;
        const int effective_local_rank = topo.rank % topo.nvl_local_ranks;
        const int lsa_group_base = my_lsa_rank - effective_local_rank;
        for (int i = 0; i < topo.nvl_local_ranks; ++i) {
            if (i == effective_local_rank) {
                buffer.p2p_ptrs[i] = buffer.data_buffer;
                continue;
            }
            // The API takes an LSA-team rank, not the global rank of this peer.
            NCCLCHECK(ncclGetLsaDevicePointer(buffer.gin_win, 0, lsa_group_base + i, buffer.p2p_ptrs + i));
        }

        if (topo.n_lsa_teams > 1) {
            if (try_ib_verbs) {
                auto ib = std::make_shared<IbVerbsTransport>();
                std::string ib_fail_reason;
                const int cord_ring = std::max(1, std::max(launch.nvl_ring, launch.rdma_ring));
                const size_t num_ib_signals =
                    ZeroSmHostCord::required_signals(topo.n_lsa_teams, cord_ring);
                bool local_init_ok = ib->init_device(topo.cuda_device_id);
                if (local_init_ok) {
                    local_init_ok = ib->register_gpu_mr(buffer.data_buffer, buffer.buffer_bytes);
                }
                if (local_init_ok) {
                    local_init_ok = ib->allocate_signal_buffer(num_ib_signals);
                }
                if (!local_init_ok) {
                    ib_fail_reason = ib->last_error();
                }

                int global_init_ok = 0;
                if (!comm_allreduce_min_int(transport.global_comm, launch.kstream, local_init_ok ? 1 : 0, &global_init_ok)) {
                    global_init_ok = 0;
                    if (ib_fail_reason.empty()) ib_fail_reason = "Collective consensus failed during IB Verbs init";
                }

                if (global_init_ok == 1) {
                    bool conn_ok = ib->connect_rail_peers(
                        transport.global_comm, launch.kstream,
                        topo.rank, topo.num_ranks, topo.nvl_local_ranks);
                    if (!conn_ok) {
                        ib_fail_reason = ib->last_error();
                    }
                    if (conn_ok) {
                        CUDACHECK(cudaStreamCreateWithFlags(&launch.host_sync_stream, cudaStreamNonBlocking));
                        CUDACHECK(cudaStreamCreateWithFlags(&launch.ack_relay_stream, cudaStreamNonBlocking));
                        CUDACHECK(cudaStreamCreateWithFlags(&launch.c2_ack_relay_stream, cudaStreamNonBlocking));

                        ZeroSmHostCordConfig cord_cfg;
                        cord_cfg.mode = transport.host_cord_mode;
                        cord_cfg.rank = topo.rank;
                        cord_cfg.num_local_ranks = topo.nvl_local_ranks;
                        cord_cfg.num_ranks = topo.num_ranks;
                        cord_cfg.ring = cord_ring;
                        cord_cfg.slot_bytes = transport.host_cord_slot_bytes;
                        cord_cfg.ag_use_ring = transport.host_cord_ag_use_ring;

                        auto cord = std::make_unique<ZeroSmHostCord>(cord_cfg, ib);
                        bool local_cord_ok = cord->start();
                        if (!local_cord_ok) {
                            ib_fail_reason = cord->error_message();
                        }
                        int global_cord_ok = 0;
                        if (!comm_allreduce_min_int(transport.global_comm, launch.kstream, local_cord_ok ? 1 : 0, &global_cord_ok)) {
                            global_cord_ok = 0;
                        }
                        if (global_cord_ok == 1) {
                            transport.ib_transport = std::move(ib);
                            transport.host_cord = std::move(cord);
                            transport.zero_sm_uses_ib_verbs = true;
                            if (topo.rank == 0 && comm_debug_enabled()) {
                                printf("[rank %d]: PACE 0SM using true-0SM ib_verbs backend (HCA=%s:%d, dmabuf=%d, data_direct=%d, gdr_flush=%d)\n",
                                       topo.rank,
                                       transport.ib_transport->hca_name().c_str(),
                                       transport.ib_transport->port_num(),
                                       transport.ib_transport->used_dmabuf() ? 1 : 0,
                                       transport.ib_transport->used_data_direct() ? 1 : 0,
                                       transport.ib_transport->gdr_flush_enabled() ? 1 : 0);
                            }
                        } else {
                            cord->stop();
                            destroy_aux_streams(launch);
                            if (ib_fail_reason.empty()) {
                                ib_fail_reason = "ZeroSmHostCord start failed on one or more ranks";
                            }
                        }
                    }
                }

                if (!transport.zero_sm_uses_ib_verbs) {
                    ib->shutdown();
                    if (ib_fail_reason.empty()) {
                        ib_fail_reason = "IB Verbs GPUDirect RDMA unavailable on one or more ranks";
                    }
                    if (eff_backend == ZeroSmRdmaBackend::IbVerbs) {
                        free(buffer.p2p_ptrs);
                        buffer.p2p_ptrs = nullptr;
                        ncclCommWindowDeregister(transport.global_comm, buffer.gin_win);
                        buffer.gin_win = nullptr;
                        ncclMemFree(buffer.data_buffer);
                        buffer.data_buffer = nullptr;
                        NcclCommRegistry::instance().release(topo.topo_key);
                        transport.global_comm = nullptr;
                        throw std::runtime_error(
                            "[PACE] rdma_backend='ib_verbs' explicitly requested, but initialization failed: " +
                            ib_fail_reason);
                    }
                    if (topo.rank == 0 && comm_debug_enabled()) {
                        printf("[rank %d]: PACE 0SM ib_verbs unavailable (%s); falling back to gin_cord\n",
                               topo.rank, ib_fail_reason.c_str());
                    }
                }
            }

            // Optional GIN creation handled below together with LSA multimem so both
            // share a single ncclDevCommCreate when both are requested.
        }

        const bool create_gin = (topo.n_lsa_teams > 1) && !transport.zero_sm_uses_ib_verbs && wants_gin;
        if (create_gin || wants_multimem) {
            ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
            if (wants_multimem) {
                reqs_enable_lsa_multimem(reqs);
            }
            size_t signal_count = 0;
            int gin_context_count = 0;
            if (create_gin) {
                HOST_ASSERT(transport.gin_sigs > 0);
                signal_count = transport.gin_sigs;
                gin_context_count = std::max(int(transport.gin_qps), GIN_QPS);
                reqs.ginSignalCount = signal_count;
                reqs.ginContextCount = gin_context_count;
                reqs.ginExclusiveContexts = true;
                reqs.ginQueueDepth = 1024;
                try {
                    configure_gin_connection(
                        props, reqs, topo.nvl_local_ranks, topo.nccl_lsa_team_size,
                        transport.gin_connection_full);
                } catch (...) {
                    free(buffer.p2p_ptrs);
                    buffer.p2p_ptrs = nullptr;
                    ncclCommWindowDeregister(transport.global_comm, buffer.gin_win);
                    buffer.gin_win = nullptr;
                    ncclMemFree(buffer.data_buffer);
                    buffer.data_buffer = nullptr;
                    NcclCommRegistry::instance().release(topo.topo_key);
                    transport.global_comm = nullptr;
                    throw;
                }
            }
            const ncclResult_t dev_res = ncclDevCommCreate(transport.global_comm, &reqs, &transport.dev_comm);
            if (dev_res != ncclSuccess && create_gin && transport.gin_optional && !wants_multimem) {
                if (topo.rank == 0 && comm_debug_enabled()) {
                    printf("[rank %d]: PACE optional GIN DevCommCreate returned %d; falling back\n",
                           topo.rank, static_cast<int>(dev_res));
                }
                transport.gin_active = false;
                transport.dev_comm_active = false;
            } else {
                NCCLCHECK(dev_res);
                transport.dev_comm_active = true;
                if (wants_multimem) {
                    void* mm_ptr = nullptr;
                    const ncclResult_t mm_res = try_get_lsa_multimem_ptr(buffer.gin_win, 0, &mm_ptr);
                    if (mm_res == ncclSuccess && mm_ptr != nullptr) {
                        buffer.multimem_ptr = mm_ptr;
                    }
                    if (topo.rank == 0 && comm_debug_enabled()) {
                        printf("[rank %d]: PACE LSA multimem ptr=%p (res=%d, nvl_local_ranks=%d)\n",
                               topo.rank, buffer.multimem_ptr, static_cast<int>(mm_res), topo.nvl_local_ranks);
                    }
                }
                if (create_gin) {
                    transport.gin_active = true;
                    if (transport.dev_comm.ginSignalCount < signal_count) {
                        printf("[rank %d]: ginSignalCount %d is less than signal_count %lu\n", topo.rank, transport.dev_comm.ginSignalCount, signal_count);
                        HOST_ASSERT(transport.dev_comm.ginSignalCount >= signal_count);
                    }
                    if (transport.dev_comm.ginContextCount < gin_context_count) {
                        printf("[rank %d]: ginContextCount %u is less than requested %d (per-SM exclusive QP may not be honored)\n",
                            topo.rank, transport.dev_comm.ginContextCount, gin_context_count);
                        HOST_ASSERT(transport.dev_comm.ginContextCount >= gin_context_count);
                    }
                    first_sync_func(signal_count, static_cast<uint32_t>(transport.dev_comm.ginContextCount), transport.dev_comm, launch.kstream);
                }
            }
        }
    }

    // cudaMemsetAsync (not the synchronous cudaMemset) so the zeroing is
    // ordered on launch.kstream ahead of the p2p_ptrs memcpy below — both ops
    // target the same signal_buffer and must not race. Synchronize launch.kstream
    // before Connect() returns so an immediate synchronous collective launched on
    // compute_stream never races against signal_buffer / p2p_ptrs initialization.
    CUDACHECK(cudaMemsetAsync(buffer.signal_buffer, 0, signal_bytes, launch.kstream));
    CUDACHECK(cudaMemcpyAsync(buffer.signal_buffer, buffer.p2p_ptrs, topo.nvl_local_ranks * sizeof(void*), cudaMemcpyHostToDevice, launch.kstream));
    CUDACHECK(cudaStreamSynchronize(launch.kstream));

    // Kernel-arg marshaling buffers (skipped for comms that drive kernels
    // directly, e.g. EP — see LaunchContext::marshals_args).
    if (launch.marshals_args) {
        constexpr size_t arg_size = kMaxArgs * 8 * sizeof(uint64_t);
        CUDACHECK(cudaMalloc(&launch.args_gpu, arg_size));
        launch.args_host_buffer = (uint64_t*)malloc(arg_size);
        if (launch.num_sms > 0) {
            memset(launch.mparam, 0, sizeof(CUstreamBatchMemOpParams) * kMaxArgs * 8);
            for (int w = 0; w < kMaxArgs * 8; ++w) {
                launch.mparam[w].operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
                launch.mparam[w].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_64;
                launch.mparam[w].writeValue.address = reinterpret_cast<CUdeviceptr>(launch.args_gpu + w);
                launch.mparam[w].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
            }
        }
    }
    transport.active = true;
    return 0;
}

std::string Comm::ZeroSmRdmaBackendName() const {
    if (buffer.use_ipc_path || topo.n_lsa_teams <= 1) {
        return "local";
    }
    if (transport.zero_sm_uses_ib_verbs) {
        return "ib_verbs";
    }
    return "gin_cord";
}

void Comm::FillArgs(const int& u64s) {
    HOST_ASSERT(launch.num_sms > 0);

    for (int i = 0; i < u64s; ++i) {
        launch.mparam[i].writeValue.value64 = launch.args_host_buffer[i];
    }
}

void Comm::Destroy() {
    if (!transport.active) return;
    CUDACHECK(cudaFree(launch.args_gpu));

    if (buffer.use_ipc_path) {
        CUDACHECK(cudaDeviceSynchronize());

        // Mirror the Connect() IPC loop's effective-group indexing. p2p_ptrs
        // is sized nvl_local_ranks; iterate the effective group, never
        // num_local_ranks (hypernode group can span more than num_local_ranks).
        const int ipc_eff_base = (topo.rank / topo.nvl_local_ranks) * topo.nvl_local_ranks;
        const int ipc_eff_local = topo.rank - ipc_eff_base;
        for (int i = 0; i < topo.nvl_local_ranks; ++i) {
            if (i != ipc_eff_local && buffer.p2p_ptrs[i] != nullptr) {
                CUDACHECK(cudaIpcCloseMemHandle(buffer.p2p_ptrs[i]));
            }
        }
        CUDACHECK(cudaFree(buffer.data_buffer));
    } else {
        // Ensure any prior synchronous launch on compute_stream (last_launch_stream)
        // completes before tearing down VMM / multicast windows.
        SerializeCrossStream(launch.kstream);
        if (transport.zero_sm_uses_ib_verbs) {
            CUDACHECK(cudaStreamSynchronize(launch.kstream));
            CUDACHECK(cudaStreamSynchronize(launch.c1_stream));
            CUDACHECK(cudaStreamSynchronize(launch.c2_stream));
            CUDACHECK(cudaStreamSynchronize(launch.c3_stream));
            if (launch.host_sync_stream) CUDACHECK(cudaStreamSynchronize(launch.host_sync_stream));
            if (launch.ack_relay_stream) CUDACHECK(cudaStreamSynchronize(launch.ack_relay_stream));
            if (launch.c2_ack_relay_stream) CUDACHECK(cudaStreamSynchronize(launch.c2_ack_relay_stream));
            if (transport.host_cord) {
                transport.host_cord->drain();
            }
        }

        // Barrier all ranks on this (possibly shared) ncclComm so the collective
        // teardown happens in lock-step across ranks.
        NCCLCHECK(ncclAllReduce(nullptr, nullptr, 0, ncclFloat, ncclSum, transport.global_comm, launch.kstream));
        CUDACHECK(cudaStreamSynchronize(launch.kstream));

        if (transport.zero_sm_uses_ib_verbs) {
            transport.host_cord.reset();
            if (transport.ib_transport) {
                transport.ib_transport->shutdown();
                transport.ib_transport.reset();
            }
            destroy_aux_streams(launch);
            transport.zero_sm_uses_ib_verbs = false;
        }
        if (transport.dev_comm_active) {
            NCCLCHECK(ncclDevCommDestroy(transport.global_comm, &transport.dev_comm));
            transport.dev_comm_active = false;
            transport.gin_active = false;
        }
        buffer.multimem_ptr = nullptr;

        NCCLCHECK(ncclCommWindowDeregister(transport.global_comm, buffer.gin_win));

        NCCLCHECK(ncclMemFree(buffer.data_buffer));

        NcclCommRegistry::instance().release(topo.topo_key);
        transport.global_comm = nullptr;
    }

    // Do NOT cudaStreamDestroy the launch streams: they come from torch's
    // stream pool (at::cuda::getStreamFromPool), which owns a fixed set of
    // streams per device (32 high-priority) handed out round-robin. Destroying
    // them frees handles that the pool keeps handing out, so after 8 comms
    // (8 * 4 streams) the next comm reuses a dangling stream and crashes
    // (e.g. cudaMemsetAsync). torch owns the pool streams; leave them alone.
    launch.last_launch_event.reset();
    launch.last_launch_stream = nullptr;
    free(launch.mparam);
    free(buffer.p2p_ptrs);
    free(launch.args_host_buffer);
    transport.active = false;
}

Comm::~Comm() {
    if (transport.active) {
        printf("Pace Communicator is not correctly finalized\n");
        Destroy();
    }
}

}
