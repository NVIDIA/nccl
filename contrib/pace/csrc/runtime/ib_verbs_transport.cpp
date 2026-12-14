#include "runtime/ib_verbs_transport.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <unistd.h>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#define PACE_HAS_IBV_HEADERS 1
#include <infiniband/verbs.h>
#endif
#endif

namespace pace {

namespace {

constexpr int kDefaultMaxSendWr = 512;
constexpr size_t kAtomicSinkBytes = 4096;
constexpr size_t kAtomicSinkMask = (kAtomicSinkBytes / sizeof(uint64_t)) - 1;

bool pace_debug_enabled() {
    const char* v = std::getenv("PACE_DEBUG");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

const char* getenv_pair(const char* primary, const char* fallback) {
    const char* v = std::getenv(primary);
    if (v != nullptr && v[0] != '\0') return v;
    if (fallback != nullptr) {
        v = std::getenv(fallback);
        if (v != nullptr && v[0] != '\0') return v;
    }
    return nullptr;
}

int getenv_int_pair(const char* primary, const char* fallback, int default_val) {
    const char* v = getenv_pair(primary, fallback);
    if (v == nullptr) return default_val;
    char* end = nullptr;
    long parsed = std::strtol(v, &end, 10);
    if (end == v) return default_val;
    return static_cast<int>(parsed);
}

std::string read_trimmed_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    std::string line;
    std::getline(ifs, line);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    return line;
}

#if defined(PACE_HAS_IBV_HEADERS)

struct IbvSymbols {
    void* handle = nullptr;
    bool loaded = false;

    struct ibv_device** (*fn_get_device_list)(int* num_devices) = nullptr;
    void (*fn_free_device_list)(struct ibv_device** list) = nullptr;
    const char* (*fn_get_device_name)(struct ibv_device* device) = nullptr;
    struct ibv_context* (*fn_open_device)(struct ibv_device* device) = nullptr;
    int (*fn_close_device)(struct ibv_context* context) = nullptr;
    int (*fn_query_device)(struct ibv_context* context, struct ibv_device_attr* device_attr) = nullptr;
    int (*fn_query_port)(struct ibv_context* context, uint8_t port_num, struct ibv_port_attr* port_attr) = nullptr;
    int (*fn_query_gid)(struct ibv_context* context, uint8_t port_num, int index, union ibv_gid* gid) = nullptr;
    struct ibv_pd* (*fn_alloc_pd)(struct ibv_context* context) = nullptr;
    int (*fn_dealloc_pd)(struct ibv_pd* pd) = nullptr;
    struct ibv_mr* (*fn_reg_mr)(struct ibv_pd* pd, void* addr, size_t length, int access) = nullptr;
    struct ibv_mr* (*fn_reg_mr_iova2)(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova, unsigned int access) = nullptr;
    struct ibv_mr* (*fn_reg_dmabuf_mr)(struct ibv_pd* pd, uint64_t offset, size_t length, uint64_t iova, int fd, int access) = nullptr;
    struct ibv_mr* (*fn_mlx5dv_reg_dmabuf_mr)(struct ibv_pd* pd, uint64_t offset, size_t length, uint64_t iova, int fd, int access, uint32_t mlx5_access) = nullptr;
    int (*fn_mlx5dv_get_data_direct_sysfs_path)(struct ibv_context* context, char* buf, size_t buf_len) = nullptr;
    int (*fn_dereg_mr)(struct ibv_mr* mr) = nullptr;
    struct ibv_cq* (*fn_create_cq)(struct ibv_context* context, int cqe, void* cq_context, struct ibv_comp_channel* channel, int comp_vector) = nullptr;
    int (*fn_destroy_cq)(struct ibv_cq* cq) = nullptr;
    struct ibv_qp* (*fn_create_qp)(struct ibv_pd* pd, struct ibv_qp_init_attr* qp_init_attr) = nullptr;
    int (*fn_destroy_qp)(struct ibv_qp* qp) = nullptr;
    int (*fn_modify_qp)(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask) = nullptr;
    void (*fn_ack_cq_events)(struct ibv_cq* cq, unsigned int nevents) = nullptr;
};

const IbvSymbols& get_ibv_symbols() {
    static IbvSymbols syms;
    static std::once_flag once;
    std::call_once(once, []() {
        syms.handle = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!syms.handle) {
            syms.handle = dlopen("libibverbs.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (!syms.handle) return;

        auto load_sym = [](void* h, const char* name, auto& fn_ptr) -> bool {
            void* p = dlsym(h, name);
            if (!p) return false;
            fn_ptr = reinterpret_cast<std::remove_reference_t<decltype(fn_ptr)>>(p);
            return true;
        };

        bool ok = true;
        ok &= load_sym(syms.handle, "ibv_get_device_list", syms.fn_get_device_list);
        ok &= load_sym(syms.handle, "ibv_free_device_list", syms.fn_free_device_list);
        ok &= load_sym(syms.handle, "ibv_get_device_name", syms.fn_get_device_name);
        ok &= load_sym(syms.handle, "ibv_open_device", syms.fn_open_device);
        ok &= load_sym(syms.handle, "ibv_close_device", syms.fn_close_device);
        ok &= load_sym(syms.handle, "ibv_query_device", syms.fn_query_device);
        ok &= load_sym(syms.handle, "ibv_query_port", syms.fn_query_port);
        ok &= load_sym(syms.handle, "ibv_query_gid", syms.fn_query_gid);
        ok &= load_sym(syms.handle, "ibv_alloc_pd", syms.fn_alloc_pd);
        ok &= load_sym(syms.handle, "ibv_dealloc_pd", syms.fn_dealloc_pd);
        ok &= load_sym(syms.handle, "ibv_dereg_mr", syms.fn_dereg_mr);
        ok &= load_sym(syms.handle, "ibv_create_cq", syms.fn_create_cq);
        ok &= load_sym(syms.handle, "ibv_destroy_cq", syms.fn_destroy_cq);
        ok &= load_sym(syms.handle, "ibv_create_qp", syms.fn_create_qp);
        ok &= load_sym(syms.handle, "ibv_destroy_qp", syms.fn_destroy_qp);
        ok &= load_sym(syms.handle, "ibv_modify_qp", syms.fn_modify_qp);
        load_sym(syms.handle, "ibv_ack_cq_events", syms.fn_ack_cq_events);
        load_sym(syms.handle, "ibv_reg_mr_iova2", syms.fn_reg_mr_iova2);
        load_sym(syms.handle, "ibv_reg_mr", syms.fn_reg_mr);
        load_sym(syms.handle, "ibv_reg_dmabuf_mr", syms.fn_reg_dmabuf_mr);

        void* mlx5_handle = dlopen("libmlx5.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!mlx5_handle) mlx5_handle = dlopen("libmlx5.so", RTLD_LAZY | RTLD_LOCAL);
        if (mlx5_handle) {
            load_sym(mlx5_handle, "mlx5dv_reg_dmabuf_mr", syms.fn_mlx5dv_reg_dmabuf_mr);
            load_sym(mlx5_handle, "mlx5dv_get_data_direct_sysfs_path", syms.fn_mlx5dv_get_data_direct_sysfs_path);
        }

        if (ok && (syms.fn_reg_mr_iova2 != nullptr || syms.fn_reg_mr != nullptr)) {
            syms.loaded = true;
        }
    });
    return syms;
}

struct HcaFilterItem {
    std::string name;
    int port = -1;  // -1 = any port
};

struct HcaFilter {
    bool active = false;
    bool deny = false;
    bool exact = false;
    std::vector<HcaFilterItem> items;

    static HcaFilter parse(const char* env_val) {
        HcaFilter f;
        if (env_val == nullptr || env_val[0] == '\0') return f;
        f.active = true;
        std::string s(env_val);
        size_t pos = 0;
        if (pos < s.size() && s[pos] == '^') {
            f.deny = true;
            ++pos;
        }
        if (pos < s.size() && s[pos] == '=') {
            f.exact = true;
            ++pos;
        }
        std::stringstream ss(s.substr(pos));
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            HcaFilterItem item;
            auto colon = tok.find(':');
            if (colon != std::string::npos) {
                item.name = tok.substr(0, colon);
                item.port = std::atoi(tok.substr(colon + 1).c_str());
            } else {
                item.name = tok;
            }
            f.items.push_back(std::move(item));
        }
        if (f.items.empty()) f.active = false;
        return f;
    }

    bool matches(const std::string& hca_name, int port_num) const {
        if (!active) return true;
        bool matched = false;
        for (const auto& item : items) {
            bool name_ok = exact
                ? (hca_name == item.name)
                : (hca_name.compare(0, item.name.size(), item.name) == 0);
            bool port_ok = (item.port < 0 || item.port == port_num);
            if (name_ok && port_ok) {
                matched = true;
                break;
            }
        }
        return deny ? !matched : matched;
    }
};

std::vector<std::string> split_path(const std::string& p) {
    std::vector<std::string> parts;
    std::stringstream ss(p);
    std::string seg;
    while (std::getline(ss, seg, '/')) {
        if (!seg.empty()) parts.push_back(seg);
    }
    return parts;
}

int read_sysfs_numa_node(const std::string& path) {
    std::string s = read_trimmed_file(path);
    if (s.empty()) return -1;
    char* end = nullptr;
    long val = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || val < 0) return -1;
    return static_cast<int>(val);
}

int gpu_numa_node(int cuda_device_id) {
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), cuda_device_id) != cudaSuccess) {
        return -1;
    }
    std::string bdf(bus_id);
    for (char& c : bdf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return read_sysfs_numa_node("/sys/bus/pci/devices/" + bdf + "/numa_node");
}

int hca_numa_node(const std::string& hca_name) {
    return read_sysfs_numa_node("/sys/class/infiniband/" + hca_name + "/device/numa_node");
}

int gpu_index_within_numa(int cuda_device_id, int my_numa) {
    if (my_numa < 0) return std::max(0, cuda_device_id);
    int idx = 0;
    for (int d = 0; d < cuda_device_id; ++d) {
        if (gpu_numa_node(d) == my_numa) ++idx;
    }
    return idx;
}

int sysfs_pcie_distance(int cuda_device_id, const std::string& hca_name, const std::string& data_direct_sysfs = "") {
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), cuda_device_id) != cudaSuccess) {
        return 1000;
    }
    std::string bdf(bus_id);
    for (char& c : bdf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::string gpu_link = "/sys/bus/pci/devices/" + bdf;
    std::string nic_link;
    if (!data_direct_sysfs.empty()) {
        if (data_direct_sysfs.rfind("/sys/", 0) == 0) {
            nic_link = data_direct_sysfs;
        } else if (data_direct_sysfs[0] == '/') {
            nic_link = "/sys" + data_direct_sysfs;
        } else {
            nic_link = "/sys/" + data_direct_sysfs;
        }
    } else {
        nic_link = "/sys/class/infiniband/" + hca_name + "/device";
    }

    char gpu_real[PATH_MAX] = {};
    char nic_real[PATH_MAX] = {};
    if (!realpath(gpu_link.c_str(), gpu_real) || !realpath(nic_link.c_str(), nic_real)) {
        return 1000;
    }
    auto g = split_path(gpu_real);
    auto n = split_path(nic_real);
    size_t common = 0;
    while (common < g.size() && common < n.size() && g[common] == n[common]) {
        ++common;
    }
    return static_cast<int>((g.size() - common) + (n.size() - common));
}

bool gid_is_zero(const union ibv_gid& g) {
    for (int i = 0; i < 16; ++i) {
        if (g.raw[i] != 0) return false;
    }
    return true;
}

bool gid_is_ipv4_mapped(const union ibv_gid& g) {
    for (int i = 0; i < 10; ++i) {
        if (g.raw[i] != 0) return false;
    }
    return g.raw[10] == 0xff && g.raw[11] == 0xff;
}

int select_gid_index(
    const IbvSymbols& syms,
    struct ibv_context* ctx,
    const std::string& hca_name,
    uint8_t port_num,
    const struct ibv_port_attr& port_attr,
    union ibv_gid* out_gid) {
    int env_gid = getenv_int_pair("PACE_IB_GID_INDEX", "NCCL_IB_GID_INDEX", -1);
    if (env_gid >= 0) {
        if (env_gid < port_attr.gid_tbl_len &&
            syms.fn_query_gid(ctx, port_num, env_gid, out_gid) == 0) {
            return env_gid;
        }
        return -1;
    }

    if (port_attr.link_layer != IBV_LINK_LAYER_ETHERNET) {
        // InfiniBand uses LID routing by default unless GID index is forced.
        std::memset(out_gid, 0, sizeof(*out_gid));
        return -1;
    }

    int best_rocev2_v4 = -1;
    int best_rocev2_any = -1;
    int best_any = -1;
    union ibv_gid g_v4{}, g_v2{}, g_any{};

    for (int idx = 0; idx < port_attr.gid_tbl_len; ++idx) {
        union ibv_gid g{};
        if (syms.fn_query_gid(ctx, port_num, idx, &g) != 0) continue;
        if (gid_is_zero(g)) continue;

        std::string type_path = "/sys/class/infiniband/" + hca_name +
                                "/ports/" + std::to_string(port_num) +
                                "/gid_attrs/types/" + std::to_string(idx);
        std::string type_str = read_trimmed_file(type_path);
        const bool is_rocev2 = (type_str.find("RoCE v2") != std::string::npos);

        if (is_rocev2 && gid_is_ipv4_mapped(g) && best_rocev2_v4 < 0) {
            best_rocev2_v4 = idx;
            g_v4 = g;
            break;
        }
        if (is_rocev2 && best_rocev2_any < 0) {
            best_rocev2_any = idx;
            g_v2 = g;
        }
        if (best_any < 0) {
            best_any = idx;
            g_any = g;
        }
    }

    if (best_rocev2_v4 >= 0) {
        *out_gid = g_v4;
        return best_rocev2_v4;
    }
    if (best_rocev2_any >= 0) {
        *out_gid = g_v2;
        return best_rocev2_any;
    }
    if (best_any >= 0) {
        *out_gid = g_any;
        return best_any;
    }
    return -1;
}

struct RankExchangeHeader {
    uint64_t data_addr;
    uint32_t data_rkey;
    uint32_t num_signals;
    uint64_t sig_addr;
    uint32_t sig_rkey;
    uint16_t lid;
    uint8_t mtu;
    uint8_t link_layer;
    uint8_t gid[16];
    uint8_t gid_valid;
    uint8_t num_qps_per_peer;
    uint16_t num_entries;
    uint32_t reserved;
};

struct QpExchangeEntry {
    int32_t dst_world_rank;
    uint32_t qp_idx;
    uint32_t qpn;
    uint32_t psn;
};

struct SqRingEntry {
    uint64_t user_wr_id = 0;
    uint8_t wr_count = 0;  // 1 for single WR, 2 for chained write+atomic
};

struct SqRingState {
    struct ibv_qp* qp = nullptr;
    int max_send_wr = 0;
    int inflight = 0;
    uint64_t head = 0;
    uint64_t tail = 0;
    std::vector<SqRingEntry> entries;
};

struct PeerState {
    int world_rank = -1;
    uint64_t remote_addr = 0;
    uint32_t remote_rkey = 0;
    uint64_t remote_sig_addr = 0;
    uint32_t remote_sig_rkey = 0;
    size_t remote_num_signals = 0;
    std::vector<SqRingState> qps;
};

inline uint64_t encode_sq_wr_id(uint32_t peer_idx, uint32_t qp_idx, uint32_t ring_pos) {
    return (static_cast<uint64_t>(peer_idx) << 32) |
           (static_cast<uint64_t>(qp_idx) << 20) |
           static_cast<uint64_t>(ring_pos & 0xFFFFFu);
}

inline void decode_sq_wr_id(uint64_t wr_id, int* peer_idx, int* qp_idx, uint32_t* ring_pos) {
    *peer_idx = static_cast<int>(wr_id >> 32);
    *qp_idx = static_cast<int>((wr_id >> 20) & 0xFFFu);
    *ring_pos = static_cast<uint32_t>(wr_id & 0xFFFFFu);
}

bool nccl_allreduce_int(
    ncclComm_t nccl_comm,
    cudaStream_t stream,
    int local_val,
    ncclRedOp_t op,
    int* out_val) {
    int* d_buf = nullptr;
    if (cudaMalloc(&d_buf, 2 * sizeof(int)) != cudaSuccess) return false;
    bool ok = true;
    if (cudaMemcpyAsync(d_buf, &local_val, sizeof(int), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        ncclAllReduce(d_buf, d_buf + 1, 1, ncclInt, op, nccl_comm, stream) != ncclSuccess ||
        cudaMemcpyAsync(out_val, d_buf + 1, sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        ok = false;
    }
    cudaFree(d_buf);
    return ok;
}

#endif  // PACE_HAS_IBV_HEADERS

}  // namespace

struct IbVerbsTransport::Impl {
    std::string last_error;
    std::string hca_name;
    std::string nic_cpulist;
    int port_num = 0;
    bool gdr_flush_enabled = false;
    bool used_dmabuf = false;
    bool used_data_direct = false;
    int num_qps_per_peer = 1;
    uint64_t* sig_buf = nullptr;
    uint64_t sig_dev_addr = 0;
    size_t sig_count = 0;

#if defined(PACE_HAS_IBV_HEADERS)
    struct ibv_context* ctx = nullptr;
    struct ibv_pd* pd = nullptr;
    struct ibv_mr* data_mr = nullptr;
    struct ibv_mr* sig_mr = nullptr;
    uint64_t* atomic_sink_buf = nullptr;
    struct ibv_mr* atomic_sink_mr = nullptr;
    uint64_t atomic_sink_cursor = 0;
    struct ibv_cq* send_cq = nullptr;

    // Optional loopback flush QP & host sink buffer for GPUDirect RDMA HBM visibility.
    static constexpr int kFlushQpDepth = 64;
    struct ibv_cq* flush_cq = nullptr;
    struct ibv_qp* flush_qp = nullptr;
    void* flush_host_buf = nullptr;
    struct ibv_mr* flush_host_mr = nullptr;
    int flush_inflight = 0;

    void* data_buf = nullptr;
    size_t data_size = 0;

    uint16_t lid = 0;
    uint8_t mtu = IBV_MTU_4096;
    uint8_t link_layer = IBV_LINK_LAYER_INFINIBAND;
    int gid_index = -1;
    union ibv_gid gid{};

    int sl = 0;
    int tc = 0;
    int timeout = 20;
    int retry_cnt = 7;
    int rnr_retry = 7;
    int max_send_wr = kDefaultMaxSendWr;
    int max_qp_rd_atomic = 1;
    int max_cqe = 0;

    std::vector<PeerState> peers;

    bool transition_qp(
        struct ibv_qp* qp,
        uint32_t local_psn,
        uint32_t remote_qpn,
        uint32_t remote_psn,
        uint16_t remote_lid,
        uint8_t remote_mtu,
        const uint8_t remote_gid[16],
        bool use_grh,
        int access_flags,
        uint8_t rd_atomic_depth) {
        const auto& syms = get_ibv_symbols();

        struct ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = static_cast<uint8_t>(port_num);
        attr.qp_access_flags = access_flags;
        int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        if (syms.fn_modify_qp(qp, &attr, mask) != 0) {
            last_error = std::string("ibv_modify_qp(INIT) failed: ") + std::strerror(errno);
            return false;
        }

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = static_cast<enum ibv_mtu>(std::min<int>(mtu, remote_mtu));
        attr.dest_qp_num = remote_qpn;
        attr.rq_psn = remote_psn;
        attr.max_dest_rd_atomic = rd_atomic_depth;
        attr.min_rnr_timer = 12;
        attr.ah_attr.sl = static_cast<uint8_t>(sl);
        attr.ah_attr.src_path_bits = 0;
        attr.ah_attr.port_num = static_cast<uint8_t>(port_num);
        if (use_grh) {
            attr.ah_attr.is_global = 1;
            attr.ah_attr.dlid = 0;
            std::memcpy(attr.ah_attr.grh.dgid.raw, remote_gid, 16);
            attr.ah_attr.grh.flow_label = 0;
            attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index >= 0 ? gid_index : 0);
            attr.ah_attr.grh.hop_limit = 255;
            attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(tc);
        } else {
            attr.ah_attr.is_global = 0;
            attr.ah_attr.dlid = remote_lid;
        }
        mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (syms.fn_modify_qp(qp, &attr, mask) != 0) {
            last_error = std::string("ibv_modify_qp(RTR) failed: ") + std::strerror(errno);
            return false;
        }

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = static_cast<uint8_t>(timeout);
        attr.retry_cnt = static_cast<uint8_t>(retry_cnt);
        attr.rnr_retry = static_cast<uint8_t>(rnr_retry);
        attr.sq_psn = local_psn;
        attr.max_rd_atomic = rd_atomic_depth;
        mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
               IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
        if (syms.fn_modify_qp(qp, &attr, mask) != 0) {
            last_error = std::string("ibv_modify_qp(RTS) failed: ") + std::strerror(errno);
            return false;
        }
        return true;
    }

    void setup_flush_qp() {
        const char* env_flush = std::getenv("PACE_IB_GDR_FLUSH");
        if (env_flush != nullptr && std::strcmp(env_flush, "0") == 0) {
            gdr_flush_enabled = false;
            return;
        }
        const auto& syms = get_ibv_symbols();
        flush_cq = syms.fn_create_cq(ctx, kFlushQpDepth * 2, nullptr, nullptr, 0);
        if (!flush_cq) return;

        struct ibv_qp_init_attr init_attr{};
        init_attr.send_cq = flush_cq;
        init_attr.recv_cq = flush_cq;
        init_attr.qp_type = IBV_QPT_RC;
        init_attr.sq_sig_all = 0;
        init_attr.cap.max_send_wr = kFlushQpDepth;
        init_attr.cap.max_recv_wr = 1;
        init_attr.cap.max_send_sge = 1;
        init_attr.cap.max_recv_sge = 1;
        flush_qp = syms.fn_create_qp(pd, &init_attr);
        if (!flush_qp) {
            syms.fn_destroy_cq(flush_cq);
            flush_cq = nullptr;
            return;
        }

        const bool use_grh = (link_layer == IBV_LINK_LAYER_ETHERNET || gid_index >= 0);
        const uint32_t psn = 0x12345u;
        const uint8_t flush_rd_depth = static_cast<uint8_t>(std::clamp(max_qp_rd_atomic, 1, 16));
        if (!transition_qp(
                flush_qp, psn, flush_qp->qp_num, psn, lid, mtu, gid.raw, use_grh,
                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ, flush_rd_depth)) {
            syms.fn_destroy_qp(flush_qp);
            syms.fn_destroy_cq(flush_cq);
            flush_qp = nullptr;
            flush_cq = nullptr;
            gdr_flush_enabled = false;
            last_error.clear();
            return;
        }

        if (posix_memalign(&flush_host_buf, 64, 64) != 0 || !flush_host_buf) {
            flush_host_buf = nullptr;
            syms.fn_destroy_qp(flush_qp);
            syms.fn_destroy_cq(flush_cq);
            flush_qp = nullptr;
            flush_cq = nullptr;
            return;
        }
        std::memset(flush_host_buf, 0, 64);
        if (syms.fn_reg_mr_iova2) {
            flush_host_mr = syms.fn_reg_mr_iova2(
                pd, flush_host_buf, 64, reinterpret_cast<uint64_t>(flush_host_buf), IBV_ACCESS_LOCAL_WRITE);
        } else if (syms.fn_reg_mr) {
            flush_host_mr = syms.fn_reg_mr(pd, flush_host_buf, 64, IBV_ACCESS_LOCAL_WRITE);
        }
        if (!flush_host_mr) {
            free(flush_host_buf);
            flush_host_buf = nullptr;
            syms.fn_destroy_qp(flush_qp);
            syms.fn_destroy_cq(flush_cq);
            flush_qp = nullptr;
            flush_cq = nullptr;
            return;
        }
        gdr_flush_enabled = true;
    }

    bool post_rdma_write_impl(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        uint64_t user_wr_id,
        bool signaled,
        int qp_hint) {
        if (peer_idx < 0 || peer_idx >= static_cast<int>(peers.size())) return false;
        auto& peer = peers[peer_idx];
        if (peer.qps.empty()) return false;
        if (bytes > 0 && (!data_mr || !data_buf)) {
            last_error = "post_rdma_write called without GPU data MR";
            return false;
        }
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % static_cast<int>(peer.qps.size());
        auto& q = peer.qps[qp_idx];
        if (q.inflight + 1 > q.max_send_wr) {
            return false;
        }

        const uint32_t cap = static_cast<uint32_t>(q.entries.size());
        const uint32_t ring_pos = static_cast<uint32_t>(q.tail % cap);
        q.entries[ring_pos].user_wr_id = user_wr_id;
        q.entries[ring_pos].wr_count = 1;

        struct ibv_sge sge{};
        struct ibv_send_wr wr{};
        wr.wr_id = encode_sq_wr_id(static_cast<uint32_t>(peer_idx), static_cast<uint32_t>(qp_idx), ring_pos);
        wr.next = nullptr;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
        wr.wr.rdma.remote_addr = peer.remote_addr + remote_off;
        wr.wr.rdma.rkey = peer.remote_rkey;
        if (bytes > 0) {
            sge.addr = reinterpret_cast<uint64_t>(data_buf) + local_off;
            sge.length = static_cast<uint32_t>(bytes);
            sge.lkey = data_mr->lkey;
            wr.sg_list = &sge;
            wr.num_sge = 1;
        } else {
            wr.sg_list = nullptr;
            wr.num_sge = 0;
        }

        struct ibv_send_wr* bad_wr = nullptr;
        if (ibv_post_send(q.qp, &wr, &bad_wr) != 0) {
            q.entries[ring_pos].wr_count = 0;
            last_error = std::string("ibv_post_send(rdma_write) failed: ") + std::strerror(errno);
            return false;
        }
        ++q.tail;
        ++q.inflight;
        return true;
    }

    bool post_rdma_write_atomic_fa_impl(
        int peer_idx,
        size_t local_off,
        size_t remote_off,
        size_t bytes,
        size_t remote_sig_idx,
        uint64_t add_val,
        uint64_t user_wr_id,
        bool signaled,
        int qp_hint) {
        if (peer_idx < 0 || peer_idx >= static_cast<int>(peers.size())) return false;
        auto& peer = peers[peer_idx];
        if (peer.qps.empty()) return false;
        if (!atomic_sink_mr || !atomic_sink_buf) {
            last_error = "post_rdma_write_atomic_fa called before allocate_signal_buffer";
            return false;
        }
        if (remote_sig_idx >= peer.remote_num_signals) {
            last_error = "remote_sig_idx out of range";
            return false;
        }
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % static_cast<int>(peer.qps.size());
        auto& q = peer.qps[qp_idx];
        const int need_wr = (bytes > 0) ? 2 : 1;
        if (q.inflight + need_wr > q.max_send_wr) {
            return false;
        }

        const uint32_t cap = static_cast<uint32_t>(q.entries.size());
        const uint32_t ring_pos = static_cast<uint32_t>(q.tail % cap);
        q.entries[ring_pos].user_wr_id = user_wr_id;
        q.entries[ring_pos].wr_count = static_cast<uint8_t>(need_wr);

        const uint64_t encoded_wr_id =
            encode_sq_wr_id(static_cast<uint32_t>(peer_idx), static_cast<uint32_t>(qp_idx), ring_pos);
        const size_t sink_slot = static_cast<size_t>(atomic_sink_cursor++ & kAtomicSinkMask);

        struct ibv_sge sge_atomic{};
        sge_atomic.addr = reinterpret_cast<uint64_t>(atomic_sink_buf + sink_slot);
        sge_atomic.length = sizeof(uint64_t);
        sge_atomic.lkey = atomic_sink_mr->lkey;

        struct ibv_send_wr wr_atomic{};
        wr_atomic.wr_id = encoded_wr_id;
        wr_atomic.next = nullptr;
        wr_atomic.sg_list = &sge_atomic;
        wr_atomic.num_sge = 1;
        wr_atomic.opcode = IBV_WR_ATOMIC_FETCH_AND_ADD;
        wr_atomic.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
        wr_atomic.wr.atomic.remote_addr =
            peer.remote_sig_addr + remote_sig_idx * sizeof(uint64_t);
        wr_atomic.wr.atomic.compare_add = add_val;
        wr_atomic.wr.atomic.rkey = peer.remote_sig_rkey;

        struct ibv_send_wr* head_wr = &wr_atomic;
        struct ibv_sge sge_data{};
        struct ibv_send_wr wr_data{};
        if (bytes > 0) {
            if (!data_mr || !data_buf) {
                q.entries[ring_pos].wr_count = 0;
                last_error = "post_rdma_write_atomic_fa(bytes > 0) called without GPU data MR";
                return false;
            }
            sge_data.addr = reinterpret_cast<uint64_t>(data_buf) + local_off;
            sge_data.length = static_cast<uint32_t>(bytes);
            sge_data.lkey = data_mr->lkey;

            wr_data.wr_id = encoded_wr_id;
            wr_data.next = &wr_atomic;
            wr_data.sg_list = &sge_data;
            wr_data.num_sge = 1;
            wr_data.opcode = IBV_WR_RDMA_WRITE;
            wr_data.send_flags = 0;
            wr_data.wr.rdma.remote_addr = peer.remote_addr + remote_off;
            wr_data.wr.rdma.rkey = peer.remote_rkey;
            head_wr = &wr_data;
        }

        struct ibv_send_wr* bad_wr = nullptr;
        if (ibv_post_send(q.qp, head_wr, &bad_wr) != 0) {
            q.entries[ring_pos].wr_count = 0;
            last_error = std::string("ibv_post_send(atomic_fa) failed: ") + std::strerror(errno);
            return false;
        }
        ++q.tail;
        q.inflight += need_wr;
        return true;
    }

    bool post_signal_inline_impl(
        int peer_idx,
        size_t remote_sig_idx,
        uint64_t sig_val,
        uint64_t user_wr_id,
        bool signaled,
        int qp_hint) {
        if (peer_idx < 0 || peer_idx >= static_cast<int>(peers.size())) return false;
        auto& peer = peers[peer_idx];
        if (peer.qps.empty() || peer.remote_sig_addr == 0 || !atomic_sink_buf || !atomic_sink_mr) {
            last_error = "post_signal_inline called without registered signal buffer";
            return false;
        }
        const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % static_cast<int>(peer.qps.size());
        auto& q = peer.qps[qp_idx];
        if (!q.qp) return false;
        if (q.inflight + 1 > q.max_send_wr) return false;

        const uint32_t cap = static_cast<uint32_t>(q.entries.size());
        const uint32_t ring_pos = static_cast<uint32_t>(q.tail % cap);
        q.entries[ring_pos].user_wr_id = user_wr_id;
        q.entries[ring_pos].wr_count = 1;

        const size_t sink_idx = static_cast<size_t>(atomic_sink_cursor++ & kAtomicSinkMask);
        atomic_sink_buf[sink_idx] = sig_val;

        struct ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(&atomic_sink_buf[sink_idx]);
        sge.length = sizeof(uint64_t);
        sge.lkey = atomic_sink_mr->lkey;

        struct ibv_send_wr wr{};
        wr.wr_id = encode_sq_wr_id(
            static_cast<uint32_t>(peer_idx), static_cast<uint32_t>(qp_idx), ring_pos);
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_INLINE | (signaled ? IBV_SEND_SIGNALED : 0);
        wr.wr.rdma.remote_addr = peer.remote_sig_addr + remote_sig_idx * sizeof(uint64_t);
        wr.wr.rdma.rkey = peer.remote_sig_rkey;

        struct ibv_send_wr* bad_wr = nullptr;
        if (ibv_post_send(q.qp, &wr, &bad_wr) != 0) {
            q.entries[ring_pos].wr_count = 0;
            last_error = std::string("ibv_post_send(signal_inline) failed: ") + std::strerror(errno);
            return false;
        }
        ++q.tail;
        q.inflight += 1;
        return true;
    }

    int poll_send_cq_impl(uint64_t* out_wr_ids, int max_wc) {
        if (!send_cq || max_wc <= 0) return 0;
        constexpr int kBatch = 64;
        struct ibv_wc wcs[kBatch];
        const int to_poll = std::min(max_wc, kBatch);
        const int n = ibv_poll_cq(send_cq, to_poll, wcs);
        if (n < 0) {
            last_error = "ibv_poll_cq(send_cq) returned error";
            return -1;
        }
        int out_n = 0;
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                last_error = "IB send WC failed with status=" + std::to_string(static_cast<int>(wcs[i].status));
                return -1;
            }
            int peer_idx = 0, qp_idx = 0;
            uint32_t ring_pos = 0;
            decode_sq_wr_id(wcs[i].wr_id, &peer_idx, &qp_idx, &ring_pos);
            if (peer_idx >= 0 && peer_idx < static_cast<int>(peers.size()) &&
                qp_idx >= 0 && qp_idx < static_cast<int>(peers[peer_idx].qps.size())) {
                auto& q = peers[peer_idx].qps[qp_idx];
                const uint32_t cap = static_cast<uint32_t>(q.entries.size());
                if (cap > 0 && q.head != q.tail) {
                    const uint32_t head_pos = static_cast<uint32_t>(q.head % cap);
                    const uint64_t delta = static_cast<uint64_t>(((ring_pos + cap - head_pos) % cap) + 1);
                    const uint64_t active = q.tail - q.head;
                    const uint64_t count = std::min(delta, active);
                    for (uint64_t k = 0; k < count; ++k) {
                        const uint32_t idx = static_cast<uint32_t>((q.head + k) % cap);
                        q.inflight -= static_cast<int>(q.entries[idx].wr_count);
                        q.entries[idx].wr_count = 0;
                    }
                    if (q.inflight < 0) q.inflight = 0;
                    q.head += count;
                }
                if (out_wr_ids != nullptr && ring_pos < cap) {
                    out_wr_ids[out_n] = q.entries[ring_pos].user_wr_id;
                }
                ++out_n;
            }
        }
        return out_n;
    }

    void flush_gpu_recv_impl(size_t gpu_off) {
        if (!gdr_flush_enabled || !flush_qp || !flush_cq || !flush_host_mr || !data_mr) return;
        struct ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(flush_host_buf);
        sge.length = 4;
        sge.lkey = flush_host_mr->lkey;

        struct ibv_send_wr wr{};
        wr.wr_id = 0xF105ULL;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.wr.rdma.remote_addr = reinterpret_cast<uint64_t>(data_buf) + gpu_off;
        wr.wr.rdma.rkey = data_mr->rkey;

        struct ibv_send_wr* bad_wr = nullptr;
        if (ibv_post_send(flush_qp, &wr, &bad_wr) != 0) return;

        struct ibv_wc wc{};
        while (true) {
            int n = ibv_poll_cq(flush_cq, 1, &wc);
            if (n != 0) break;
        }
    }

    int post_flush_gpu_recv_async_impl(size_t gpu_off, uint64_t wr_id) {
        if (!gdr_flush_enabled || !flush_qp || !flush_cq || !flush_host_mr || !data_mr) return 0;
        if (flush_inflight >= kFlushQpDepth) return -1;
        struct ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(flush_host_buf);
        sge.length = 4;
        sge.lkey = flush_host_mr->lkey;

        struct ibv_send_wr wr{};
        wr.wr_id = wr_id;
        wr.opcode = IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.wr.rdma.remote_addr = reinterpret_cast<uint64_t>(data_buf) + gpu_off;
        wr.wr.rdma.rkey = data_mr->rkey;

        struct ibv_send_wr* bad_wr = nullptr;
        if (ibv_post_send(flush_qp, &wr, &bad_wr) != 0) {
            return -1;
        }
        ++flush_inflight;
        return 1;
    }

    int poll_flush_cq_impl(uint64_t* out_wr_ids, int max_wc) {
        if (!gdr_flush_enabled || !flush_cq || flush_inflight <= 0 || max_wc <= 0) return 0;
        constexpr int kBatch = 32;
        struct ibv_wc wcs[kBatch];
        const int to_poll = std::min(max_wc, kBatch);
        const int n = ibv_poll_cq(flush_cq, to_poll, wcs);
        if (n <= 0) return 0;
        int out_n = 0;
        for (int i = 0; i < n; ++i) {
            if (flush_inflight > 0) --flush_inflight;
            if (out_wr_ids != nullptr) {
                out_wr_ids[out_n] = wcs[i].wr_id;
            }
            ++out_n;
        }
        return out_n;
    }

    void teardown_signal_buffer() {
        const auto& syms = get_ibv_symbols();
        if (syms.loaded) {
            if (atomic_sink_mr) {
                syms.fn_dereg_mr(atomic_sink_mr);
                atomic_sink_mr = nullptr;
            }
            if (sig_mr) {
                syms.fn_dereg_mr(sig_mr);
                sig_mr = nullptr;
            }
        }
        if (atomic_sink_buf) {
            free(atomic_sink_buf);
            atomic_sink_buf = nullptr;
        }
        if (sig_buf) {
            cudaFreeHost(sig_buf);
            sig_buf = nullptr;
        }
        sig_dev_addr = 0;
        sig_count = 0;
        atomic_sink_cursor = 0;
    }

    void teardown() {
        const auto& syms = get_ibv_symbols();
        if (!syms.loaded) {
            teardown_signal_buffer();
            return;
        }

        if (flush_qp) {
            syms.fn_destroy_qp(flush_qp);
            flush_qp = nullptr;
        }
        if (flush_cq) {
            syms.fn_destroy_cq(flush_cq);
            flush_cq = nullptr;
        }
        if (flush_host_mr) {
            syms.fn_dereg_mr(flush_host_mr);
            flush_host_mr = nullptr;
        }
        if (flush_host_buf) {
            free(flush_host_buf);
            flush_host_buf = nullptr;
        }
        for (auto& p : peers) {
            for (auto& q : p.qps) {
                if (q.qp) {
                    syms.fn_destroy_qp(q.qp);
                    q.qp = nullptr;
                }
            }
        }
        peers.clear();
        if (send_cq) {
            syms.fn_destroy_cq(send_cq);
            send_cq = nullptr;
        }
        teardown_signal_buffer();
        if (data_mr) {
            syms.fn_dereg_mr(data_mr);
            data_mr = nullptr;
        }
        if (pd) {
            syms.fn_dealloc_pd(pd);
            pd = nullptr;
        }
        if (ctx) {
            syms.fn_close_device(ctx);
            ctx = nullptr;
        }
        gdr_flush_enabled = false;
    }
#endif  // PACE_HAS_IBV_HEADERS
};

IbVerbsTransport::IbVerbsTransport() : impl_(std::make_unique<Impl>()) {}

IbVerbsTransport::~IbVerbsTransport() {
    shutdown();
}

bool IbVerbsTransport::is_available() {
#if defined(PACE_HAS_IBV_HEADERS)
    const auto& syms = get_ibv_symbols();
    if (!syms.loaded) return false;
    int num_devices = 0;
    struct ibv_device** dev_list = syms.fn_get_device_list(&num_devices);
    if (!dev_list) return false;
    const bool has_dev = (num_devices > 0);
    syms.fn_free_device_list(dev_list);
    return has_dev;
#else
    return false;
#endif
}

bool IbVerbsTransport::init_device(int cuda_device_id) {
#if !defined(PACE_HAS_IBV_HEADERS)
    (void)cuda_device_id;
    impl_->last_error = "IbVerbsTransport built without <infiniband/verbs.h> or on non-Linux platform";
    return false;
#else
    const auto& syms = get_ibv_symbols();
    if (!syms.loaded) {
        impl_->last_error = "Failed to dlopen libibverbs.so.1 or resolve required ibv_* symbols";
        return false;
    }

    int num_devices = 0;
    struct ibv_device** dev_list = syms.fn_get_device_list(&num_devices);
    if (!dev_list || num_devices <= 0) {
        if (dev_list) syms.fn_free_device_list(dev_list);
        impl_->last_error = "No InfiniBand/RoCE devices found by ibv_get_device_list";
        return false;
    }

    const HcaFilter filter = HcaFilter::parse(getenv_pair("PACE_IB_HCA", "NCCL_IB_HCA"));

    struct Candidate {
        struct ibv_device* dev = nullptr;
        std::string name;
        int port = 0;
        int distance = 10000;
        int numa_penalty = 1;
        uint8_t link_layer = 0;
        uint8_t mtu = 0;
        uint16_t lid = 0;
        int gid_index = -1;
        union ibv_gid gid{};
        int max_qp_wr = kDefaultMaxSendWr;
        int max_qp_rd_atomic = 1;
        int max_cqe = 0;
    };

    const int my_gpu_numa = gpu_numa_node(cuda_device_id);
    std::vector<Candidate> candidates;
    bool skipped_no_atomic = false;

    for (int i = 0; i < num_devices; ++i) {
        const char* raw_name = syms.fn_get_device_name(dev_list[i]);
        if (!raw_name) continue;
        std::string name(raw_name);

        struct ibv_context* probe_ctx = syms.fn_open_device(dev_list[i]);
        if (!probe_ctx) continue;

        struct ibv_device_attr dev_attr{};
        if (syms.fn_query_device(probe_ctx, &dev_attr) != 0) {
            syms.fn_close_device(probe_ctx);
            continue;
        }
        if (dev_attr.atomic_cap == IBV_ATOMIC_NONE) {
            skipped_no_atomic = true;
            syms.fn_close_device(probe_ctx);
            continue;
        }

        // On ConnectX-8 / Grace-Blackwell Data-Direct systems, each HCA's Data-Direct
        // PCIe DMA path sits under the paired GPU's PCIe domain (e.g. mlx5_1 -> pci0008
        // for GPU0, mlx5_0 -> pci0009 for GPU1). Query mlx5dv_get_data_direct_sysfs_path
        // just like NCCL src/transport/net_ib/init.cc:527 so PCIe distance selects the
        // exact Data-Direct HCA attached to this GPU.
        std::string dd_sysfs;
        if (syms.fn_mlx5dv_get_data_direct_sysfs_path != nullptr &&
            getenv_int_pair("PACE_IB_DATA_DIRECT", "NCCL_IB_DATA_DIRECT", 1) != 0) {
            char dd_buf[PATH_MAX] = {};
            if (syms.fn_mlx5dv_get_data_direct_sysfs_path(probe_ctx, dd_buf, sizeof(dd_buf)) == 0 &&
                dd_buf[0] != '\0') {
                dd_sysfs = dd_buf;
            }
        }
        const int dist = sysfs_pcie_distance(cuda_device_id, name, dd_sysfs);
        const int nic_numa = hca_numa_node(name);
        const int numa_pen = (my_gpu_numa >= 0 && nic_numa >= 0 && my_gpu_numa == nic_numa) ? 0 : 1;

        for (uint8_t p = 1; p <= dev_attr.phys_port_cnt; ++p) {
            if (!filter.matches(name, static_cast<int>(p))) continue;
            struct ibv_port_attr port_attr{};
            if (syms.fn_query_port(probe_ctx, p, &port_attr) != 0) continue;
            if (port_attr.state != IBV_PORT_ACTIVE) continue;

            union ibv_gid chosen_gid{};
            const int chosen_gid_idx = select_gid_index(syms, probe_ctx, name, p, port_attr, &chosen_gid);
            if (port_attr.link_layer == IBV_LINK_LAYER_ETHERNET && chosen_gid_idx < 0) {
                continue;
            }

            Candidate c;
            c.dev = dev_list[i];
            c.name = name;
            c.port = static_cast<int>(p);
            c.distance = dist;
            c.numa_penalty = numa_pen;
            c.link_layer = port_attr.link_layer;
            c.mtu = static_cast<uint8_t>(port_attr.active_mtu);
            c.lid = port_attr.lid;
            c.gid_index = chosen_gid_idx;
            c.gid = chosen_gid;
            c.max_qp_wr = (dev_attr.max_qp_wr > 0)
                ? std::min(kDefaultMaxSendWr, dev_attr.max_qp_wr)
                : kDefaultMaxSendWr;
            c.max_qp_rd_atomic = std::min<int>(std::max<int>(dev_attr.max_qp_rd_atom, 1), 16);
            c.max_cqe = dev_attr.max_cqe;
            candidates.push_back(std::move(c));
        }
        syms.fn_close_device(probe_ctx);
    }

    if (candidates.empty()) {
        syms.fn_free_device_list(dev_list);
        impl_->last_error = skipped_no_atomic
            ? "No active IB/RoCE HCA port with RDMA atomic support matched filter (PACE_IB_HCA / NCCL_IB_HCA)"
            : "No active IB/RoCE HCA port matched filter (PACE_IB_HCA / NCCL_IB_HCA)";
        return false;
    }

    // Score each candidate by (pcie_distance, numa_mismatch_penalty, non_ib_penalty).
    // On PCIe-switch topologies (e.g. DGX H100), a single co-located HCA has the unique
    // smallest pcie_distance. On Grace-Blackwell NVLink-C2C topologies (e.g. GB300),
    // GPUs and HCAs live on separate PCI domains, so NUMA affinity narrows to the local
    // socket's HCAs and deterministic round-robin maps each GPU to its dedicated HCA.
    auto score_of = [](const Candidate& c) {
        int link_pen = (c.link_layer == IBV_LINK_LAYER_INFINIBAND) ? 0 : 1;
        return std::make_tuple(c.distance, c.numa_penalty, link_pen);
    };
    auto best_score = score_of(candidates[0]);
    for (const auto& c : candidates) {
        auto s = score_of(c);
        if (s < best_score) best_score = s;
    }
    std::vector<Candidate> tied;
    for (const auto& c : candidates) {
        if (score_of(c) == best_score) tied.push_back(c);
    }
    std::sort(tied.begin(), tied.end(), [](const Candidate& a, const Candidate& b) {
        if (a.name != b.name) return a.name < b.name;
        return a.port < b.port;
    });
    const int rr_idx = gpu_index_within_numa(cuda_device_id, my_gpu_numa);
    const Candidate best = tied[static_cast<size_t>(rr_idx) % tied.size()];

    impl_->ctx = syms.fn_open_device(best.dev);
    syms.fn_free_device_list(dev_list);
    if (!impl_->ctx) {
        impl_->last_error = "ibv_open_device failed for " + best.name;
        return false;
    }

    impl_->pd = syms.fn_alloc_pd(impl_->ctx);
    if (!impl_->pd) {
        impl_->last_error = "ibv_alloc_pd failed for " + best.name;
        impl_->teardown();
        return false;
    }

    impl_->hca_name = best.name;
    impl_->port_num = best.port;
    impl_->link_layer = best.link_layer;
    impl_->mtu = best.mtu;
    impl_->lid = best.lid;
    impl_->gid_index = best.gid_index;
    impl_->gid = best.gid;
    impl_->max_send_wr = std::max(1, best.max_qp_wr);
    impl_->max_qp_rd_atomic = best.max_qp_rd_atomic;
    impl_->max_cqe = best.max_cqe;
    impl_->nic_cpulist = read_trimmed_file("/sys/class/infiniband/" + best.name + "/device/local_cpulist");

    impl_->sl = getenv_int_pair("PACE_IB_SL", "NCCL_IB_SL", 0);
    impl_->tc = getenv_int_pair("PACE_IB_TC", "NCCL_IB_TC", 0);
    impl_->timeout = getenv_int_pair("PACE_IB_TIMEOUT", "NCCL_IB_TIMEOUT", 20);
    impl_->retry_cnt = getenv_int_pair("PACE_IB_RETRY_CNT", nullptr, 7);
    impl_->rnr_retry = getenv_int_pair("PACE_IB_RNR_RETRY", nullptr, 7);
    impl_->num_qps_per_peer = std::clamp(getenv_int_pair("PACE_IB_QPS_PER_PEER", nullptr, 4), 1, 8);

    if (pace_debug_enabled()) {
        fprintf(stderr,
                "[PACE IB] gpu=%d selected HCA=%s port=%d dist=%d link=%s gid_idx=%d mtu=%d qps_per_peer=%d max_rd_atomic=%d\n",
                cuda_device_id, impl_->hca_name.c_str(), impl_->port_num, best.distance,
                impl_->link_layer == IBV_LINK_LAYER_ETHERNET ? "RoCE" : "IB",
                impl_->gid_index, static_cast<int>(impl_->mtu), impl_->num_qps_per_peer,
                impl_->max_qp_rd_atomic);
    }
    return true;
#endif
}

bool IbVerbsTransport::register_gpu_mr(void* ptr, size_t size) {
#if !defined(PACE_HAS_IBV_HEADERS)
    (void)ptr;
    (void)size;
    impl_->last_error = "IbVerbsTransport built without <infiniband/verbs.h>";
    return false;
#else
    if (!impl_->pd || !ptr || size == 0) {
        impl_->last_error = "Invalid PD or GPU buffer for register_gpu_mr";
        return false;
    }
    const auto& syms = get_ibv_symbols();
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    impl_->data_buf = ptr;
    impl_->data_size = size;
    impl_->used_dmabuf = false;

    // 1. Primary path: Linux DMA-BUF GPUDirect RDMA (kernel >= 5.12 + CUDA >= 11.7).
    std::string dmabuf_err;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
    if (syms.fn_reg_dmabuf_mr != nullptr) {
        using CuGetHandleFn = CUresult (*)(void*, CUdeviceptr, size_t, CUmemRangeHandleType, unsigned long long);
        static CuGetHandleFn fn_get_handle = []() -> CuGetHandleFn {
            void* p = dlsym(RTLD_DEFAULT, "cuMemGetHandleForAddressRange");
            if (!p) {
                void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
                if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (h) p = dlsym(h, "cuMemGetHandleForAddressRange");
            }
            return reinterpret_cast<CuGetHandleFn>(p);
        }();
        if (fn_get_handle != nullptr) {
            const size_t page_size = static_cast<size_t>(std::max<long>(4096L, sysconf(_SC_PAGESIZE)));
            const CUdeviceptr req_ptr = reinterpret_cast<CUdeviceptr>(ptr);
            const CUdeviceptr aligned_ptr = req_ptr & ~(static_cast<CUdeviceptr>(page_size) - 1);
            const uint64_t offset_in_fd = static_cast<uint64_t>(req_ptr - aligned_ptr);
            const size_t aligned_size = ((offset_in_fd + size + page_size - 1) / page_size) * page_size;

            int access_candidates[2] = { access, access };
            int num_access = 1;
            // IBV_ACCESS_RELAXED_ORDERING (1 << 20 in libibverbs >= 1.8) improves GDR throughput.
            if (getenv_int_pair("PACE_IB_RELAXED_ORDERING", "NCCL_IB_PCI_RELAXED_ORDERING", 1) != 0) {
                access_candidates[0] = access | (1 << 20);
                access_candidates[1] = access;
                num_access = 2;
            }
            auto try_register_dmabuf = [&](unsigned long long cu_flags, bool use_data_direct) -> bool {
                int dmabuf_fd = -1;
                CUresult cu_rc = fn_get_handle(
                    &dmabuf_fd, aligned_ptr, aligned_size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, cu_flags);
                if (cu_rc != CUDA_SUCCESS || dmabuf_fd < 0) {
                    dmabuf_err = "cuMemGetHandleForAddressRange(flags=" + std::to_string(cu_flags) +
                                 ") rc=" + std::to_string(static_cast<int>(cu_rc));
                    return false;
                }
                for (int ai = 0; ai < num_access; ++ai) {
                    errno = 0;
                    if (use_data_direct && syms.fn_mlx5dv_reg_dmabuf_mr != nullptr) {
                        // MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT == (1 << 0)
                        // Register the page-aligned range matching NCCL src/transport/net_ib/reg.cc:37
                        impl_->data_mr = syms.fn_mlx5dv_reg_dmabuf_mr(
                            impl_->pd, 0ULL, aligned_size, static_cast<uint64_t>(aligned_ptr),
                            dmabuf_fd, access_candidates[ai], 1u);
                    } else if (!use_data_direct) {
                        impl_->data_mr = syms.fn_reg_dmabuf_mr(
                            impl_->pd, 0ULL, aligned_size, static_cast<uint64_t>(aligned_ptr),
                            dmabuf_fd, access_candidates[ai]);
                    }
                    if (impl_->data_mr != nullptr) {
                        close(dmabuf_fd);
                        impl_->used_dmabuf = true;
                        impl_->used_data_direct = use_data_direct;
                        return true;
                    }
                    dmabuf_err = std::string(use_data_direct ? "mlx5dv_reg_dmabuf_mr" : "ibv_reg_dmabuf_mr") +
                                 " errno=" + std::to_string(errno) + " (" + std::strerror(errno) + ")";
                    if (pace_debug_enabled()) {
                        fprintf(stderr, "[PACE IB] %s failed (access=0x%x): %s\n",
                                use_data_direct ? "mlx5dv_reg_dmabuf_mr" : "ibv_reg_dmabuf_mr",
                                access_candidates[ai], dmabuf_err.c_str());
                    }
                }
                close(dmabuf_fd);
                return false;
            };

            // 1a. Try ConnectX-8 / Grace-Blackwell Data-Direct DMA-BUF FIRST
            //     (matching NCCL src/transport/net_ib/gdaki/gin_host_gdaki.cc:123-145).
            //     Standard DMA-BUF without DATA_DIRECT routes through the host root
            //     complex (~25-35 GB/s/HCA on GB300), whereas DATA_DIRECT achieves
            //     full PCIe/XDR line rate (~95 GB/s/HCA).
#if CUDA_VERSION >= 12080
            if (syms.fn_mlx5dv_reg_dmabuf_mr != nullptr &&
                getenv_int_pair("PACE_IB_DATA_DIRECT", "NCCL_IB_DATA_DIRECT", 1) != 0 &&
                try_register_dmabuf(static_cast<unsigned long long>(CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE), true)) {
                return true;
            }
#endif
            // 1b. Fallback to standard Linux DMA-BUF (Hopper/RoCE/older drivers).
            if (try_register_dmabuf(0ULL, false)) {
                return true;
            }
        } else {
            dmabuf_err = "cuMemGetHandleForAddressRange symbol not found";
        }
    }
#endif

    // 2. Fallback path: nvidia-peermem via standard ibv_reg_mr(_iova2).
    if (syms.fn_reg_mr_iova2 != nullptr) {
        impl_->data_mr = syms.fn_reg_mr_iova2(
            impl_->pd, ptr, size, reinterpret_cast<uint64_t>(ptr), static_cast<unsigned int>(access));
    } else if (syms.fn_reg_mr != nullptr) {
        impl_->data_mr = syms.fn_reg_mr(impl_->pd, ptr, size, access);
    }

    if (!impl_->data_mr) {
        impl_->last_error = std::string("GPU MR registration failed (DMA-BUF: ") +
                            (dmabuf_err.empty() ? "unavailable" : dmabuf_err) +
                            "; ibv_reg_mr: " + std::strerror(errno) + ")";
        return false;
    }
    return true;
#endif
}

bool IbVerbsTransport::allocate_signal_buffer(size_t num_signals) {
#if !defined(PACE_HAS_IBV_HEADERS)
    (void)num_signals;
    impl_->last_error = "IbVerbsTransport built without <infiniband/verbs.h>";
    return false;
#else
    if (!impl_->pd || num_signals == 0) {
        impl_->last_error = "Invalid PD or zero signal count for allocate_signal_buffer";
        return false;
    }
    impl_->teardown_signal_buffer();

    const auto& syms = get_ibv_symbols();
    const size_t min_bytes = std::max<size_t>(64, num_signals * sizeof(uint64_t));
    const size_t alloc_bytes = (min_bytes + 4095u) & ~static_cast<size_t>(4095u);

    void* raw_sig = nullptr;
    cudaError_t cerr = cudaHostAlloc(&raw_sig, alloc_bytes, cudaHostAllocMapped);
    if (cerr != cudaSuccess || !raw_sig) {
        impl_->last_error = std::string("cudaHostAlloc(signal_buffer) failed: ") + cudaGetErrorString(cerr);
        return false;
    }
    std::memset(raw_sig, 0, alloc_bytes);

    void* dev_sig = nullptr;
    cerr = cudaHostGetDevicePointer(&dev_sig, raw_sig, 0);
    if (cerr != cudaSuccess || !dev_sig) {
        cudaFreeHost(raw_sig);
        impl_->last_error = std::string("cudaHostGetDevicePointer(signal_buffer) failed: ") + cudaGetErrorString(cerr);
        return false;
    }

    // Strict PCIe ordering: DO NOT set IBV_ACCESS_RELAXED_ORDERING on signal MR.
    const int sig_access =
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
    struct ibv_mr* sig_mr = nullptr;
    if (syms.fn_reg_mr_iova2 != nullptr) {
        sig_mr = syms.fn_reg_mr_iova2(
            impl_->pd, raw_sig, alloc_bytes, reinterpret_cast<uint64_t>(raw_sig),
            static_cast<unsigned int>(sig_access));
    } else if (syms.fn_reg_mr != nullptr) {
        sig_mr = syms.fn_reg_mr(impl_->pd, raw_sig, alloc_bytes, sig_access);
    }
    if (!sig_mr) {
        const int err_no = errno;
        cudaFreeHost(raw_sig);
        impl_->last_error = std::string("Signal MR registration failed: ") + std::strerror(err_no);
        return false;
    }

    void* sink_raw = nullptr;
    if (posix_memalign(&sink_raw, 64, kAtomicSinkBytes) != 0 || !sink_raw) {
        syms.fn_dereg_mr(sig_mr);
        cudaFreeHost(raw_sig);
        impl_->last_error = "posix_memalign(atomic_sink_buf) failed";
        return false;
    }
    std::memset(sink_raw, 0, kAtomicSinkBytes);

    struct ibv_mr* sink_mr = nullptr;
    if (syms.fn_reg_mr_iova2 != nullptr) {
        sink_mr = syms.fn_reg_mr_iova2(
            impl_->pd, sink_raw, kAtomicSinkBytes, reinterpret_cast<uint64_t>(sink_raw),
            static_cast<unsigned int>(IBV_ACCESS_LOCAL_WRITE));
    } else if (syms.fn_reg_mr != nullptr) {
        sink_mr = syms.fn_reg_mr(impl_->pd, sink_raw, kAtomicSinkBytes, IBV_ACCESS_LOCAL_WRITE);
    }
    if (!sink_mr) {
        const int err_no = errno;
        free(sink_raw);
        syms.fn_dereg_mr(sig_mr);
        cudaFreeHost(raw_sig);
        impl_->last_error = std::string("Atomic sink MR registration failed: ") + std::strerror(err_no);
        return false;
    }

    impl_->sig_buf = static_cast<uint64_t*>(raw_sig);
    impl_->sig_dev_addr = reinterpret_cast<uint64_t>(dev_sig);
    impl_->sig_count = num_signals;
    impl_->sig_mr = sig_mr;
    impl_->atomic_sink_buf = static_cast<uint64_t*>(sink_raw);
    impl_->atomic_sink_mr = sink_mr;
    impl_->atomic_sink_cursor = 0;
    return true;
#endif
}

bool IbVerbsTransport::connect_rail_peers(
    ncclComm_t nccl_comm,
    cudaStream_t stream,
    int my_rank,
    int num_ranks,
    int nvl_local_ranks) {
    const int num_nodes = num_ranks / nvl_local_ranks;
    const int node_id = my_rank / nvl_local_ranks;
    const int local_rank = my_rank % nvl_local_ranks;
    std::vector<int> peers(static_cast<size_t>(num_nodes), -1);
    for (int n = 0; n < num_nodes; ++n) {
        if (n == node_id) continue;
        peers[static_cast<size_t>(n)] = n * nvl_local_ranks + local_rank;
    }
    return connect_peers(nccl_comm, stream, my_rank, num_ranks, peers);
}

bool IbVerbsTransport::connect_peers(
    ncclComm_t nccl_comm,
    cudaStream_t stream,
    int my_rank,
    int num_ranks,
    const std::vector<int>& peer_world_ranks) {
#if !defined(PACE_HAS_IBV_HEADERS)
    (void)nccl_comm;
    (void)stream;
    (void)my_rank;
    (void)num_ranks;
    (void)peer_world_ranks;
    impl_->last_error = "IbVerbsTransport built without <infiniband/verbs.h>";
    return false;
#else
    if (!impl_->ctx || !impl_->pd || !impl_->data_mr) {
        impl_->last_error = "IbVerbsTransport::connect_peers called before init_device + register_gpu_mr";
        return false;
    }
    if (!impl_->sig_mr || !impl_->sig_buf || !impl_->atomic_sink_mr || impl_->sig_count == 0) {
        impl_->last_error = "IbVerbsTransport::connect_peers called before allocate_signal_buffer";
        return false;
    }
    const auto& syms = get_ibv_symbols();

    int local_active_peers = 0;
    for (int wr : peer_world_ranks) {
        if (wr >= 0) ++local_active_peers;
    }

    int max_peers = 0;
    if (!nccl_allreduce_int(nccl_comm, stream, local_active_peers, ncclMax, &max_peers)) {
        impl_->last_error = "ncclAllReduce(max_peers) failed during IB bootstrap";
        return false;
    }
    int min_qps = 0, max_qps = 0;
    if (!nccl_allreduce_int(nccl_comm, stream, impl_->num_qps_per_peer, ncclMin, &min_qps) ||
        !nccl_allreduce_int(nccl_comm, stream, impl_->num_qps_per_peer, ncclMax, &max_qps)) {
        impl_->last_error = "ncclAllReduce(num_qps_per_peer) failed during IB bootstrap";
        return false;
    }
    int min_rd_atomic = 0;
    if (!nccl_allreduce_int(nccl_comm, stream, impl_->max_qp_rd_atomic, ncclMin, &min_rd_atomic)) {
        impl_->last_error = "ncclAllReduce(max_qp_rd_atomic) failed during IB bootstrap";
        return false;
    }
    impl_->max_qp_rd_atomic = std::clamp(min_rd_atomic, 1, 16);
    // Use the minimum agreed QPs per peer across all ranks.
    impl_->num_qps_per_peer = std::max(1, min_qps);
    const int Q = impl_->num_qps_per_peer;

    const int total_qps = std::max(1, local_active_peers * Q);
    int send_cqe = std::max(1024, total_qps * impl_->max_send_wr);
    if (impl_->max_cqe > 0 && send_cqe > impl_->max_cqe) {
        send_cqe = impl_->max_cqe;
    }

    impl_->send_cq = syms.fn_create_cq(impl_->ctx, send_cqe, nullptr, nullptr, 0);
    bool local_qp_ok = (impl_->send_cq != nullptr);
    if (!local_qp_ok) {
        impl_->last_error = "ibv_create_cq(send_cq) failed";
    }

    impl_->peers.clear();
    impl_->peers.resize(peer_world_ranks.size());

    std::vector<QpExchangeEntry> local_entries;
    local_entries.reserve(static_cast<size_t>(max_peers) * static_cast<size_t>(Q));

    for (size_t p = 0; p < peer_world_ranks.size() && local_qp_ok; ++p) {
        const int remote_world = peer_world_ranks[p];
        impl_->peers[p].world_rank = remote_world;
        if (remote_world < 0) continue;

        impl_->peers[p].qps.resize(static_cast<size_t>(Q));
        for (int q = 0; q < Q; ++q) {
            struct ibv_qp_init_attr init_attr{};
            init_attr.send_cq = impl_->send_cq;
            init_attr.recv_cq = impl_->send_cq;  // libibverbs requires non-null recv_cq
            init_attr.qp_type = IBV_QPT_RC;
            init_attr.sq_sig_all = 0;
            init_attr.cap.max_send_wr = static_cast<uint32_t>(impl_->max_send_wr);
            init_attr.cap.max_recv_wr = 1;
            init_attr.cap.max_send_sge = 1;
            init_attr.cap.max_recv_sge = 1;

            struct ibv_qp* qp = syms.fn_create_qp(impl_->pd, &init_attr);
            if (!qp) {
                impl_->last_error = std::string("ibv_create_qp failed: ") + std::strerror(errno);
                local_qp_ok = false;
                break;
            }
            auto& qs = impl_->peers[p].qps[static_cast<size_t>(q)];
            qs.qp = qp;
            qs.max_send_wr = impl_->max_send_wr;
            qs.entries.assign(static_cast<size_t>(impl_->max_send_wr), SqRingEntry{});

            QpExchangeEntry ent{};
            ent.dst_world_rank = remote_world;
            ent.qp_idx = static_cast<uint32_t>(q);
            ent.qpn = qp->qp_num;
            ent.psn = static_cast<uint32_t>((my_rank * 997 + remote_world * 31 + q * 7) & 0xFFFFFFu);
            local_entries.push_back(ent);
        }
    }

    int global_qp_ok = 0;
    if (!nccl_allreduce_int(nccl_comm, stream, local_qp_ok ? 1 : 0, ncclMin, &global_qp_ok) ||
        global_qp_ok != 1) {
        if (impl_->last_error.empty()) {
            impl_->last_error = "Remote peer failed IB CQ/QP creation";
        }
        return false;
    }

    const size_t max_entries = static_cast<size_t>(max_peers) * static_cast<size_t>(Q);
    const size_t entry_bytes = sizeof(RankExchangeHeader) + max_entries * sizeof(QpExchangeEntry);
    std::vector<uint8_t> send_blob(entry_bytes, 0);
    std::vector<uint8_t> all_blobs(entry_bytes * static_cast<size_t>(num_ranks), 0);

    RankExchangeHeader hdr{};
    hdr.data_addr = reinterpret_cast<uint64_t>(impl_->data_buf);
    hdr.data_rkey = impl_->data_mr->rkey;
    hdr.num_signals = static_cast<uint32_t>(impl_->sig_count);
    hdr.sig_addr = reinterpret_cast<uint64_t>(impl_->sig_buf);
    hdr.sig_rkey = impl_->sig_mr->rkey;
    hdr.lid = impl_->lid;
    hdr.mtu = impl_->mtu;
    hdr.link_layer = impl_->link_layer;
    std::memcpy(hdr.gid, impl_->gid.raw, 16);
    hdr.gid_valid = (impl_->gid_index >= 0) ? 1 : 0;
    hdr.num_qps_per_peer = static_cast<uint8_t>(Q);
    hdr.num_entries = static_cast<uint16_t>(local_entries.size());
    std::memcpy(send_blob.data(), &hdr, sizeof(hdr));
    if (!local_entries.empty()) {
        std::memcpy(
            send_blob.data() + sizeof(hdr),
            local_entries.data(),
            local_entries.size() * sizeof(QpExchangeEntry));
    }

    void* d_send = nullptr;
    void* d_recv = nullptr;
    if (cudaMalloc(&d_send, entry_bytes) != cudaSuccess ||
        cudaMalloc(&d_recv, entry_bytes * static_cast<size_t>(num_ranks)) != cudaSuccess) {
        if (d_send) cudaFree(d_send);
        if (d_recv) cudaFree(d_recv);
        impl_->last_error = "cudaMalloc failed for IB QP metadata ncclAllGather";
        return false;
    }

    bool gather_ok =
        cudaMemcpyAsync(d_send, send_blob.data(), entry_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
        ncclAllGather(d_send, d_recv, entry_bytes, ncclUint8, nccl_comm, stream) == ncclSuccess &&
        cudaMemcpyAsync(all_blobs.data(), d_recv, all_blobs.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess;
    cudaFree(d_send);
    cudaFree(d_recv);
    if (!gather_ok) {
        impl_->last_error = "ncclAllGather failed for IB QP metadata exchange";
        return false;
    }

    const int data_qp_access =
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
    const uint8_t rd_atomic_depth = static_cast<uint8_t>(impl_->max_qp_rd_atomic);

    bool local_connect_ok = true;
    for (size_t p = 0; p < impl_->peers.size() && local_connect_ok; ++p) {
        const int remote_world = impl_->peers[p].world_rank;
        if (remote_world < 0) continue;
        if (remote_world >= num_ranks) {
            impl_->last_error = "Invalid remote world rank " + std::to_string(remote_world);
            local_connect_ok = false;
            break;
        }

        const uint8_t* rbase = all_blobs.data() + static_cast<size_t>(remote_world) * entry_bytes;
        RankExchangeHeader rhdr{};
        std::memcpy(&rhdr, rbase, sizeof(rhdr));
        impl_->peers[p].remote_addr = rhdr.data_addr;
        impl_->peers[p].remote_rkey = rhdr.data_rkey;
        impl_->peers[p].remote_sig_addr = rhdr.sig_addr;
        impl_->peers[p].remote_sig_rkey = rhdr.sig_rkey;
        impl_->peers[p].remote_num_signals = static_cast<size_t>(rhdr.num_signals);
        if (rhdr.sig_addr == 0 || rhdr.num_signals == 0) {
            impl_->last_error = "Remote rank " + std::to_string(remote_world) + " advertised empty signal MR";
            local_connect_ok = false;
            break;
        }

        const auto* rentries = reinterpret_cast<const QpExchangeEntry*>(rbase + sizeof(rhdr));
        for (int q = 0; q < Q && local_connect_ok; ++q) {
            bool found_remote = false;
            uint32_t remote_qpn = 0;
            uint32_t remote_psn = 0;
            for (uint16_t e = 0; e < rhdr.num_entries; ++e) {
                if (rentries[e].dst_world_rank == my_rank && rentries[e].qp_idx == static_cast<uint32_t>(q)) {
                    remote_qpn = rentries[e].qpn;
                    remote_psn = rentries[e].psn;
                    found_remote = true;
                    break;
                }
            }
            if (!found_remote) {
                impl_->last_error = "Missing matching remote QP entry from rank " + std::to_string(remote_world);
                local_connect_ok = false;
                break;
            }
            const uint32_t local_psn = static_cast<uint32_t>((my_rank * 997 + remote_world * 31 + q * 7) & 0xFFFFFFu);
            const bool use_grh = (impl_->link_layer == IBV_LINK_LAYER_ETHERNET ||
                                  rhdr.link_layer == IBV_LINK_LAYER_ETHERNET ||
                                  impl_->gid_index >= 0 || rhdr.gid_valid != 0);
            if (!impl_->transition_qp(
                    impl_->peers[p].qps[static_cast<size_t>(q)].qp,
                    local_psn, remote_qpn, remote_psn,
                    rhdr.lid, rhdr.mtu, rhdr.gid, use_grh,
                    data_qp_access, rd_atomic_depth)) {
                local_connect_ok = false;
                break;
            }
        }
    }

    if (local_connect_ok) {
        impl_->setup_flush_qp();
    }

    // Collective barrier + consensus check so all ranks have QPs in RTS before
    // any one-sided RDMA Write or Atomic Fetch-and-Add is issued.
    int global_connect_ok = 0;
    if (!nccl_allreduce_int(nccl_comm, stream, local_connect_ok ? 1 : 0, ncclMin, &global_connect_ok)) {
        impl_->last_error = "ncclAllReduce(connect_ok) failed after IB QP transition";
        return false;
    }
    if (global_connect_ok != 1) {
        if (impl_->last_error.empty()) {
            impl_->last_error = "Remote peer failed IB QP transition";
        }
        return false;
    }
    return true;
#endif
}

void IbVerbsTransport::shutdown() {
#if defined(PACE_HAS_IBV_HEADERS)
    if (impl_) impl_->teardown();
#endif
}

bool IbVerbsTransport::post_rdma_write(
    int peer_idx,
    size_t local_off,
    size_t remote_off,
    size_t bytes,
    uint64_t wr_id,
    bool signaled,
    int qp_hint) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->post_rdma_write_impl(peer_idx, local_off, remote_off, bytes, wr_id, signaled, qp_hint);
#else
    (void)peer_idx; (void)local_off; (void)remote_off; (void)bytes; (void)wr_id; (void)signaled; (void)qp_hint;
    return false;
#endif
}

bool IbVerbsTransport::post_rdma_write_atomic_fa(
    int peer_idx,
    size_t local_off,
    size_t remote_off,
    size_t bytes,
    size_t remote_sig_idx,
    uint64_t add_val,
    uint64_t wr_id,
    bool signaled,
    int qp_hint) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->post_rdma_write_atomic_fa_impl(
        peer_idx, local_off, remote_off, bytes, remote_sig_idx, add_val, wr_id, signaled, qp_hint);
#else
    (void)peer_idx; (void)local_off; (void)remote_off; (void)bytes;
    (void)remote_sig_idx; (void)add_val; (void)wr_id; (void)signaled; (void)qp_hint;
    return false;
#endif
}

bool IbVerbsTransport::post_atomic_fa(
    int peer_idx,
    size_t remote_sig_idx,
    uint64_t add_val,
    uint64_t wr_id,
    bool signaled,
    int qp_hint) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->post_rdma_write_atomic_fa_impl(
        peer_idx, 0, 0, 0, remote_sig_idx, add_val, wr_id, signaled, qp_hint);
#else
    (void)peer_idx; (void)remote_sig_idx; (void)add_val; (void)wr_id; (void)signaled; (void)qp_hint;
    return false;
#endif
}

bool IbVerbsTransport::post_signal_inline(
    int peer_idx,
    size_t remote_sig_idx,
    uint64_t sig_val,
    uint64_t wr_id,
    bool signaled,
    int qp_hint) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->post_signal_inline_impl(
        peer_idx, remote_sig_idx, sig_val, wr_id, signaled, qp_hint);
#else
    (void)peer_idx; (void)remote_sig_idx; (void)sig_val; (void)wr_id; (void)signaled; (void)qp_hint;
    return false;
#endif
}

uint64_t IbVerbsTransport::read_signal(size_t sig_idx) const {
    if (!impl_->sig_buf || sig_idx >= impl_->sig_count) return 0;
    return __atomic_load_n(&impl_->sig_buf[sig_idx], __ATOMIC_ACQUIRE);
}

int IbVerbsTransport::poll_send_cq(uint64_t* out_wr_ids, int max_wc) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->poll_send_cq_impl(out_wr_ids, max_wc);
#else
    (void)out_wr_ids; (void)max_wc;
    return 0;
#endif
}

void IbVerbsTransport::flush_gpu_recv(size_t gpu_off) {
#if defined(PACE_HAS_IBV_HEADERS)
    impl_->flush_gpu_recv_impl(gpu_off);
#else
    (void)gpu_off;
#endif
}

int IbVerbsTransport::post_flush_gpu_recv_async(size_t gpu_off, uint64_t wr_id) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->post_flush_gpu_recv_async_impl(gpu_off, wr_id);
#else
    (void)gpu_off; (void)wr_id;
    return 0;
#endif
}

int IbVerbsTransport::poll_flush_cq(uint64_t* out_wr_ids, int max_wc) {
#if defined(PACE_HAS_IBV_HEADERS)
    return impl_->poll_flush_cq_impl(out_wr_ids, max_wc);
#else
    (void)out_wr_ids; (void)max_wc;
    return 0;
#endif
}

int IbVerbsTransport::sq_available(int peer_idx, int qp_hint) const {
#if defined(PACE_HAS_IBV_HEADERS)
    if (peer_idx < 0 || peer_idx >= static_cast<int>(impl_->peers.size())) return 0;
    const auto& p = impl_->peers[peer_idx];
    if (p.qps.empty()) return 0;
    const int qp_idx = (qp_hint >= 0 ? qp_hint : 0) % static_cast<int>(p.qps.size());
    const auto& q = p.qps[qp_idx];
    return std::max(0, q.max_send_wr - q.inflight);
#else
    (void)peer_idx; (void)qp_hint;
    return 0;
#endif
}

int IbVerbsTransport::num_qps_per_peer() const {
    return impl_->num_qps_per_peer;
}

std::string IbVerbsTransport::nic_local_cpulist() const {
    return impl_->nic_cpulist;
}

uint64_t* IbVerbsTransport::local_signal_host_ptr() const {
    return impl_->sig_buf;
}

uint64_t IbVerbsTransport::local_signal_dev_addr() const {
    return impl_->sig_dev_addr;
}

size_t IbVerbsTransport::num_signals() const {
    return impl_->sig_count;
}

const std::string& IbVerbsTransport::last_error() const {
    return impl_->last_error;
}

const std::string& IbVerbsTransport::hca_name() const {
    return impl_->hca_name;
}

int IbVerbsTransport::port_num() const {
    return impl_->port_num;
}

bool IbVerbsTransport::gdr_flush_enabled() const {
    return impl_->gdr_flush_enabled;
}

bool IbVerbsTransport::used_dmabuf() const {
    return impl_->used_dmabuf;
}

bool IbVerbsTransport::used_data_direct() const {
    return impl_->used_data_direct;
}

}  // namespace pace
