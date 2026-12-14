
#include <cassert>
#include <cstddef>
#include <nccl.h>
#include <optional>
#include <torch/python.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <torch/types.h>
#include "jit/pace_jit.hpp"
#include "runtime/gincomm.hpp"
#include "services/nccl_comm_cache.hpp"
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "PACE: Parallelism Aware Collective Engine";

    pybind11::class_<deep_jit::Runtime<deep_jit::CUDA>,
                     std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>>>(
        m, "Runtime", pybind11::module_local());

    m.def("init_jit", &pace::jit::init,
          py::arg("library_root"),
          py::arg("nccl_include_dir") = "",
          py::arg("extra_sig") = "");
    m.def("get_jit", &pace::jit::get_runtime_shared);
    m.def("get_kernel_backend", [](int requested) {
        return std::string(pace::jit::kernel_backend_name(pace::jit::resolve_kernel_backend(requested)));
    }, py::arg("requested") = 0);
    m.def("get_device_arch", &pace::jit::get_device_arch);

    m.def("has_cached_comm", [](const std::vector<int>& key) {
        return pace::NcclCommRegistry::instance().has(key);
    });
    m.def("cached_comm_count", []() {
        return pace::NcclCommRegistry::instance().size();
    });

    pybind11::class_<pace::EventHandle>(m, "EventHandle")
        .def(pybind11::init<>())
        .def("current_stream_wait", &pace::EventHandle::current_stream_wait)
        .def("host_wait", &pace::EventHandle::host_wait)
        .def("host_query", &pace::EventHandle::host_query)
        .def("wait", &pace::EventHandle::wait);

    // Collectives HAVE-A pace::Comm (composition; see runtime/gincomm.hpp).
    // The lifecycle methods live on Comm, so each collective exposes them to
    // Python via thin forwarding lambdas to its `.comm` member.
    pybind11::class_<pace::SGComm>(m, "SGComm")
        .def(pybind11::init<int, int, int, int, int, int, int, std::vector<int>, bool, bool, int, bool, int, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"), pybind11::arg("unroll"),
             pybind11::arg("nvl_ring"), pybind11::arg("rdma_ring"), pybind11::arg("num_sms"), pybind11::arg("topo_key"),
             pybind11::arg("use_graph") = false, pybind11::arg("force_graph_capture") = false,
             pybind11::arg("min_graph_nodes") = 32, pybind11::arg("d2d_over_p2p") = false,
             pybind11::arg("kernel_backend") = 0, pybind11::arg("p2p_domain_size") = 0,
             pybind11::arg("zero_sm_rdma_backend") = 0)
        .def("get_head_info", [](pace::SGComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::SGComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::SGComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", [](pace::SGComm& s, pybind11::bytearray h) { return s.comm.Connect(h); })
        .def("destroy", [](pace::SGComm& s) { s.comm.Destroy(); })
        .def("scatter_gather", &pace::SGComm::ScatterGather, py::call_guard<py::gil_scoped_release>())
        .def("is_ring_mode", &pace::SGComm::is_ring_mode)
        .def("num_sms", &pace::SGComm::num_sms)
        .def_property_readonly("p2p_domain_size", &pace::SGComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::SGComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::SGComm::nccl_lsa_team_size)
        .def_property_readonly("zero_sm_rdma_backend", &pace::SGComm::zero_sm_rdma_backend);

    pybind11::class_<pace::AGComm>(m, "AGComm")
        .def(pybind11::init<int, int, int, int, int, int, int, bool, bool, bool, int, std::vector<int>, bool, int, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"), pybind11::arg("unroll"),
             pybind11::arg("nvl_ring"), pybind11::arg("rdma_ring"), pybind11::arg("num_sms"), pybind11::arg("use_ring"),
             pybind11::arg("use_graph"), pybind11::arg("force_graph_capture"), pybind11::arg("min_graph_nodes"),
             pybind11::arg("topo_key"), pybind11::arg("d2d_over_p2p") = false,
             pybind11::arg("kernel_backend") = 0, pybind11::arg("p2p_domain_size") = 0,
             pybind11::arg("zero_sm_rdma_backend") = 0)
        .def("get_head_info", [](pace::AGComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::AGComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::AGComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", [](pace::AGComm& s, pybind11::bytearray h) { return s.comm.Connect(h); })
        .def("destroy", [](pace::AGComm& s) { s.comm.Destroy(); })
        .def("all_gather", &pace::AGComm::AllGather, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("p2p_domain_size", &pace::AGComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::AGComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::AGComm::nccl_lsa_team_size)
        .def_property_readonly("zero_sm_rdma_backend", &pace::AGComm::zero_sm_rdma_backend);

    pybind11::class_<pace::RSComm>(m, "RSComm")
        .def(pybind11::init<int, int, int, int, int, int, int, bool, std::vector<int>, int, int>(),
             pybind11::arg("rank"), pybind11::arg("num_ranks"), pybind11::arg("num_local_ranks"), pybind11::arg("unroll"),
             pybind11::arg("nvl_ring"), pybind11::arg("rdma_ring"), pybind11::arg("num_sms"), pybind11::arg("use_wg"),
             pybind11::arg("topo_key"), pybind11::arg("kernel_backend") = 0, pybind11::arg("p2p_domain_size") = 0)
        .def("get_head_info", [](pace::RSComm& s) { return s.comm.GenHeadInfo(); })
        .def("get_stream", [](pace::RSComm& s) { return s.comm.GetStream(); })
        .def("get_shared_memory_bytes", [](pace::RSComm& s) { return s.comm.GetSharedMemoryBytes(); })
        .def("connect", [](pace::RSComm& s, pybind11::bytearray h) { return s.comm.Connect(h); })
        .def("destroy", [](pace::RSComm& s) { s.comm.Destroy(); })
        .def("out_numel_alignment", &pace::RSComm::out_numel_alignment)
        .def("reduce_scatter", &pace::RSComm::ReduceScatter, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("p2p_domain_size", &pace::RSComm::p2p_domain_size)
        .def_property_readonly("num_p2p_domains", &pace::RSComm::num_p2p_domains)
        .def_property_readonly("nccl_lsa_team_size", &pace::RSComm::nccl_lsa_team_size);

}
