import torch
import torch.distributed as dist
from typing import List, Tuple, Union, Optional

import copy
import pace_cpp
from ..utils import EventOverlap, CommConfig, BaseComm, resolve_p2p_domain_size


class SGComm(BaseComm):

    def __init__(self, group : dist.ProcessGroup, num_local_ranks : int, config : CommConfig = None):
        """
            Initialize the SGComm buffer.
            Args:
                group: the process group to exchange information.
                num_local_ranks: the number of local ranks in a node.
                config: the communication configuration.
        """
        if config is None:
            env_p2p = resolve_p2p_domain_size(0)
            eff_local = env_p2p if (0 < env_p2p <= num_local_ranks and group.size() % env_p2p == 0) else num_local_ranks
            self.config = self.get_recommended_config(eff_local, group.size())
            self.config.p2p_domain_size = env_p2p
        else:
            self.config = copy.deepcopy(config)
        super().__init__(group, num_local_ranks)

    def _build_runtime(self, topo_key):
        c = self.config
        z = c.sg_zero_sm
        return pace_cpp.SGComm(
            self.rank, self.num_ranks, self.num_local_ranks, c.slot_unroll,
            c.nvl_ring_size, c.rdma_ring_size, c.num_sms, topo_key,
            z.use_graph, z.force_graph_capture, z.min_graph_nodes, z.d2d_over_p2p,
            c.kernel_backend_code(), c.resolved_p2p_domain_size(),
            z.rdma_backend_code(),
        )

    @property
    def zero_sm_rdma_backend(self) -> str:
        return self.runtime.zero_sm_rdma_backend

    @staticmethod
    def get_recommended_config(num_local_ranks: int, num_ranks: int, num_sms: Optional[int] = None) -> CommConfig:
        """
        Recommended data-ring configs, tuned per GPU, node count, and SM budget.

        Selection logic:
          0-SM (num_sms == 0):
              Intranode: unroll=1024 (16 MiB/slot), nvl_ring=2, rdma_ring=0, num_sms=0.
              Multinode: unroll=256  (4 MiB/slot),  nvl_ring=4, rdma_ring=4, num_sms=0.
          SM-resident (num_sms > 0 or None):
              Pure RDMA (num_local_ranks == 1, multinode):
                  unroll=16, nvl_ring=1, rdma_ring=8, num_sms=16.
              Multinode / MNNVL hypernode (num_local_ranks > 1, num_local_ranks != num_ranks):
                  unroll=16 (Blackwell) / 4 (Hopper), nvl_ring=4, rdma_ring=4, num_sms=32.
              Intranode (num_local_ranks == num_ranks):
                  num_sms defaults to 32 (matches NCCL's 32-SM budget), unroll=32 on Blackwell / 4 on Hopper.
        """
        is_multinode = (num_local_ranks != num_ranks)
        if num_sms == 0:
            if is_multinode:
                return CommConfig(slot_unroll=256, nvl_ring_size=4, rdma_ring_size=4, num_sms=0)
            return CommConfig(slot_unroll=1024, nvl_ring_size=2, rdma_ring_size=0, num_sms=0)

        if is_multinode and num_local_ranks == 1:
            sms = 16 if num_sms is None else num_sms
            return CommConfig(16, 1, 8, sms)

        # Detect GPU type via compute capability (sm_90 = H100, sm_100+ = Blackwell).
        # Fallback to H100 values if detection fails (e.g. no CUDA context yet).
        try:
            props = torch.cuda.get_device_properties(0)
            cc_major = props.major
        except Exception:
            cc_major = 9  # Assume H100.
        is_blackwell = cc_major >= 10
        sms = 32 if num_sms is None else num_sms

        if is_multinode:
            unroll = 16 if (is_blackwell and sms <= 32) else 4
            return CommConfig(unroll, 4, 4, sms)

        if is_blackwell:
            unroll = 32 if sms <= 32 else 16
            return CommConfig(unroll, 4, 2, sms)
        return CommConfig(4, 4, 2, sms)

    def scatter_gather(self, tensor: Union[torch.Tensor, List[torch.Tensor]], scatter_dim = 0, gather_dim = 1, out: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None, previous_event: Optional[EventOverlap] = None, async_finish: bool = False):
        """
        Perform scatter-gather on different dimensions

        Input:
            `tensor`: the tensor to be scattered and gathered, shaped like (S, H, D). If it is tensor List, all tensor shall share same shape except gather_dim
            `scatter_dim`: the dimension to be scattered. Either scatter 0 gather 1 or scatter 1 gather 0 is supported.
            `gather_dim`: the dimension to be gathered. Either scatter 0 gather 1 or scatter 1 gather 0 is supported.
            `previous_event`: the previous event to be waited for. If None, it will capture newest event on the current stream.
            `async_finish`: whether to make current stream await sgcomm stream immediately. If not, function will return an event, which can be called when you need to make current stream await sgcomm stream.
            `out`: optional pre-allocated output tensor(s) to write the result into (in-place). Must match `tensor` in count and, per tensor, the computed result shape ((S // num_ranks, H * num_ranks, D) for scatter 0 gather 1, else (S * num_ranks, H // num_ranks, D)), dtype, be contiguous CUDA, and 16-byte (int4) aligned. If None, the library allocates the result.

            Strided input: the source may be any non-contiguous 3-D (S, H, D)
            view whose innermost axis D is contiguous and 16-byte aligned, with
            non-negative 16-byte-aligned strides along S and H (strictly
            positive when extent > 1) and a 16-byte-aligned base pointer:
              stride(2) == 1,  (D * element_size) % 16 == 0,
              stride(1) >= 0 (and > 0 if H > 1),  (stride(1) * element_size) % 16 == 0,
              stride(0) >= 0 (and > 0 if S > 1),  (stride(0) * element_size) % 16 == 0,
              data_ptr() % 16 == 0.
            Covers strided-S (e.g. qkv[:, 0, :, :]), strided-H (qkv[:, :, 0, :]),
            strided-S+H, and transposed (H, S, D).transpose(0, 1) views.
            See `_validate_sg_input` for the exact checks.

        Output:
            `result` (Union[torch.Tensor, List[torch.Tensor]]): the result tensor, shaped like (S // num_ranks, H * num_ranks, D) if scatter 0 gather 1 else (S * num_ranks, H // num_ranks, D). Same object(s) as `out` when provided.
            `event` (Optional[EventOverlap]): the completion event if async_finish is True, else None.
        """
        assert (scatter_dim, gather_dim) in [(1, 0), (0, 1)], 'Only support scatter_dim=1 and gather_dim=0 or scatter_dim=0 and gather_dim=1.'
        list_trans = False
        if isinstance(tensor, torch.Tensor):
            tensor = [tensor]
            list_trans = True
        else:
            for t in tensor:
                assert isinstance(t, torch.Tensor)
        # Validate each input tensor's layout. Contiguous tensors take the
        # unchanged fast path; non-contiguous tensors must satisfy the strided
        # contract (honored directly by the strided SG kernel, no copy-in).
        for i, t in enumerate(tensor):
            self._validate_sg_input(t, i)
        out_list = None
        if out is not None:
            out_list = [out] if isinstance(out, torch.Tensor) else list(out)
            assert len(out_list) == len(tensor), 'out must provide one tensor per input tensor'
        result, event = self.runtime.scatter_gather(tensor, scatter_dim, gather_dim, getattr(previous_event, 'event', None), async_finish, out_list)
        evt = EventOverlap(event) if event is not None else None
        result = result[0] if list_trans else result
        return result, evt

    # --- General 3-D strided-input layout contract ---------------------------
    # Any 3-D (S, H, D) view with contiguous 16B-aligned innermost D, non-negative
    # 16B-aligned stride(0) and stride(1) (strictly positive when extent > 1),
    # and 16B-aligned data_ptr() is accepted (strided-S, strided-H, strided-S+H,
    # and transposed (H, S, D).transpose(0, 1)). Mirrors the C++ host checks in
    # sgcomm.cpp ScatterGather; keep these in sync with the kernel's contract.
    _STRIDE_ALIGN = 16  # sizeof(float4) / int4

    def _validate_sg_input(self, t: torch.Tensor, idx: int) -> None:
        if t.is_contiguous():
            return  # unchanged fast path
        if t.dim() != 3:
            raise ValueError(
                f"[SGComm] input {idx}: expected a 3-D (S, H, D) tensor, got dim={t.dim()}")
        S, H, D = t.size(0), t.size(1), t.size(2)
        esize = t.element_size()
        st = t.stride()
        reasons = []
        if st[2] != 1:
            reasons.append(f"stride(2)=={st[2]} (must be 1)")
        if (D * esize) % self._STRIDE_ALIGN != 0:
            reasons.append(f"size(2)*element_size={D * esize} (must be %{self._STRIDE_ALIGN} == 0)")
        if st[1] < 0 or (H > 1 and st[1] <= 0):
            reasons.append(f"stride(1)=={st[1]} (must be >= 0, and > 0 when size(1)={H} > 1)")
        if (st[1] * esize) % self._STRIDE_ALIGN != 0:
            reasons.append(f"stride(1)*element_size={st[1] * esize} (must be %{self._STRIDE_ALIGN} == 0)")
        if st[0] < 0 or (S > 1 and st[0] <= 0):
            reasons.append(f"stride(0)=={st[0]} (must be >= 0, and > 0 when size(0)={S} > 1)")
        if (st[0] * esize) % self._STRIDE_ALIGN != 0:
            reasons.append(f"stride(0)*element_size={st[0] * esize} (must be %{self._STRIDE_ALIGN} == 0)")
        if (t.data_ptr() % self._STRIDE_ALIGN) != 0:
            reasons.append(f"data_ptr()={t.data_ptr()} (must be %{self._STRIDE_ALIGN} == 0)")
        if reasons:
            raise ValueError(
                f"[SGComm] input {idx}: non-contiguous tensor does not satisfy the 3-D strided "
                f"contract: " + "; ".join(reasons))
        return

    def get_split_tensors(self, tensors : Union[torch.Tensor, List[torch.Tensor]], output: torch.Tensor):
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        outs = []
        tsizes = [t.numel() * t.element_size() for t in tensors]
        align = 16 # int4 aligned
        aligned_sizes = [(s + align - 1) & ~(align - 1) for s in tsizes]
        prefix_sizes = [0]
        psize = 0
        for s in aligned_sizes:
            psize += s // tensors[0].element_size()
            prefix_sizes.append(psize)
        outs = [output[prefix_sizes[i]:prefix_sizes[i] + tensors[i].numel()] for i in range(len(tensors))]
        return outs

    def get_comm_slots(self, tensors : Union[torch.Tensor, List[torch.Tensor]]):
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        tsizes = [t.numel() * t.element_size() // self.num_ranks for t in tensors]
        align = 16 # int4 aligned
        aligned_sizes = [(s + align - 1) & ~(align - 1) for s in tsizes]
        total_size = sum(aligned_sizes)
        slot_bytes = align * 1024 * self.config.slot_unroll
        return (total_size + slot_bytes - 1) // slot_bytes

    def is_ring_mode(self):
        return self.runtime.is_ring_mode()
