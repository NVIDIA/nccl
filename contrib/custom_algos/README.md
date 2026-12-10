# contrib/custom_algos/

Reference custom collective kernels built on the NCCL Device API.

## Contents

| Directory | Description |
|-----------|-------------|
| [`allgather/`](allgather/) | Multi-domain AllGather (RailRR_LsaSTMC): direct GIN puts across NVLink domains, multicast within each |
| [`allreduce/`](allreduce/) | Custom AllReduce kernels using NVLink multicast (MC) on Hopper/Blackwell GPUs, and one-shot push kernels over LSA unicast pointers for PCIe P2P GPUs |
| [`alltoall/`](alltoall/) | Custom AllToAll kernels for GPUs within an NVLink island (LSA team) |

## Maintainers

| GitHub | Areas |
|--------|------|
| @akhillanger | All |
| @prajwal1210 | AllGather |
| @Ishannaik | `allreduce/` LSA push kernels (`oneshot_lsa_push*`, `lsa_push_reduce.cuh`) |
