# NCCL Example Routing

Open the example-specific `README.md` first for requirements, behavior, and run
instructions. When the answer benefits from code, inspect the relevant `c/` or
`python/` implementation and use the smallest useful section. Present the code
or an adapted snippet in the answer, then link the word `README` to the
matching repository-relative README path.

Paths are relative to `NCCL_REPO_ROOT`.

| Lookup topic | README path | Implementations |
|---|---|---|
| Multiple devices, single process | `docs/examples/01_communicators/01_multiple_devices_single_process/README.md` | `c/`, `python/` |
| One device per pthread | `docs/examples/01_communicators/02_one_device_per_pthread/README.md` | `c/` |
| One device per MPI process | `docs/examples/01_communicators/03_one_device_per_process_mpi/README.md` | `c/`, `python/` |
| Point-to-point ring | `docs/examples/02_point_to_point/01_ring_pattern/README.md` | `c/`, `python/` |
| Collective AllReduce | `docs/examples/03_collectives/01_allreduce/README.md` | `c/`, `python/` |
| Registered-buffer AllReduce | `docs/examples/04_user_buffer_registration/01_allreduce/README.md` | `c/`, `python/` |
| Symmetric-memory AllReduce | `docs/examples/05_symmetric_memory/01_allreduce/README.md` | `c/`, `python/` |
| Symmetric-memory AllGather | `docs/examples/05_symmetric_memory/02_allgather/README.md` | `c/`, `python/` |
| Device API AllReduce with LSA | `docs/examples/06_device_api/01_allreduce_lsa/README.md` | `c/` |
| Device API AllToAll with GIN | `docs/examples/06_device_api/02_alltoall_gin/README.md` | `c/` |
| Device API hybrid AllToAll | `docs/examples/06_device_api/03_alltoall_hybrid/README.md` | `c/` |
| Device API CFT barrier | `docs/examples/06_device_api/04_cft_barrier/README.md` | `c/` |
| Device API counted CFT AllGather | `docs/examples/06_device_api/05_allgather_cft_counted/README.md` | `c/` |
| Device API counted multimem CFT AllGather | `docs/examples/06_device_api/06_allgather_cft_multimem_counted/README.md` | `c/` |
| Fused RMSNorm with LSA | `docs/examples/07_kernel_fusion/01_rmsnorm_lsa/README.md` | `c/` |
| Fused RMSNorm with multimem | `docs/examples/07_kernel_fusion/02_rmsnorm_multimem/README.md` | `c/` |
| Fused RMSNorm with GIN | `docs/examples/07_kernel_fusion/03_rmsnorm_gin/README.md` | `c/` |
| Fused RMSNorm hybrid | `docs/examples/07_kernel_fusion/04_rmsnorm_hybrid/README.md` | `c/` |
| RAS fault detection | `docs/examples/08_ras/01_fault_detection/README.md` | `c/` |
| GIN ring exchange | `docs/examples/09_gin_optimizations/01_ring_exchange/README.md` | `c/` |
