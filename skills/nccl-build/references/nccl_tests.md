# nccl-tests

Read only when the user wants
[NVIDIA/nccl-tests](https://github.com/NVIDIA/nccl-tests).

1. Clone outside the NCCL tree:
   `git clone --depth 1 https://github.com/NVIDIA/nccl-tests ../nccl-tests`
2. Look for `mpicc` in `<MPI_HOME>/bin` when `MPI_HOME` is given, otherwise
   on `PATH`. If found, ask once: with MPI, without MPI (default), or skip.
   Never enable MPI silently.
3. Build against the `NCCL_HOME` produced by `nccl-build`:
   ```bash
   make -C ../nccl-tests -j <N> CUDA_HOME=<cuda> NCCL_HOME=<nccl_home> \
     NVCC_GENCODE="<same as NCCL>" [MPI=1 MPI_HOME=<mpi> [MPI_INCLUDE=<dir>]]
   ```
4. If a GPU is visible and the user agrees, run:
   ```bash
   LD_LIBRARY_PATH="<nccl_home>/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
     ../nccl-tests/build/all_reduce_perf -b 8 -e 128M -f 2 -g <ngpus>
   ```
   Otherwise report “built, not run”.

If MPI headers or libraries are missing, derive the paths from the wrapper:
`mpicc --showme:incdirs` / `--showme:libdirs` for Open MPI, or `mpicc -show`
for MPICH-derived MPIs. If neither works, ask for `MPI_HOME` and
`MPI_INCLUDE`; do not guess.
