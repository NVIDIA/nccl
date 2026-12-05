# NCCL repository examples

Read this when the user wants to build or run examples under `docs/examples`.
These are repository examples, not the external `nccl-tests` project.

1. Read `docs/examples/README.md` and the selected example's `README.md`.
   Resolve only paths beneath `docs/examples`; do not guess targets.
2. Complete the normal environment, CUDA architecture, and NCCL build checks.
   Use the verified build directory as `NCCL_HOME`.
3. Ask whether to build all examples, one category, or one C/CUDA example.
   Python variants are run from their README and are not Make builds.
4. Resolve one command:

   ```bash
   # All examples; also builds NCCL (but prefer to build separately)
   env -u LD_PRELOAD -u LD_AUDIT -u LD_LIBRARY_PATH \
     make -j<N> examples CUDA_HOME=<cuda> BUILDDIR=<build> \
     NVCC_GENCODE="<targets>" [MPI=1 MPI_HOME=<mpi>]
   ```

   A single C/CUDA example path ends in `/c`. Do not use `examples.build`; that
   target builds NCCL but does not invoke the examples Makefile.
5. Enable MPI only when requested or required by the selected example. Verify
   `mpicxx` and `mpirun` first; derive them from `MPI_HOME` when supplied.
6. Before building, use the standard goal, parameter table, and consent prompt.
   A build does not authorize a run.
7. Verify Make exited successfully and the selected executable exists. For a
   broad build, report the categories Make completed.
8. Offer the exact README run command only when a suitable GPU is visible.
   State expected output and request separate consent before running. Otherwise
   report `built, not run`.
