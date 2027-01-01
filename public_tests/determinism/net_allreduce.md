# Two-node AllReduce regression

This opt-in case targets [#2776](https://github.com/NVIDIA/nccl/issues/2776).
Two ranks can return the same wrong value. Each rank checks every element
against an independent integer sum after each 1 MiB in-place FP32 AllReduce.
Both inputs change at every step. All sums are positive integers below
2^24, so the correct FP32 representation is unique. With two operands this
case does not exercise sensitivity to reduction order.

## Build and run

Use two hosts with one visible GPU each and the same NCCL build. Compile
on each host from this directory. Set `NCCL_HOME` to the build directory
containing `include/nccl.h` and `lib/libnccl.so.2`.

```sh
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
g++ -std=c++17 -O2 -I"$NCCL_HOME/include" -I"$CUDA_HOME/include" net_allreduce.cc \
    -L"$NCCL_HOME/lib" -L"$CUDA_HOME/lib64" -Wl,-rpath,"$NCCL_HOME/lib:$CUDA_HOME/lib64" \
    -l:libnccl.so.2 -lcudart -o net_allreduce
ldd ./net_allreduce | grep libnccl
```

Set `RANK=0` on the first host and `RANK=1` on the second. Use the same
reachable rank 0 address and available port on both. Start both commands
together, with the same step count (1 through 3072, default 3072).
For a smoke test, replace 3072 with 8 on both hosts.

```sh
export NCCL_COMM_ID=rank0.example.org:41001
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TUNING
unset NCCL_ALGO NCCL_PROTO NCCL_MIN_CTAS NCCL_MAX_CTAS
export NCCL_IB_DISABLE=1 NCCL_SOCKET_NTHREADS=0
timeout 180 ./net_allreduce "$RANK" 3072
```

For the fixed-CTA reproduction, set `NCCL_MIN_CTAS=64 NCCL_MAX_CTAS=64`
in the environment on both hosts. For an RDMA control on capable hardware,
unset both CTA settings, `NCCL_IB_DISABLE` and `NCCL_SOCKET_NTHREADS`.
Use a fresh port for each run. Record the actual network, algorithm,
protocol and channel count from the logs. A different selection may miss
the affected path.

## Interpretation

Require a complete `RESULT` line for each rank and the requested step count.
Exit 0 on both ranks means all checks passed. Exit 1 on either rank means
a data mismatch. Each failing call reports the number of incorrect elements
and the first differing index and value. Count failed calls by the union of
step numbers across ranks. A timeout, missing result or setup/runtime
error (exit 2) leaves the run incomplete. The failure is intermittent.
