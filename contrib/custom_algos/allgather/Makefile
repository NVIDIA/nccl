# custom_algos: multi-domain AllGather benchmark
#
# Build with:
#   make -C contrib/custom_algos/allgather MPI=1
#
# Requires NCCL to be built first:
#   make src.build
#
# Optional variables:
#   MPI_HOME    - path to MPI installation (default: detected from mpicc)
#   CUDA_HOME   - path to CUDA installation (default: /usr/local/cuda)
#   DEBUG=1     - enable debug build (-O0 -G -g)

include ../../../makefiles/common.mk

BUILDDIR  ?= $(abspath ../../../build)
DST_DIR   := $(BUILDDIR)/test/custom_algos/allgather

INCFLAGS := \
    -I. \
    -I$(BUILDDIR)/include \
    -I$(BUILDDIR)/include/nccl_device \
    -I../../../src/include

# Honor DEBUG=1 (the NVCUFLAGS := below clobbers common.mk's debug flags), and
# pin C++17 rather than inherit common.mk's version-dependent CXXSTD (c++14 on
# CUDA<13).
ifeq ($(DEBUG),1)
  AG_OPT := -O0 -G -g
else
  AG_OPT := -O3
endif

NVCUFLAGS := $(NVCC_GENCODE) $(INCFLAGS) \
    --expt-relaxed-constexpr \
    --compiler-options "-fPIC" \
    -ccbin $(CXX) -std=c++17 \
    $(AG_OPT) -Xptxas -maxrregcount=96 -Xfatbin -compress-all

KERNEL_HEADERS := \
    kernels/rr_ag_kernel.cuh \
    kernels/kernel_common.cuh \
    common.h \
    Makefile

.PHONY: all clean

ifeq ($(MPI), 1)
MPI_HOME    ?= $(shell mpicc --showme:prefix 2>/dev/null || echo /usr/local/mpi)
MPI_CFLAGS  := -I$(MPI_HOME)/include
MPI_LDFLAGS := -L$(MPI_HOME)/lib -lmpi

LDFLAGS := -L$(BUILDDIR)/lib -lnccl $(MPI_LDFLAGS) -lpthread -lrt -ldl -lcuda

all: $(DST_DIR)/allgather $(DST_DIR)/test_correctness $(DST_DIR)/bench_tune

$(DST_DIR)/allgather: main.cu $(KERNEL_HEADERS)
	@mkdir -p $(DST_DIR)
	@printf "Compiling+linking allgather\n"
	$(NVCC) $(NVCUFLAGS) $(MPI_CFLAGS) $< -o $@ $(LDFLAGS)
	@printf "Built: $@\n"

$(DST_DIR)/test_correctness: test_correctness.cu $(KERNEL_HEADERS)
	@mkdir -p $(DST_DIR)
	@printf "Compiling+linking test_correctness\n"
	$(NVCC) $(NVCUFLAGS) $(MPI_CFLAGS) $< -o $@ $(LDFLAGS)
	@printf "Built: $@\n"

$(DST_DIR)/bench_tune: bench_tune.cu $(KERNEL_HEADERS)
	@mkdir -p $(DST_DIR)
	@printf "Compiling+linking bench_tune\n"
	$(NVCC) $(NVCUFLAGS) $(MPI_CFLAGS) $< -o $@ $(LDFLAGS)
	@printf "Built: $@\n"

else
all:
	@echo "Skipping allgather (MPI not enabled). Build with: make MPI=1"
endif

clean:
	rm -rf $(DST_DIR)
