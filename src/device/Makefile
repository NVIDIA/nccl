#
# SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#

SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:
.SECONDARY:

NCCLDIR := ../..
include $(NCCLDIR)/makefiles/common.mk
include $(NCCLDIR)/makefiles/version.mk

BUILDDIR ?= $(abspath ../../build)
OBJDIR := $(BUILDDIR)/obj/device

MANIFEST := $(OBJDIR)/manifest
DEVGLUE_OBJ  := $(OBJDIR)/device_glue.o

INCFLAGS  = -I. -I.. -I$(BUILDDIR)/include -I../include -I../include/plugin
NVCUFLAGS += $(INCFLAGS) --compiler-options "-fPIC -fvisibility=hidden"
CXXFLAGS  += $(INCFLAGS)

# Genk may launch up to 640 threads, while Symk remains capped at 512 threads.
NVCUFLAGS_SYM_GENK := -ccbin $(CXX) $(CXXSTD) --expt-extended-lambda
NVCUFLAGS_SYM += $(NVCUFLAGS_SYM_GENK) -Xptxas -maxrregcount=128 $(NVCC_COMPRESS)
NVCUFLAGS_GENK += $(NVCUFLAGS_SYM_GENK) -Xptxas -maxrregcount=96 $(NVCC_COMPRESS)
NVCUFLAGS_SYM += $(INCFLAGS) --compiler-options "-fPIC -fvisibility=hidden"
NVCUFLAGS_GENK += $(INCFLAGS) --compiler-options "-fPIC -fvisibility=hidden"
# So that nccl_device.h includes gin__funcs.h and device GIN kernels get ncclGin_BackendMask<12> definition
ifeq ($(NCCL_OS_LINUX), 1)
NVCUFLAGS += -DNCCL_OS_LINUX
NVCUFLAGS_SYM += -DNCCL_OS_LINUX -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER
NVCUFLAGS_GENK += -DNCCL_OS_LINUX -DDOCA_GPUNETIO_USE_CUDA_WRAPPER -DDOCA_VERBS_USE_NET_WRAPPER
endif
# Device asserts run in every kernel thread: debug builds only, unless DEVICE_ASSERTS=1.
DEVICE_ASSERTS ?= $(DEBUG)
ifeq ($(DEVICE_ASSERTS), 0)
NVCUFLAGS += -DNDEBUG
NVCUFLAGS_SYM += -DNDEBUG
NVCUFLAGS_GENK += -DNDEBUG
endif
#NVCUFLAGS_SYM += --ptx
#NVCUFLAGS_GENK += --ptx

SAY = @bash -c 'path="$$2"; [[ "$$(realpath "$$2")" =~ ^$(subst .,\.,$(abspath $(NCCLDIR)))/(.*)$$ ]] && path="$${BASH_REMATCH[1]}"; printf "%-15s %s\n" "$$1" "$$path"' SAY

COMPILE.cu = $(NVCC) $(NVCUFLAGS) -dc $2 -o $1
COMPILE.kernel = $(NVCC) $(NVCUFLAGS) -c --relocatable-device-code=false $2 -o $1
COMPILE.cc = $(CXX) $(CXXFLAGS) -c $2 -o $1
define COMPILE
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
 $(call COMPILE$(or $3,$(suffix $2)),$1,$2)
endef

ifeq ($(shell echo "$$((1000*$(CUDA_MAJOR) + 10*$(CUDA_MINOR) >= 12090))"),1)
	NVCC_GENCODE_LDMC_FP8 = -gencode=arch=compute_100f,code=sm_100f
else ifeq ($(shell echo "$$((1000*$(CUDA_MAJOR) + 10*$(CUDA_MINOR) >= 12070))"),1)
  NVCC_GENCODE_LDMC_FP8 = -gencode=arch=compute_100a,code=sm_100a
else
	NVCC_GENCODE_LDMC_FP8 =
endif

define COMPILE_SYM
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
 if [[ -n "$3" ]]; then\
 $(NVCC) $(NVCUFLAGS_SYM) $3 -c --relocatable-device-code=false $2 -o $1;\
 else\
 touch $2.empty.cu; $(NVCC) $(NVCUFLAGS_SYM) -c --relocatable-device-code=false $2.empty.cu -o $1; rm $2.empty.cu;\
 fi
endef

define COMPILE_GENK
@$(SAY) "Compiling" $2;\
 mkdir -p $(dir $1);\
 if [[ -n "$3" ]]; then\
 $(NVCC) $(NVCUFLAGS_GENK) $3 -c --relocatable-device-code=false $2 -o $1;\
 else\
 touch $2.empty.cu; $(NVCC) $(NVCUFLAGS_GENK) -c --relocatable-device-code=false $2.empty.cu -o $1; rm $2.empty.cu;\
 fi
endef

DEPENDS.cu = $(NVCC) $(NVCUFLAGS) -MM -dc $1
DEPENDS.cc = $(CXX) $(CXXFLAGS) -MM -c $1
define DEPENDS
@$(SAY) "Dependencies" $2;\
 mkdir -p $(dir $1);\
 mk=$$($(call DEPENDS$(suffix $2),$2));\
 [[ $$mk =~ ^[^:]*:(.*)$$ ]];\
 files=$${BASH_REMATCH[1]};\
 files=$$(for x in $$files; do case "$$x" in '\'|$$'\t') ;; *) echo "$$x"; esac; done);\
 files=$$(for x in $$files; do [[ "$$(realpath "$$x")" == "$$(realpath "$(NCCLDIR)")"* ]] && echo "$$x"; done);\
 echo "$(patsubst %.d,%.o,$1) $1: " $$files > $1
endef

all: $(MANIFEST)

$(OBJDIR)/gensrc: generate.py
	@mkdir -p $@
	(which python3 >/dev/null || \
	  (bar='!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!'; \
	   printf "\n$${bar}\nERROR: Building NCCL requires a Python 3 installation invokable as 'python3'.\n$${bar}\n\n" 1>&2; \
	   exit 1)) \
	&& NCCL_EXACT_KERNEL_NAMES="$(NCCL_EXACT_KERNEL_NAMES)" python3 ./generate.py $@ "$(ONLY_FUNCS)"

$(OBJDIR)/gensrc/symmetric: $(OBJDIR)/gensrc symmetric/generate.py
	@mkdir -p $@
	python3 ./symmetric/generate.py $@

# Named after the option value, so changing SYM_GENK_PROFILE in a built tree reruns the generator.
GENK_PROFILE_FLAG := $(OBJDIR)/genk_profile_$(SYM_GENK_PROFILE)
$(GENK_PROFILE_FLAG): ALWAYS_REBUILD
	@[ -e $@ ] || { mkdir -p $(OBJDIR) && rm -f $(OBJDIR)/genk_profile_* && touch $@; }

$(OBJDIR)/gensrc/general: $(OBJDIR)/gensrc general/generate.py $(GENK_PROFILE_FLAG)
	@mkdir -p $@
	SYM_GENK="$(SYM_GENK)" SYM_GENK_PROFILE="$(SYM_GENK_PROFILE)" python3 ./general/generate.py $@

# The trailing ";" is necessary to make this an "empty recipe":
# https://www.gnu.org/software/make/manual/html_node/Empty-Recipes.html
$(OBJDIR)/gensrc/rules.mk: $(OBJDIR)/gensrc ;

$(OBJDIR)/gensrc/symmetric/rules.mk: $(OBJDIR)/gensrc/symmetric ;

$(OBJDIR)/gensrc/general/rules.mk: $(OBJDIR)/gensrc/general ;

-include $(OBJDIR)/gensrc/rules.mk
# "gensrc/rules.mk" populates $(LIB_OBJS_GEN)

-include $(OBJDIR)/gensrc/symmetric/rules.mk
# "gensrc/symmetric/rules.mk" populates $(LIB_OBJS_SYM_GEN)

-include $(OBJDIR)/gensrc/general/rules.mk
# "gensrc/general/rules.mk" populates $(LIB_OBJS_GENK_GEN)

SRCS = common.cu onerank.cu

# GIN symbol flow (how ncclGin_BackendMask<...> reaches the test):
#   - common.cu uses ncclGin and is built with the default rule below (no -G).
#   - Without -G, the template is implicitly instantiated; the ctor/members are emitted in common.cu.o.
#   - common.cu.o is in LIB_OBJS -> device link (dlink) -> DEVGLUE_OBJ -> MANIFEST.
#   - src/Makefile links libnccl.so with $$(cat $(DEVMANIFEST)), so device objs (incl. common.cu.o) are in the .so.
#   - test/perf links with -lnccl; the test's device code references the symbol; it is resolved from the .so.
LIB_OBJS = $(patsubst %, $(OBJDIR)/%.o, $(SRCS)) $(LIB_OBJS_GEN) $(LIB_OBJS_SYM_GEN) $(LIB_OBJS_GENK_GEN)

$(OBJDIR)/%.o: % $(OBJDIR)/%.d
	$(call COMPILE,$@,$<)

$(OBJDIR)/genobj/%.o: $(OBJDIR)/gensrc $(OBJDIR)/genobj/%.d
	$(call COMPILE,$@,$(OBJDIR)/gensrc/$*)

$(OBJDIR)/genobj/symmetric/%.o: $(OBJDIR)/gensrc/symmetric $(OBJDIR)/genobj/symmetric/%.d
	$(call COMPILE,$@,$(OBJDIR)/gensrc/symmetric/$*)

$(OBJDIR)/genobj/general/%.o: $(OBJDIR)/gensrc/general $(OBJDIR)/genobj/general/%.d
	$(call COMPILE,$@,$(OBJDIR)/gensrc/general/$*)

$(OBJDIR)/%.d: %
	$(call DEPENDS,$@,$<)

$(OBJDIR)/genobj/%.d: $(OBJDIR)/gensrc/%
	$(call DEPENDS,$@,$<)

$(OBJDIR)/genobj/symmetric/%.d: $(OBJDIR)/gensrc/symmetric/%
	$(call DEPENDS,$@,$<)

$(OBJDIR)/genobj/general/%.d: $(OBJDIR)/gensrc/general/%
	$(call DEPENDS,$@,$<)

# Device link: combine all device .o (incl. common.cu.o with GIN symbol) into device_glue.o
$(DEVGLUE_OBJ): $(LIB_OBJS)
	$(NVCC) $(NVCUFLAGS) --cudadevrt=none -dlink $^ -o $@

# Manifest lists device objs for src/Makefile; they get linked into libnccl.so so tests can resolve device symbols
$(MANIFEST): $(LIB_OBJS) $(DEVGLUE_OBJ)
	@echo $^ > $@

-include $(wildcard $(OBJDIR)/*.d)
-include $(wildcard $(OBJDIR)/genobj/*.d)
-include $(wildcard $(OBJDIR)/genobj/symmetric/*.d)
-include $(wildcard $(OBJDIR)/genobj/general/*.d)

.PHONY: clean ALWAYS_REBUILD
clean:
	rm -rf $(OBJDIR)
