#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

import argparse
import os
import platform
import re
import shutil

################################################################################
# Parse the effective CUDA targets supplied by the build system. Keep this logic
# here so Make and CMake generate the same runtime availability gates for FP8
# LDMC kernels.

cmake_cuda_target_re = re.compile(r"^([0-9]+[af]?)(?:-(real|virtual))?$")

def parse_nvcc_architectures(raw):
  # Device preprocessing follows the virtual arch= target, while code= controls
  # which images are retained in the fatbin. Only accept the usual matching
  # frontend/backend pair so unusual cross-target combinations are disabled
  # conservatively rather than requiring a complete CUDA compatibility model.
  targets = set()
  gencode = re.compile(r"(?:^|\s)(?:-gencode|--generate-code)(?:=|\s+)(\S+)")
  for spec in gencode.findall(raw):
    arch_match = re.search(r"(?:^|,)arch=(?:compute_|sm_)([0-9]+[af]?)\b", spec)
    code_match = re.search(r"(?:^|,)code=(?:\[([^\]]*)\]|([^,\s]+))", spec)
    if not arch_match or not code_match:
      continue
    target = arch_match.group(1)
    code_values = (code_match.group(1) or code_match.group(2)).split(",")
    if any(code.strip() in ("compute_" + target, "sm_" + target) for code in code_values):
      targets.add(target)
  shorthand = re.compile(
    r"(?:^|\s)(?:-arch|--gpu-architecture)(?:=|\s+)(?:compute_|sm_)?([0-9]+[af]?)(?=\s|$)"
  )
  targets.update(shorthand.findall(raw))
  return targets

def parse_cmake_cuda_architectures(raw):
  targets = set()
  for value in re.split(r"[;,]", raw):
    value = value.strip()
    if not value:
      continue
    match = cmake_cuda_target_re.fullmatch(value)
    if match:
      targets.add(match.group(1))
  return targets

parser = argparse.ArgumentParser(
  description="Generate symmetric device kernels for the requested CUDA targets."
)
parser.add_argument("gensrc", help="directory to generate and populate")
parser.add_argument(
  "only_funcs", nargs="?", help="function filter forwarded by the build system"
)
targets = parser.add_mutually_exclusive_group(required=True)
targets.add_argument(
  "--nvcc-gencode",
  metavar="FLAGS",
  help="Make-style NVCC -gencode and architecture flags",
)
targets.add_argument(
  "--cmake-cuda-architectures",
  metavar="ARCHS",
  help="comma- or semicolon-separated CMAKE_CUDA_ARCHITECTURES values",
)
parser.add_argument(
  "--cmake-cuda-flags",
  default="",
  metavar="FLAGS",
  help="additional CMake CUDA flags containing NVCC architecture options",
)
args = parser.parse_args()

if args.nvcc_gencode is not None:
  requested_sms = parse_nvcc_architectures(args.nvcc_gencode)
else:
  requested_sms = parse_cmake_cuda_architectures(args.cmake_cuda_architectures)
  requested_sms.update(parse_nvcc_architectures(args.cmake_cuda_flags))

gensrc = args.gensrc

if os.path.exists(gensrc):
  for name in os.listdir(gensrc):
    path = os.path.join(gensrc, name)
    if os.path.isfile(path):
      os.remove(path)
else:
  os.mkdir(gensrc)

# On Windows, GIN device code is excluded; do not generate or build any GIN kernels.
exclude_gin = platform.system() == "Windows"

def paste(sep, *args):
  return sep.join(args)

indents = 0
def emitln(f, lines):
  global indents
  for ln in ((lines,) if isinstance(lines, str) else lines):
    f.write('  '*indents + ln + '\n')

def indent(s):
  endl = '\n' if s.endswith('\n') else ''
  return '\n'.join('  '+l for l in s.splitlines()) + endl

class Rec(object):
  def __init__(me, **kw):
    me.__dict__.update(kw)
  def __eq__(x, y):
    return x.__dict__ == y.__dict__
  def __hash__(me):
    h = 0
    for k in me.__dict__:
      h += hash((k, me.__dict__[k]))
    return h

################################################################################
# Edit this region for introducing new algos etc

reductions = ["AllReduce","ReduceScatter"]
all_reds = ["sum", "avg"]
all_tys = ["f32","f16","bf16","f8e4m3","f8e5m2"]
gin_algos = ["RailA2A_LsaLD", "RailA2A_LsaLDMC", "RailRing_LsaSTMC"]
# AlltoAll_Generic is one user-facing kernel ID backed by one generated kernel per variant, so that each variant only
# carries its own registers and shared memory. Nvl: the CFT team is the communicator (no GIN). HierNvlGin: it is several
# NVLink domains (GIN over the rail). The host picks the variant (ncclSymkA2AVariant in sym_kernels.h, keep in sync).
# The kernel is layered in src/device/symmetric/alltoall/: an ordering (order.cuh), the routes (nvl.cuh,
# hier_nvl_gin.cuh) and the NVLink transport (transport_cft.cuh).
# variant name -> template arguments (transport, Hier).
generic_variants = {
  "Nvl":        ("ncclSymkA2ANvlTransport", "false"),
  "HierNvlGin": ("ncclSymkA2ANvlTransport", "true"),
}
alltoall_gin_algos = ["LL", "Generic"]

def is_gin_kernel(k):
  return k.algo in gin_algos or (k.coll == "AlltoAll" and k.algo in alltoall_gin_algos)
tma_algos = ["TmaST", "TmaSTMC", "TmaLD", "RSxTmaLD_AGxTmaST"]
cft_algos = ["RailA2A_Cft"]

nvls_algos_by_coll = {
  "AllReduce": ["AGxLLMC_R","RSxLDMC_AGxSTMC"],
  "ReduceScatter": ["LDMC","RailA2A_LsaLDMC"]
}
ldmc_algos = ["RSxLDMC_AGxSTMC", "LDMC", "RailA2A_LsaLDMC"]
# FP8 LDMC targets mapped to the device architectures able to run their cubin.
# Family-specific ("f") cubins run on every member of their family; other
# targets run only on their own architecture.
fp8_ldmc_runtime_arches = {
  "100a": [1000],
  "101a": [1010],
  "107":  [1070],
  "100f": [1000, 1030, 1070],
  "101f": [1010],
  "120a": [1200],
  "121a": [1210],
}
fp8_ldmc_sms = list(fp8_ldmc_runtime_arches)

coll_to_lower = {
  "AllGather": "all_gather",
  "AllReduce": "all_reduce",
  "AlltoAll": "alltoall",
  "ReduceScatter": "reduce_scatter"
}

red_to_ncclDevRedOp = {
  "sum": "ncclDevSum",
  "avg": "ncclDevSumPostDiv"
}
red_to_Func = {
  "sum": "FuncSum",
  "avg": "FuncSumPostDiv"
}

ty_to_ncclDataType = {
  "f32": "ncclFloat32",
  "f16": "ncclFloat16",
  "bf16": "ncclBfloat16",
  "f8e4m3": "ncclFloat8e4m3",
  "f8e5m2": "ncclFloat8e5m2",
}
ty_to_cxxtype = {
  "f32": "float",
  "f16": "half",
  "bf16": "__nv_bfloat16",
  "f8e4m3": "__nv_fp8_e4m3",
  "f8e5m2": "__nv_fp8_e5m2",
}

def enumerate_kernels():
  for algo in ["LL","LLMC","ST","STMC","TmaST","TmaSTMC","RailRing_LsaSTMC"] + cft_algos:
    yield Rec(coll="AllGather", algo=algo)
  yield Rec(coll="AlltoAll", algo="LL")
  for variant in generic_variants:
    yield Rec(coll="AlltoAll", algo="Generic", variant=variant)
  for red in all_reds:
    for ty in all_tys:
      for algo in ["AGxLL_R","AGxLLMC_R","RSxLD_AGxST","RSxLDMC_AGxSTMC","RSxTmaLD_AGxTmaST"]:
        if red == "avg":
          continue
        yield Rec(coll="AllReduce", algo=algo, red=red, ty=ty)
      for algo in ["LL","LD","LDMC","TmaLD","RailA2A_LsaLD","RailA2A_LsaLDMC"]:
        yield Rec(coll="ReduceScatter", algo=algo, red=red, ty=ty)

def required_cuda(k):
  cudart, arch, specific_sms  = 0, 600, None
  if k.algo in cft_algos:
    cudart, arch = 13030, 1000
  is_tma = k.algo in tma_algos
  if is_tma:
    cudart = max(cudart, 12000)
    arch = 900
  if k.coll == "AlltoAll" and k.algo == "Generic":
    # CFT needs CUDA 13.3 and sm_100.
    cudart = max(cudart, 13030)
    arch = 1000
  is_nvls = k.algo in nvls_algos_by_coll.get(k.coll, [])
  if is_nvls:
    cudart = max(cudart, 12010)
    arch = 900
  if k.coll in reductions:
    if k.ty == "bf16":
      cudart = max(cudart, 11000)
    if k.ty.startswith("f8"):
      cudart = max(cudart, 11080)
      arch = 900
      if k.algo in ldmc_algos:
        cudart = 12070
        arch = None
        specific_sms = fp8_ldmc_sms
  return (cudart, arch, specific_sms)

def is_fp8_ldmc(k):
  return k.coll in reductions and k.algo in ldmc_algos and k.ty.startswith("f8")

################################################################################

def alltoall_gin_fbase(k):
  if k.coll == "AlltoAll" and k.algo == "LL": return "alltoall_LL"
  if k.coll == "AlltoAll" and k.algo == "Generic": return "alltoall_generic"
  return None

# The A2A kernel is layered in its own directory; its generated .cu keeps a flat name.
def kernel_header(fbase):
  return "alltoall/alltoall_generic" if fbase == "alltoall_generic" else fbase

def kernel_fbase(k):
  fbase = alltoall_gin_fbase(k)
  if fbase is not None: return fbase
  return coll_to_lower[k.coll] + ("_cft" if k.algo in cft_algos else "_gin" if is_gin_kernel(k) else "")

def kernel_fname(k):
  fbase = alltoall_gin_fbase(k)
  if fbase is not None: return fbase + '.cu'
  parts = [coll_to_lower[k.coll]]
  if is_gin_kernel(k): parts += ['gin']
  if k.algo in cft_algos: parts += ['cft']
  if k.coll in reductions:
    if k.algo in ldmc_algos and k.ty.startswith('f8'):
      parts += [k.red, k.ty, k.algo]
    else:
      parts += [k.red, k.ty]
  return paste('_', *parts) + '.cu'

# Sibling .cu holding the instrumented (_profile) instantiations, kept separate so
# `make -j` compiles the default and profile variants concurrently.
def profile_fname(fname):
  assert fname.endswith('.cu')
  return fname[:-len('.cu')] + '_profile.cu'

def kernel_gencode(k):
  return "$(NVCC_GENCODE)"

def kernel_cname(k):
  if k.coll in reductions:
    return paste("_", "ncclSymkDevKernel", k.coll, k.algo, k.red, k.ty)
  elif k.coll == "AlltoAll" and k.algo == "Generic":
    return paste("_", "ncclSymkDevKernel", k.coll, k.algo, k.variant)
  else:
    return paste("_", "ncclSymkDevKernel", k.coll, k.algo)

def kernel_conds(k):
  cudart, arch, specific_sms = required_cuda(k)
  if cudart == 0 and arch == 0: return (None, None)

  cudart_cond = "CUDART_VERSION >= %d"%cudart
  if not specific_sms:
    arch_cond = "__CUDA_ARCH__ >= %d"%arch
  else:
    arch_cond = " || ".join(["0"] + ["NCCL_CUDA_ARCH_%sSPECIFIC==%d"%("FAMILY_" if sm[-1] == "f" else "", 10*int(sm.replace('a', '').replace('f', ''))) for sm in specific_sms])
  return cudart_cond, arch_cond

# Each kernel has two __global__ entrypoints: {cname} -> ncclSymkRun_{id}<false,...>
# (no profiler code) and {cname}_profile -> Start + ncclSymkRun_{id}<true,...> + Stop.
# The host selects the _profile variant only when profiling is active.
def kernel_cname_profile(k):
  return kernel_cname(k) + "_profile"

def instantiate(k, profile):
  cudart_cond, arch_cond = kernel_conds(k)
  id = k.coll + '_' + k.algo
  cname = kernel_cname_profile(k) if profile else kernel_cname(k)
  prof = 'true' if profile else 'false'
  if k.coll in reductions:
    targs = '<{prof}, {red}, {ty}>'.format(prof=prof, red=red_to_Func[k.red], ty=ty_to_cxxtype[k.ty])
  elif k.coll == "AlltoAll" and k.algo == "Generic":
    transport, hierarchical = generic_variants[k.variant]
    targs = '<{prof}, {transport}, {hierarchical}>'.format(prof=prof, transport=transport, hierarchical=hierarchical)
  else:
    targs = '<{prof}>'.format(prof=prof)

  if (cudart_cond, arch_cond) == (None, None):
    start = '  ncclSymkProfilerStart(&args4K.args);\n' if profile else ''
    stop  = '  ncclSymkProfilerStop(&args4K.args);\n' if profile else ''
    form = (
      "__global__ void {cname}(ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K) {{\n"
      "  #if CUDART_VERSION >= 12030 && __CUDA_ARCH__ >= 900\n"
      "    cudaGridDependencySynchronize();\n"
      "  #endif\n"
      "{start}"
      "  ncclSymkRun_{id}{targs}(&args4K.args);\n"
      "{stop}"
      "}}"
    )
    return form.format(cname=cname, id=id, targs=targs, start=start, stop=stop)
  else:
    start = '    ncclSymkProfilerStart(&args4K.args);\n' if profile else ''
    stop  = '    ncclSymkProfilerStop(&args4K.args);\n' if profile else ''
    unsupported = '    #else\n      __trap();\n' if is_fp8_ldmc(k) else ''
    form = (
      "#if {cudart_cond}\n"
      "  __global__ void {cname}(ncclSymkDevWorkArgs4K NCCL_GRID_CONSTANT const args4K) {{\n"
      "    #if CUDART_VERSION >= 12030 && __CUDA_ARCH__ >= 900\n"
      "      cudaGridDependencySynchronize();\n"
      "    #endif\n"
      "{start}"
      "    #if {arch_cond}\n"
      "      ncclSymkRun_{id}{targs}(&args4K.args);\n"
      "{unsupported}"
      "    #endif\n"
      "{stop}"
      "  }}\n"
      "#endif"
    )
    return form.format(cname=cname, id=id, targs=targs, start=start, stop=stop, unsupported=unsupported,
                       cudart_cond=cudart_cond, arch_cond=arch_cond)

def prototype(k):
  cudart_cond, arch_cond = kernel_conds(k)
  out = []
  for cname in (kernel_cname(k), kernel_cname_profile(k)):
    if cudart_cond is None:
      form = "__global__ void {cname}(ncclSymkDevWorkArgs4K const);"
    else:
      form = (
        "#if {cudart_cond}\n"
        "  __global__ void {cname}(ncclSymkDevWorkArgs4K const);\n"
        "#else\n"
        "  constexpr void* {cname} = nullptr;\n"
        "#endif"
      )
    out.append(form.format(cname=cname, cudart_cond=cudart_cond))
  return "\n".join(out)

################################################################################

def partition(vals, keyfn):
  ans = {}
  for x in vals:
    k = keyfn(x)
    if k not in ans:
      ans[k] = []
    ans[k].append(x)
  return ans


# When exclude_gin (Windows), do not generate or reference any GIN kernels.
kernels_to_build = [k for k in enumerate_kernels() if not (exclude_gin and is_gin_kernel(k))]
kernels_by_file = partition(kernels_to_build, lambda k: (kernel_fname(k), kernel_fbase(k)))

# Add dependency only files (e.g. allreduce.cu)
for fbase in set(kernel_fbase(k) for k in kernels_to_build):
  fname = fbase + '.cu'
  if (fname, fbase) not in kernels_by_file:
    kernels_by_file[fname, fbase] = []

files_to_print = ""
# Generate each kernel instantiation file (no GIN .cu when exclude_gin), plus a
# sibling _profile.cu with the instrumented variants.
for (fname, fbase), ks in kernels_by_file.items():
  files_to_print += fname + ";"
  with open(os.path.join(gensrc, fname), "w") as f:
    emitln(f, '#include "sym_kernels.h"')
    emitln(f, '#include "symmetric/kernel.cuh"')
    emitln(f, '#include "symmetric/{hdr}.cuh"'.format(hdr=kernel_header(fbase)))
    for k in ks:
      emitln(f, instantiate(k, profile=False))
  if ks:
    pfname = profile_fname(fname)
    files_to_print += pfname + ";"
    with open(os.path.join(gensrc, pfname), "w") as f:
      emitln(f, '#include "sym_kernels.h"')
      emitln(f, '#include "symmetric/kernel.cuh"')
      emitln(f, '#include "symmetric/{hdr}.cuh"'.format(hdr=kernel_header(fbase)))
      for k in ks:
        emitln(f, instantiate(k, profile=True))

# Generate <gensrc>/sym_kernels_host.cc (kernel list already excludes GIN when exclude_gin)
with open(os.path.join(gensrc, "sym_kernels_host.cc"), "w") as f:
  emitln(f, '#include "sym_kernels.h"')
  emitln(f, '#include "device.h"')
  emitln(f, '#include "debug.h"')
  emitln(f, '')

  kernel_list = kernels_to_build
  for k in kernel_list:
    emitln(f, prototype(k))
  emitln(f, '')

  emitln(f, 'extern int const ncclSymkKernelCount = %d;' % len(kernel_list))
  emitln(f, 'void* ncclSymkKernelList[] = {')
  for k in kernel_list:
    emitln(f, '(void*){cname},'.format(cname=kernel_cname(k)))
  emitln(f, 'nullptr};')
  emitln(f, '')

  # Parallel list of instrumented variants, indexed identically to
  # ncclSymkKernelList (ncclSymkGetKernelIndex / requirements / smem are shared).
  emitln(f, 'void* ncclSymkKernelListProfile[] = {')
  for k in kernel_list:
    emitln(f, '(void*){cname},'.format(cname=kernel_cname_profile(k)))
  emitln(f, 'nullptr};')
  emitln(f, '')

  emitln(f, 'int ncclSymkKernelRequirements[] = {')
  for index,k in enumerate(kernel_list):
    cudart, _, _ = required_cuda(k)
    sym = kernel_cname(k)
    emitln(f, '  %7d, /*%4d %s*/' % (cudart or 0, index, sym));
  emitln(f, '};')
  emitln(f, '')

  emitln(f, 'int ncclSymkKernelMaxDynamicSmem[%d];' % len(kernel_list))
  emitln(f, 'int ncclSymkKernelMaxThreads[%d];' % len(kernel_list))
  emitln(f, '')

  fp8_ldmc_indices = [index for index,k in enumerate(kernel_list) if is_fp8_ldmc(k)]
  supported_fp8_ldmc_sms = requested_sms.intersection(fp8_ldmc_sms)

  emitln(f, 'bool ncclSymkKernelAvailable(int kernelIndex, int cudaArch) {')
  indents += 1
  emitln(f, 'switch (kernelIndex) {')
  for index in fp8_ldmc_indices:
    emitln(f, 'case %d:' % index)
  if fp8_ldmc_indices:
    indents += 1
    if not supported_fp8_ldmc_sms:
      emitln(f, 'return false;')
    else:
      emitln(f, 'switch (cudaArch) {')
      indents += 1
      runtime_arches = sorted(set(
        arch for sm in supported_fp8_ldmc_sms for arch in fp8_ldmc_runtime_arches[sm]
      ))
      for runtime_arch in runtime_arches:
        emitln(f, 'case %d:' % runtime_arch)
      indents += 1
      emitln(f, 'return true;')
      indents -= 1
      emitln(f, 'default: return false;')
      indents -= 1
      emitln(f, '}')
    indents -= 1
  emitln(f, 'default: return true;')
  emitln(f, '}')
  indents -= 1
  emitln(f, '}')
  emitln(f, '')

  emitln(f, 'int ncclSymkGetKernelIndex(ncclSymkKernelId id, int red, ncclDataType_t ty, int variant) {')
  indents += 1
  emitln(f, 'switch (id) {')
  emitln(f, 'default: WARN("ncclSymkGetKernelIndex: unknown kernel id %d", (int)id); return -1;')
  for (coll, algo), coll_algo_ks in partition(kernel_list, lambda k: (k.coll, k.algo)).items():
    emitln(f, 'case ncclSymkKernelId_'+coll+'_'+algo+':')
    indents += 1
    if len(coll_algo_ks) == 1:
      emitln(f, 'return %d;' % kernel_list.index(coll_algo_ks[0]))
    elif algo == "Generic":
      emitln(f, 'switch (variant) {')
      emitln(f, 'default: WARN("ncclSymkGetKernelIndex: unknown variant %d for id %d", variant, (int)id); return -1;')
      for k in coll_algo_ks:
        emitln(f, 'case ncclSymkA2AVariant_%s: return %d;' % (k.variant, kernel_list.index(k)))
      emitln(f, '}')
    else:
      emitln(f, 'switch ((ncclDevRedOp_t)red) {')
      emitln(f, 'default: WARN("ncclSymkGetKernelIndex: unknown red op %d for id %d", red, (int)id); return -1;')
      for red, coll_algo_red_ks in partition(coll_algo_ks, lambda k: k.red).items():
        emitln(f, 'case '+red_to_ncclDevRedOp[red]+':')
        indents += 1
        emitln(f, 'switch (ty) {')
        emitln(f, 'default: WARN("ncclSymkGetKernelIndex: unknown type %d for id %d red %d", (int)ty, (int)id, red); return -1;')
        for k in coll_algo_red_ks:
          emitln(f, 'case %s: return %d;' % (ty_to_ncclDataType[k.ty], kernel_list.index(k)))
        emitln(f, '}')
        indents -= 1
      emitln(f, '}')
    indents -= 1
  emitln(f, '}')
  indents -= 1
  emitln(f, '}')

# Output file list for CMake (excludes rules.mk since it's not generated for CMake)
files_to_print += "sym_kernels_host.cc;"
if os.environ.get("NCCL_USE_CMAKE", "0") == "1":
  print(files_to_print.rstrip(';'))

# Generate <gensrc>/rules.mk (only needed for Makefile builds, not CMake)
if os.environ.get("NCCL_USE_CMAKE", "0") != "1":
  with open(os.path.join(gensrc, "rules.mk"), "w") as f:
    inst_names = sorted(set(kernel_fname(k) for k in kernels_to_build))
    # Each kernel file has a sibling _profile.cu that must be compiled+linked too.
    profile_names = [profile_fname(n) for n in inst_names]
    names = inst_names + profile_names + ["sym_kernels_host.cc"]
    f.write("LIB_OBJS_SYM_GEN = $(patsubst %,$(OBJDIR)/genobj/symmetric/%.o,{names})\n"
            .format(names=" ".join(names)))
    f.write("\n")

    inst_names = sorted(set((kernel_fname(k), kernel_fbase(k), kernel_gencode(k)) for k in kernels_to_build))
    for fname, fbase, gencode in inst_names:
      # The default and profile translation units share fbase (same .cu.d) and
      # gencode; they differ only by the source file compiled.
      for src in (fname, profile_fname(fname)):
        f.write(
          "$(OBJDIR)/genobj/symmetric/{src}.o: $(OBJDIR)/gensrc/symmetric $(OBJDIR)/genobj/symmetric/{fbase}.cu.d\n"
          "\t" "$(call COMPILE_SYM,$@,$(OBJDIR)/gensrc/symmetric/{src},{gencode})\n"
          "\n"
          .format(src=src, fbase=fbase, gencode=gencode)
        )
