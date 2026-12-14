import os
import subprocess
import setuptools
import importlib

from pathlib import Path
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import ctypes


def get_nccl_version(so_path):
    """
    Get the NCCL library version

    Args:
        so_path: path to the NCCL shared library, e.g. '/usr/lib/x86_64-linux-gnu/libnccl.so.2'

    Returns:
        tuple: (major_version, minor_version, patch_version)
    """
    try:
        # Load the NCCL library
        nccl_lib = ctypes.CDLL(so_path)

        # Define the function prototype
        nccl_lib.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        nccl_lib.ncclGetVersion.restype = ctypes.c_int

        # Prepare the argument
        version_ptr = ctypes.c_int()

        # Call the function
        result = nccl_lib.ncclGetVersion(ctypes.byref(version_ptr))

        if result != 0:
            print(f"Error calling ncclGetVersion, return code: {result}")
            return None

        # Parse the version number
        version = version_ptr.value
        major = version // 10000
        minor = (version - major * 10000) // 100
        patch = version % 100
        return major, minor, patch

    except Exception as e:
        print(f"Error loading NCCL library: {e}")
        return None


def get_extension_gin_cpp():

    nccl_dir = os.environ.get('NCCL_DIR', None)
    nccl_header_dir = None
    nccl_so_path = None
    nccl_a_path = None
    if nccl_dir is None:
        nccl_so_path = subprocess.check_output("ldconfig -p | grep libnccl.so", shell=True, text=True).splitlines()
        if len(nccl_so_path) == 0:
            raise Exception('libnccl.so is not found in default library path')
        nccl_so_path = nccl_so_path[0].split()[3]
        if not os.path.exists(nccl_so_path):
            raise Exception(f'ldconfig tells libnccl.so is on {nccl_so_path}, but it does not exist')
    else:
        nccl_header_dir = os.path.join(nccl_dir, 'include')
        nccl_a_path = os.path.join(nccl_dir, 'lib/libnccl_static.a')
        nccl_so_path = os.path.join(nccl_dir, 'lib/libnccl.so')
        assert os.path.exists(nccl_header_dir), f'{nccl_header_dir} not found'
        assert os.path.exists(nccl_a_path), f'{nccl_a_path} not found'
    assert os.path.exists(nccl_so_path)

    major, minor, patch = get_nccl_version(nccl_so_path)
    if major * 100 + minor < 230:
        raise Exception(f'requested nccl library (at {nccl_so_path}) version is '
                        f'{major}.{minor}.{patch}, while pace requires >= 2.30')

    cxx_flags = ['-std=c++20', '-O3', '-Wno-deprecated-declarations', '-Wno-unused-variable',
                 '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes']
    if os.environ.get('PACE_TIMEOUT_DEBUG', '1') not in ['0', 'false', 'False']:  # default on
        cxx_flags.extend(['-DPACE_TIMEOUT_DEBUG'])
    if os.environ.get('PACE_ARRIVAL_DEBUG', None) in ['1', 'true', 'True']:  # default off
        cxx_flags.extend(['-DPACE_ARRIVAL_DEBUG'])
    if os.environ.get('PACE_FAST_DEBUG', None) in ['1', 'true', 'True']:  # default off
        cxx_flags.extend(['-DPACE_FAST_DEBUG'])

    build_nccl_include_dir = nccl_header_dir
    if build_nccl_include_dir is None:
        for cand in ['/usr/include', '/usr/local/include']:
            if os.path.exists(os.path.join(cand, 'nccl.h')):
                build_nccl_include_dir = cand
                break
        if build_nccl_include_dir is None:
            build_nccl_include_dir = '/usr/include'
    build_nccl_include_dir = os.path.abspath(build_nccl_include_dir)
    # pace_jit.cpp stringifies PACE_BUILD_NCCL_INCLUDE_DIR via PACE_JIT_STRINGIFY,
    # so pass the bare path without shell-sensitive embedded quotes.
    cxx_flags.append(f'-DPACE_BUILD_NCCL_INCLUDE_DIR={build_nccl_include_dir}')

    # All PACE device kernels are compiled via DeepJIT at runtime from
    # pace/include/pace_jit/; pace_cpp itself is a pure C++20 host extension
    # with zero AOT .cu files, zero -rdc/-dlink, and zero generated template TUs.
    sources = [
        'csrc/bindings.cpp',
        'csrc/jit/pace_jit.cpp',
        'csrc/services/event.cpp',
        'csrc/runtime/commoncomm.cpp',
        'csrc/runtime/ib_verbs_transport.cpp',
        'csrc/runtime/zero_sm_host_cord.cpp',
        'csrc/services/nccl_comm_cache.cpp',
        'csrc/collective/sg/sgcomm.cpp',
        'csrc/collective/sg/sg.cpp',
        'csrc/collective/rs/rscomm.cpp',
        'csrc/collective/rs/rs.cpp',
        'csrc/collective/ag/agcomm.cpp',
        'csrc/collective/ag/ag_zero_sm.cpp',
        'csrc/collective/ag/ag_ring.cpp',
        'csrc/device/sync.cpp',
    ]
    include_dirs = [
        os.path.abspath('csrc'),  # absolute so root-relative includes resolve regardless of ninja cwd
        os.path.abspath('csrc/third_party/deep_jit/include'),
    ]

    library_dirs = []
    extra_link_args = []

    if nccl_header_dir is not None:
        include_dirs.extend([f'{nccl_header_dir}'])
    # pace_cpp calls the CUDA driver API (cuGraphLaunch / cuStreamBatchMemOp /
    # cuMem*), so libcuda must be a hard runtime dependency. On driver-less
    # build hosts (e.g. a devbox with a 0-byte libcuda.so.1 stub), the linker's
    # default --as-needed drops -lcuda from DT_NEEDED, and the built .so then
    # fails to load on real GPUs with "undefined symbol: cuGraphLaunch". Force
    # it back on (harmless on hosts with a real driver).
    extra_link_args.extend(([] if nccl_a_path is None else [f'{nccl_a_path}']) + ['-Wl,--no-as-needed', '-lcuda', '-Wl,--as-needed'])

    # Keep the statically-embedded NCCL copies local to this module so calls
    # inside pace_cpp resolve to the GIN-capable NCCL it was built against,
    # rather than being preempted by a (possibly older) libnccl.so.2 that
    # PyTorch already loaded into the process.
    if nccl_a_path is not None:
        extra_link_args.extend(['-Wl,--exclude-libs,ALL'])

    # Put them together
    extra_compile_args = {
        'cxx': cxx_flags,
    }

    # Summary
    print(f'Build summary:')
    print(f' > Sources: {sources}')
    print(f' > Includes: {include_dirs}')
    print(f' > Libraries: {library_dirs}')
    print(f' > Compilation flags: {extra_compile_args}')
    print(f' > Link flags: {extra_link_args}')
    print(f' > NCCL dir: {nccl_dir}')

    extension_gin_cpp = CUDAExtension(
        name='pace_cpp',
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        sources=sources,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args
    )

    return extension_gin_cpp


if __name__ == '__main__':
    setuptools.setup(
        name='pace',
        version='0.2.0',
        packages=setuptools.find_packages(
            include=['pace', 'pace.sg', 'pace.rs', 'pace.ag']
        ),
        package_data={
            'pace': ['include/pace_jit/*.cuh', 'include/pace_jit/*/*.cuh'],
        },
        ext_modules=[
            get_extension_gin_cpp(),
        ],
        cmdclass={
            'build_ext': BuildExtension
        }
    )
