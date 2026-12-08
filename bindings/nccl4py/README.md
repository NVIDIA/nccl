# nccl4py: Python Bindings for NCCL

nccl4py provides low-level Cython bindings and a high-level Python API for the
[NVIDIA Collective Communications Library (NCCL)](https://developer.nvidia.com/nccl).
It supports multi-GPU and multi-node communication from Python.

## Installation

nccl4py requires Python 3.11 or later. Running NCCL operations requires a
supported NVIDIA GPU and a compatible NVIDIA driver. Choose the extra that
matches the CUDA major version of the other CUDA packages in your environment:

```bash
python -m pip install "nccl4py[cu12]"
# or
python -m pip install "nccl4py[cu13]"
```

The extras install CUDA Python and, on Linux, the matching NCCL runtime.

### Support matrix

| Platform                       | `cu12` | `cu13` |
| ------------------------------ | :----: | :----: |
| Linux x86_64                   |  Yes   |  Yes   |
| Linux aarch64                  |  Yes   |  Yes   |
| Windows x86_64 (experimental)  |  Yes   |  Yes   |
| Windows ARM64 (experimental)   |   No   |  Yes   |

On Windows the extras do not install the NCCL runtime. Set `NCCL_HOME` so that
`%NCCL_HOME%\bin` contains `nccl64_2.dll` (or `nccl.dll` for older builds).

### Verify the installation

Print the versions of the loaded components:

```python
import nccl.core as nccl

nccl.show_versions()
```

## Usage

`nccl.core` is the high-level Python API. See
[`examples/01_basic`](examples/01_basic) for MPI-based collective and
point-to-point examples.

`nccl.core` ships inline type information for
[PEP 561](https://peps.python.org/pep-0561/)-compatible type checkers.

## Experimental Cython support

The wheel includes `nccl/bindings/cynccl.pxd` as an experimental Cython API:

```cython
from nccl.bindings cimport cynccl
```

This allows Cython extensions to call NCCL functions with minimal Python
overhead.

## Namespace package

`nccl` is a [PEP 420](https://peps.python.org/pep-0420/) implicit namespace
package. nccl4py provides `nccl.bindings` and `nccl.core`; other NCCL extension
distributions can provide additional `nccl.*` subpackages.

## Building from source

Requirements:

- Linux or Windows (Windows support is experimental)
- Python 3.11 or later
- A C++ compiler
- CUDA Toolkit 12.x or 13.x, including its headers

Point `CUDA_HOME` or `CUDA_PATH` at the CUDA Toolkit root, the directory that
contains `include/`. If both are set, `CUDA_HOME` takes precedence.

Clone the repository and change to the nccl4py directory, then build and
install nccl4py in a virtual environment:

```bash
git clone https://github.com/NVIDIA/nccl.git
cd nccl/bindings/nccl4py

python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .venv\Scripts\Activate.ps1

# Select exactly one CUDA extra.
python -m pip install ".[cu12]"
# python -m pip install ".[cu13]"
```


## References

- [NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/)
- [NCCL repository](https://github.com/NVIDIA/nccl)
- [nccl4py package documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/nccl4py.html)
