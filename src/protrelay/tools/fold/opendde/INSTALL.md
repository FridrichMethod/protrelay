# OpenDDE runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/aurekaresearch/OpenDDE.git "$source"
git -C "$source" checkout --detach c6e3cdb41795fed8948e68999991c8779a642131
uv venv --python 3.12 "$prefix"
# the gpu extra installs opendde-kernel with torch 2.12 and cuEquivariance 0.13
uv pip install --python "$prefix" -e "$source[gpu]"
```

That environment needs Python 3.12 to 3.14 and a host NVIDIA driver that supports CUDA 13.

## CUDA 12

On a host whose driver supports CUDA 12 only, install a resolution of
`examples/resolutions/opendde` with `protrelay install opendde --resolution ... --apply`,
chosen by the compute capability of the GPUs:

| Profile | PyTorch build | Compute capability | Optional kernels |
| --- | --- | --- | --- |
| `cuda12` | CUDA 12.6 | 7.0 through 9.x | OpenDDE-Kernel, cuEquivariance |
| `cuda12.9` | CUDA 12.9 | 7.5 and above, including 10.0 and 12.0 | cuEquivariance |

PyTorch built for CUDA 12.6 holds no device code for compute capability 10.0 or 12.0, so
those devices need `cuda12.9` or the CUDA 13 environment; the CUDA 12.9 build holds none for
7.0. Both profiles hold the `cu12` cuEquivariance packages.

`opendde-kernel` and its `bionemo-ir` dependency declare the `cu13` cuEquivariance operations
and `cuda-python` 13, which cannot be installed beside a CUDA 12 build of PyTorch, so the
`cuda12` resolution excludes those three requirements. OpenDDE-Kernel requires `bionemo-ir`
to be importable; the single-GPU `sm80` and `sm90` routes load none of its CUDA code.

## Kernel routes and prebuilt objects

The default `use_kernels="auto"` runs OpenDDE-Kernel in `bf16` where the environment holds
it: on compute capability 8.0 and 9.0 under `cuda12`, and also on 12.0 under CUDA 13. Other
devices of compute capability 8.0 and above use cuEquivariance. The `cu12` cuEquivariance
operations carry no `sm_70` code, so a V100 runs the PyTorch reference in `fp32`.

The `sm90` member is compiled by Triton on first use, with Triton's own `ptxas`: it needs no
`nvcc` and no just-in-time compilation by the driver. OpenDDE-Kernel's CUDA core and its `sm80`
and `sm120` members are CUDA extensions. The published wheel holds a core for CUDA 13 only and
no member objects. The kernel smoke of `use_kernels="auto"` compiles no CUDA code: it requires
the installed package's core, built for the CUDA runtime of PyTorch, and an `sm80` or `sm120`
member serves from a prebuilt object in the package's `lib/` directory, or from a PyTorch
extension build that ninja finds up to date; otherwise cuEquivariance serves.
`use_kernels=True` runs no smoke, so the model compiles a missing member on first use.

A `cuda12` environment therefore runs the packaged `prebuild.sh` once, when it is built, and
its resolution records `policy.requires_prebuild`. The script compiles the core for 8.0 and 9.0
and the `sm80` member as device code only, with no PTX, checks them with `cuobjdump`, installs
them into the `opendde_kernel` package and loads them back. It needs no GPU; it needs a CUDA 12
toolkit with `nvcc` and `cuobjdump` at `CUDA_HOME` (default `/usr/local/cuda`), a C++ compiler
and `ninja`.

```sh
# in the environment that holds ProtRelay
prebuild=$(python -c 'from importlib.resources import files
print(files("protrelay.tools.fold.opendde") / "prebuild.sh")')
# an existing installation
PATH="$prefix/bin:$PATH" bash "$prebuild"
# a container image
protrelay container build-script opendde ... --prebuild "$prebuild"
```

A CUDA 13 environment that serves compute capability 8.0 or 12.0 builds its objects once, with
an `nvcc` of the CUDA release of PyTorch:

```sh
"$prefix/bin/python" -m opendde_kernel.native_build --inplace --arch "12.0"
```

List every compute capability that the environment serves (separated by `;`), without `+PTX`,
because the command also replaces the packaged core.

In either environment the kernel takes a member object from `lib/` only while
`TRIATTN_SM80_NVCC_FLAGS` is unset and `TRIATTN_SM80_DIMS` is unset or `32`.

The resident sets `OPENDDE_KERNEL_AUTO_BUILD=0` unless the caller set it, so a run never
compiles the core. The kernel's loader still returns the published CUDA 13 core as a last
resort, so the smoke, and on the OpenDDE-Kernel route the resident before it builds a model,
refuse a core other than the installed package's and one whose `native_abi.json` records
another CUDA runtime than PyTorch's. Keep `TRITON_CACHE_DIR`, `LIFERNEL_TRIATTN_GEN_DIR` and
`LIFERNEL_TUNE_CACHE` on job-local or per-user storage.

## Models and binding

Declare `runtime.model_name` to choose the weights: `opendde_v2` (the default when the name is
omitted) takes `opendde_v2.pt` (general purpose) or `opendde_v2_co.pt` (design optimized), and `opendde_v1`
takes `opendde.pt` and runs the v1 weights under the v2 code. The `opendde_v2` weights are under
the OpenDDE-v2 Community License.

Bind the editable checkout via source_dir and source_sha. The native assets mapping identifies checkpoint, ccd_components_file and ccd_components_rdkit_mol_file. Each entry records an absolute path, byte size and SHA256. The driver also accepts an asset_identity JSON receipt and separate absolute path strings per asset. It verifies each identity before importing runner.inference. Bind a git executable and readable checkout metadata inside containers.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
