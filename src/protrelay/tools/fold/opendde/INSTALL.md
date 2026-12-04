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

The default `use_kernels="auto"` runs OpenDDE-Kernel on compute capability 8.0, 9.0 and 12.0
in `bf16`. Its `sm90` member is compiled by Triton. Its `sm80` and `sm120` members are CUDA
extensions: they load prebuilt objects from the installed package's `lib/` directory, and they
otherwise compile on first use, which needs an `nvcc` matching the CUDA major version of the PyTorch build, a host C++
compiler and `ninja` in the environment. Provision those objects in the environment build, so that jobs do not compile. Keep
`TRITON_CACHE_DIR` and `LIFERNEL_TUNE_CACHE` on job-local or per-user storage. Other devices use
cuEquivariance.

The environment needs Python 3.12 to 3.14 and a host NVIDIA driver that supports CUDA 13. On a
host whose driver supports CUDA 12 only, install the checkout without the `gpu` extra, with a
CUDA 12 build of PyTorch and the `cu12` cuEquivariance packages, as the `cuda12` resolution in
`examples/resolutions/opendde` does: `opendde-kernel` requires CUDA 13 packages, so OpenDDE-Kernel
is absent there and cuEquivariance serves compute capability 8.0 and above. Declare
`runtime.model_name` to choose the weights: `opendde_v2` (the default when the name is omitted)
takes `opendde_v2.pt` (general purpose) or `opendde_v2_co.pt` (design optimized), and `opendde_v1`
takes `opendde.pt` and runs the v1 weights under the v2 code. The `opendde_v2` weights are under
the OpenDDE-v2 Community License.

Bind the editable checkout via source_dir and source_sha. The native assets mapping identifies checkpoint, ccd_components_file and ccd_components_rdkit_mol_file. Each entry records an absolute path, byte size and SHA256. The driver also accepts an asset_identity JSON receipt and separate absolute path strings per asset. It verifies each identity before importing runner.inference. Bind a git executable and readable checkout metadata inside containers.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
