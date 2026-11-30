# OpenDDE runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/aurekaresearch/OpenDDE.git "$source"
git -C "$source" checkout --detach 9d0d9c975178074c1ce722d2d6eefac8b7057062
uv venv --python 3.12 "$prefix"
uv pip install --python "$prefix" --torch-backend cu126 -e "$source[gpu]"
```

Bind the editable checkout via source_dir and source_sha. The native assets mapping identifies checkpoint, ccd_components_file and ccd_components_rdkit_mol_file. Each entry records an absolute path, byte size and SHA256. The driver also accepts an asset_identity JSON receipt and separate absolute path strings per asset. It verifies each identity before importing runner.inference. Bind a git executable and readable checkout metadata inside containers.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
