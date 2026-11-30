# ESMFold2 runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/Biohub/esm.git "$source"
git -C "$source" checkout --detach 8f0834cbc350aeaf507f755475873f7c61fa44a1
uv venv --python 3.12 "$prefix"
uv pip install --python "$prefix" -e "$source"
```

Bind native.model_snapshot to the directory for the requested Fast or Full checkpoint and native.esmc_snapshot to the associated ESMC snapshot. Bind a local model cache, chemical-component resources and HF_HUB_OFFLINE=1. The Full and Fast identifiers have separate lock entries.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
