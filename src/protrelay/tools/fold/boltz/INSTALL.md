# Boltz-2 runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/jwohlwend/boltz.git "$source"
git -C "$source" checkout --detach b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc
uv venv --python 3.12 "$prefix"
uv pip install --python "$prefix" -e "$source[cuda]"
```

Set native.cache to the directory holding boltz2_conf.ckpt and the extracted mols directory. Set the cache environment variables required by the pinned upstream build. The structure predictor uses local single-sequence or explicitly supplied MSA inputs.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
