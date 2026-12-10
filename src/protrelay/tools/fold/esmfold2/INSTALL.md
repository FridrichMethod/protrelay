# ESMFold2 runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/Biohub/esm.git "$source"
git -C "$source" checkout --detach 0e49787c701f63416d39b0007a2ee4269e740620
uv venv --python 3.12 "$prefix"
uv pip install --python "$prefix" -e "$source"
```

Revision v3.5.1 requires `transformers>=5.16.0` and `torch>=2.11.0` without an upper bound; install
`torch==2.11.*` and `triton==3.6.*` explicitly to match the resolution the upstream lock file records.

The revision registers the ESMFold2.1 checkpoints, `biohub/ESMFold2.1-Fast` and
`biohub/ESMFold2.1`. Each snapshot holds the folding model and its ESMC-6B language
model in one set of shards. Bind `native.model_snapshot` to the Fast or Full snapshot
directory and register its files as `fast/<filename>` or `full/<filename>`,
including the shards and their index file; such a binding names no
`native.esmc_snapshot` and no `esmc/` role. A checkpoint whose `config.json` has no
`esmc_config` instead loads ESMC from `native.esmc_snapshot`, registered as
`esmc/<filename>`. The adapter compares each registered file with the
corresponding path in the selected snapshot before model loading.

The chemical-component dictionary `ccd.pkl` comes from the `biohub/ESMFold2`
repository (the lock's `ccd.pkl` artifact). Bind a local model cache, that file
through `ESMCFOLD_CCD_PATH`, and `HF_HUB_OFFLINE=1`.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
