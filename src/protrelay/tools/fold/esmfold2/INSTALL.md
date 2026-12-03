# ESMFold2 runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/Biohub/esm.git "$source"
git -C "$source" checkout --detach 42fc6babbfe499aeb42beaba232376d4e811bd71
uv venv --python 3.12 "$prefix"
uv pip install --python "$prefix" -e "$source"
```

Revision v3.5.0 requires `transformers>=5.16.0` and `torch>=2.11.0` without an upper bound; install
`torch==2.11.*` and `triton==3.6.*` explicitly to match the resolution the upstream lock file records.

Bind `native.model_snapshot` to the Fast or Full checkpoint directory and
`native.esmc_snapshot` to its separate ESMC snapshot. Register snapshot files as
`fast/<filename>` or `full/<filename>` and `esmc/<filename>`, including shards
and their index files. The adapter compares each registered file with the
corresponding path in the selected snapshot before model loading. A checkpoint
with an embedded ESMC loads the backbone from the folding snapshot itself.
Bind a local model cache, chemical-component resources and `HF_HUB_OFFLINE=1`.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
