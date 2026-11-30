# Protenix runtime

The packaged lock describes the source revision and model resources. Check the
upstream license and model terms before acquiring assets. Provision the native
environment on a compatible host or in a container build environment. Existing
installations can be bound directly. The following example uses a new prefix
and a clean checkout at the locked revision.

```sh
git clone https://github.com/bytedance/Protenix.git "$source"
git -C "$source" checkout --detach 85767b811c40ed46e73a9b39519cf6bfca8701ba
uv venv --python 3.12 "$prefix"
uv pip install --python "$prefix" -e "$source"
```

Bind native.source_dir to the pinned checkout and native.runtime_root to the host data tree with checkpoint and common subdirectories. Template features require the additional upstream release and obsolete-ID tables. The runner consumes local alignments and templates.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
