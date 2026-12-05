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

The data tree may be read-only. Templates given as embedded mmCIF JSON carry their structures and need no mmCIF library. Search alignments (.a3m, .hhr) read structures from the upstream mmCIF library, runtime_root/mmcif, and align them with kalign, which the Python environment does not provide. Where that library does not exist and cannot be created, the runner refuses such a request. Where it can be written, upstream downloads missing structures from PDBe and omits any hit it cannot load or align, so provide the library and kalign before relying on search alignments.

Upstream omits a template it cannot use without failing: an mmCIF it cannot parse, template indices past the end of the template chain, or a search hit it cannot load, align or admit by release date (search hits are cut off at 2021-09-30). The runner therefore fails a templated request, of either kind, when a protein chain that supplies templates and is longer than four residues gets no template backbone frame; upstream applies no template to a shorter chain. The check covers each chain as a whole. A chain that keeps only some of its templates, or only some of the mapped residues, still predicts.

Use the environment's python as the binding entrypoint. Store model bytes and
host-specific paths in the deployment. Model checkpoints and upstream Python
dependencies are installed separately from the ProtRelay CPU wheel.
