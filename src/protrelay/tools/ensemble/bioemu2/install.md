# BioEmu2

The adapter uses the source revisions, checkpoints and configs registered in
lock.json. Check out the source.sha of the revision you intend to run into a
clean location, create a Python >=3.12 venv, and use
its Python to install the checkout with the appropriate CUDA extra, for example
`python -m pip install -e ".[cuda]"` from the source root. Editable source is
required for the driver's source identity check. For CUDA 12, follow the
pinned upstream CUDA 12 installation instructions.

Bind native.source_dir, native.checkpoint_path, native.ccd_cache,
native.source_sha and native.model_name, and record checkpoint, config,
polymer_templates and each ccd/CODE as a `{path, sha256, size}` record in the
binding's assets. The model identity is the source_sha, the model name and the
sha256 and size of each record; a specification's model_identity takes its
place. The polymer template resides under src/bioemu2/assets in the checkout.
Provide an explicit local A3M for each protein instance, a reference
structure and an atom-order map bound to the reference bytes. In an image
bind the checkout and all referenced assets. A native-sampler receipt
establishes evidence for that sampler and its recorded configuration.
