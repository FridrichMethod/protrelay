# Absolute stability predictor

Both variants use a Python interpreter binding and the same registered upstream
source revisions in lock.json; check out the source.sha of the one you intend to
run. Provision a separate Python 3.12 Conda prefix and a
PyTorch build for the site GPU. Install the upstream project there and install
the Git revision of the esm dependency declared under transitive_sources. The
recorded installation uses the biotite override in metadata_overrides.

Bind native.weights to the directory containing esm3dg_weights and
saprotdg_weights, native.cache to the local Hugging Face cache, and, for
saprotdg, native.foldseek to the executable. Populate the base snapshot and
the selected ensemble revision using the model records in lock.json. Access
to ESM3 requires the owner's approval of its model terms. Run the prefix
interpreter to check that ESM3dG and SaProtdG import. Bind the same paths for
input, weights and cache inside an Apptainer image.

Register the selected three ensemble checkpoints as `ensemble/1`, `ensemble/2`
and `ensemble/3`, in prediction order. The native cache resolves the model's
`base_revision` at `hub/models--<owner>--<repo>/refs/main` and `base/<filename>`
inside that snapshot. Register the SaProt executable as `foldseek`. The adapter
compares these paths with the bound assets before loading and checks the observed
ensemble and Foldseek digests during collection. Both execution modes select
the same offline cache and explicit seed.
