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
