# OpenDDE binding fixtures

`opendde_sif.json` and `opendde_venv.json` copy the structure of two deployed OpenDDE
bindings (an Apptainer image and a venv), including the record form of the assets
(`native.assets` with path, size and digest next to the plain `assets` locators). Every
site path is replaced by a path below `/fixture-root`, which the tests substitute with a
temporary directory. Sizes and digests describe the small stand-in files the tests write.
The fixture selects v1 weights under the registered v2 source revision. The source checkout is
a plain directory. The CPU fixture registers the small stand-in checkpoint in a test-only lock.
