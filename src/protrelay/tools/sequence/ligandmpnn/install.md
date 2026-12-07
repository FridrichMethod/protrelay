# LigandMPNN

Bind an existing LigandMPNN Python 3.11 installation as a Conda prefix, venv,
executable interpreter, or an Apptainer image containing that interpreter. Set
native.source_dir to the pinned Git checkout and the binding's assets.checkpoint
to the `{path, sha256, size}` record of the selected weights file. The resident
refuses a direct checkpoint locator that names another file. Keep the source
clean. The resident driver applies its packaged MIT-licensed run.py
patch to a temporary copy.

To provision a new prefix, check out the source.sha of a registered lock.json
revision. Create a
Python 3.11 prefix and install a CUDA-compatible PyTorch build and the packages
in the checkout's requirements.txt. For the selected GPU and CUDA version,
verify that torch and ProDy import with that interpreter. Download the
checkpoint from the release URL in lock.json. Record its actual SHA-256.
The checkpoint and dependency prefix are external deployment assets.
