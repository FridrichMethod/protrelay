# bindcraft2 native installation

Use the source revision and bundled MPNN files from lock.json. Stage AF2 parameters under af_params_dir and bind the selected checkpoint from the matching weights directory as mpnn_checkpoint. Supply source_dir, source_sha and a checksummed asset_inventory, or asset_identity and assets. Model execution uses the Python interpreter from the installation and reads the native source with Git. Preserve upstream LICENSE and third-party notices, including its hosting restrictions.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

The cuEquivariance triangle updates need Triton, which cuequivariance-jax imports without declaring it, so the environment must hold it. Build a tool image with prebuild.sh from this package as the `--prebuild` file of `protrelay container build-script`. It needs no GPU, and it fails the build unless the Triton kernels of those updates compile to device code for compute capabilities 8.0, 8.6, 8.9 and 9.0.

[Upstream installation and license](https://github.com/PacesaLab/BindCraft2/tree/b972681f4910fd4e343f06b70d6b86cde0b22896)
