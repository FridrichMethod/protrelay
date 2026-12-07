# bindcraft2 native installation

Use the source revision and bundled MPNN files from lock.json. Stage AF2 parameters under af_params_dir and bind the selected checkpoint from the matching weights directory as mpnn_checkpoint. Supply source_dir and source_sha, and a `{path, sha256, size}` record for each consumed file in the binding's assets. Model execution uses the Python interpreter from the installation and reads the native source with Git. Preserve upstream LICENSE and third-party notices, including its hosting restrictions.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

The cuEquivariance triangle updates need Triton, which cuequivariance-jax imports without declaring it, so the environment must hold it. Build a tool image with prebuild.sh from this package as the `--prebuild` file of `protrelay container build-script`. It needs no GPU, and it fails the build unless the Triton kernels of those updates compile to device code for compute capabilities 8.0, 8.6, 8.9 and 9.0.

Under `use_kernels="auto"`, a device of compute capability 8.0 or higher takes cuDNN attention and cuEquivariance triangle updates when each passes its own smoke, and that selection replaces `attention_backend` and `use_cueq` of the native document. The smokes run each operator alone on fixed inputs, and BindCraft2 falls back to chunked attention by itself only when memory runs out. Passing smokes therefore do not show that the native gradient runs. Qualify each GPU model, including each memory size of it, with one member whose complex is longer than 100 residues (cuEquivariance computes shorter triangle updates in plain JAX):

- `kernel-selection.json` selects `cudnn` with `use_cueq` true and has empty `probe_errors`.
- `native-compute.json` counts a `sequence_gradients` call and observes both `attention:cudnn_custom_call` and `triangle:cuequivariance_triton_custom_call`.

XLA records cuDNN calls into command buffers (CUDA graphs). With a driver older than the CUDA toolkit of the environment this can fail on compute capability 9.0 (`cudaGraphAddMemsetNode: invalid argument`, with driver 550 and cuDNN 9.28). The cuDNN smoke then fails, and the receipt records a route without cuDNN attention. Set `XLA_FLAGS` to `--xla_gpu_enable_command_buffer=-CUDNN` in the binding's `env` to keep cuDNN calls out of command buffers.

Where the native gradient fails on cuDNN attention, set `use_kernels` to false in the specification, and `attention_backend` to `"chunked"` and `use_cueq` to true in the native document. BindCraft2 then takes chunked attention with cuEquivariance triangle updates. No smoke runs and no `kernel-selection.json` or `native-compute.json` is written; `receipt.json` records both settings under `resolved_settings`.

[Upstream installation and license](https://github.com/PacesaLab/BindCraft2/tree/b972681f4910fd4e343f06b70d6b86cde0b22896)
