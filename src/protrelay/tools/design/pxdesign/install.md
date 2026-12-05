# pxdesign native installation

Build the locked PXDesign source and its pinned auxiliary sources in the Python environment identified by lock.json. Apply the listed metadata overrides when reproducing the pinned environment. Stage the PXDesign and three Protenix checkpoint files under checkpoints and bind data_dir to the CCD and cluster files consumed by its inference loader. The native model and transitive packages retain their respective terms.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

## Fused LayerNorm extension

The Protenix fork compiles its fused LayerNorm extension into its own package on first import, which a read-only image cannot do. Build a PXDesign tool image with the prebuild script that this adapter packages:

```sh
protrelay container build-script pxdesign ... --prebuild /path/to/protrelay/src/protrelay/tools/design/pxdesign/prebuild.sh
```

An installed distribution holds the same file at `importlib.resources.files("protrelay.tools.design.pxdesign") / "prebuild.sh"`. The script runs inside the writable sandbox with the base image's `nvcc` and with `cuobjdump` from `PATH` or from the environment's Triton, needs no GPU and refuses an existing `/opt/protrelay/pxdesign/extensions`. It compiles with the fork's own compile helper in a temporary directory, requires device code for `sm_70`, `sm_80`, `sm_86` and `sm_90` and no PTX, installs `/opt/protrelay/pxdesign/extensions/layernorm/fastfold_layer_norm_cuda.so`, which no import path reaches, loads that file back and requires the eight functions the fork calls, then writes its `{path, size, sha256}` record to `/opt/protrelay/pxdesign/extensions/pxdesign-layernorm-binding.json` and prints the digest to the build log. Devices of other compute capability majors have no code in this extension.

Bind the record in the runtime binding of the installation that holds it:

```json
{"native": {"pxdesign_layernorm_binding": "/opt/protrelay/pxdesign/extensions/pxdesign-layernorm-binding.json"}}
```

Under `use_kernels` `auto` the adapter verifies the record and the extension, copies the record beside `kernel-selection.json` and lets the kernel decision probe the fused route; compute capability 7 keeps the reference LayerNorm. A bound record or extension that is missing or differs is an error. Without the key the reference LayerNorm serves. `use_kernels` `true` and `false` do not read the key; `true` imports the extension as the fork does, so it needs an installation in which the fork finds or can build it.

A request states the dtype the allocated device runs: compute capability 7 runs `fp32`, and a `bf16` request under `auto` is refused there.

[Upstream installation and license](https://github.com/bytedance/PXDesign/tree/f788441313c84c3074fe9596ac2433f96b15c763)
