# pxdesign native installation

Build the locked PXDesign source and its pinned auxiliary sources in the Python environment identified by lock.json. Apply the listed metadata overrides when reproducing the pinned environment. Stage the PXDesign and three Protenix checkpoint files under checkpoints and bind data_dir to the CCD and cluster files consumed by its inference loader. The native model and transitive packages retain their respective terms.

Check out the upstream source at the source.sha of the registered lock.json revision you intend to run (protrelay install TOOL lists them) and follow the instructions bundled with that revision. Select a host executable, venv or Conda prefix providing that interpreter, or an Apptainer image containing it. Pass host installation paths through the runtime binding. The CPU distribution contains neither model weights nor the upstream program.

## Fused LayerNorm extension

A frozen fused LayerNorm extension is described by a `{path, size, sha256}` record. Bind the record in the runtime binding of the installation that holds it:

```json
{"native": {"pxdesign_layernorm_binding": "/opt/protrelay/pxdesign/extensions/pxdesign-layernorm-binding.json"}}
```

Under `use_kernels` `auto` the adapter verifies the record and the extension, copies the record beside `kernel-selection.json` and lets the kernel decision probe the fused route; compute capability 7 keeps the reference LayerNorm. A bound record or extension that is missing or differs is an error. Without the key the reference LayerNorm serves. `use_kernels` `true` and `false` do not read the key; `true` imports the extension as the fork does, so it needs an installation in which the fork finds or can build it.

A request states the dtype the allocated device runs: compute capability 7 runs `fp32`, and a `bf16` request under `auto` is refused there.

[Upstream installation and license](https://github.com/bytedance/PXDesign/tree/f788441313c84c3074fe9596ac2433f96b15c763)
