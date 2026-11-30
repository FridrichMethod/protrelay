# Native runtime bindings

A CPU installation can prepare requests and read results without installing a
model. A deployment binds a tool to an existing executable, venv, Conda prefix,
or Apptainer SIF. The adapter supplies arguments, the working directory, native
inputs, and output roles. The runtime never upgrades a bound installation.

A JSON profile has `schema_version` 1 and a `bindings` object keyed by tool ID.
Load a binding with `load_binding(profile, tool)`. The
[CPU example](../configs/runtime/example.json) selects the system Python
interpreter for the query-only ColabFold adapter. A model binding records the
paths to that tool's installation and its assets on the execution host.
The source object records the model revision and checksum of the existing asset
receipt; the assets map gives the physical files. Each worker verifies the bound Git revision and hashes declared asset files.
When a receipt is present, its asset names and digests must match. The worker
can reuse an observed digest while file identity, size and timestamps agree. Input file verification
belongs to the workflow consuming or staging the files. The optional native
object provides tool-specific options such as checkpoint_path or model_snapshot.

| Kind | Required fields | Execution |
| --- | --- | --- |
| executable | entrypoint | Resolve the program on the host. Supply version_argv when the upstream exposes a bounded version query. |
| venv | prefix, entrypoint | Use the entry from the prefix's bin directory, prepend that directory to PATH, set VIRTUAL_ENV and isolate ambient Python paths. |
| conda | prefix, entrypoint | Use the selected prefix and CONDA_PREFIX. Set conda_sh to the deployment activation script for full prefix activation or declare specific activation_hooks in execution order. Each hook runs in the launch shell with positional arguments. |
| sif | image, image_sha256, entrypoint | Verify the image, select the in-image entry point, and launch through apptainer exec. Use gpu for CUDA passthrough. |

For a SIF, mounts is a list of host, guest and writable fields. Mount source
directories, weights and caches explicitly. An argv path must resolve through
a mount. The runtime mounts the wheel's driver resources and native work
directories, translates path arguments and flag=value paths, and retains
same-path aliases for paths embedded in native input documents. It checks
writability for declared expected outputs. GPU visibility follows the allocation.
A profile can override the apptainer command with a site-specific executable.

```python
from pathlib import Path
from protrelay.contracts import NativeInvocation
from protrelay.runtime import launch

cwd = str(Path.cwd())
binding = {"kind": "executable", "entrypoint": "python3", "version_argv": ["--version"]}
inv = NativeInvocation("python", ("-c", "print(13)"), cwd)
run = launch(binding, inv, timeout=10)
assert run.returncode == 0
```

## Resident execution

Call run_resident(binding, invocations, timeout=seconds) for a finite list of
ordinary or resident-capable invocations. For resident tools the native
interpreter loads the packaged adapter once for each compatible group. The
upstream need not install the ProtRelay CPU wheel. A single invocation through
launch uses the same implementation.

Adapters attach a resident object to invocation.settings. It names the module
(an absolute packaged Python file exposing Adapter(request).predict(request)),
engine (torch, jax, or cpu), compatibility (the load-time settings), and request
(per-member seed, scientific arguments, and input/output paths). Distinct
bindings, variants, dtypes, kernel policies and model-load settings require
separate interpreter processes. The driver resets the declared RNG for each
member and retains its settings and outputs. A failed prediction retires its
process before another member runs. Native tensor batching and ordered RNG
units remain adapter-specific. Each member gets a bounded deadline. A process-group supervisor holds the
worker's lifetime pipe. If the local worker exits unexpectedly, the supervisor
stops the native model and helpers in that process group.

Run provenance contains the argv, binding and asset identities, requested
settings, return code through Run.returncode, and subprocess output tails up
to 64 KiB per stream. Set invocation.settings.log_path to a new absolute
filename per attempt to stream complete combined native output and preserve
it across a timeout. Resident requests add the observed interpreter, device
and native adapter observations. A CPU stand-in exercises isolated launch and
model reuse. GPU integration requires a run with the indicated upstream model.
Set PROTRELAY_TEST_SIF to an existing image containing Python to run the real
Apptainer smoke test when the runtime is available.

## Reusing a cluster deployment

Start with the [Sherlock](../configs/sites/sherlock/profile.json) or
[Marlowe](../configs/sites/marlowe/profile.json) site profile. Each example
has an empty binding map. Fill in the Kit project settings and record the
tools available on that site. For each model, bind the upstream source
revision, interpreter or container, weights, and required databases.
Keep machine-specific profiles in your deployment.

Install or copy the selected JSON in the deployment alongside the Kit site
profile. Set that profile's runtime_bindings value to the JSON filename.
The following lookup resolves the deployment for constructing the worker
manifest. Supply the Kit project and work directory for the selected site and
stage the resulting manifest and its input artifacts there.

```python
from dataclasses import asdict
from pathlib import Path

from protrelay.execution.slurm.jobs import SiteProfile
from protrelay.runtime import load_binding

site = SiteProfile.load(Path("deployment/sherlock/profile.json"))
model = load_binding(site.runtime_bindings, "opendde")
model.registered_assets()
binding = asdict(model)
```

When a deployment supplies `native.asset_inventory` and
`source.asset_digests`, `registered_assets()` checks the role names, locators,
SHA-256 digests and byte counts offline. The worker checks deployed file
sizes and hashes their contents before launch.

The same interface accepts a new site already supported by the Kit. The Kit
dry run reads the site profile and can run before the native files are mounted.
Use on_result(index, run) with run_resident to verify and persist each member
as soon as its native report is visible, even while later group members run.
