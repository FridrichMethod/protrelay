# Native runtime bindings

A CPU installation can prepare requests and read results without installing a
model. A deployment binds a tool to an existing executable, venv, Conda prefix,
or Apptainer SIF. The adapter supplies arguments, the working directory, native
inputs, and output roles. The runtime never upgrades a bound installation.

A JSON profile has `schema_version` 1 and a `bindings` object keyed by tool ID.
Load a binding with `load_binding(profile, tool)`. The
[CPU example](../examples/query_only_binding.json) selects the system Python
interpreter for the query-only ColabFold adapter. A model binding records the
paths to that tool's installation and its assets on the execution host.
The source object records the model revision and checksum of the existing asset
receipt; the assets map gives the physical files. Each worker verifies the bound Git revision and hashes declared asset files. Where a tool registers its supported source revisions, the worker requires a bound checkout's revision to be one of them, at an adapter_api the adapter serves ([native revisions](revisions.md)).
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
writability for declared expected outputs. `run_resident` repeats that check for every
member before launching it, in the container view built from the binding's mounts, the wheel
resources, the member's working path and the bound assets. A working path inside a read-only
mount, an expected output outside every mount, or an expected output whose innermost mount
is read-only (a read-only mount nested below a writable one) refuses that member: it
returns a failed `Run` (`returncode` 1, the reason in `stderr`, `provenance["launched"]`
false) and the other members run. `launch` of a single invocation raises `ValueError`
instead. `protrelay.runtime.container.check_writable(binding, invocation)` runs the same
check without launching. GPU visibility follows the allocation.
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

Keep tool bindings in the repository that runs the workflow. For a worker on a
workstation or in an allocation, use `dataclasses.asdict(load_binding(path, tool))`
as the `binding` in the worker manifest. For each model, bind its upstream
source revision, interpreter or container, weights, and required databases.

For the optional sherlock-kit integration, the [deployment guide](slurm.md)
links downloadable site templates with empty binding maps. Populate the map
in your project's copy and set the site profile's `runtime_bindings` to its
path, relative to the profile's directory. The following lookup constructs the
worker binding for a deployment that has an OpenDDE installation.

```python
from dataclasses import asdict
from pathlib import Path

from protrelay.integrations.sherlock_kit import SiteProfile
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

A binding states its assets in one of two forms. In the flat form `assets` maps each
role to a locator and an optional receipt (`source.asset_receipt`) carries size and
digest; the prepared request keeps the locators and the receipt path. In the record form
`native.assets` maps each role to a `{path, sha256, size}` record next to the locators. The
records must equal the registered inventory, which must agree with the locators and the
pinned digests: `Binding.asset_records()` returns them or raises `ValueError`. The worker
runs that check when it prepares a member, and the resident launcher repeats it for each
group. When a prepared request names the bound files by locator, the launcher presents the
records, so the resident process receives the installation's own representation. A request
that names other files conflicts with the installation and is refused. A wrong path, size
or digest in the records, the inventory or the pinned digests is refused before a member
starts, and changed file sizes or bytes are refused by `run_resident` before any group is
built. A worker preparation, an unbound preparation and a direct adapter call reach the same
representation, because the launcher makes the choice.

The same interface accepts a new site already supported by the Kit. The Kit
dry run reads the site profile and can run before the native files are mounted.
Use on_result(index, run) with run_resident to verify and persist each member
as soon as its native report is visible, even while later group members run.
