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
The source object records the model revision; the assets map gives each physical
file as a `{path, sha256, size}` record. Each worker verifies the bound Git revision and hashes declared asset files. Where a tool registers its supported source revisions, the worker requires a bound checkout's revision to be one of them, at an adapter_api the adapter serves ([native revisions](revisions.md)).
The worker can reuse an observed digest while file identity, size and timestamps agree. Input file verification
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
binding = asdict(model)
```

A binding names its model files in its top-level `assets`, which maps each role to a
`{"path": ..., "sha256": ..., "size": ...}` record: an absolute path without `..`, 64
lowercase hex digits and a byte count. `load_binding` and `Binding.parse` refuse any other
form, offline. The worker passes the records to the adapter as `runtime.assets`, and the
resident launcher refuses a request whose runtime names other records. `run_resident` calls
`Binding.check_assets()`, which compares each file's size and SHA-256 with its record, before
it builds any group, and records the observed digests in the run provenance as
`asset_digests`.

The same interface accepts a new site already supported by the Kit. The Kit
dry run reads the site profile and can run before the native files are mounted.
Use on_result(index, run) with run_resident to verify and persist each member
as soon as its native report is visible, even while later group members run.

## Container images

A profile can deploy a label as an Apptainer tool image that a
[container launcher](slurm.md#container-deployment) runs. The label keeps its ordinary
binding (`conda`, `venv` or `executable`, never `sif`), whose paths are paths inside the
image; the launcher supplies the controller, the bundles and a writable cache around it.
The [deployment lifecycle](slurm.md#lifecycle) orders the builds of these objects.

| Path in the container | Content |
| --- | --- |
| `/opt/protrelay/<dir>/src` | The tool's source checkout. |
| `/opt/protrelay/<dir>/env` | The tool's installation; a Conda environment's prefix is `env/prefix`. |
| `/opt/protrelay/<dir>/receipt.json` | The receipt of the image build. |
| The `guest` of each bundle (by convention `/assets/<dir>/`) | Bundles: weights and databases mounted read-only from their own images. A bundle built with `protrelay container bundle-script` has the guest `/assets/<dir>` and `SHA256SUMS` at its root ([build a bundle](installation.md#build-a-bundle)). |
| `/ctl` | The controller, mounted read-only: the interpreter in `/ctl/python` and the environment in `/ctl/venv`, with the consuming repository's locked dependencies and the repository itself as an editable install whose links point at `/project` ([build a controller](installation.md#build-a-controller)); `/ctl/venv/bin/python` runs ProtRelay and `/ctl/venv/bin/shk` the Kit. |
| `/cache` | The job's writable cache, with `home/` (the home directory) and `tmp/`. |
| `/project` | The project directory of `site_runtime.project`, bound read-only: the consuming repository's tree, which the controller's editable install points at. Absent when the profile names none. |

`<dir>` is the label's directory name, which the labels of one family share
([build a tool image](installation.md#build-a-tool-image)).

A tool image obeys these rules:

- It holds the tool's source, environment and receipt at the paths above, and the binding
  names them (for example `"prefix": "/opt/protrelay/opendde/env/prefix"`).
- It holds no weights, databases or kernel caches. Those reach the container as bundles at
  their `guest` paths and as kernel seeds in `/cache`.
- It writes only under `/cache` and `/tmp`. The launcher runs with `--containall`
  and `--cleanenv`; `HOME` is `/cache/home`, `TMPDIR` is `/cache/tmp` and `XDG_CACHE_HOME`
  is `/cache/home/.cache`, so compiled kernels land in the job cache.
- It reads only the host variables that the profile's `pass_env` names, and it needs no
  host path outside the profile's `binds`.
- For a GPU container its kernels serve every compute capability listed in
  `compute_capabilities`, as derived from its receipt's `arch_list`
  ([image receipts](#image-receipts)).

A label without a tool image of its own, such as ColabFold, names the base image as its
`image` in `containers`.

Bundles are read-only, and the Protenix runner serves templated requests from a read-only
data tree when the templates are embedded mmCIF JSON. Search alignments (`.a3m`, `.hhr`)
need the mmCIF library at `runtime_root/mmcif`, and the runner refuses them where it
neither exists nor can be created. It also fails a templated request in which a templated
chain got no template geometry
([Protenix installation](../src/protrelay/tools/fold/protenix/INSTALL.md)).

### Image receipts

A tool image built with `protrelay container build-script` holds
`/opt/protrelay/<dir>/receipt.json` ([build a tool image](installation.md#build-a-tool-image)),
`schema_version` 1, with exactly these keys:

| Key | Content |
| --- | --- |
| `label`, `directory` | The label, and its directory under `/opt/protrelay`: the last component of `--root`. |
| `revision` | `id` and `sha` of the registered revision the checkout is at. |
| `resolution` | `profile`, `sha256` of `resolution.json` and the `location` it was read from. |
| `base_image_sha256` | The sha256 of the base image file. |
| `python` | The version of the prefix python, such as `3.12.7`. |
| `accelerator` | `{"framework": "torch", "version", "arch_list"}` for an environment with torch, `{"framework": "jax", "version"}` for one with JAX and without torch, otherwise null. |
| `protrelay` | `version` of the ProtRelay that built the image. |
| `packages` | Installed distribution names (normalized to lowercase with `-`) and versions. |

`arch_list` is what `torch._C._cuda_getArchFlags()` reports in the prefix python, which
needs no visible device. The compute capabilities an image serves are derived from it with
`protrelay.runtime.image.served(arch_list, "X.Y")`: true when the list holds `sm_XZ` (or
the family form `sm_XZf`) with `Z <= Y`, or the architecture-specific `sm_XYa`. So
`["sm_70", "sm_80"]` serves 7.0, 7.5, 8.0, 8.6 and 8.9 but not 9.0, and `sm_100` serves
nothing below 10.0. `protrelay container receipt` refuses a `--base-sha256` that is not 64
lowercase hex digits, a checkout at a revision the label does not register and an
architecture list entry that is not `sm_<N>` or `compute_<N>` (optionally suffixed `a` or `f`).

### Bundle receipts

A bundle built with `protrelay container bundle-script`
([build a bundle](installation.md#build-a-bundle)) is stored beside its receipt,
`<dir>-<set>-<sha12>.receipt.json`, `schema_version` 1, with exactly these keys:

| Key | Content |
| --- | --- |
| `labels` | The labels whose roles the build checked, in the order given. |
| `directory`, `set`, `guest` | The image directory, the name of the set of files and the guest, `/assets/<dir>`. |
| `roles` | `{label: {role: {"path", "sha256", "size"}}}`: the asset records of each label's binding under the guest, with `path` relative to it. |
| `files` | The number of files and links that `SHA256SUMS` lists. |
| `sha256sums_sha256` | The sha256 of the bundle's `SHA256SUMS`. |
| `mksquashfs` | The version of `mksquashfs` that packed the bundle, such as `4.6.1`. |

### Controller receipts

A controller built with `protrelay container controller-script`
([build a controller](installation.md#build-a-controller)) is stored beside its receipt,
`<name>-<id>.receipt.json`, `schema_version` 1, with exactly these keys:

| Key | Content |
| --- | --- |
| `name` | `[project].name` of the repository's `pyproject.toml`. |
| `commit` | The full sha of the commit the controller was built from. |
| `inputs`, `inputs_id` | The git object id of each input path at that commit, and the inputs id. |
| `python` | The version of `/ctl/venv/bin/python`, such as `3.13.5`. |
| `base_image_sha256` | The sha256 of the base image file. |
| `protrelay`, `shk`, `package` | The installed versions of ProtRelay and sherlock-kit, and the version of the repository's own distribution in the metadata that the build installed. |

### Kernel seeds

Compiled kernels depend on the image and the GPU model. After a run on one GPU model, the
job cache holds them under `home/`; `protrelay container kernel-seed` exports them as a seed
([commands](slurm.md#commands) lists its options and their defaults inside a launcher):

```sh
DIR/protrelay container kernel-seed /cache --output /cache/tmp/seed.tar
```

A seed is an uncompressed tar of the regular files and directories under each `--include`
path, excluding `tmp/`, sockets, devices and anything a symbolic link would take outside the
cache. Members are sorted by name with owner fields cleared and modification times kept,
so the same cache content gives the same bytes. The first member, `seed.json`, records
`schema_version` 1, the label, `image_sha256`, `gpu_model` and every file's size and
sha256. Copy the seed to a source root and list its object record under the GPU model token
in the label's `kernels`; a launcher on that GPU model unpacks it into a new job cache
before the tool starts and reports its digest as `PROTRELAY_CONTAINER_SEED`.

### Container identity in bindings

`load_binding(profile, tool)` derives `source.container` for a label that the profile's
`containers` deploy: `{"image": sha256, "controller": sha256, "bundles": {guest: sha256}}`.
A binding that already states a different `source.container` is a `ValueError`. A worker
started by a launcher compares that identity with the one the launcher reports, so a worker
manifest cannot run against an image, controller or bundle it was not bound to.
The observed record the worker writes as `execution["container"]` also holds `project`:
the host path of the project directory (`site_runtime.project`), or null when the launcher
binds none. The project is no part of the identity a binding states and its content is
mutable, so a consuming repository that needs the commit of a run records it itself.

## Native interface facts

A cold invocation carries the adapter's actual entry script and arguments.
For resident execution, the prepared request identifies the module, engine,
load-time settings and per-member seed. The registered tool revision and
adapter's `ADAPTER_API` determine load compatibility. RFD4 records the root
seed, width and ordered members of its replay unit in the prepared invocation.

### Resident module loader

`runtime/native/_loader.py` (standard library only) builds the synthetic package
`_protrelay_native` for a tool module. Its search path lists, in this order, the directory of
the tool's module and `runtime/native`. A name in the first hides the same name in the second,
so a fold adapter's `resident.py` is the module `_protrelay_native.resident`. After the
package is registered, both directories leave `sys.path`: a vendor import of a top-level
module named `resident`, `supervise` or `_kernel_policy` reaches the vendor module. One
process holds one namespace; installing a different tool in it is refused. `resident.py` and
the PXDesign cold entry (`_launch.py`) load the tool through this one implementation.
`resident.py` loads `_loader.py` by path so that no helper name enters the vendor namespace.

Resident launch semantics: members of one compatible group run in one interpreter, and the
later members reuse the loaded model (`model_initialized` is false). A failed member, a
member that exceeds its deadline (return code 124) and a process that exits without a record
each end that interpreter. The failure belongs to that member alone, and the remaining
members run in a new interpreter. `on_result(index, run)` receives each member as soon as its
record is visible, so a later failure cannot withdraw an earlier result.

### Kernel and precision facts

A tool states its precision through its declaration (`protrelay.tools.declaration`): the
`dtype` setting, the receipt field that reports the executed dtype (`ObservedField`) and the
capability rules. `protrelay.contracts.settings.capability(declaration, "dtype", value, given)`
answers with `supported`, `unsupported` or `unverifiable` and a reason. A dtype outside the
declared `values` (`fp16` for Boltz) is `unsupported`; so is a spelling of a declared value that
the adapter does not list (`bf16-mixed` for Boltz, `float32` for RFD4), because the declared
values are the tuples of `protrelay.tools._precision`, which the adapters' own validators check
by literal membership. The canonical `bf16` and `fp32` are also accepted for a tool whose
trainer spells them `bf16-mixed` and `32-true` (BioEmu2). Preflight, the worker's alignment and
`settings_report` give the same answer through that function. Code that runs in a vendor
environment cannot import that table, so its own whitelists must list the same values.

A tool that declares `use_kernels` either asks the shared decision of `_kernel_policy`
(*shared*) or selects its own kernels (*own*); a tool without that setting has no optional
kernel path (*none*):

| Tool | Kernel selection | Fused family the shared policy probes | `fp32` on compute capability 7 |
| --- | --- | --- | --- |
| Boltz, BoltzGen, Protenix, OpenDDE | shared | `cuequivariance` (OpenDDE also probes its OpenDDE-Kernel route, below) | yes |
| ESMFold2 | shared | `esm` | yes |
| PXDesign | shared | `layernorm` | yes |
| RFD4 | shared | none: the optional path is not applicable | yes |
| LigandMPNN | shared | none: the optional path is not applicable | no |
| BindCraft2 | own | not probed | no |
| ColabFold, BioEmu2, ESM3dG, SaProtdG | none | not probed | no |

`tests/runtime/test_policy.py` holds these rows. It runs the shared decision against a
stand-in `torch` for every shared tool and requires the rows to equal its receipt, and it
requires each adapter's sources to ask the shared policy exactly when its row says so.

### Kernel routes by compute capability

Every adapter that declares `use_kernels` defaults to `auto`. Under `auto`,
`_kernel_policy.ROUTES` lists a tool's optional routes, fastest first. The decision takes the
first route that the allocated device's compute capability and the requested dtype admit and
whose smoke passes in an isolated subprocess on that device. When none passes, the reference
path serves. A smoke fails when its process exits nonzero or exceeds its time limit, and also
when it exits 0 but its output names a CUDA launch error: PTX that the driver does not support
or cannot compile, no kernel image for the device or an invalid device function. A launch is
asynchronous, and some drivers report success from the following synchronize. The recorded
error then holds the matching lines.

Automatic selection completes before the resident process initializes its GPU framework or
seeds a model; a resident adapter exports `prepare_kernels` for that. Device inspection and
operator probes use the allocated CUDA UUID, so one process at a time can own the context on
an exclusive-process GPU. When device inspection or the reference smoke fails in a process
that has already initialized CUDA, the error says that no probe can open such a GPU. The
model checks its device against the selected device before using the receipt. `True` takes
the first admitted route without a smoke, and `False` keeps the reference path.
`kernel-selection.json` records `selected_route`, `route_attempts` (each route's eligibility,
the reason when it is not eligible, and its smoke result and error) and
`selected_kernel_backend` (`fused` for any optional route, otherwise `reference`).

| Tool | cc 7.x | 8.0 | 8.6, 8.9 | 9.0 | 10.0 | 12.0 |
| --- | --- | --- | --- | --- | --- | --- |
| OpenDDE, `bf16`, `opendde_v2` | reference, `fp32` | OpenDDE-Kernel `sm80` | cuEquivariance | OpenDDE-Kernel `sm90` | cuEquivariance | OpenDDE-Kernel `sm120` |
| OpenDDE, `fp32` or `opendde_v1` | reference, `fp32` | cuEquivariance | cuEquivariance | cuEquivariance | cuEquivariance | cuEquivariance |
| Boltz, BoltzGen, Protenix | reference, `fp32` | cuEquivariance | cuEquivariance | cuEquivariance | cuEquivariance | cuEquivariance |
| ESMFold2 | reference, `fp32` | `fast` | `fast` | `fast` | `fast` | `fast` |
| PXDesign | reference, `fp32` | fast LayerNorm | fast LayerNorm | fast LayerNorm | fast LayerNorm | fast LayerNorm |
| BindCraft2 (own driver) | chunked attention, JAX triangles | cuDNN attention, cuEquivariance triangles | same as 8.0 | same as 8.0 | same as 8.0 | same as 8.0 |
| LigandMPNN, RFD4 | reference | reference | reference | reference | reference | reference |

Each cell is the route `auto` prefers in an environment that holds it; a failed smoke moves to
the next route in the row's list (OpenDDE-Kernel to cuEquivariance, any route to reference).
OpenDDE-Kernel needs the kernel and its CUDA objects: the OpenDDE `cuda12` resolution holds
them for compute capability 8.0 and 9.0, and a CUDA 13 environment can also hold them for 12.0
([OpenDDE installation](../src/protrelay/tools/fold/opendde/INSTALL.md)). Elsewhere
cuEquivariance serves those columns.

On compute capability 7, every tool whose shared policy selects `fp32` there (the table above)
runs in `fp32`, and under `use_kernels="auto"` its adapter refuses a request for another dtype
before it builds a model, with a message that names the dtype the device needs. A
`kernel_selection` supplied to the RFD4 generator is enforced the same way under any
`use_kernels`. BindCraft2 is the exception: its own driver selects `bfloat16` on every device,
including compute capability 7.

A device is served only when the environment's builds carry its architecture. CUDA 13 builds
of PyTorch and JAX carry no `sm_70` code, and neither does PyTorch 2.11 built for CUDA 12.8,
so a V100 needs a CUDA 12 environment whose builds do. The `cuda12` resolutions of BoltzGen,
ESMFold2, OpenDDE and RFD4 lock PyTorch built for CUDA 12.6 (`sm_50` to `sm_90`), which does
not run on compute capability 10.0 or 12.0. Those devices take the `cuda12.8` resolution of
BoltzGen and ESMFold2 (`sm_75` to `sm_120`), the `cuda12.9` resolution of OpenDDE or the
`cuda13` resolution of RFD4.

PXDesign's fast LayerNorm is eligible only when a frozen extension is bound. The native binding
key `pxdesign_layernorm_binding` names the extension's `{path, size, sha256}` record by
absolute path. Under `use_kernels="auto"` the adapter verifies the record and the extension and
copies the record to `pxdesign-layernorm-binding.json` beside `kernel-selection.json` before the
decision; a bound record or extension that is missing or differs is an error. Without the key
the receipt records that no frozen extension is bound and the reference LayerNorm serves. An
image built with the adapter's `prebuild.sh` holds the record at
`/opt/protrelay/pxdesign/extensions/pxdesign-layernorm-binding.json`. That extension carries
device code for compute capability major versions 7, 8 and 9 only, so the 10.0 and 12.0 cells
need an extension built for those devices. The smoke compares the extension's output for random
operands with PyTorch's `layer_norm`, because the extension does not check its launches
([PXDesign installation](../src/protrelay/tools/design/pxdesign/install.md)).

BindCraft2 probes cuDNN attention and cuEquivariance triangle updates on compute capability 8
and above and keeps each one only when its probe passes. Each probe runs one operator alone, so
the native gradient is qualified separately for each GPU model
([BindCraft2 installation](../src/protrelay/tools/design/bindcraft2/install.md)).
cuEquivariance computes triangle updates of 100 residues or fewer in plain JAX, so that
qualification needs a longer complex.

ESMFold2's `fast` backend is the bit-exact fused Triton set plus approximate inference kernels
(MSA-encoder triangle multiplication, diffusion and atom-transformer steps, and `opt_core`
kernels on `sm_90` when that package is installed). Those kernels check their own shape and
device conditions and otherwise use the fused path, so the fused-kernel smoke qualifies the
route. An `fp32` fold disables the checkpoint's hard-coded CUDA `bf16` autocast and keeps the
upstream explicit `bf16` casts, such as those of atom attention, so the receipt records `fp32`
while `native-compute.json` can report a mixed effective dtype. Compute capability 7.x runs
this way.

OpenDDE-Kernel serves only the devices for which it has a native FlashPairformer member;
on other devices its own runner policy keeps PyTorch triangle kernels, which cuEquivariance
outperforms. Its smoke requires the CUDA core that the resident accepts (the installed
package's core, built for the CUDA runtime of this PyTorch), loads it, requires the operators
of the kernel's inference preflight, and compares its SwiGLU and a masked, biased `bf16`
attention through the member with PyTorch. It forces the expected member through
`LIFERNEL_FLASHPAIRFORMER_MEMBER`, so a member that cannot load fails the smoke instead of
falling back to the portable Triton member. It compiles no CUDA code: an `sm80` or `sm120`
member must be an object in the package's `lib/` directory or a PyTorch extension build that
`ninja -n` finds up to date. The `sm90` member is a Gluon kernel that Triton compiles; the
smoke has 30 minutes for those compiles on a cold cache. On this route the resident requires
the same core, sets `OPENDDE_KERNEL=1` and the forced member, enters the native
`opendde_kernel_inference_context` before it constructs the runner and holds that context for
the life of the process. On other routes it sets `OPENDDE_KERNEL=0`. The resident always sets
`LAYERNORM_TYPE=torch`, because OpenDDE's fast LayerNorm compiles into the source tree on first
use. `native-compute.json` reports `native_reports.opendde_kernel`: the member each
OpenDDE-Kernel family resolved, the alternatives it rejected, and the FlashPairformer calls of
that request. The kernel's diffusion fusion status counts each call that it hands back to the
upstream forward; the input embedder's atom attention, which has no sample dimension, is one
such call in each forward of the model.

The routes leave these faster paths unused:

| Path | Why no route takes it |
| --- | --- |
| RFD4 cuEquivariance attention and triangle multiplication | The fused triangle multiplication runs only under `torch.compile`, and the adapter passes `compile_lengths=null`, so the bundle's `tri_mult_backend` falls back to PyTorch with one warning. Compiling the fifteen default length buckets costs minutes per worker, and the shared policy has no RFD4 smoke, so RFD4 lists no route and its receipt records the reference path. |
| Protenix fast LayerNorm | Protenix compiles the extension into its source tree when the prebuilt object does not load on the device, so `auto` keeps `LAYERNORM_TYPE=torch`. `use_kernels=True` sets `fast_layernorm`, which a container cannot compile where the source tree and the `runtime_root` that holds `TORCH_EXTENSIONS_DIR` are read-only. |
| OpenDDE fast LayerNorm | It compiles into the source tree on first use. |
| OpenDDE-Kernel on compute capability 8.6, 8.9 and 10.0 | Only its portable Triton member serves these devices, and its runner policy keeps PyTorch triangle kernels there, so cuEquivariance serves them. |
| OpenDDE-Kernel under the OpenDDE `cuda12.9` resolution | That resolution installs OpenDDE without its `gpu` extra. There the OpenDDE-Kernel smoke fails at import, the receipt records that attempt, and cuEquivariance serves compute capability 8.0, 9.0 and 12.0. `use_kernels=True` selects OpenDDE-Kernel on those devices without a smoke, which that environment cannot serve, so keep `auto` there. |
| TF32 and fp8 | A route selects kernels, not the matmul precision protocol. Boltz keeps the native `float32_matmul_precision("highest")`, ESMFold2's `fast` diffusion sampler stays fp32, ESMC, bundled in the ESMFold2.1 checkpoint or loaded from a separate snapshot, runs in the requested dtype rather than the loader's fp8 default, and BioEmu2 and the stability adapters keep their native precision. |
| ESMFold2 `opt_core` and FlashAttention | The bound environments do not install them. Without `opt_core`, `fast` on `sm_90` uses its Triton members, and the model warns once. |
| BindCraft2 chunked attention with cuEquivariance | `auto` takes cuDNN attention whenever its smoke passes, and no kernel policy selects the combination. The native document requests it: with `use_kernels` false in the specification, `attention_backend: "chunked"` and `use_cueq: true` there reach BindCraft2 without a smoke or a kernel record ([BindCraft2 installation](../src/protrelay/tools/design/bindcraft2/install.md)). |

### Source and offline policy

`Declaration.guards`, a `GuardFacts` of `protrelay.contracts.roles`, records what a tool's
native modules enforce themselves: an import from the bound checkout (`imports`), an asset
re-hash (`assets`) and how downloads are kept away (`download`: `hook`, `env`, `precheck`,
`protocol` or `none`). It also lists the tool's intentional network modes (`network`, `msa`
for ColabFold). A binding states what its installation guarantees in `source.capabilities`:

| Key | Meaning |
| --- | --- |
| `clean` | `tracked`: no modified or staged tracked file at HEAD. `all`: additionally no untracked file that git does not ignore. Needs `source.checkout`, which must be the root of a git repository with a commit; a missing directory, a directory inside another repository, a non-git directory and a repository without a commit raise `ValueError` naming the checkout. The host reads the checkout with git's optional locks, `core.fsmonitor` and every configured filter driver (`filter.<name>.clean`, `smudge`, `process` and `required`) disabled and without inherited `GIT_*` variables, so the check never rewrites the index or runs a command the checkout configures. The paths of hidden files are read from NUL-separated output and decoded with the file system encoding, so a name that is not valid UTF-8 survives as surrogate escapes; the modified and untracked entries keep the spelling git prints, in which such a name is quoted. A checkout with an assume-unchanged or skip-worktree tracked file is reported `unverifiable`, because git does not compare those files with HEAD. |
| `imports` | `checkout`: the vendor package is imported from the bound checkout. |
| `assets` | `consumed`: the native process reads exactly the bound asset files. |
| `offline` | The installation holds every file the run needs. A tool with a network mode (ColabFold) also needs `native.offline` true, its cache-only option. |
| `caches` | Names of provided caches; each is an asset role or a `native` key. |
| `network` | Intentional network modes (`msa`). Only a tool that has the mode accepts it, and it excludes `offline`. |

The worker checks declared source capabilities before launch and records its
report in `metadata["execution"]["policy"]`. A clean checkout can be verified
on the host. Import, asset and offline declarations depend on the native
guard in the selected adapter. Each capability carries its own evidence state.
