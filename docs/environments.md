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
or digest in the records, the inventory or the pinned digests, and a relative locator, are
refused before a member starts (a binding too incomplete to parse as an installation, with no
`kind` or `entrypoint`, is left to the launcher), and changed file sizes or bytes are refused by `run_resident` before any group is
built. A worker preparation, an unbound preparation and a direct adapter call reach the same
representation, because the launcher makes the choice.

The same interface accepts a new site already supported by the Kit. The Kit
dry run reads the site profile and can run before the native files are mounted.
Use on_result(index, run) with run_resident to verify and persist each member
as soon as its native report is visible, even while later group members run.

## Native interface facts

An adapter package reaches its vendor environment through up to four separate interfaces.
`protrelay.runtime.native.contract` declares each as its own table with one row per adapter
package (twelve packages, fourteen execution labels). A row is `None` where the package has
no such interface, so a new adapter states what it does not have.

| Table | Fact |
| --- | --- |
| `COLD` (`ColdArgv`) | The one-shot start. `packaged`: `prepare` puts a script that ships beside the adapter at `argv[0]`. `vendor`: `argv[0]` is a script of the bound checkout (LigandMPNN `run.py`). `none`: `argv` is empty because the tool only runs resident. |
| `RESIDENT` (`ResidentMember`) | The resident batch protocol: the packaged module that defines `Adapter(request).predict(request)`, and its engine (`cpu`, `jax` or `torch`). Every request carries a nonnegative integer `seed`. The resident process answers each member with a record of `MEMBER_KEYS`, plus `device` and `metrics` on success or `error` on failure. |
| `LOAD` (`LoadTime`) | Load-time compatibility: the adapter package exposes `ADAPTER_API`, the `adapter_api` levels it serves, and every registered revision's level must be in it (`check_source_revision`, `protrelay install`). `native_lock` names the native-side module that reads the sibling `lock.json` with the standard library. A tool without a vendor source has no registry. |
| `REPLAY` (`OrderedReplay`) | The ordered replay unit. RFD4 records `settings["replay"]` (seed, batch size and the members in registered order) and `settings["replay_id"]`, the identity of the whole unit. `collect` accepts a member only when the observed native order is a prefix of the registered order, the resolved native seed and width equal the unit's, and every insertion event belongs to an observed member. |

`contract.cold(label)`, `resident(label)`, `load_time(label)` and `replay(label)` take an
execution label or a package name. The module uses the standard library only; a vendor
process never imports it.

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
capability rules. `protrelay.runtime.policy.precision_facts(label)` returns them and answers
`result(dtype, **given)` with `supported`, `unsupported` or `unverifiable` and a reason. A dtype
outside the declared `values` (`fp16` for Boltz) is `unsupported`; so is a spelling of a declared
value that the adapter does not list (`bf16-mixed` for Boltz, `float32` for RFD4), because the
declared values are the tuples of `protrelay.tools._precision`, which the adapters' own
validators check by literal membership. The canonical `bf16` and `fp32` are also accepted
for a tool whose trainer spells them `bf16-mixed` and `32-true` (BioEmu2). Preflight, the
worker's alignment and `settings_report` give the same answer through
`protrelay.execution.alignment.capability`. Code that runs in a vendor environment cannot
import that table, so its own whitelists must list the same values.
`kernel_policy_facts(label)` adds the `use_kernels` setting and the driver-side facts of
`runtime/native/capability.py`:

| Fact | Meaning |
| --- | --- |
| `KernelFacts.policy` | `shared`: the tool asks `_kernel_policy` (Boltz, BoltzGen, Protenix, OpenDDE, ESMFold2, PXDesign, LigandMPNN, RFD4). `own`: BindCraft2 selects its own. `none`: no optional kernel path. |
| `KernelFacts.optional` | The fused family the shared policy probes: `cuequivariance`, `esm` or `layernorm`. None for LigandMPNN and RFD4, whose optional path is not applicable. |
| `KernelFacts.fp32_on_cc7` | The selected dtype is `fp32` on devices of compute capability 7. |

A test runs the shared decision against a stand-in `torch` for every shared tool and requires
these rows to equal its receipt.

### Source and offline policy

`GuardFacts` (same module) records what a tool's native modules enforce themselves: a clean
tracked tree, an import from the bound checkout, an asset re-hash, and how downloads are kept
away (`hook`, `env`, `precheck`, `protocol` or `none`). It also lists the tool's intentional
network modes (`msa` for ColabFold). A binding states what its installation guarantees in
`source.capabilities`:

| Key | Meaning |
| --- | --- |
| `clean` | `tracked`: no modified or staged tracked file at HEAD. `all`: additionally no untracked file that git does not ignore. Needs `source.checkout`, which must be the root of a git repository with a commit; a missing directory, a directory inside another repository, a non-git directory and a repository without a commit raise `ValueError` naming the checkout. The host reads the checkout with git's optional locks, `core.fsmonitor` and every configured filter driver (`filter.<name>.clean`, `smudge`, `process` and `required`) disabled and without inherited `GIT_*` variables, so the check never rewrites the index or runs a command the checkout configures. The paths of hidden files are read from NUL-separated output and decoded with the file system encoding, so a name that is not valid UTF-8 survives as surrogate escapes; the modified and untracked entries keep the spelling git prints, in which such a name is quoted. A checkout with an assume-unchanged or skip-worktree tracked file is reported `unverifiable`, because git does not compare those files with HEAD. |
| `imports` | `checkout`: the vendor package is imported from the bound checkout. |
| `assets` | `consumed`: the native process reads exactly the bound asset files. |
| `offline` | The installation holds every file the run needs. A tool with a network mode (ColabFold) also needs `native.offline` true, its cache-only option. |
| `caches` | Names of provided caches; each is an asset role or a `native` key. |
| `network` | Intentional network modes (`msa`). Only a tool that has the mode accepts it, and it excludes `offline`. |

`protrelay.runtime.policy.check_policy(tool, binding, profile)` applies them. The legacy
profile (`None`) checks nothing. A shard with `execution_mode` `validated` selects the
`validated` profile: the worker verifies `clean` on the host (`verified`, or `unverifiable` for a checkout with hidden tracked files) and rejects contradictions
before launch, records the report in `metadata["execution"]["policy"]` of each member result it collects (a
legacy run records none; the field is outside every content digest), and reports `imports`, `assets` and `offline` as `declared` where the tool's own guard
(or, for `offline`, its checked cache-only option) covers them and `unverifiable` where
nothing does. A capability the binding does not declare is `not declared` and never fails. A binding without capability declarations keeps its legacy behavior.
`Binding.check_source` compares HEAD only.
