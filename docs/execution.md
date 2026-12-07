# Shard execution and recovery

Place the SQLite ownership database on durable local storage at the coordinator.
All coordinators for one campaign must use that same file. Use separate stores
for independent campaigns. An immutable shard describes its tool, ordered member
requests, input roles and digests, effective protocol and dtype. Its attempt token
identifies one launch. A scheduler job ID is an attribute of that attempt.

## Standalone worker

Pass one JSON file to the installed command `protrelay worker shard.json`
on the workstation or inside your Slurm allocation. Both use the CPU wheel and
the tool binding in the manifest. The [batch script](../examples/slurm/worker.sh)
runs this entry point through your site's scheduler.
For example the following local CPU shard uses two explicitly supplied sequences
and creates query-only alignments without an external search. Set the executable
to your installed CPU interpreter, the output directory to writable storage and
use a fresh attempt token for each independent launch.

```json
{
  "kind": "shard",
  "schema_version": 2,
  "shard_id": "example",
  "attempt": "example-1",
  "tool": "colabfold",
  "binding": {"kind": "executable", "entrypoint": "python3"},
  "protocol": {"mode": "query-only"},
  "members": [
    {"member_id": "example-a", "spec": {"mode": "query-only", "chains": [
      {"id": "A", "sequence": "AGT"}, {"id": "B", "sequence": "SEP"}
    ]}}
  ],
  "timeout": 60,
  "output_dir": "/tmp/protrelay-example"
}
```

Use `inputs` for staged content. Each item is an `Artifact` with unique
`role`, site-specific `path` and `sha256`. Reference it inside adapter
specs with `{"$artifact":"role-name"}` to keep physical paths out of the
scientific identity. The worker validates every staged digest before native
preparation. Site binding options are merged into the adapter's runtime map.
Put protocol-sensitive parameters and source/model identities in the protocol.
Bindings eligible for a protocol must implement its effective settings.

## Scientific inputs

Each ordinary member supplies a unique `member_id` and a `spec` object. For an
ordered request of a tool that declares ordered units (RFD4), put the complete
native group in `unit_spec`, and list the member IDs in the same order in the
outer `members`; a shard of any other tool with a `unit_spec` is refused. The
group's seed, batch width and member order determine replay. The optional
`lineage` on a member carries its scientific parentage.

Use `{"$artifact": "role"}` for a file slot in a portable specification.
List each role once in `inputs` with its SHA-256 and deployment locator. Omit
`inputs` or use `[]` for a request with no input files. Direct adapter calls
can take local paths. Changing a locator while preserving the role and bytes
preserves the registered task. Changing the role, digest, effective settings
or the order of an ordered unit changes its scientific identity.

Put deployment locations for weights, caches, source checkouts and executable
dependencies in the binding. A portable member's `spec.runtime` can name the
scientific selectors that its adapter declares, such as OpenDDE's model name
and source SHA. Direct local preparation can use deployment paths explicitly;
a shard specification that states one of the declaration's `direct_locators`
is refused.

The adapter declaration identifies the files read inside native documents.
Preflight inspects locally available documents, including BoltzGen YAML
includes and scaffold paths consumed by BindCraft2 filters. The worker verifies the actual files on its host before preparation.
Native documents may contain vendor-relative references. Stage their verified
dependencies at the locations that the document and adapter resolve.

Members are prepared separately and compatible resident requests run together:
consecutive members share one interpreter when their tool, resident module, engine,
resident `compatibility` and request `runtime` agree. Each adapter puts every value its
model load depends on into `compatibility`; a value applied per prediction stays out.
A member whose working path or expected outputs are not writable in an Apptainer
binding's container view fails alone, before launch, with the reason in its record;
the remaining members run ([runtime bindings](environments.md)).
Set `unit_spec` to the native request of a tool that declares ordered units (RFD4)
to execute a frozen multi-member RNG unit. Its ordered `members`, `batch_size`
and `seed` are retained even when handoff admits only a subset. An interrupted
attempt can retain verified published members. Native preparation and new
processes use fresh directories.
Each result records the tool disposition, artifacts and available native
provenance. The worker atomically publishes member records and the final
`<output_dir>/<attempt>/results.json`. Reentry to the same attempt verifies
the immutable request and published artifacts before reuse. The worker reads the frozen
request, member receipts and prepared invocations with the strict wire parser.
Recovery verifies the member, tool, attempt and task associated with a prepared
invocation before reading its native files. A journal mismatch preserves the
last valid checkpoint. Recovered rows follow the original admission order.

### Registering a validated chain

A chain of stages is a sequence of validated shards, one per stage, each with its own
`shard_id` and a `member_id` that is unique across the ledger. A stage declares as `inputs`
the files it reads, with the role, a `path` that exists where the worker runs and the
`sha256` of the stage that produced the file (`select_artifact(result, ...).artifact` gives
the verified artifact; `dataclasses.replace(artifact, role=...)` renames its role for the
consumer). Refer to each file from the specification with `{"$artifact": role}`. A stage that
reads one file under two roles declares both roles at the one path and names the file by
the role its slot reads; the bare path is ambiguous and is refused. A fold can carry its molecule inline. If it uses an MSA or a template, declare
the corresponding input files. The next stage reads the folded structure by role.

Register the shard through `Coordinator.register` before adding its attempt and
site binding. `protrelay preflight SHARD [--binding FILE]` reports field-specific
errors and checks that require the deployment host. `protrelay worker SHARD`
checks the resolved files and source policy there. Each attempt publishes its
request, per-member records and final return atomically. Reopening an attempt
verifies its completed artifacts before reuse.

## Alignment of protocol, binding and prepared request

The declaration describes each tool's accepted setting locations, model and
receipt fields. Supply Boltz precision as `settings.dtype` and templates as
`boltz_templates`. A misplaced setting raises a field diagnostic in direct
preparation, the CLI and the shard worker. The protocol records the requested
scientific settings. Preparation records the values it applied in the prepared
invocation's `settings["requested"]` and the model in `settings["model"]` (see
[interfaces](interfaces.md#declared-models-settings-and-observations)); the worker
compares the protocol and the binding with them before the native run.
An observation requires a native receipt that reports the setting.

## Source policy record

`metadata["execution"]["policy"]` records the worker's checks of the source
and declared capabilities. An absent observation stays unavailable.
See [runtime bindings](environments.md#source-and-offline-policy).

## Preflight

`protrelay.execution.preflight(shard, binding=None)` returns diagnostics for
schema, inputs, model and settings, and the supplied binding. The CLI exits
with status 1 for errors. Input and asset digests, mounts, output permissions,
checkout state and native runtime availability also need deployment evidence.

## Settings report

`protrelay.execution.settings_report(tool, protocol, inv=None, result=None, run=None)`
describes each protocol setting as a plain mapping. It is computed when read, from the
prepared invocation and the producer's receipt; no terminal result or content digest
contains it. For each setting it gives `requested`, `capability`, `applied` and `observed`:

| Field | States |
| --- | --- |
| `applied.state` | `applied`, `conflict`, `dropped`, `unsupported`, `unavailable` (no prepared invocation); `applied.value` is the value of `settings["requested"]` |
| `observed.state` | `consistent`, `conflict`, `indeterminate` (a value such as `mixed`), `unavailable` |
| `observed.reason` | `unsupported_setting`, `producer_cannot_observe`, `no_native_record` (a run without a native record), `recovered_after_interruption` (a partial return), `not_reported`, `not_run` (no run was given, for a resident-sourced or a metadata-sourced field alike) |

When the protocol names a model, the report also carries `model`: the requested name, its
`canonical` spelling and `applied.state` (`applied`, `conflict`, `dropped` or `unavailable`
without a prepared invocation).

An observed value that conflicts with the protocol is a different state from an
unavailable observation and from a consistent one. A producer that returns nothing for a
setting yields `producer_cannot_observe`, not consistency.

## Custom worker

`protrelay worker` prepares, runs and collects each member with five public functions. A
project that runs members its own way, with another journal or admission rule, assembles
its worker from the same functions:

```python
from protrelay.execution import collect_member, prepare_member
from protrelay.runtime import launch
from protrelay.tools import adapter

module = adapter(tool)
inv = prepare_member(module, spec, inputs, binding, workdir, protocol, validated_tool=tool)
run = launch(binding, inv, timeout=3600)
result = collect_member(module, inv, member_id, run, tool, protocol)
```

`protrelay.execution.prepare_member(module, spec, inputs, binding, workdir, protocol, *,
validated_tool=None, inspected=False)` returns the `NativeInvocation` of one member.
`module` is the adapter (`protrelay.tools.adapter(label)`), `spec` the member
specification, `inputs` maps each input role to the local path of its file, which the
caller has verified against its digest, `binding` is the binding mapping, `workdir` an
existing directory for the native documents and `protocol` the shard protocol. The
function inspects the files the specification reads, replaces each `{"$artifact": role}`
with its path, merges the bound native options and asset records into `spec["runtime"]`,
calls the adapter's `prepare` and checks the prepared request against the protocol and the
binding ([alignment](#alignment-of-protocol-binding-and-prepared-request)).
`validated_tool` is the adapter label; without it the label is looked up from the module.
`inspected=True` skips the file inspection for a caller that has inspected the whole
shard, as the worker does. A failed inspection, a runtime option that contradicts the
binding and a misaligned request raise `ValueError`.

`protrelay.execution.collect_member(module, inv, member, run, tool, protocol, *,
partial=False, policy=None, container=None)` returns the `ToolResult` of `member` from its
prepared `inv` and the `Run` that executed it. The function calls the adapter's `collect`,
checks each reported native observation against `protocol` and verifies the result
artifacts. A nonzero `run.returncode` makes the result `failed` unless the adapter
rejected the member or, with `partial=True`, completed it (an ordered unit, a recovered
partial return). A `ValueError`, `TypeError`, `KeyError`, `RuntimeError` or `OSError`
during collection gives a `failed` result whose metadata holds `error` and `kind`. The
result metadata always carries `returncode` and `execution`, the run provenance, with
`policy` and `container` added when they are given (the worker passes the source policy
record and the observed container identity).

`protrelay.runtime.run_process(argv, cwd, env, timeout, stdout, stderr, progress=(),
on_progress=None)` runs `argv` in `cwd` with exactly the environment `env` and returns its
exit status (128 plus the signal number for a process ended by a signal). A packaged
supervisor holds the native process group and kills it when the calling process
disappears. `stdout` and `stderr` are `pathlib.Path` objects that the call creates and
that must not exist; one path for both merges the streams. `timeout` is a finite positive
number of seconds; anything else raises `ValueError`. Without `progress` the process gets
`timeout` seconds in all. `progress` is an ordered sequence of `pathlib.Path`: each time
the next one appears as a file, `on_progress(index)` is called and the deadline restarts,
which gives each resident member its own deadline. When the deadline passes, the call
kills the process group and raises `subprocess.TimeoutExpired`. `launch` and
`run_resident` look up `run_process` in the module `protrelay.runtime.launch` when they
run. The package attribute of that name is the function `launch`, so a test reaches the
module with `importlib.import_module("protrelay.runtime.launch")` and patches
`run_process` there; patching `protrelay.runtime.run_process` has no effect.

`protrelay.runtime.provenance(binding, inv, argv)` returns the execution record of a
`Run`: the binding kind, identity, entrypoint, resolved entrypoint, source, asset records,
image digest and requested GPU, the executable (`argv[0]`) and `argv`, the invocation
settings without the resident request, and `requested_dtype` from
`settings["requested"]`. `binding` is a `Binding` (`Binding.parse(mapping)` builds one).
`run_resident` adds the observed asset digests and source revision, a non-resident member
of a binding with `version_argv` adds the version probe result, and a resident member adds
`resident_module` and, when the member returned one, its `resident` record.

`protrelay.runtime.tail(path)` returns the last 64 KiB of the log file at the
`pathlib.Path` `path` as text, with undecodable bytes replaced, and an empty string for an
absent file. A `Run` holds this tail of the member's standard output and standard error.

## Coordinator

Register the worker payload without an attempt, binding or admission subset.
Add `requirements.size` (in the same input-shape units as the resource),
`requirements.stageable_sites`, and optionally `requirements.requires_site`
when scoring must remain with raw data. Populate one `Resource` per site with
the observed slot count, available tool bindings, compatible protocol IDs and
maximum input size. Use `identity(shard["protocol"])` from `protrelay.contracts`
for the protocol ID. Specify model and replay compatibility in this protocol.
Declare `max_attempts` on the shard to bound retries (default two).

```python
from pathlib import Path
from protrelay.contracts import identity
from protrelay.execution import Coordinator, Resource
from protrelay.execution.local import LocalBackend

campaign = Coordinator(Path("campaign.sqlite"))
shard = {k: v for k, v in worker_document.items() if k not in {"attempt", "binding"}}
shard["requirements"] = {"size": 6, "stageable_sites": ["local"]}
campaign.register(shard)
local = Resource("local", {"colabfold": worker_document["binding"]},
                 frozenset([identity(shard["protocol"])]), slots=1, max_size=100)
backend = LocalBackend(Path("local-launches"))
assignments = campaign.dispatch([local], {"local": backend})
```

Supply a resource and backend for each site your project selects. A backend
implements the [backend protocol](#execution-backends); the
[sherlock-kit integration](slurm.md) provides one for a configured Kit site. Supply multiple resources
in one dispatch call to reserve disjoint shards across sites. Slot counts
include active assignments. For comparable protocols, supply observed throughput
in members/s, a refill window and estimated setup, transfer and queue seconds. These estimates
limit new work per pass. Refresh snapshots and durations before the next refill.
For billed sites, set per-attempt worst-case core-hours and GPU-hours (including
array width and restarts), and set the explicit aggregate using
`campaign.authorize(site, core_hours=..., gpu_hours=...)`. Unresolved and used
attempts consume their reserved maximum. Only a definitively unsubmitted attempt
releases its reservation.

Run `campaign.reconcile(backends)` on restart or when a check is due. A committed
intent precedes the launch. Transport failure, scheduler delay, requeue or absent
accounting records preserve the owner. The sherlock-kit backend queries by the saved
intent token. Respect its next-check time. Bind a LocalBackend instance to the
same local state directory across restarts. A worker that dies without terminal
evidence retains ownership pending explicit reconciliation.

For each returning attempt, stage and verify all artifacts in the declared
return policy. Supply the versioned envelope to `campaign.accept_return(token,
envelope)`. For a local attempt use `backend.collect(assignment)`. A terminal
partial shard can supply `partial_return(attempt_directory)` after its files
have arrived. Repeated or out-of-order imports preserve member counts. After
confirmed non-restartable terminal status **and** reconciliation of all
available returns, set `reconciled=True` on this call to release the owner.
A subsequent dispatch admits only outstanding members. An empty envelope
represents affirmative reconciliation of a terminal attempt that produced
no members. A transfer failure or an empty status query cannot establish that
outcome. All attempts' failed/missing/rejected dispositions remain queryable
with `campaign.results(shard_id)`.

For an automatic refill call `campaign.advance(resources, backends,
collectors=...)`. A pass groups due status checks by site, reconciles verified
terminal returns, then assigns newly available capacity. Supply a collector
callback per remote site that retrieves the complete declared return.
LocalBackend has a built-in collector. A failed transfer retains its owner and
the pass returns the token and error alongside the other new assignments. The local
collector, the Kit collector and the ledger read a return, a launch receipt, a worker
lifecycle or a stored document with the same strict parser, so bytes that repeat a member
(`"state": "failed"` followed by `"state": "complete"`, say) are refused by every backend and
the attempt keeps its owner.
`campaign.population(shard_id)` returns the original denominator, unique
admitted member records in their frozen order and outstanding IDs.

Use digest-bound artifact roles for native file inputs. The worker checks prepared
precision, named model, seed and overlapping native settings against the protocol,
then compares native precision observations when available. A protocol containing
`model_assets` binds the canonical digest of the binding's asset records.
Host installations reside in the binding. The worker records each prepared
invocation durably before dispatch. Compatible resident members publish as their
native replies arrive. A terminal partial-return read also runs the adapter
collector against journaled, unacknowledged native outputs. A recovered result
identifies the interruption and leaves its native exit code unknown.

For selective returns on any worker, set `return_checkpoint` in the shard,
for example `{"directory": "/scratch/project/export", "roles": ["a3m_A"]}`. An entry of
`roles` is an exact role name or a dimension template such as `draw_{draw}_structure`,
which names that role of every draw; `protrelay.pipeline.declared_roles` lists the declared
entries of a content class.
Give each worker, including each array element, its own absolute export
directory. Each admitted member refreshes the checksummed snapshot. When
on-site campaign scoring owns the compact return, the scorer publishes it
after reading the raw native products.

A local launch receipt stores the host, process ID and available process birth
and boot identity. The installed worker persists its lifecycle before native
preparation and after normal exit or a handled failure. An interrupted launch
that never reached native preparation can release through terminal reconciliation.
Abrupt process death with possible detached descendants retains ownership until
their fate is established.

Use `protrelay.execution.model_asset_fingerprint(binding)` when freezing a
deployed protocol. It hashes the canonical role, byte size and SHA256 map of the
binding's asset records, independent of their paths, so it runs offline. Native
launch verifies the physical source and asset bytes. A protocol can also name
required role digests under `asset_digests` or supply a `weight_sha256` for
`weight_role` (default `checkpoint`).
An unbound planning protocol must be regenerated with its deployment before
dispatch.

## Execution backends

`protrelay.execution.backends` declares what the coordinator needs from a site. A backend is
any object with two methods, each returning an `Observation`:

| Method | Required | Meaning |
| --- | --- | --- |
| `submit(assignment)` | yes | Start the attempt once for its token and report what is known. |
| `status(assignment)` | yes | Report the current state of that token without starting anything. |
| `status_many(assignments)` | optional | Read several due assignments of one site; return a mapping from attempt token to `Observation` with exactly the requested tokens. |
| `collect(assignment)` | optional | Return the versioned return envelope of a terminal attempt. |

`ExecutionBackend` is a runtime-checkable `Protocol` for the required pair.
`capabilities(backend)` returns a `BackendCapabilities(status_many, collect)` that tells
which optional methods are callable, and `batch_status(backend)` and `collector(backend)`
return them or `None`. A collector callable passed to `advance(..., collectors=...)`
takes precedence over `backend.collect`. No backend cancels a job.

`Assignment`, `Observation` and the state vocabularies live in `protrelay.contracts.attempts`;
the Local backend and the sherlock-kit implementation depend on that module only, so a backend
can be written without importing the coordinator. `protrelay.execution.coordinator`,
`protrelay.execution` and `protrelay.contracts` re-export `Assignment` and `Observation`. The
worker and the coordinator never import the Kit integration; importing either leaves
the optional Kit integration unloaded.

### Attempt lifecycle and external observation

Two vocabularies are separate types.

- `Observation.state` (`ObservationState`) is an external report: `unknown`, `pending`,
  `running`, `terminal` or `not_submitted`.
- `AttemptRecord.state` (`AttemptState`) is the lifecycle the coordinator persisted: the same
  five strings plus `intent`, which only `reserve` writes before the backend is called.
  `Coordinator.attempt(token)` and `Coordinator.attempts(shard_id)` return the records;
  `Coordinator.assignment(token)` carries the assignment and its latest provenance.

`protrelay.contracts.attempts.lifecycle_after(observation)` is the single mapping. The stored
state equals the reported one, an `intent` report is rejected, and only `not_submitted`
releases the owner.

| Report | Owner afterwards | New attempt for the shard | Return with `reconciled=True` |
| --- | --- | --- | --- |
| `unknown` (lost submit, absent or partial scheduler record, transport failure, a launch receipt or worker identity from another host or process) | kept | refused | refused, the attempt may still run |
| `pending`, `running`, or `terminal` with `restartable=True` | kept | refused | refused |
| `terminal` with `restartable=False` | kept until a reconciled return | refused | accepted and releases |
| `not_submitted` (requires `restartable=False` and definitive evidence) | released | allowed within `max_attempts` | refused |

A backend that raises `ValueError`, `OSError`, `RuntimeError` or a subprocess error, and a
batch reply with the wrong token set, is recorded as `unknown`. A collector that raises, or
returns something that is not a return envelope (not a mapping, a missing field, a malformed
member row), leaves the owner in place; `advance` returns the token and message in its error
mapping, still dispatches for the other sites, and the next pass collects again. A report
that arrives after an attempt is terminal and not restartable, or after it was released,
changes nothing, and `observe` raises `ValueError` for a job id that contradicts the saved
one. Returns for a released attempt cannot add members, and an identical repeated return is
accepted without change. The Local and sherlock-kit backends
have the same effects for each row; a parity test runs both through the coordinator. The one
difference is recovery of a refusal whose reply was lost: the Local backend reads its durable
launch receipt by token and releases the attempt, while a Kit status read cannot tell a refused
submission from an unrecorded one and keeps the owner as `unknown`.

### Backend validation

The coordinator checks for callable `submit` and `status` methods before
reserving an attempt. Status calls must return an `Observation`; an invalid
observation leaves the attempt unknown with its diagnostic. A collector
returns a dictionary containing the versioned worker result envelope.
