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
  "schema_version": 1,
  "shard_id": "example",
  "attempt": "example-1",
  "tool": "colabfold",
  "binding": {"kind": "executable", "entrypoint": "python3"},
  "protocol": {"dtype": "cpu", "mode": "query-only"},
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

A shard document without `kind` is accepted by shape: `schema_version` 1 and the declared
member types. A top-level member that another document kind declares (`metadata`, `state`,
`artifacts` or `results`, for example) is an extension of the shard, like a key that no kind
declares, unless the document also holds every member of that other kind: only then is it a
mixed document, refused with a `WireError`. A `kind` member that is not a string is such an
extension as well. A `kind` string must name a document kind and the kind of the reader: a
string that names no kind (`"sweep"`, `""`) or another kind is refused with a `WireError` at
the member `kind`: an explicit unknown tag is rejected, and only a `kind` that is not a string
is an extension ([compatibility](compatibility.md) lists the accepted and refused forms). A
stored view of a shard carries its own tag, which replaces a `kind` extension.

## Validated execution mode

Set `"execution_mode": "validated"` on a shard to bind its scientific files to content.
The marker is additive: a shard without it, or with `"legacy"`, keeps the original
identity algorithm, roles and ordering. Any other value is rejected. The marker is
part of a validated shard's identity, so a validated registration never reuses a
legacy task ID; enter the mode with a new `shard_id` and register it beside the
legacy plan, which keeps its IDs and evidence.

In validated mode every file slot declared by the tool (`protrelay.tools.declaration`,
see [interfaces](interfaces.md#declarations)) of every member `spec` and of
`unit_spec` is either `{"$artifact": role}` or a string equal to the `path` of exactly one
declared input. A slot value that is anything else is rejected, including bare file
names, relative paths and `~` paths. Each input carries a 64-digit `sha256`. A required
slot must be present, and an inline mapping or list is accepted only for slots that
declare `inline`. A locator is canonicalized to its `$artifact` reference, so the task ID
depends on role, digest and the canonical specification, not on where the file lives.
A string inside an accepted inline mapping or list is checked as well: a value that starts
with `/`, `./`, `../` or `~`, or ends in a structure, alignment, sequence, molecule, YAML,
JSON, table, text, array or checkpoint suffix (`protocol.FILE_SUFFIXES`, optionally followed
by `.gz`, `.bz2`, `.xz` or `.zst`), must be an `$artifact` reference or equal the `path` of
a declared input. Inline path detection is by form, not by existence: a string that merely
contains `/` is not refused, and a file named by a string of another form is not part of the
task identity. Declare every file the task reads as an input.
One physical path declared under two roles is ambiguous: write explicit `$artifact`
references, which give the same ID for any input order. Two roles at one path with
different digests are rejected. An `$artifact` reference to a role that no input declares, or
whose value is no role name at all (a list, a mapping, a number), is
refused with the role, its place (`members[0] backbone` for a slot, `members[0].spec.note[0]`
for any other field of a member, `unit_spec` for the unit) and the declared roles, by every
entry that binds a shard and by registration and `task_identity` for legacy shards as well; the
preflight and the evidence of a legacy shard report a slot whose reference names no declared
role as not bound and do not refuse it.

`Coordinator.register`, `task_identity`, `protrelay worker` and the worker's preparation
step each enforce the binding, and the worker prepares the canonical specification.
Direct calls to an adapter's `prepare` accept local filesystem paths.

A settings document bound to a file names its files by its own bytes. A host that holds
the file with its declared `sha256` reads it as the adapter does (`FileSlot.parse`: JSON for
BindCraft2, PXDesign, RFD4 and BioEmu2, whatever the suffix, and YAML for BoltzGen), at most
`protocol.MAX_DOCUMENT_BYTES` (32 MiB; an RFD4 contract takes about 2 KB per residue). The
bytes are decoded as UTF-8 text, as the adapters read them, so a byte-order mark or UTF-16 is no
JSON document (YAML text skips a leading byte-order mark, as `yaml.safe_load` does), and the
root must be what the adapter takes: a mapping, or for PXDesign a mapping or a list.
BindCraft2, PXDesign and RFD4 write the document out again as JSON with `allow_nan=False`, so
for them `NaN`, `Infinity` and a number beyond the float range (`FileSlot.finite`) are as
unparseable as at the adapter; the BioEmu2 contract is read and not written out, and YAML takes
`.nan`. The JSON text is read by the C scanner of `json.loads` with no callback per number, the
parsed document is checked for a NaN or an infinity in one C-speed pass, and only a document that
holds one is read again with the hooks that name the first such number in the text. The rule
skips the top-level keys that the adapter sets itself before it writes the document out
(`FileSlot.replaced`: `campaign_seed` and `project_folder` of BindCraft2, taken from the mapping
that `prepare` applies), so a `NaN` there is accepted, and a key that the text repeats is judged
by the last value, which the adapter keeps; a non-finite number at any other key is refused, in
a document file only (an inline document is canonical JSON and carries no such number). The
authoritative set of files is what the adapter reads: the nested slots of its declaration,
`native.targets[].target_path`, `native.binder_scaffold` and the `scaffold` parameter of each
filter (`native.filters.*.params.scaffold`) of BindCraft2, `native.entities[].file.path` of BoltzGen (a
file or a list of files), `native[].condition.structure_file` of PXDesign and
`source_spec.*.input` of RFD4. Each value there must equal the `path` of exactly one declared
input, or be a `{role, path, sha256}` mapping. A mapping whose `path` equals a declared input
must state that input's digest: inspection compares the two in every entry and refuses a
difference with the field, both digests and the document, and the row is `bound` to the input.
A mapping whose `path` no input declares carries only the digest the document states: its row
is `verified_by_document`, and no host compares that digest with a file at inspection. The
adapter verifies a stated digest (`Artifact.verify`, when the worker prepares the member) only
where it reads the value as a path: `native.targets[].target_path` of BindCraft2 and the paths
of RFD4. It forwards the value of every other field unchanged, namely the scaffold fields of
BindCraft2, `native.entities[].file.path` of BoltzGen and `native[].condition.structure_file`
of PXDesign, and the vendor reads a path string there (it raises a `TypeError` or an
`AttributeError` on a mapping), so a mapping at one of those fields is accepted by inspection
and fails when the vendor reads it; give a path that equals a declared input there. A value that
is none of these, a named file that no
input declares, an ambiguous locator and an `$artifact` reference at such a field are
refused with the field path and the document, because the adapter reads the file as it is.
A path there must be absolute: BindCraft2 and RFD4 resolve a relative or `~` path against the
working directory of their process and BoltzGen against the staged copy of the document, none
of which the checking host can know, so such a path is refused with its location and the
same shard gets the same outcome from any working directory. An absolute path matches a
declared input by its text or by its real path (links resolved). A declared locator that is
relative never matches a path named inside a document, because every such path is absolute: the
file the document names is found only through an input declared by its absolute path. A
document that is itself declared by a relative locator is opened relative to the working
directory of the process that checks the shard: a host that does not find it there sees it as
`absent` and leaves its files declared only, while a process started where it is inspects it
and refuses a named file that no input declares by its absolute path. Declare each input by an
absolute path for one outcome from every directory.
A few fields of a document are names that the tool turns into the path of a file of its own
installation (`FileSlot.names`): BindCraft2 builds `<tier>/<name>.json` from each name of `core`,
`target` and `modality` and reads it as a full settings layer, which can override any setting
including the targets and the binder scaffold, and builds `<name>.npz` from `mpnn_model`. The RFD4
driver joins each code of the contract at `params.required_ccds` and each `residue_name` of
`source_inventory.atoms[]` into `<mirror>/<code[0]>/<code>/<code>.cif` of the locked CCD mirror and
reads the file for the reference chemistry. Each of them takes a bare name, a list of bare names
or a mapping whose keys are bare names. A name that holds a `/` or a `\`, such as `/scratch/layer`
or `../layer`, would make the tool read the file it spells, which no declared input binds, so a
validated shard that states it, in a document file the host holds or in an inline document, is
refused with the field, the name and the reason by every entry that binds a shard. A CCD code is
also a directory of its path (`FileSlot.directories`), so the bare `..` is the parent of the
mirror and is refused as well; a lone `.`, a code with dots such as `..x` and an empty code stay
inside the mirror or read nothing, and are names. A bare name is not compared with the presets
that the pinned source ships, nor a CCD code with the mirror, which the checking host does not
hold; the tool refuses an unknown name when it runs. A name field is not listed under
`named_not_read`. A legacy shard and a direct call to `prepare` are not judged and forward the
value as written.
A null or an empty string at `native.binder_scaffold` or at the `scaffold` parameter of a filter
is no scaffold, as the vendor reads it (its shipped core preset spells `binder_scaffold` null): it
is no file, no input and no evidence row, in a document file and in an inline document, and a
value that is any other non-path (blank text, a number, a flag) is still refused. Each entry of
`filters` and the `params` of an entry, where present, must be a mapping (`FileSlot.mappings`): the
vendor merges an entry as `{**base, **entry}` and builds the parameters of a filter from `params`,
so it raises a `TypeError` when it builds the settings from a null or any other non-mapping, for
each registered filter, and a validated shard that states one is refused with its field. `filters`
itself is not read as a mapping by the vendor and is not judged, and an empty entry is a mapping.
The task ID covers each named file through its declared input. Every other string of the
document with the form of a file path, or equal to a declared input, is something no field of
the adapter reads: it is never refused, appears in `paths_named_inside_bound_documents_not_covered`
with the reason `named_not_read`, and preflight reports one `path_named_not_read` info
diagnostic per document (a contract that carries the path of its source at another site, a
`project_folder` the adapter overwrites, a note such as `see paper.txt`). A BoltzGen `file.path`
that is one string ending in `.yaml` or `.yml`, and every element of a `file.path` that is a list
whatever its suffix (the vendor opens each element of a list as YAML without a suffix test, so a
plain structure file in a list fails there and is refused here as an unparseable specification),
is a specification of its own, which the vendor parses once and
whose `path` it takes as the structure. That file is read under the same rules (YAML, the size
bound, the outcomes for a file the host does not hold) and the one file it names is a row
of its own, in the field `native.entities[1].file.path>path`, bound by role and digest like the
others and not followed again; its other path-like strings are listed with `named_not_read`
under fields such as `native.entities[1].file.path>note`, and a specification that this host
did not inspect is listed with its reason like any document. The inspection visits each list
and mapping of the parsed document once, so the work is linear in the number of distinct nodes
(a YAML alias shares an object and adds none) however deeply aliases nest, and a node that
several places share is inspected at the first place in document order that reaches it: a
string inside it is listed once, and a file that a slot reads there is one row, not one row per
place that aliases the node (a design whose 2000 entities are one node, each naming a list of
2000 files, has 2000 rows and not 4 million). A document without aliases has a row for every
place, as before. The walk passes by a list or mapping that holds only numbers, booleans and
nulls without building a path for it.
The names are part of the document's bytes, so relocating a named
file changes the document and with it the task ID; supply the document inline, with each file
as an `$artifact` reference, for an identity that does not depend on where the files live.
Registration, `task_identity`, preflight, the worker and the worker's preparation step read the
document when their host holds it, and they agree on what its bytes mean: a held document
above the bound (`too_large`) or that is no document of the adapter's rule (`unparseable`, a
nesting too deep to parse included) is refused by every one of them, with the reason and the
document's location. A host that does not hold the file (`absent`) or holds other bytes
(`digest_differs`) does not inspect it and proceeds on the declaration, which is the one
outcome that depends on the host; the worker's preparation step refuses a document it cannot
inspect for any reason.

`protrelay.execution.protocol.input_evidence(shard, result=None)` reports the declared slots of a
shard with their state (`bound`, `inline` or `unbound`), role and digest. The files a
bound document names appear as rows of their own with the document's role under
`document`; a file that an `{role, path, sha256}` mapping names without a declared input is
a row in the state `verified_by_document` with the digest the document states (a digest that
nothing at inspection verifies). A validated shard reports `declared file slots bound to input digests`. A
legacy shard always reports `no content-verification evidence`, because its identity does
not require its slots to be bound. The report lists a document slot bound to a file whose
named paths the host did not inspect under `paths_named_inside_bound_documents_not_covered`,
with the `reason` for a validated shard, and every string that no adapter field reads with the
reason `named_not_read` and the text under `named`; a legacy shard never inspects, so it lists
every such slot.

The `policy` entry shows the source policy a validated worker recorded
([below](#source-policy-record)).

Members are prepared separately and compatible resident requests run together.
A member whose working path or expected outputs are not writable in an Apptainer
binding's container view fails alone, before launch, with the reason in its record;
the remaining members run ([runtime bindings](environments.md)).
Set `unit_spec` to an RFD4 native request to execute a frozen multi-member RNG
unit. Its ordered `members`, `batch_size` and `seed` are retained even when
handoff admits only a subset. An interrupted attempt can retain verified
published members. Native preparation and new processes use fresh directories.
Each result records the tool disposition, artifacts and available native
provenance. The worker atomically publishes member records and the final
`<output_dir>/<attempt>/results.json`. Reentry to the same attempt verifies
the immutable request and published artifacts before reuse. The worker reads the frozen
request, the member records and the prepared invocations of an attempt with the strict
wire parser: a member written twice in one of them is a `WireError`, never its last value.

### Registering a validated chain

A chain of stages is a sequence of validated shards, one per stage, each with its own
`shard_id` and a `member_id` that is unique across the ledger. A stage declares as `inputs`
the files it reads, with the role, a `path` that exists where the worker runs and the
`sha256` of the stage that produced the file (`select_artifact(result, ...).artifact` gives
the verified artifact; `dataclasses.replace(artifact, role=...)` renames its role for the
consumer). Refer to each file from the specification with `{"$artifact": role}`. A stage that
reads one file under two roles declares both roles at the one path and names the file by
the role its slot reads; the bare path is ambiguous and is refused. A fold stage carries its
molecule inline and has no file slot. The stage after it reads the folded structure by role.

Register, check and run each shard in this order:

1. `Coordinator.register(document)` freezes the task ID. The document is the shard without
   `attempt` and `binding`.
2. `preflight(shard, binding)` shows a mis-bound slot as a `file_slot` error that names the
   member and the field, and reports the checks only the host can make as `not_checked`.
3. `run_worker(manifest)` verifies every input digest before preparation, applies
   `check_policy` and records its report in `metadata["execution"]["policy"]`, and compares
   what the producer reports with the protocol (`observed` in the
   [settings report](#settings-report)). A producer that reports a dtype other than the
   protocol's fails the member.
4. With `return_checkpoint`, the roles from `declared_roles(tool, kind=...)` are published
   with `SHA256SUMS`. `read_checkpoint(directory, views=...)` verifies the moved copy and
   gives each stored object a suffixed view that the next stage reads as an input.

Each stage's task ID covers its own specification and input digests. A stage whose input
bytes change at the same path gets a new task ID, and so does every later stage that reads a
file derived from it; the same bytes at another path give the same IDs. The result ID of a
member does not name the task, so a legacy and a validated run of one stage store one result,
and a validated shard never takes a legacy task ID.

`tests/pipeline/test_validated_chain.py` runs this chain on CPU for each of the four fold
backends: RFD4, LigandMPNN with the mmCIF conversion, a Boltz, OpenDDE, Protenix or
ESMFold2-full fold, and the ESM3dG and SaProtdG scores. It runs it as direct adapter calls
with bound inputs, as the validated worker and as the validated worker with a relocated
return checkpoint, and compares sequences, structure digests, confidence measurements, task
IDs and result IDs stage by stage. The same chain with legacy shards pins the task IDs of the
original algorithm. This is fixture evidence: the adapters, shard documents, identities,
worker and readers are the real code, and the native tools are replaced by stand-ins that
write the files each tool would leave from the bytes it was given. It does not run a model,
and it does not qualify a native or GPU installation.

## Alignment of protocol, binding and prepared request

The protocol states the model and the settings a result claims. In validated mode the
worker compares them with the binding and with the invocation `prepare` returned, through
the tool's declaration ([interfaces](interfaces.md#declared-models-settings-and-observations)).
The legacy checks (`check_binding`, `check_invocation`, `check_observed`) stay as they are
and run first. The alignment adds these checks and raises `ValueError` before any native
launch:

- The model name the protocol (`model`, string or `{"name": ...}`) and the binding
  (`source.model_name`, `native.model_name`) state must equal the name the prepared request
  carries, up to the spellings the declaration groups as equivalent. The same holds for the
  revision (`source_revision`, `model.source_sha`, `source.revision`, `native.source_sha`).
  A name that the prepared request does not carry is an error; a missing revision is a warning.
  Names are compared through `protrelay.execution.protocol.canonical_model`: every spelling
  that a declaration groups as one model (`esmfold2-fast` and `biohub/ESMFold2-Fast`) maps to
  its first spelling, and preflight, the worker, `check_binding` and `settings_report` use
  that one function. Groups of different declarations never share a spelling.
  A protocol `model` that is neither a name nor a mapping, or a `model.name` or
  `model.source_sha` that is not a string, is a `protocol_model` error that quotes the value.
- A setting stated under `settings`, or at the top level as `dtype`, `seed` or a declared
  setting name, must reach every prepared-request place the declaration lists with the same
  value. A missing place is a dropped setting, a different value a conflict, and two places
  that disagree a carrier conflict, whatever the protocol states. A specification value
  that the prepared request does not carry is a rewritten setting.
- A setting under `settings` that the adapter does not declare is an error: it is reported
  as unsupported and not applied. A top-level `dtype` or `seed` that the adapter does not
  declare is a warning.
- A specification field that the adapter does not read where the specification states it is
  an error with the field path and the path the adapter reads instead (`field_misplaced`):
  a fold specification with `dtype` at the top level instead of under `settings`, a design
  specification with `settings.dtype` instead of `dtype`, a BioEmu2 specification with
  `dtype` instead of `profile.precision`, a Boltz specification with `templates` instead of
  `boltz_templates`. The check covers the top-level and `settings` spellings of every declared
  setting and the field names that `Declaration.misplaced` lists. When the field also
  contradicts the protocol, the message states both values. Preflight reports the same
  diagnostic as a warning for a legacy shard, whose worker ignores the field.
- A requested value is checked against the declared `values` and capability rules through
  `alignment.capability`, the one answer that `precision_facts` and `settings_report` also
  give. A value outside the declared `values` (`value_unsupported`) and an `unsupported`
  capability result are errors. An `unverifiable` result is a warning and never blocks the
  launch. A value that the specification selects for a declared setting is checked against
  the same `values` by literal membership, whether or not the protocol states it: the
  adapters' own validators accept exactly the declared spellings, so `bf16-mixed`,
  `float32`, `32-true` and `torch.bfloat16` are no `bf16` or `fp32` of a Boltz, ESMFold2,
  Protenix, OpenDDE, PXDesign, RFD4 or BoltzGen specification, and `bf16` or `fp32` is no
  BioEmu2 `profile.precision` (`32-true`, `bf16-mixed`). The protocol states a precision as a
  declared value or as its canonical spelling `bf16` or `fp32`, which the BioEmu2 trainer
  precisions match through the dtype normalizer. Any other spelling of a declared value in
  a protocol is `protocol_spelling`: an error for a validated shard and a warning in
  preflight for a legacy one, whose worker compares the spellings through the normalizer.
  The normalizer compares a protocol value with the value a prepared request carries or a
  producer reports (`torch.bfloat16` observed for `bf16` requested); it never admits a
  specification value. RFD4 and BoltzGen preparation forward the specification value to the
  driver without validating it, so validated mode is where a misspelled dtype is refused for
  them.
- After each member, the values the producer reports (`ObservedField`) are compared with
  the protocol. A conflicting value fails the member. A missing value, or a value such as
  `mixed` that cannot be compared, does not.

`protrelay.execution.alignment.align(tool, spec, protocol, binding=None, inv=None)` returns
the `Diagnostic` list (`code`, `severity`, `subject`, `message`) behind these checks.
Without `inv` it predicts from the specification and the adapter defaults.

## Source policy record

A validated worker applies `check_policy` to the binding's declared capabilities
([runtime bindings](environments.md)) before preparing any member, and records the report
in `metadata["execution"]["policy"]` of every member result it collects. The report maps
`clean`, `imports`, `assets`, `offline` and `network` to `verified`, `declared`,
`unverifiable` or `not declared`. `clean` is `unverifiable` for a checkout with an
assume-unchanged or skip-worktree tracked file, which the run still proceeds with; it is
`not declared` for a binding without a clean-source capability. A legacy run records no
policy. A member recovered after an interruption, and a member that failed before launch,
carry none. The record lives in the execution provenance, which no content digest covers.

`input_evidence(shard, result)` and `settings_report(..., result=result)` show it under
`policy`: `{"state": "recorded", "report": {...}}`, or `{"state": "unavailable", "reason":
...}` with reason `not_run` (no result given) or `not_recorded` (the result carries no
report).

## Preflight

`protrelay.execution.preflight(shard, binding=None)` returns the diagnostics a shard shows
before submission, and `protrelay preflight SHARD [--binding FILE]` prints them as JSON and
exits with status 1 when one is an error. It reads the shard, the adapter declarations, the
packaged revision registry and the optional binding document. It opens no asset and no input
file other than a settings document that the checking host holds with its declared digest
(see [validated execution mode](#validated-execution-mode)), so no server-side file is
needed. The command reads the shard and the binding with the strict wire parser: a member
written twice, bytes that are not UTF-8 text or a file that is not JSON is reported as one
`schema` error (shard) or `binding` error (binding document), followed by the `not_checked`
entries, and the command exits with status 1. `protrelay worker`, `protrelay prepare` and
`protrelay collect` read the shard, the specification and the invocation the same way and stop
before the worker or the adapter runs with one line on standard error and status 1:
`protrelay: the <shard|spec|invocation> file PATH is not valid: <kind>: field <field>: <reason>`
for a file that is not UTF-8 text, not JSON or not a document of that kind. A file that cannot
be read at all (it does not exist, or is a directory) ends the four commands with the line
`protrelay: cannot read the <shard|spec|invocation|binding> file PATH: <reason>`. The library
functions raise the `WireError` or `OSError` that these lines report: `execution.worker.read_shard`
reads a shard file and `run_worker` runs one. The preflight checks are:

- the shard schema, the execution mode, the worker fields and the registration requirements;
- the declared file slots, roles and digests (validated mode), or the unbound slots that
  carry no content evidence (legacy mode), and input suffixes the slot does not read;
- the protocol against the specification: model, revision, settings, unsupported settings
  and capability results, by prediction from the specification and the adapter defaults;
- with a binding, the protocol against the binding and the binding's revision against the
  tool's registry.

The result ends with one `not_checked` entry for each check only the host can make: input
files and digests, mounts and the output directory, model asset files and the deployment
receipt, the source checkout, the adapter's own validation of fields no declaration names,
and the executable, container, scheduler and GPU.

## Settings report

`protrelay.execution.settings_report(tool, protocol, inv=None, result=None, run=None)`
describes each protocol setting as a plain mapping. It is computed when read, from the
prepared invocation and the producer's receipt; no terminal result or content digest
contains it. For each setting it gives `requested`, `capability`, `applied` and `observed`:

| Field | States |
| --- | --- |
| `applied.state` | `applied`, `conflict`, `dropped`, `unsupported`, `unavailable` (no prepared invocation) |
| `observed.state` | `consistent`, `conflict`, `indeterminate` (a value such as `mixed`), `unavailable` |
| `observed.reason` | `unsupported_setting`, `producer_cannot_observe`, `no_native_record` (a run without a native record), `recovered_after_interruption` (a partial return), `not_reported`, `not_run` (no run was given, for a resident-sourced or a metadata-sourced field alike) |

When the protocol names a model, the report also carries `model`: the requested name, its
`canonical` spelling and `applied.state` (`applied`, `conflict`, `dropped` or `unavailable`
without a prepared invocation).

An observed value that conflicts with the protocol is a different state from an
unavailable observation and from a consistent one. A producer that returns nothing for a
setting yields `producer_cannot_observe`, not consistency.

## Direct preparation

An adapter's `prepare` accepts local paths and needs no binding or protocol. The
alignment runs only in validated mode. A legacy shard that names a bare file or a directory
keeps its identity and runs, and `input_evidence` labels it `no content-verification
evidence`.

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

Pass `profile="validated"` to `Coordinator` to enforce the backend protocol (see
[Execution backends](#execution-backends)). The default profile keeps every
constructor shape and accepts duck-typed backends, collector callables and
observation-like objects.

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
`model_assets` binds the canonical digest of the validated asset inventory.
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
deployed protocol. Flat model receipts and deployment receipts containing
`identity.assets` bind to the same canonical role, byte size and SHA256 map.
Site profiles with registered digests and native inventory paths support
offline fingerprinting. A profile with only role digests reads the sizes from
the deployment files. Native launch verifies the physical source and asset
bytes. A protocol can also name required role digests under `asset_digests`
or supply a `weight_sha256` for `weight_role` (default `checkpoint`).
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
`protrelay.integrations.sherlock_kit` and `protrelay.execution.slurm` unloaded.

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

### Execution profile

By default the coordinator calls `submit`, `status`, `status_many` and `collect` on
whatever object a site maps to, and reads observation attributes by name. Constructing
`Coordinator(database, profile="validated")` enforces the protocol instead:

- `dispatch` and `reconcile` raise `TypeError` before any attempt is reserved when a backend
  lacks a callable `submit` or `status`;
- a value that is not an `Observation` (also inside a `status_many` mapping) is recorded as
  `unknown` with the reason in the provenance;
- a collector must return a `dict` (the default profile accepts any mapping); anything else is
  a collector error.

The profile is a property of the coordinator process, not of the stored database, so the same
ledger opens in either profile.
