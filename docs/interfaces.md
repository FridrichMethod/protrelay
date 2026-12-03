# Adapter and worker interfaces

Each tool package exports prepare(spec: dict, workdir: Path) -> NativeInvocation
and collect(invocation: NativeInvocation, member_id: str) -> ToolResult. Where
a family supports variants, name the variant in the spec. Use absolute host paths
for prepared inputs, outputs and packaged drivers. NativeInvocation.argv follows
the binding's entry point (for example, the interpreter for a Python driver).
Keep site names and campaign policies outside adapters. A JSON object representation
of each shared record uses its dataclass fields. Passing native options is supported
where the upstream interface allows it. Keep failed, missing and rejected distinct.

The shared runtime exports launch(binding, invocation, *, timeout) for an existing
binding. The installed CLI exposes protrelay worker SHARD; local and Slurm use
that same entry point. Execution owns shard schema, dispatch and ownership.
Pipeline owns lineage, ingest, per-parent results and export. Record content
digests and protocol inputs in identity keys; physical paths are locators.

## Declarations

Each tool package keeps its scientific file inputs and its emitted artifact roles in a
sibling module `_declaration.py` as a `protrelay.contracts.roles.Declaration`. Obtain it with
`protrelay.tools.declaration(label)` for any execution label (`esmfold2-fast` and
`esmfold2-full` share one declaration, as do `esm3dg` and `saprotdg`). The call
imports the tool's package chain (`protrelay.tools.<family>.<tool>` and its parents) and
the declaration module, which uses only standard-library descriptor types. No native
environment is needed. The fold packages (`boltz`, `protenix`, `opendde`, `esmfold2`)
load numpy and gemmi only when a confidence reader or `read_confidence` is used; the
other tool packages may import their declared CPU libraries (gemmi, numpy, PyYAML) when
their package is imported. A declaration is data; it does not change what `prepare` reads or
what `collect` emits.

| Descriptor | Meaning |
| --- | --- |
| `FileSlot(field, kind, formats, cardinality, optional, inline, parse, lists, include, finite, shape, names, nullable, mappings, replaced, directories)` | One scientific file read from the specification. `kind` is `structure`, `alignment`, `template` or `document`. `formats` lists accepted suffixes (empty when the adapter does not constrain them). `cardinality` is `many` exactly when `field` has a wildcard. `inline` marks documents that the adapter also accepts as a mapping in place of a file. `parse` is `json` or `yaml` for a document file that the adapter reads with that parser whatever its suffix (`None` leaves the choice to the suffix). `lists` marks a field at which the adapter takes one file or a list of files. `names` lists the fields of a document whose value the tool joins into a path of its own installation (BindCraft2 `core`, `target`, `modality` and `mpnn_model`; the RFD4 contract `params.required_ccds` and `source_inventory.atoms[].residue_name`, which the driver joins into the locked CCD mirror): the value is a name, a list of names or a mapping of names, and `FileSlot.named(content)` returns each. `directories` lists the names that the tool also joins as a directory of the path (the RFD4 CCD codes, joined as `mirror/<code>/<code>.cif`), where the bare name `..` is the parent of that directory: `FileSlot.parents(content)` returns each such `..`. `nullable` marks an optional slot at which a null or an empty string is no file (BindCraft2 `binder_scaffold` and the `scaffold` parameter of a filter): `locate` and `rewrite` skip it. `mappings` lists the document fields that the tool takes as a mapping whenever they are present (BindCraft2 each entry of `filters` and its `params`). `replaced` lists the top-level keys of a `finite` document that the adapter sets itself before it writes the document out, which the finite-number rule skips (BindCraft2 `campaign_seed`, `project_folder`). |
| `Declaration(adapter, inputs, model, settings, observed, outputs, capabilities, misplaced)` | The slots, the model and settings descriptors below, observed fields, capability rules, the `OutputRole` entries of the emitted artifact roles and the `Misplaced(field, expected, reason)` entries for fields that sibling adapters read and this one ignores (Boltz `templates` and `constraint`, Protenix `boltz_templates` and `constraints`, OpenDDE `constraints`). The containers may be empty. `output(name)` returns the declared output that emits a role name with its dimension values; `select(kind, mode)` filters the outputs; `resolve_alias(name, format, direction)` resolves a historical name. |

`field` is a path into a member specification or `unit_spec`. Segments are joined by `.`;
`*` selects every value of a mapping and `name[]` every element of a list (a bare `[]` is
the first segment of a path seen from a document whose root is a list). For example
`msa.*.unpaired` is the unpaired alignment of each protein instance and
`chains[].a3m` is the alignment of each ColabFold chain. `FileSlot.locate(spec)` returns
the selected `(path, value)` pairs and `FileSlot.rewrite(spec, visit)` returns a copy with
each selected value replaced.

A name field is not a slot: the file it selects belongs to the pinned tool source, so only the
form of the name is judged, as described in [execution](execution.md#validated-execution-mode).

Slots cover files the adapter reads from the specification. Site assets (checkpoints,
weights, vendor sources, caches) belong to the binding and are not slots. A slot whose path
continues a document slot, such as `native.targets[].target_path` under `native`, names a
file inside that document: `FileSlot.within(field)` returns it as seen from the document's
root. The files that those slots select inside an inline document, and inside a document
file the host holds with its declared digest, must be `$artifact` references or declared input
locators in validated mode. Any other string with the form of a path is refused in an inline
document and only listed for a document file, which the adapter reads as it is (see
[execution](execution.md#validated-execution-mode)).

RFD4 `collect` reads `chemistry.json` and `materialization.json` from the staging directory of the
member in the working directory, next to the copy of the contract that `prepare` writes there;
the native run writes both, so they are run outputs, never inputs, and files of those names next
to a declared contract are not read.

| Package | Declared slots |
| --- | --- |
| RFD4 | `annotated_cif`, `source_spec`, `contract`, `source_spec.*.input`, each also under `members[]` |
| BindCraft2 | `native`, `native.targets[].target_path`, `native.binder_scaffold`, `native.filters.*.params.scaffold` |
| BoltzGen | `native`, `native.entities[].file.path`, and the `path` of a specification named there (a single `.yaml` or `.yml` file, or any element of a list) |
| PXDesign | `native`, `native[].condition.structure_file` |
| LigandMPNN | `backbone` (`.pdb`, `.cif` or `.mmcif`) |
| ColabFold | `chains[].a3m` |
| BioEmu2 | `msa.*`, `chemistry_contract`, `reference_structure` |
| Boltz | `msa.*.native`, `msa.*.paired`, `msa.*.unpaired`, `boltz_templates[].cif`, `boltz_templates[].pdb`, `native.templates[].cif`, `native.templates[].pdb` |
| ESMFold2, OpenDDE | `msa.*.paired`, `msa.*.unpaired` |
| Protenix | `msa.*.paired`, `msa.*.unpaired`, `templates.*` |
| ESM3dG, SaProtdG | `structure` |

## Declared models, settings and observations

The same declaration states how an adapter's effective model and executable settings
enter `prepare` and come back in a receipt, so that a protocol and a binding can be
compared with what `prepare` produced (see
[execution](execution.md#alignment-of-protocol-binding-and-prepared-request)).

| Descriptor | Meaning |
| --- | --- |
| `ModelField(kind, applied, spec, default, fixed, equivalents)` | The effective model `name` or source `revision`. `spec` lists the specification paths that select it, `default` the value `prepare` uses otherwise, `fixed` a name the adapter always applies (`{label}` is the execution label), `applied` the prepared-request locators that carry it and `equivalents` groups of spellings that name one model, such as an adapter name and its registry identifier. |
| `SettingField(name, spec, default, values, applied, normalize)` | One executable setting the adapter claims to support. `default` is `UNSET` when it depends on other fields and `ABSENT` when `prepare` applies nothing unless the caller sets it. `values` are the literal spellings the adapter accepts for a specification value. `applied` lists every place `prepare` records the value; they must agree. `normalize="dtype"` equates `bf16`, `bf16-mixed` and `torch.bfloat16` when a protocol value is compared with a carried or observed one; it never makes a spelling that `values` omits a specification value. |
| `ObservedField(setting, source, path)` | A receipt value that reports how a setting ran: `resident` is the member record of a resident run (`run.provenance["resident"]`), `metadata` the `ToolResult.metadata`. |
| `Capability(setting, value, result, reason, given)` | Whether a requested value is `supported`, `unsupported` (no code path applies it) or `unverifiable` (the code cannot establish that the native process ran it). `given` restricts the rule to requests whose other settings take the listed values. A value without a rule is supported when the setting is declared. |

A prepared-request locator names a place in `NativeInvocation.settings`. `a.b.c` walks
nested mappings. `argv[N]:a.b` walks the JSON document that `argv[N]` names.
`a.b|--flag` is the element after `--flag` in the list at `a.b`, and `a.b|key=` the text
after `key=` in the list element that starts with it.

| Package | Model | Settings | Observed |
| --- | --- | --- | --- |
| Protenix | `spec.model`, default `protenix-v2` | `dtype`, `num_cycles`, `num_steps`, `samples_per_seed`, `use_template`, `use_msa`, `use_kernels`, `seed` | `dtype` (`metrics.effective_dtype`), `samples_per_seed` |
| OpenDDE | `runtime.model_name`; revision `runtime.source_sha` | `dtype`, `num_cycles`, `num_steps`, `samples_per_seed`, `guided`, `use_msa`, `use_kernels`, `seed` | `dtype`, `samples_per_seed`, `num_cycles`, `num_steps`, `guided` (resident metrics) |
| Boltz | fixed `boltz2_conf` | `samples_per_seed`, `dtype`, `use_kernels`, `num_cycles`, `num_steps`, `use_potentials`, `max_parallel_samples`, `seed` | none |
| ESMFold2 | the execution label | `samples_per_seed`, `dtype`, `num_loops`, `num_sampling_steps`, `use_kernels`, `seed` | none |
| RFD4 | `model_identity` or `runtime.model_name`; revision `runtime.source_sha` | `dtype`, `seed`, `batch_size`, `recycle_strategy`, `use_kernels` | `dtype` (`metadata.precision`) |
| BindCraft2 | revision `runtime.source_sha` | `seed`, `endpoint`, `use_kernels` | none |
| BoltzGen | revision `runtime.source_sha` | `dtype`, `use_kernels`, `seed`, `step_scale`, `noise_scale`, `sampling_steps`, `recycling_steps` | none |
| PXDesign | fixed `pxdesign_v0.1.0` | `dtype`, `num_steps`, `use_kernels`, `seed` | none |
| LigandMPNN | `model_type`, default `ligand_mpnn` | `seed`, `use_kernels`, `use_side_chain_context`, `omit_AA` | none |
| BioEmu2 | `model_identity.name` and `.source_sha` | `dtype` (`profile.precision`), `seed`, `seeds`, `mode`, `num_steps`, `batch_size`, `samples_per_seed` | `dtype` (`metadata.resolved_profile.precision`) |
| ESM3dG, SaProtdG | `variant` | `seed`, `ensemble` | none |
| ColabFold | none | `mode` | none |

BindCraft2, ColabFold, LigandMPNN and the stability adapters apply no precision, so they
declare no `dtype`.

BoltzGen's command line carries no precision. Only a kernel selection that resolves to
`fp32` adds `trainer.precision=32-true`, and no receipt returns the precision that ran. Its
capability rules therefore read:

| `dtype` | `use_kernels` | Result |
| --- | --- | --- |
| `fp32` | `auto` | supported |
| `bf16` | `auto` | unverifiable (some devices resolve `fp32`; nothing reports it) |
| `fp32` | `False` or `True` | unsupported (no precision override reaches the command line) |
| `bf16` | `False` or `True` | unverifiable (the native default applies and the adapter neither sets nor reads it) |

## Declared outputs

An `OutputRole` declares one role of `Artifact.role` that the adapter emits. Roles stay
arbitrary strings: a role no declaration lists is a valid artifact role and can be
selected by its exact name.

| Field | Meaning |
| --- | --- |
| `role` | The exact role name, or a template over the dimensions of the output, for example `draw_{draw}_structure` or `{seed}/coordinates.npz`. |
| `kind` | The content: `structure`, `confidence`, `sequence`, `alignment`, `trajectory`, `table`, `score` or `document`. |
| `mode` | How the file relates to the native tool: `raw_native` (written by the tool as is), `placeholder` (a derived structure whose sequence is a stand-in for sequence design), `folded` (a structure predicted by a fold tool), `receipt` (records or proves a production step) or `derived` (computed from native outputs). |
| `producer` | The adapter package; the declaration sets it. |
| `cardinality`, `dimensions` | `many` exactly when the role has dimensions: `draw`, `group`, `chain`, `seed` or `index`. |
| `optional` | A complete result may lack the role. |
| `formats` | The file suffixes of the content. |
| `aliases` | `RoleAlias(name, format, direction)` entries: historical names of the role. |

An alias resolves only for a stated context: the producer's declaration, the document
`format` that uses the name (for example `placeholder.json/1`) and the `direction`
(`to_emitted` reads the name as the declared role, `from_emitted` writes the role under the
historical name). Outside that context the name is an ordinary, possibly missing role. The
placeholder receipts of BoltzGen and PXDesign call the prepared structure
`placeholder_structure` and BoltzGen's native arrays `boltzgen_native_metadata`; their
declarations list those names as aliases of the emitted `backbone` and `native_metadata`.

The declared vocabulary is the emitted vocabulary. Per-draw fold roles carry the prefix
`draw_<ordinal>_` when a request has several draws per seed and no prefix with one.

| Package | Declared output roles (kind, mode) |
| --- | --- |
| RFD4 | `backbone` (structure, raw native), `native_config`, `batch_observation`, `materialization`\*, `chemistry`\* |
| BindCraft2 | `receipt`, `trajectories`, `state`, `campaign_metadata`, `backbone`\* (structure, raw native), `ranking`\*, `ranked_structure_{index}`\* (structure, raw native) |
| BoltzGen | `protocol`, `native_structure` (structure, raw native), `placeholder`\* (the placeholder receipt, a document), `native_metadata`\*, `backbone` (structure, placeholder), `features`\*, `projection`\* |
| PXDesign | `native_structure` (structure, raw native), `backbone` (structure, placeholder), `placeholder` (receipt) |
| LigandMPNN | `sequences`, `sequences_{group}` (sequence, raw native), `structure_conversion`\* (document, derived; only for an mmCIF backbone) |
| ColabFold | `a3m_{chain}` (alignment, raw native), `provenance` |
| BioEmu2 | `receipt`, `{seed}/coordinates.npz`, `{seed}/samples.xtc`, `{seed}/topology.cif`, `{seed}/atoms.json`, `{seed}/physicality.json` |
| Boltz | `structure` (structure, folded), `confidence`, `plddt`, `pae` (confidence, raw native), each also as `draw_{draw}_...` |
| ESMFold2 | `structure` (folded), `confidence`, `confidence_arrays`, `native_invalid`\*, `native_invalid_confidence`\*, each also per draw |
| OpenDDE, Protenix | `structure` (folded), `full_confidence`, `confidence`, each also per draw |
| ESM3dG, SaProtdG | `score` |

\* optional. The BoltzGen and PXDesign `backbone` is the sequence-ready placeholder: the
metadata flag `sequence_is_placeholder` tells whether it is the placeholder structure or,
when BoltzGen replaced no residue, the native file itself under a second role with the same
path and digest.

LigandMPNN emits `structure_conversion` only when its backbone was an mmCIF file and
converted; a PDB backbone is used as supplied and adds no role, setting or metadata (see
[pipeline](pipeline.md#structure-and-sequence-handoff)).

Declarations are data. They never enter a task, prediction, score or result identity or the
digest of an existing result.

## Selecting an artifact

`protrelay.pipeline.select_artifact(source, *, tool=None, role=None, kind=None, mode=None,
alias_format=None, alias_direction="to_emitted", verify=True, **dimensions)` takes a
`ToolResult` or an artifact list and returns one `Selected` (the artifact, its declared
output, dimension values and verified `path`). `select_artifacts` returns every match
without verification. `tool` is an execution label and defaults to the result's tool.

- `role` is the exact artifact role. `kind`, `mode` and dimensions (`draw=1`) need the
  tool's declaration. With `alias_format`, `role` is a historical name read from a document
  of that format and designates every artifact of the declared output that lists it.
- The selection is exact-one. A missing match, several matches and a role that two
  artifacts list raise `ValueError`; so does a changed file. The check is the one of
  `stage_inputs`.
- Two roles on one physical file are two artifacts. BoltzGen without placeholder residues
  emits `native_structure` and `backbone` with one path and digest: `role=` selects either,
  `kind="structure", mode="raw_native"` selects `native_structure` and `mode="placeholder"`
  selects `backbone`. `Selected.is_placeholder` is true for a `placeholder` role unless two
  things agree: the result's `sequence_is_placeholder` is false and the file has the digest of
  the result's raw native structure (`Selected.native_sha256`). The flag alone never makes a
  file native, so a PXDesign `backbone`, whose residues are always replaced, and a BoltzGen
  `backbone` that differs from its `native_structure` stay placeholders whatever the metadata
  says, and a result without a `native_structure` cannot show that its `backbone` is native.
- `declared_roles(tool, kind=None, mode=None)` lists the declared role names and templates
  of a content class. A `return_checkpoint` role list accepts exact names and these
  templates (see [execution](execution.md)).

```python
from protrelay.pipeline import select_artifact

raw = select_artifact(design, kind="structure", mode="raw_native")        # native coordinates
ready = select_artifact(design, kind="structure", mode="placeholder")     # for sequence design
folded = select_artifact(fold, kind="structure", mode="folded", draw=1)
```

## Sequence view and instance replacement

`protrelay.pipeline` exports `sequence_view` and `apply_draw` (defined in
`protrelay.pipeline.sequences`), which turn the FASTA artifacts of a LigandMPNN result into
designed sequences on molecular instances. Both functions are read-time: they store nothing
into a result and keep every identity.

| Function | Meaning |
| --- | --- |
| `sequence_view(result, *, chain_order=None, designed_chains=None, record=None, seed=None) -> SequenceView` | Selects each FASTA with `select_artifact` (digest verified), parses it in the chain order of the records and returns frozen `SequenceView`, `GroupView` and `DrawView` objects keyed by group and native draw ID. Duplicate, missing or surplus draws, a wrong file, group or chain count, a changed fixed chain, unknown residues, a header temperature that contradicts the declared one, a native seed outside 1..2147483647, a draw that changes a position the request did not release (a `fixed_residues` entry or a residue outside `redesigned_residues`; the error names chain, position and residue) and draws that differ from the result metadata raise `ValueError`; each `DrawView` carries the declared `temperature`, the `observed_temperature` of its header and its `fixed_positions`. `chain_order` and `designed_chains` are required for a PDB call and checked against the conversion record for an mmCIF call. |
| `apply_draw(molecule, draw, instances) -> Molecule` | Returns a new `Molecule` whose designed protein instances carry the sequences of `draw`. `instances` maps every FASTA chain of the draw to a distinct protein instance ID; chains are never matched by sequence or name. Fixed chains must equal their instance, designed chains keep its length, keep the residue of every position in `draw.fixed_positions` and the instance must hold the chain's native sequence (an `X` of the native record matches any residue), other components are untouched. |

See [pipeline](pipeline.md#sequence-view-of-the-designed-draws) for the checks and the
object fields. The consuming repository chooses binary or ternary systems, nucleotides,
ligands, MSAs and templates; neither function branches on them.

## Adapter admission checklist

A new adapter package is admitted when `tests/conformance` passes against the installed
wheel on CPU. The suite is table-driven: it reads the tables in `protrelay.tools`
(`TOOLS`, declarations) and `protrelay.runtime.native` (`contract`, `capability`), so a
package that a table does not name fails the admission test.

1. Export `prepare` and `collect` from the package `__init__.py`, add every execution label
   to `protrelay.tools.TOOLS` and ship `lock.json` and an installation guide beside it.
2. Write `_declaration.py` (inputs, model, settings, observed fields, capability rules and
   every emitted output role). Every role a fixture `collect` emits must be declared.
3. Add one row for the package to each of `COLD`, `RESIDENT`, `LOAD` and `REPLAY` in
   `runtime/native/contract.py` (`None` where it has no such interface) and to `KERNELS` and
   `GUARDS` in `runtime/native/capability.py`.
4. Serve `ADAPTER_API` from the package for every `adapter_api` its registered revisions
   state; a tool without a vendor source states none and has no registry.
5. Add CPU fixture scenarios (prepare, and collect on synthetic native files) to the probes
   in `tests/compat/probes.py`; the conformance suite records them through the adapter. Every
   label must also have a fixture `collect` that completes with artifacts: add it to
   `completing_scenarios` in `tests/conformance/conftest.py` when the probes only reach a
   missing or failed state.
6. Package the driver files beside the adapter and keep a resident module's helper imports
   relative (it is loaded as `_protrelay_native.<module>`).

The suite checks, per execution label (fourteen labels of twelve packages): `prepare` and
fixture `collect` (at least one completing collect with artifacts per label), the declared
roles of every collected artifact, the cold argv, resident request and replay facts, the
load-time `ADAPTER_API` against the registry, the capability tables, and the declared
variants. It checks, from the installed distribution: that every non-Python file under
the source package (declarations, locks, environment resolutions, installation guides,
patches) and every driver, control driver and runtime helper file is a readable resource,
that the `protrelay` CLI lists and accepts every label for `prepare`, `collect` and
`install`, the kernel policy script's argument checks, translation of every prepared
invocation into an Apptainer namespace, the legacy resident file names, and the old import
and `-m` entry points. Unit tests under `tests/runtime` cover the loader, the facts, the
policy and the replay unit with CPU stand-ins.

The suite does not prove:

- that a vendor model starts, loads weights or produces a valid result: no native, vendor or
  GPU process runs, and every `collect` reads files the test wrote;
- that a deployment's binding, mounts, weights or caches are right on the target host;
- that a kernel selection, dtype or offline guard behaves as declared on real hardware (the
  facts are compared with the shared policy under a stand-in device, not with a GPU);
- that the SIF namespace works under a real Apptainer runtime or with real site mounts;
- scheduler behavior of any site.

Real hardware coverage is a separate qualification record.
