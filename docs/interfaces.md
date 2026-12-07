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
`protrelay.tools.declaration(label)` for any execution label.
ESMFold2 Fast and Full declare their respective MSA interfaces. The two stability labels
share a declaration. The call
imports the tool's package chain (`protrelay.tools.<family>.<tool>` and its parents) and
the declaration module, which uses only standard-library descriptor types. No native
environment is needed. The fold packages (`boltz`, `protenix`, `opendde`, `esmfold2`)
load numpy and gemmi only when a confidence reader or `read_confidence` is used; the
other tool packages may import their declared CPU libraries (gemmi, numpy, PyYAML) when
their package is imported. Direct preparation and worker alignment use the same declaration to validate setting placement.

| Descriptor | Meaning |
| --- | --- |
| `FileSlot(field, kind, formats, optional, inline, parse, lists, include, shape, names, nullable, mappings, artifact_locator)` | One scientific file read from the specification. `kind` is `structure`, `alignment`, `template` or `document`. `formats` lists accepted suffixes (empty when the adapter does not constrain them). `cardinality` is `many` exactly when `field` has a wildcard. `inline` marks documents that the adapter also accepts as a mapping in place of a file. `parse` is `json`, or `yaml` for YAML with unique explicit keys: every document slot names the parser that the adapter reads its file with whatever the suffix, and no other slot names one; a JSON document that holds a non-finite number (`NaN`, `Infinity`, `1e999`) is refused. `lists` marks a field at which the adapter takes one file or a list of files. `include` marks a file field whose file may itself be a specification that names one more file: the tool reads a single file with the suffix `.yaml` or `.yml`, and every element of a list of files whatever its suffix, again as YAML with unique explicit keys, and the `path` of its root is a file of the slot's kind, which is not followed again (BoltzGen `native.entities[].file.path`). `names` lists the fields of a document whose value the tool joins into a path of its own installation (BindCraft2 `core`, `target`, `modality` and `mpnn_model`; the RFD4 contract `params.required_ccds` and `source_inventory.atoms[].residue_name`, which the driver joins into the locked CCD mirror): the value is a name, a list of names or a mapping of names, and `FileSlot.named(content)` returns each. A name that holds a path separator, or the bare name `..` (the parent of a directory that the tool joins a name as, such as the RFD4 CCD codes joined as `mirror/<code>/<code>.cif`), is refused at every field of `names`. `nullable` marks an optional slot at which a null or an empty string is no file (BindCraft2 `binder_scaffold` and the `scaffold` parameter of a filter): `locate` and `rewrite` skip it. `mappings` lists the document fields that the tool takes as a mapping whenever they are present (BindCraft2 each entry of `filters` and its `params`). `artifact_locator` marks a file field inside a document at which the tool also accepts a `{role, path, sha256}` mapping in place of the path; the path must name a declared input and the digest must be that input's (RFD4 `source_spec.*.input`, BindCraft2 `native.targets[].target_path`). |
| `Declaration(adapter, inputs, model, settings, observed, outputs, capabilities, misplaced, guards, ordered_units, model_from_binding, direct_locators, placeholder_format)` | The slots, the model and settings descriptors below, observed fields, capability rules, the `OutputRole` entries of the emitted artifact roles and the `Misplaced(field, expected, reason)` entries for fields that sibling adapters read and this one ignores (Boltz `templates` and `constraint`, Protenix `boltz_templates` and `constraints`, OpenDDE `constraints`). The containers may be empty. `guards` is the `GuardFacts(imports, assets, download, network)` of the guards the native modules enforce themselves ([source and offline policy](environments.md#source-and-offline-policy)). `ordered_units` marks a tool that runs a frozen ordered group of members as one native request, a shard's `unit_spec` (RFD4). `model_from_binding` marks a tool whose model the binding selects (OpenDDE): the binding's `source.revision` and `source.model_name` fill the absent native `source_sha` and `model_name`, a shard's protocol must state the `model_assets` fingerprint, and the adapter exports `feature_defaults(spec)` and `resolve_model(runtime)`, which preflight alignment calls to predict the model without preparing. `direct_locators` lists the top-level specification keys that a direct call may set to a local deployment path and that a shard specification may not state, since its binding supplies them (RFD4 `model_snapshot`; LigandMPNN `source_dir` and `checkpoint`; ESM3dG and SaProtdG `weights`, `cache` and `foldseek`). `placeholder_format` is the `native_format` of the placeholder receipt the adapter writes, empty when it writes none (BoltzGen `boltzgen-atom14-UNK`, PXDesign `pxdesign-xpb-backbone`); `read_placeholder_receipt` selects the producer by it. `output(name)` returns the declared output that emits a role name with its dimension values; `select(kind, mode)` filters the outputs; `resolve_alias(name, format, direction)` resolves a historical name. |

`field` is a path into a member specification or `unit_spec`. Segments are joined by `.`;
`*` selects every value of a mapping and `name[]` every element of a list (a bare `[]` is
the first segment of a path seen from a document whose root is a list). For example
`msa.*.unpaired` is the unpaired alignment of each protein instance and
`chains[].a3m` is the alignment of each ColabFold chain. `FileSlot.locate(spec)` returns
the selected `(path, value)` pairs and `FileSlot.rewrite(spec, visit)` returns a copy with
each selected value replaced.

A name field is not a slot: the file it selects belongs to the pinned tool source, so only the
form of the name is judged, as described in [execution](execution.md#scientific-inputs).

Slots cover files the adapter reads from the specification. Site assets (checkpoints,
weights, vendor sources, caches) belong to the binding and are not slots. A slot whose path
continues a document slot, such as `native.targets[].target_path` under `native`, names a
file inside that document: `FileSlot.within(field)` returns it as seen from the document's
root. Inline specifications refer to scientific inputs by artifact role. Native files
can contain vendor-relative locators. The execution layer verifies the nested
files the adapter actually reads. See [scientific inputs](execution.md#scientific-inputs).

RFD4 `collect` reads `chemistry.json` and `materialization.json` from the staging directory of the
member in the working directory, next to the copy of the contract that `prepare` writes there;
the native run writes both, so they are run outputs, never inputs, and files of those names next
to a declared contract are not read.

| Package | Declared slots |
| --- | --- |
| RFD4 | `annotated_cif`, `source_spec`, `contract`, `source_spec.*.input`, each also under `members[]` |
| BindCraft2 | `native`, `native.targets[].target_path`, `native.binder_scaffold`, the `params.scaffold` of `Scaffold_Framework_RMSD` and `Scaffold_Sequence_Retained_Fraction` |
| BoltzGen | `native`, `native.entities[].file.path`, and the `path` of a specification named there (a single `.yaml` or `.yml` file, or any element of a list) |
| PXDesign | `native`, `native[].condition.structure_file` |
| LigandMPNN | `backbone` (`.pdb`, `.cif` or `.mmcif`) |
| ColabFold | `chains[].a3m` |
| BioEmu2 | `msa.*`, `chemistry_contract`, `reference_structure` |
| Boltz | `msa.*.native`, `msa.*.paired`, `msa.*.unpaired`, `boltz_templates[].cif`, `boltz_templates[].pdb`, `native.templates[].cif`, `native.templates[].pdb` |
| ESMFold2 Fast | No MSA inputs |
| ESMFold2 Full, OpenDDE | `msa.*.paired`, `msa.*.unpaired` |
| Protenix | `msa.*.paired`, `msa.*.unpaired`, `templates.*` |
| ESM3dG, SaProtdG | `structure` |

## Declared models, settings and observations

The same declaration states how an adapter's effective model and executable settings
enter `prepare` and come back in a receipt, so that a protocol and a binding can be
compared with what `prepare` produced (see
[execution](execution.md#alignment-of-protocol-binding-and-prepared-request)).
`prepare` records what it applied at the top level of `NativeInvocation.settings`:
`requested` maps the name of each declared setting `prepare` applied to the typed value
applied. It leaves out a setting `prepare` applied no value for: an `ABSENT` setting the
caller did not state, or a setting the selected mode does not use (BioEmu2
`samples_per_seed` outside `equilibrium` mode). `model` holds the effective model `name`
and its `source_sha` for the model fields the declaration declares; a field the
specification and the binding state no value for is `None` or left out. Run provenance
records both under `settings`.

| Descriptor | Meaning |
| --- | --- |
| `ModelField(kind, spec, default, fixed, equivalents)` | The effective model `name` or source `revision`, recorded as `settings["model"]["name"]` or `["source_sha"]`. `spec` lists the specification paths that select it, `default` the value `prepare` uses otherwise, `fixed` a name the adapter always applies (`{label}` is the execution label) and `equivalents` groups of spellings that name one model, such as an adapter name and its registry identifier. |
| `SettingField(name, spec, default, values, normalize)` | One executable setting the adapter claims to support, recorded as `settings["requested"][name]`. `default` is `UNSET` when it depends on other fields and `ABSENT` when `prepare` applies nothing unless the caller sets it. `values` are the literal spellings the adapter accepts for a specification value. `normalize="dtype"` equates `bf16`, `bf16-mixed` and `torch.bfloat16` when a protocol value is compared with a requested or observed one; it never makes a spelling that `values` omits a specification value. |
| `ObservedField(setting, source, path)` | A receipt value that reports how a setting ran: `resident` is the member record of a resident run (`run.provenance["resident"]`), `metadata` the `ToolResult.metadata`. A declaration observes each setting at most once. |
| `Capability(setting, value, result, reason, given)` | Whether a requested value is `supported`, `unsupported` (no code path applies it) or `unverifiable` (the code cannot establish that the native process ran it). `given` restricts the rule to requests whose other settings take the listed values. A value without a rule is supported when the setting is declared. |

| Package | Model | Settings | Observed |
| --- | --- | --- | --- |
| Protenix | `spec.model`, default `protenix-v2` | `dtype`, `num_cycles`, `num_steps`, `samples_per_seed`, `use_template`, `use_msa`, `use_kernels`, `seed` | `dtype` (`metrics.effective_dtype`), `samples_per_seed` |
| OpenDDE | `runtime.model_name`; revision `runtime.source_sha` | `dtype`, `num_cycles`, `num_steps`, `samples_per_seed`, `guided`, `use_msa`, `use_kernels`, `seed` | `dtype`, `samples_per_seed`, `num_cycles`, `num_steps`, `guided` (resident metrics) |
| Boltz | fixed `boltz2_conf` | `samples_per_seed`, `dtype`, `use_kernels`, `num_cycles`, `num_steps`, `use_potentials`, `max_parallel_samples`, `seed` | `samples_per_seed` |
| ESMFold2 | the execution label | `samples_per_seed`, `dtype`, `num_cycles`, `num_steps`, `use_kernels`, `seed` | none |
| RFD4 | `model_identity` or `runtime.model_name`; revision `runtime.source_sha` | `dtype`, `seed`, `batch_size`, `recycle_strategy`, `use_kernels` | `dtype` (`metadata.precision`) |
| BindCraft2 | revision `runtime.source_sha` | `seed`, `endpoint`, `use_kernels` | none |
| BoltzGen | revision `runtime.source_sha` | `dtype`, `use_kernels`, `seed`, `step_scale`, `noise_scale`, `sampling_steps`, `recycling_steps` | none |
| PXDesign | fixed `pxdesign_v0.1.0` | `dtype`, `num_steps`, `use_kernels`, `seed` | none |
| LigandMPNN | `model_type`, default `ligand_mpnn` | `seed`, `use_kernels`, `use_side_chain_context`, `omit_AA` | none |
| BioEmu2 | `model_identity.name` and `.source_sha` | `dtype` (`profile.precision`), `seed`, `seeds`, `mode`, `num_steps`, `batch_size`, `samples_per_seed` (`equilibrium` mode) | `dtype` (`metadata.resolved_profile.precision`) |
| ESM3dG, SaProtdG | `variant` | `seed`, `ensemble` | `ensemble` |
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
converted. Both input formats carry chain layout and position evidence (see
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
into a result and keep every identity. The records they return and take, `SequenceView`,
`GroupView` and `DrawView`, are defined in `protrelay.contracts.sequences` next to
`STANDARD_RESIDUES`, the twenty one-letter codes a draw may hold, and are exported from
`protrelay.pipeline` as well.

A tool package that designs sequences exports, next to `prepare` and `collect`, the adapter
function `designed_sequences(result, *, chain_order=None, designed_chains=None, record=None,
seed=None) -> SequenceView`. LigandMPNN is the package that does
(`protrelay.tools.sequence.ligandmpnn.designed_sequences`).

| Function | Meaning |
| --- | --- |
| `sequence_view(result, *, chain_order=None, designed_chains=None, record=None, seed=None) -> SequenceView` | Calls `designed_sequences` of the adapter of `result.tool` with the same arguments and refuses a tool whose adapter exports none (`produces no designed sequences`). The LigandMPNN adapter takes exactly the FASTA roles of the draw plan, each once and digest verified, parses each file in the chain order of the records and returns frozen `SequenceView`, `GroupView` and `DrawView` objects keyed by group and native draw ID. Both collection and readback check group sizes, native IDs, seeds, temperatures, chains and unreleased residues against the prepared layout. Optional layout arguments assert the recorded values. |
| `apply_draw(molecule, draw, instances) -> Molecule` | Returns a new `Molecule` whose designed protein instances carry the sequences of `draw`. `instances` maps every FASTA chain of the draw to a distinct protein instance ID; chains are never matched by sequence or name. Fixed chains must equal their instance, designed chains keep its length, keep the residue of every position in `draw.fixed_positions` and the instance must hold the chain's native sequence (an `X` of the native record matches any residue), other components are untouched. |

See [pipeline](pipeline.md#sequence-view-of-the-designed-draws) for the checks and the
object fields. The consuming repository chooses binary or ternary systems, nucleotides,
ligands, MSAs and templates; neither function branches on them.

## Adapter admission checklist

1. Export `prepare` and `collect`, register the execution labels in
   `protrelay.tools.TOOLS`, and ship the tool's installation guide and lock.
2. Define inputs, scientific settings, observed fields, capabilities and output
   roles in `_declaration.py`. Use its setting validation in direct preparation.
3. Serve the revision's `adapter_api` and record applicable source guards and
   kernel capabilities. Package entry scripts and standalone dependencies beside
   their adapter. Native modules load their helpers with relative imports.
4. Exercise each label with CPU fixture inputs and completing native output
   files in `tests/conformance`. The installed wheel must expose the declared
   resources, prepare the invocation, and collect its named artifacts.

CPU conformance covers the CLI, package resources, process protocol and offline
container path translation. Native qualification requires the deployed checkout,
weights and environment on the target hardware.
