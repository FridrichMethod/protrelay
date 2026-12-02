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

## Declared inputs

Each tool package keeps its scientific file inputs in a sibling module
`_declaration.py` as a `protrelay.contracts.roles.Declaration`. Obtain it with
`protrelay.tools.declaration(label)` for any execution label (`esmfold2-fast` and
`esmfold2-full` share one declaration, as do `esm3dg` and `saprotdg`). The call imports
only that module and its standard-library descriptor types, so it works without any
native environment. A declaration is data; it does not change what `prepare` reads or
what `collect` emits.

| Descriptor | Meaning |
| --- | --- |
| `FileSlot(field, kind, formats, cardinality, optional, inline)` | One scientific file read from the specification. `kind` is `structure`, `alignment`, `template` or `document`. `formats` lists accepted suffixes (empty when the adapter does not constrain them). `cardinality` is `many` exactly when `field` has a wildcard. `inline` marks documents that the adapter also accepts as a mapping in place of a file. |
| `Declaration(adapter, inputs, model, settings, observed, outputs, capabilities)` | The slots, the model and settings descriptors below, observed fields, capability rules and a reserved container for `OutputRole` entries. The containers may be empty. |

`field` is a path into a member specification or `unit_spec`. Segments are joined by `.`;
`*` selects every value of a mapping and `name[]` every element of a list. For example
`msa.*.unpaired` is the unpaired alignment of each protein instance and
`chains[].a3m` is the alignment of each ColabFold chain. `FileSlot.locate(spec)` returns
the selected `(path, value)` pairs and `FileSlot.rewrite(spec, visit)` returns a copy with
each selected value replaced.

Slots cover files the adapter reads from the specification. Site assets (checkpoints,
weights, vendor sources, caches) belong to the binding and are not slots. Paths written
inside the bytes of a bound document file, such as the target path in a native design file,
are not slots: the document's digest does not cover the file it names. Paths inside an
inline document are checked in validated mode and must be `$artifact` references or
declared input locators (see [execution](execution.md#validated-execution-mode)).

| Package | Declared slots |
| --- | --- |
| RFD4 | `annotated_cif`, `source_spec`, `contract`, `source_spec.*.input`, each also under `members[]` |
| BindCraft2 | `native`, `native.targets[].target_path` |
| BoltzGen, PXDesign | `native` |
| LigandMPNN | `backbone` |
| ColabFold | `chains[].a3m` |
| BioEmu2 | `msa.*`, `chemistry_contract`, `reference_structure` |
| Boltz | `msa.*.native`, `msa.*.paired`, `msa.*.unpaired`, `boltz_templates[].cif`, `boltz_templates[].pdb` |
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
| `SettingField(name, spec, default, values, applied, normalize)` | One executable setting the adapter claims to support. `default` is `UNSET` when it depends on other fields and `ABSENT` when `prepare` applies nothing unless the caller sets it. `applied` lists every place `prepare` records the value; they must agree. `normalize="dtype"` equates `bf16`, `bf16-mixed` and `torch.bfloat16`. |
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

