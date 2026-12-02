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
| `Declaration(adapter, inputs, model, settings, observed, outputs)` | The slots plus reserved containers for model identity, executable settings, observable fields and `OutputRole` entries. The reserved containers may be empty. |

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
