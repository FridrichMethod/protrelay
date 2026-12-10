# Folding

The fold adapters expose `prepare(spec, workdir)` and `collect(invocation,
member_id)`. Each preparation writes the native input, binds its declared
molecular instances, and defines the expected draw files. The engine passes a
fresh output directory and launches the packaged resident module in the bound
native Python environment. Draw count and seed belong to each member. Compatible
inputs can share a model load. The resident compatibility key includes the loaded model, precision and
load-time configuration. Each request carries its own draw count and seed. Boltz records diffusion ordinal separately from
confidence rank. OpenDDE and Protenix disable rank-sorted writing.

```python
from pathlib import Path
from protrelay.contracts import Component, Molecule
from protrelay.tools.fold import opendde

molecule = Molecule((Component("A", "protein", "GAV", "monomer"),))
invocation = opendde.prepare({
    "molecule": molecule.to_dict(),
    "seed": 8,
    "settings": {"dtype": "fp32", "samples_per_seed": 2},
}, Path("fold-member-8"))
```

For production measurements, specify the binding, checkpoint, dtype, sample
settings and feature sources. Worker execution supplies the actual host binding.
The `runtime.native` fields consumed by each model and its source/model lock
are documented with the adapter in its installation recipe. OpenDDE takes its native
model name from `runtime.model_name` or the default of the registered revision.
The v2 code supports both v1 and v2 weights. For a scientific shard, declare
the bound model asset fingerprint in its protocol. The general and co v2
checkpoints have distinct digests and prediction identities. Set
`protocol["model_assets"] = model_asset_fingerprint(binding)`. Preparation
records `name`, `source_sha` and the bound `checkpoint_sha256` in
`metadata["resolved_model"]`. The resident receipt independently records the
loaded model and the rigid-contact setting resolved from the upstream config.
See [native revisions](revisions.md).

Construct a ligand with `Component("L", "ligand", "ATP", "cofactor")` for a CCD
entry or `Component("L", "ligand", "N[C@@H](C)C(=O)[O-]", "substrate", encoding="smiles")`
for a literal SMILES. Explicit `encoding="ccd"` uses the same serialized molecule
and prediction ID as the four-argument CCD form. Separate copies have distinct
instance IDs. The literal SMILES participates in the prediction ID with its
encoding, including charge and stereochemistry.

Each complete SMILES draw exposes `smiles_atom_maps[instance_id]` under
`ToolResult.metadata["draws"]`. Its keys are decimal strings giving zero-based
RDKit atom indices in the source SMILES before hydrogen removal. Each entry
identifies the native CIF atom name, element and zero-based confidence token.
Ordinary explicit hydrogen atoms are omitted from the map. Preparation raises
an error for molecules with retained explicit hydrogens, such as deuterium.
Collection verifies the prepared input digest and exported atom names and
elements against the pinned backend's naming convention. ESMFold2 also records
the literal ligand on its consumed native input object. Use the original
SMILES for source bond orders and stereochemistry. Native coordinate and
confidence files can omit those properties.

| Package | Native input options and draw products |
| --- | --- |
| [OpenDDE](../src/protrelay/tools/fold/opendde/INSTALL.md) | Explicit protein/CCD entities, local paired and unpaired MSAs, optional `constraint` and `settings.guided`. Cycles, steps, seed, diffusion draws and dtype are recorded. Coordinates, summary and full data are keyed by draw ordinal. |
| [ESMFold2](../src/protrelay/tools/fold/esmfold2/INSTALL.md) | `variant="fast"` or `"full"`. Full accepts per-protein local MSAs. An explicit `msa_policy` selects and limits the supplied rows. Fast rejects both MSA inputs and `msa_policy`. Released models accept no structural template. Result includes CIF, confidence JSON with exact chain/token indices and NPZ arrays for each draw. |
| [Boltz](../src/protrelay/tools/fold/boltz/INSTALL.md) | Explicit per-chain local alignments, `boltz_templates`, `constraints`, potential steering and draw count. The native writer's rank map associates each draw with its structure, pLDDT/PAE arrays and summary. |
| [Protenix](../src/protrelay/tools/fold/protenix/INSTALL.md) | V2 plus the specified base checkpoints. Local MSA, native JSON template hits and distance constraints are optional. An explicit template file binds the aligned protein instance to its native template indices. Each draw retains its CIF, atom/token full data and summary. |

Declare `msa={instance_id: {"unpaired": path, "paired": path}}`. Either feature
can be omitted. Paired homolog rows across protein instances must share ordered
positive integer `key=N` identifiers. ESMFold2 retains the keys in its pinned
MSA representation. Boltz writes them to CSV before unpaired hits. Protenix and
OpenDDE encode reversible UniRef-shaped grouping headers for their native
species parsers. These keys represent supplied pairs. The Boltz adapter also
accepts an existing native alignment under `native`. All files and query
sequences are checked during preparation; an A3M follows the
[A3M rules](aux-tools.md#a3m-alignments).

Read OpenDDE scores with `read_opendde_native_confidence(structure, full_path,
summary_path, roles)` from `protrelay.tools.fold.opendde.confidence`. The role map associates observation
IDs with author chain IDs. It can use one instance ID per copy in a homooligomer.
The reader reports native residue/token order, atom-mean pLDDT on a 0-1 scale,
PAE in angstrom when supplied, optional token frame validity and native
chain-pair ipTM. A pLDDT-only layout yields missing PAE. PDE has a separate
meaning. Selection, metric definitions, cutoffs and nomination belong to
analysis and campaign code.

Protenix averages `chain_pair_pae_mean` and `chain_pair_pae_min` over the token
pairs of two chains that both have a token frame. A chain without a frame, such
as a single-atom ion, leaves its row and column undefined. The native dumper
writes `NaN` there. The confidence reader checks the frame mask and returns
`None` for those entries, including when a stored summary uses JSON `null`.
It rejects a value for a frameless pair and requires a finite non-negative
value for a framed pair. This includes a pair whose only framed token pair
is the first one of its block, for which Protenix 2.0.0 can produce NaN.
Missing global `iptm` and `ptm` scores read as unavailable. Converting the
matrices to a NumPy float dtype represents `None` as NaN.

## Reading confidence of a collected draw

`read_confidence(result, ordinal, *, instances, variant=None, model=None,
revision=None)` in `protrelay.tools.fold` reads one draw of a `ToolResult`
returned by a fold `collect`. `ordinal` is the draw ordinal in
`result.metadata["draws"]`; it keys the draw's artifact roles (`structure`
without a prefix for one draw, `draw_<ordinal>_structure` for several). Boltz's
native confidence rank is only reported as `native_rank`: file selection never
uses it, and the recorded ranks must form a permutation of the ordinals. The
draw record and the artifact roles identify a draw and its rank, so a file that
transport renamed to `<sha256><suffix>` reads like the native one. A file name
that still carries a rank (`<name>_model_<rank>`) must agree with the recorded
rank. `instances` is the trusted molecular instance
map, either the `Molecule` or `{instance_id: role}`, and must equal the
molecule the result was prepared for. `variant`, when given, must equal
`result.tool`, for example `esmfold2-full`. The reader reconciles the requested, prepared, bound and observed model
identities. OpenDDE results can also supply the checkpoint digest with a
`checkpoint_basis` of `declared` or `observed`. A contradictory digest is
an error. `execution.source.model_name` is the
binding's declaration of its model, copied into the record, so it is not an observation
(basis `binding`); `execution.source_revision` is the checkout HEAD that the worker
observed (basis `observed`). A recorded model name that the adapter of `result.tool` fixes
to another model, by the `fixed` value of its model declaration and the spellings that it
groups, raises `ValueError`: an `esmfold2-full` result does not read with the name of
`esmfold2-fast` or of another tool's model. A model that the caller selects in the
specification (Protenix, OpenDDE) is not fixed by the adapter, so its recorded name is read
as written. A `model` or `revision` that the caller supplies is a declaration: it is used
when the result carries no record, and a value that contradicts the record raises
`ValueError`. A declared `model` or `revision` must be a string with a visible character
or `None`; anything else, an empty string and a string of white space included, raises
`ValueError`, with or without a record. An adapter label and its registry name
(for example `esmfold2-fast` and `biohub/ESMFold2.1-Fast`) are one model, and a declared
revision of seven or more hexadecimal digits that begins the recorded 40- or 64-digit hash
is the same revision as the full one; the model keeps the spelling of the record. Only the
declared value may be the abbreviation: a declared value longer than the recorded hash, one
that begins with it (`<hash>-dirty`, `<hash>` and more digits) and a different hash are other
revisions. A branch name, a tag or a shorter string cannot be compared with a recorded hash,
because the reading cannot show that the name resolves to it; such a declaration is refused
while the record names a revision, and it is a plain declaration when the record names none.
Declaring nothing reads the revision from the record.

The read validates, in order: the result is not rejected and the chosen draw is
`complete`; the SHA-256 of every file of the draw; the native decoder with its
token, chain and axis maps; each token role label against the instance map. A
failure raises `ValueError` and nothing is partly read. Another draw of the
same result can be changed without affecting this read.

The returned `ConfidenceReading` holds the decoded `NativeConfidence` as
`native` and the evidence that defines it:

| Field | Meaning |
| --- | --- |
| `producer`, `variant` | Tool family (`boltz`, `esmfold2`, `opendde`, `protenix`) and adapter label. OpenDDE keeps its own producer when it writes the Protenix layout. |
| `layout` | Schema of the native layout, for example `protenix-full-native-v1`. |
| `plddt_definition`, `plddt_scale` | `native_token` (Boltz, ESMFold2: the value the model reports per token) or `atom_mean` (Protenix and OpenDDE: the mean of the atom scores in a token), and the scale of `native.plddt`, always `0-1`. Values from the two definitions are not interchangeable. |
| `pae_unit`, `pae_availability` | `angstrom` when present, else `None`. |
| `pair_iptm_availability`, `frame_availability` | Native chain-pair ipTM and the per-token frame mask. Frames exist only in the Protenix layout. |
| `global_iptm`, `global_ptm` and their availability | Copied from the native summary only when it carries a valid score. |
| `draw`, `native_rank`, `result_state`, `group_digest` | Draw identity, the result state, and a digest of the draw's role-to-SHA-256 map. |
| `addressing`, `instances` | `role` when roles are unique; `instance` when a role repeats. `native.tokens[i]["role"]` then holds the instance ID. |
| `model`, `revision` | The value the worker recorded, else the value the caller declared, else `None`. A declaration that agrees with the record reads as the recorded spelling. |
| `model_basis`, `revision_basis`, `checkpoint_basis` | `observed` for a measured checkout or a resolved native model receipt, `binding` for a declaration from the binding, `declared` for a prepared or caller-supplied value, or `unknown`. |
| `checkpoint_sha256` | Digest of the checkpoint when the prepared request or native model receipt supplies it. |

Availability takes three values. `present`: values were read and validated.
`absent`: the layout defines the quantity but the native files lack it, such as
an ESMFold2 array file without PAE. `unavailable`: the layout does not define
it, or reading it needs an axis map that is not supplied. The OpenDDE pLDDT-only
layout has no PAE. Boltz pair ipTM is `unavailable` without a native-to-author
chain map. ESMFold2 pair ipTM is `unavailable`. Missing PAE is never replaced by
zero.

Every token of an ESMFold2 sidecar carries a role label: the biological role that the
request gave the instance of the token. Instance IDs and biological roles are separate
namespaces, so `collect` and `read_confidence` check each label against the
`{instance_id: role}` map of the molecule. Chains `A` and `B` that both hold the role `B` are
valid, and a role that is spelled like the instance ID of another chain is still a role. A
label that is absent, null, not a string, empty, the role of another instance or only the
instance ID of another chain is refused (exchanged and unknown labels). The per-format reader
`read_esmfold2_confidence(structure, arrays, sidecar, roles, instance_roles=None)` takes that
map as `instance_roles`. Without it the label is checked against the reader keys in `roles`
alone: a label that is a key must map to the chain of its token, and with instance addressing
(repeated roles) a string label that is not a key is a molecular role, which cannot be told
from an instance ID that is spelled like it, so a repeated role that equals an instance ID is
refused until `instance_roles` is given.

For raw files import the reader from the corresponding adapter's
`confidence` module, for example
`from protrelay.tools.fold.boltz.confidence import read_boltz_confidence`.
For collected results use `protrelay.tools.fold.read_confidence`.

`describe_confidence(native)` applies the same definitions to the object of a
per-format reader. It reports producer, variant and anything else the object does not
establish as `unknown` or `None` and never infers the producer from a layout
shared by two tools.

The ESMFold2 reader also requires that the sidecar's protein tokens appear in the
same order as the protein residues of the exported CIF (chain, author residue and
residue name), and that each chain carries one native asym ID that no other chain
uses. A sidecar token without a native asym ID is accepted. These checks apply to
`esmfold2.collect` and to `read_confidence` alike, because both decode the draw
with the same reader.

A native ESMFold2 JSON document must be finite. A draw whose summary scores are NaN is a
failed draw in `collect` and is refused by `read_confidence`.
