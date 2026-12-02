# Folding

The fold adapters expose `prepare(spec, workdir)` and `collect(invocation,
member_id)`. Each preparation writes the native input, binds its declared
molecular instances, and defines the expected draw files. The engine passes a
fresh output directory and launches the packaged resident module in the bound
native Python environment. Draw count and seed belong to each member. Compatible
inputs can share a model load. A changed dtype, model, sampling configuration or
binding starts another group. Boltz records diffusion ordinal separately from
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
model name from `runtime.model_name`, else from the registered revision selected by
`runtime.source_sha` ([native revisions](revisions.md)).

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
| [ESMFold2](../src/protrelay/tools/fold/esmfold2/INSTALL.md) | `variant="fast"` or `"full"`. Full accepts per-protein local MSAs with `msa_policy` controlling selection and depth. Released models accept no structural template. Result includes CIF, confidence JSON with exact chain/token indices and NPZ arrays for each draw. |
| [Boltz](../src/protrelay/tools/fold/boltz/INSTALL.md) | Explicit per-chain local alignments, `boltz_templates`, `constraints`, potential steering and draw count. The native writer's rank map associates each draw with its structure, pLDDT/PAE arrays and summary. |
| [Protenix](../src/protrelay/tools/fold/protenix/INSTALL.md) | V2 plus the specified base checkpoints. Local MSA, native JSON template hits and distance constraints are optional. An explicit template file binds the aligned protein instance to its native template indices. Each draw retains its CIF, atom/token full data and summary. |

Declare `msa={instance_id: {"unpaired": path, "paired": path}}`. Either feature
can be omitted. Paired homolog rows across protein instances must share ordered
positive integer `key=N` identifiers. ESMFold2 retains the keys in its pinned
MSA representation. Boltz writes them to CSV before unpaired hits. Protenix and
OpenDDE encode reversible UniRef-shaped grouping headers for their native
species parsers. These keys represent supplied pairs. The Boltz adapter also
accepts an existing native alignment under `native`. All files and query
sequences are checked during preparation.

Read OpenDDE scores with `read_opendde_native_confidence(structure, full_path,
summary_path, roles)` in the OpenDDE package. The role map associates observation
IDs with author chain IDs. It can use one instance ID per copy in a homooligomer.
The reader reports native residue/token order, atom-mean pLDDT on a 0-1 scale,
PAE in angstrom when supplied, optional token frame validity and native
chain-pair ipTM. A pLDDT-only layout yields missing PAE. PDE has a separate
meaning. Selection, metric definitions, cutoffs and nomination belong to
analysis and campaign code.
