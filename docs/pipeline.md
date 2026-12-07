# Workflow lineage and verified returns

Import the composition operations from `protrelay.pipeline`. An adapter's
`collect(invocation, member_id)` yields a `ToolResult`. The pipeline can also
consume files prepared by another application. Create an `Artifact` from each
declared file role and its known digest, or compute the digest at intake with
`Artifact.from_path(role, path)`. Keep an independently supplied digest when
verifying a transport.

## Enter an existing stage

Use `stage_inputs(artifacts, required_roles)` to resolve exactly one verified
file per named input, or `select_artifact` (see [interfaces](interfaces.md#selecting-an-artifact))
to pick one by declared content kind, mode or dimension. For sequence design, supply a native backbone to
LigandMPNN's `backbone` argument. For folding, supply the exact sequence and
component instances. For analysis, supply the structure and native confidence
roles consumed by that model's reader. A design adapter's mmCIF backbone is accepted
as it is (see [Structure and sequence handoff](#structure-and-sequence-handoff)). The stages have ordinary Python
entry points and a researcher can start at any of them.

```python
from pathlib import Path
from protrelay.contracts import Artifact, Component, Molecule
from protrelay.pipeline import prediction_id, sequence_view, stage_inputs
from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.fold import opendde

backbone = Artifact.from_path("backbone", Path("supplied.pdb"))
prepared = ligandmpnn.prepare({
    "backbone": str(stage_inputs([backbone], ["backbone"])["backbone"]),
    "chains_to_design": ["A"], "seed": 12,
    "runtime": {"source_dir": "/opt/LigandMPNN",
                "assets": {"checkpoint": "/models/ligandmpnn.pt"}},
}, Path("sequence"))

# After the native invocation has completed on its bound runtime:
designed = ligandmpnn.collect(prepared, "sequence-draw")
if designed.state != "complete":
    raise ValueError(designed.metadata)
sequence = sequence_view(designed).draw(0, 1).sequences["A"]
apo = Molecule((Component("A", "protein", sequence, "enzyme"),))
settings = {"dtype": "fp32", "samples_per_seed": 1}
fold = opendde.prepare({"molecule": apo.to_dict(), "name": "apo", "seed": 7,
                       "settings": settings}, Path("fold"))
```

Use `prediction_id(molecule, protocol, inputs)` as the grouping key for folds.
Include model/source and weight identities, seed, effective dtype, native draw
and conditioning settings in the protocol. Include every consumed template,
alignment or other model input as a role-tagged artifact. Add a parent structure
only if the predictor consumes it. An untemplated fold can therefore serve
two parents with the same effective scientific inputs. Compare the shared
prediction to each parent's own design geometry.

A `Molecule` retains an ordered set of distinct instance IDs. Copies of an
identical protein or ligand keep separate IDs and can share a logical role.
`observation_summary(molecule, observations)` carries the map and each declared
observation through JSON. Represent a missing observation with `value=None`. A role is a
non-empty string, `instances` name registered instances (an iterator is read once, so the
instances written are the instances checked) and a value is a finite number or `None`. The
writer applies `read_observation_summary` to the document it builds and raises `ValueError` for anything that reader would refuse: a role that
is not a string, a boolean, a string, a non-finite number or an integer outside the float range.
A numpy scalar other than `float64` or a `Decimal` is refused with its type named; convert it
with `float()`. What the writer returns therefore always reads back. The returned object counts
the entire registered population and reports its observed count separately.

## Handoff conversion libraries

These pure functions need no vendor environment and are not tied to a role or
worker. Each reports the digests of the bytes it consumed and produced, and
files are published atomically.

`protrelay.tools.sequence.ligandmpnn._structure.convert_to_pdb(source, destination,
model=1, altloc="highest-occupancy", chain_map=None, max_decompressed_bytes=...)` writes a
design-output mmCIF, or a PDB, as the PDB form LigandMPNN reads and returns a
`StructureConversion`.

- The file is read once; the input digest is that of the bytes that were parsed. A gzip
  stream is recognized by its content, whatever the file is named, and expanded in chunks.
  A file or an expansion over `max_decompressed_bytes` (default:
  `protrelay.contracts.DEFAULT_MAX_DECOMPRESSED_BYTES`, 4 GiB; `None` lifts it) raises
  `StructureConversionError` naming the limit, before the rest of the stream is read.
  `inspect_structure` takes the same limit.

- Author chain IDs, author residue numbers, insertion codes and negative numbers
  are kept; nothing is renumbered. Numbers outside -999..9999, residue names over
  three characters, atom names over four, missing elements, non-finite or
  overflowing coordinates, more than 99999 records and residues that share a
  chain, number and insertion code raise `StructureConversionError`.
- An mmCIF atom without a B factor (`.`, `?` or the `nan` of some native writers)
  gets blank tempFactor columns, not gemmi's default of 20.0; any other token that is
  not a finite number raises `StructureConversionError`. An mmCIF without a B factor
  column gets gemmi's default of 20.00.
- A chain ID that is not one letter or digit is replaced through a reversible
  `chain_map` (source to PDB). Usable IDs keep their value and the others take the
  first unused letter or digit in file order; with more than 62 chains no map
  exists and the conversion fails. A `chain_map` argument pins assignments.
- Model and conformer policy are explicit. `model` selects one 1-based model; the
  conformer of each residue is chosen by `altloc`: `highest-occupancy` keeps the
  alternate location whose atoms have the highest mean occupancy (compared to six
  decimals, ties to the identifier that sorts first; `choose_altloc` is the one rule,
  shared with the read-back verification) and `first` the first one listed.
  `model_policy`, `altloc_policy`, atoms read, atoms written and atoms dropped by
  conformer selection are recorded.
- HETATM residues, ligands and metals are kept. Within a chain, the polymer residues come
  first in file order, then a TER record, then the other HETATM residues. The polymer
  residues are the ATOM residues and every HETATM residue that LigandMPNN reads as protein.
  LigandMPNN reads a PDB with ProDy's `protein` selection, which does not depend on the
  record type: a residue is protein when it has a CA atom and its name is one of the twenty
  standard amino acids or one of ProDy 2.4.1's modified amino acids (`ASX CME CSB CSO CYX
  GLX HID HIE HIP HSD HSE HSP MEN MSE PHD PTR SEC SEP TPO XAA XLE`), the version the
  pinned LigandMPNN source requires. Such a residue (for example MSE or HID) has kind
  `protein`, keeps its record type and its place, and is `X` in `chain_sequences`. Any
  other name is not read as protein, whatever gemmi knows about it: an amino acid that
  ProDy does not select (UNK, HYP, PCA, ORN, DAL, MLY and the like) has kind `hetero` on
  ATOM and on HETATM records, is not part of any sequence and is context to LigandMPNN, and
  a HETATM residue of that kind (also a ligand or an ion) goes after the TER. A residue
  on ATOM records that is a nucleotide has kind `nucleic`. No residue is moved across the
  order the sequence readers see. A single-model PDB without conformers whose chains are
  letters or digits is published unchanged (`converted` is False); its numbering table lists
  the protein residues in the file order of their CA atoms, the order ProDy reads the
  published bytes in, which differs from the order of the residues' first atoms only when a
  residue's CA atom is written after a later residue. Every other conversion writes each
  residue as one block, so its table order is the order of the published file.
- The rendered text is read back and compared residue by residue and atom by atom
  (names, elements, charges, coordinates within 0.0005 A) before the file is
  published. An existing destination with other bytes raises `FileExistsError`.
- The result carries `input_sha256`, `output_sha256`, `provenance`, the numbering
  table (`ResidueRecord`: author and label identifiers, residue kind, PDB chain,
  number and insertion code) and `fasta_chain_order`, the sorted PDB chains with
  protein residues, which is the chain order of every LigandMPNN FASTA record.
  `to_pdb_selector` translates `fixed_residues` and `redesigned_residues` entries
  written against the source (`A12`, `B-3`, `A12B`, or `chain:number` for
  multi-character chains; `scheme="label"` takes `asym:seq_id`) and `pdb_chains`
  translates `chains_to_design`. `to_dict` and `from_dict` round-trip the record as JSON.
- `read_numbering(source, *, model=1, altloc="first")` reads a structure (PDB or mmCIF)
  into the numbering table and the `(chain, sequence)` pairs a LigandMPNN FASTA record
  holds, with the chain IDs unchanged and nothing written. `altloc` is a conversion
  policy (`first`, `highest-occupancy`) or `prody`, which keeps the atoms ProDy 2.4.1 keeps
  when LigandMPNN reads a PDB, those with a blank or an `A` alternate location. With `prody`
  a residue none of whose atoms is kept is not in the table (every atom on `B`, or on `1`),
  and of two residues that share a number (microheterogeneity) the one on `A` atoms is
  listed, whichever the file lists first. Several residue names that remain at one number are
  one residue when ProDy reads them as one: every kept name is one ProDy selects and exactly
  one of the residues has a CA atom of occupancy above 0 (a backbone on blank locations with a
  side chain on `A` of another name), and the row takes the name of that CA atom. The protein
  residues of a chain are listed in the file order of their CA atoms, the order ProDy lists
  them in, which is not the order of the residues' first atoms when a residue's CA atom is
  written after a later residue (an `A` conformer written after the blank-location atoms of
  the next residues, or the conformers of a whole chain written at the end of the file): the
  residues that are positions are permuted among the rows they hold, chain by chain, into that
  order, and every other row (a ligand, a water, a protein residue without a CA atom of
  occupancy above 0) keeps its place, so a structure whose residues are already in that
  order has the table it would have without the rule. An mmCIF has no such order and is
  listed as it is converted. Any other layout (two CA atoms, no CA, a name ProDy does not
  select, no alternate location to explain the second name, a repeated atom name) raises
  `StructureConversionError`. A call with a PDB backbone reads the input PDB this way, so its table is the vendor's reading of the file;
  `convert_to_pdb` takes the two conversion policies only. `_positions.place` puts each
  position of a chain sequence on its residue and `fixed_positions` applies the native
  selector grammar to it ([Sequence view](#sequence-view-of-the-designed-draws)).

`protrelay.tools.sequence.ligandmpnn._fasta.read_fasta(path, chain_order=...,
designed_chains=..., expected_draws=..., seed=..., temperature=...)` reads one
LigandMPNN FASTA file and `read_groups(paths, groups, seed=..., ...)` reads every file
of a draw plan; a header `T=` other than the declared `temperature` raises, and
`Draw.temperature` and `GroupSequences.temperature` hold the header values (`None`
without `T=`). `native_seed(base, offset)` and `plan_entry(entry)` are the seed and
draw-plan rules of `prepare`, `collect` and the view. The first record is the native
record; each later record needs a unique `id`. Sequences are split by `:` along
`chain_order`, designed chains are separated from fixed chains, and each fixed chain must
equal the native record. Duplicate IDs, IDs other than 1 through `expected_draws`,
chain-count and length mismatches and seed mismatches raise `FastaError`. Chains with
identical sequences remain separate entries. `collect` and the view compare the native
record with the input structure: a native chain whose sequence digest differs from the
prepared one is refused.

`protrelay.pipeline.objects.object_view(artifact, format=None, decompress=False,
directory=None)` materializes a content-addressed checkpoint object
(`objects/<sha256>`, no suffix) as a read-only file that readers can dispatch on.
The object is verified before and after copying. The suffix comes from `format`
(`cif`, `pdb`, `json`, `npz`, `fa`, `a3m`, or a literal such as `.cif`), else from
the content, else from known roles (`a3m_*`, `sequences*`); an undecidable object
raises `ValueError`. gzip, bzip2 and xz objects keep their bytes and a
compression suffix (`.cif.gz`), or with `decompress=True` become a decompressed
view with a bounded size, a new `sha256` and `converted` set; `source_sha256`
always names the stored object. zstd needs a decoder in the environment.
`formats` (the suffixes a declaration accepts) keeps sniffed content that agrees with
them, gives content that cannot be sniffed the first one and rejects content that
contradicts them; `reuse=True` accepts an existing view of the right digest in
`directory` (for a decompressed view, the digest of the decompressed object). `ObjectView.artifact()` wraps the view for `stage_inputs`, and `close()` (or
the context manager) removes the view and any directory the function created. The
readers of [Read transported artifacts](#read-transported-artifacts) apply it to whole
checkpoints and returns.

## Structure and sequence handoff

A design result hands its backbone to sequence design. Design adapters write mmCIF while
LigandMPNN reads PDB, and the structure they call `backbone` is not the same object for
every producer. This section describes how a structure reaches LigandMPNN and how the
files on the way are traced. ProtRelay verifies and reports; the consuming repository
decides which structure a step uses, which chains are designed and which residues are
fixed.

The handoff functions and their result types are exported from `protrelay.pipeline`:
`backbone_input`, `origin_of`, `require_modes`, `read_placeholder_receipt`,
`structure_lineage`, `PlaceholderTrace`, `StructureLineage`, `LineageStep`,
`sequence_view`, `apply_draw`, `SequenceView`, `GroupView` and `DrawView`. The modules
`protrelay.pipeline.handoff` and `protrelay.pipeline.sequences` define the functions and the
handoff types and stay importable; `protrelay.contracts.sequences` defines the three sequence
view records.

### Structure input of LigandMPNN

Which file is the backbone depends on the producer:

| Producer | Role | Mode | Content |
| --- | --- | --- | --- |
| RFD4 | `backbone` | raw native | the designed trajectory geometry |
| BindCraft2 | `ranked_structure_{index}` | raw native | one ranked complex |
| BoltzGen | `backbone` | placeholder | the native file with free `UNK` residues renamed `ALA`; when no residue was replaced it is the native file itself, which the result shows by `sequence_is_placeholder` false and a `backbone` digest equal to that of `native_structure` |
| BoltzGen | `native_structure` | raw native | the native file, which keeps the `UNK` residues |
| PXDesign | `backbone` | placeholder | the native file with `xpb` residues renamed `GLY`, always |
| PXDesign | `native_structure` | raw native | the native file with `xpb` residues |

`select_artifact(result, kind="structure", mode="raw_native")` or `role=` picks one (see
[interfaces](interfaces.md#selecting-an-artifact)). `backbone_input(selected, tool=None,
modes=None)` turns the verified selection into the specification entries below;
`modes` lists the modes the call accepts and a selection of another mode raises.
`origin_of(selected, tool=None)` returns the `backbone_origin` mapping alone and
`require_modes(selected_or_origin, modes, step=...)` the mode check. The effective mode of a
BoltzGen `backbone` that no residue replaced is `raw_native`; its declared mode stays
`placeholder`. The effective mode follows the files of the result: a `placeholder` role is
`raw_native` only when `sequence_is_placeholder` is false and the file has the digest of the
result's `native_structure`, so editing the metadata flag cannot turn a placeholder into a raw
native structure (a PXDesign `backbone` never is one).

`Selected.native_sha256` is the one digest recorded for the raw native structures of the same
result, and `None` when the result records none or several; the effective-mode comparison
uses these recorded digests and does not hash the native file again, so a transported result
is protected by its `SHA256SUMS` and an in-process edit of both the flag and the recorded
digest is outside the threat model.

```python
from protrelay.pipeline import backbone_input, select_artifact
from protrelay.tools.sequence import ligandmpnn

selected = select_artifact(design, kind="structure", mode="placeholder")
prepared = ligandmpnn.prepare({
    **backbone_input(selected, tool=design.tool),
    "chains_to_design": ["A"], "fixed_residues": ["B-1", "TT:2"], "seed": 12,
    "structure": {"chain_map": {"TT": "T"}},
    "runtime": {"source_dir": "/opt/LigandMPNN",
                "assets": {"checkpoint": "/models/ligandmpnn.pt"}},
}, Path("sequence"))
record = ligandmpnn.read_conversion(prepared)
```

Specification entries of `ligandmpnn.prepare`:

| Key | Meaning |
| --- | --- |
| `backbone` | A `.pdb`, `.cif` or `.mmcif` file. Preparation preserves the input PDB bytes and records the chain and residue mapping for draw validation (see [Sequence view](#sequence-view-of-the-designed-draws)). An mmCIF file is converted into `<workdir>/backbone/<stem>.pdb`, and the native FASTA is named after that stem. A compressed object needs a decompressed view first (`view_result(..., decompress=...)`), and a stored checkpoint object (`objects/<sha256>`, no suffix) needs a suffixed view from `read_checkpoint(directory, views=...)` or `view_result`; the error for a file without a structure suffix names both. |
| `backbone_origin` | Optional mapping `role`, `tool`, `kind`, `declared_mode`, `mode` and `sha256` that states what the file is. `mode` and `declared_mode` are one of the output modes or `unknown` (the default). A stated `sha256` must equal the file's digest. |
| `backbone_modes` | Optional list of modes this call accepts; the effective mode of the backbone must be in it. |
| `structure` | Conversion parameters of an mmCIF backbone (an error for a PDB backbone): `model`, `altloc`, `chain_map` and `selectors`. |

`structure` parameters:

- `model` (1-based) and `altloc` (`highest-occupancy` or `first`) are required when the file
  has several models or alternate locations, and the call raises otherwise. For a
  single-model file without alternate locations they are not choices; the record marks
  them as not explicit. A file with no model that holds atoms (an mmCIF `_atom_site` loop
  without rows or without the `label_alt_id` column) raises and names the problem.
- Several residue names at one residue identity are alternate conformers. With alternate
  locations the `altloc` policy keeps one conformer and with it its residue name (`first`
  the first listed, `highest-occupancy` the one whose atoms have the highest mean
  occupancy, so a conformer with more atoms and a lower occupancy loses; equal means go
  to the identifier that sorts first); the record does not flag the choice. Without
  alternate locations such residues are rejected as sharing a chain, number and insertion
  code. A selector cannot name a residue of this kind.
- `chain_map` maps a source author chain to the PDB chain. Every author chain that is not
  one letter or digit needs an entry naming a letter or digit; a chain that already is one
  keeps its ID. The map must be one-to-one. More than 62 chains cannot be represented and
  are rejected.
- `selectors` is `auth` (default) or `label`. In the `auth` scheme `chains_to_design`,
  `fixed_residues` and `redesigned_residues` are written in author terms: chain, author
  sequence ID and insertion code as `A12`, `B-3`, `A12B`, or `chain:number` (`TT:2`) for
  multi-character chains and whenever the plain form is ambiguous. In the `label` scheme
  residues are `label_asym_id:label_seq_id`. The selectors LigandMPNN reads are
  `<pdb chain><number><insertion code>`. Author numbers and insertion codes are never
  renumbered. The scheme covers the chains too: `chains_to_design` lists author chains
  under `auth` and label asym IDs under `label`, a label asym ID being translated to the
  author chain that holds its residues. A name of the other scheme is not read in this
  one: `AA` is refused under `label` when no label asym has that ID, and a label asym
  that holds no protein residue (a ligand, an ion) cannot be designed.

The designed set is what the caller named, never more. The native request designs every
protein residue of the PDB chains in `chains_to_design`, except the listed `fixed_residues`,
or only the listed `redesigned_residues`; a PDB chain is an author chain, so a label chain
that is a part of an author chain would drag the other label chains of that author chain
into the design. `prepare` compares the residues the request designs, computed from the
numbering table, with the residues of the named chains that survive the selectors. The
difference is added to the native `fixed_residues` after the caller's own entries and
listed in the record as `selectors.added_fixed_residues` (absent when empty). With
`redesigned_residues` the grammar cannot exclude them, and a call that would design a
residue it did not name raises `ValueError` naming the residues.

A selector that is ambiguous, names no residue, names a residue that is not a protein
residue (a ligand, an ion, water), repeats a residue, names a residue whose insertion
code is not a letter (the text `A5` plus code `1` would read as residue 51), or names a
chain without protein residues raises `ValueError` naming it.

The converted file is read back before `prepare` returns. Against the source structure it
must hold the same residues (chain translated, number and insertion code unchanged, same
residue name, and the chain map sending each author chain to the PDB chain of its rows), the
same atoms (names and elements), coordinates within 0.0005 A (half of the 0.001 A PDB grid)
of the source conformer the recorded `altloc` policy selects, and the same count of protein
heavy atoms, ligand heavy atoms, metal ions, water and hydrogens. Every selector is located
again directly in the source structure and must name the same residue in the PDB. Anything
the PDB cannot hold is rejected and nothing is truncated: residue numbers outside
-999..9999, residue names over three characters, atom names over four, missing elements,
coordinates that overflow their columns, more than 99999 records, residues that share a
chain, number and insertion code, and unmappable chains. A failed call leaves no converted
file and no record.

### Conversion record

A converted call writes `<workdir>/structure_conversion.json` and carries
`settings["structure_conversion"] = {"sidecar", "sha256"}`. `collect` adds the file as the
declared optional role `structure_conversion` and
`metadata["structure_conversion"]` (source role and mode, source, output and numbering
digests, record digest). `ligandmpnn.read_conversion(source)` returns a `HandoffRecord` from
an invocation, a result, an `Artifact` or a path, and verifies the digests; a call with a
PDB backbone has no record.

The record is a document of `kind` `protrelay.structure-handoff` and `schema_version` 1
without absolute paths, so its bytes depend only on the inputs and the stated policies:

| Field | Content |
| --- | --- |
| `source` | `role`, `tool`, `declared_mode`, `mode`, `file`, `format` and `sha256` of the structure handed over |
| `output` | `file` and `sha256` of the converted PDB |
| `policies` | `model`, `altloc` (value, whether the caller set it, models in the input, whether conformers were present), `chain_map` (explicit entries and the applied map) and `selectors` (scheme) |
| `numbering_sha256` and `conversion.numbering` | the bidirectional table: author and label chain, number and insertion code, residue name and kind, PDB chain, number and insertion code of every residue |
| `selectors` | each `chains_to_design`, `fixed_residues` and `redesigned_residues` entry as given and as applied, with residue name and author and label identifiers, and `added_fixed_residues` (residues fixed natively to keep the design inside the named label chains) when there are any |
| `verification` | residue count, selector count, the coordinate tolerance and the largest shift, atom counts per category in the source and in the PDB, and the hetero residues |
| `flags` | `placeholder_backbone`, `predicted_backbone`, `unknown_mode`, `nonstandard_protein_residue:<name>=<count>` (protein residues other than the twenty standard ones), `polymer_residue_not_protein:<name>=<count>` (ATOM-record amino acids LigandMPNN does not read as protein, such as UNK) and `unrecognized_polymer_residue:<name>=<count>` |
| `conversion` | the `StructureConversion` of the [conversion library](#handoff-conversion-libraries): chain map, FASTA chain order, protein sequences and policies |

`HandoffRecord.to_pdb_selector(selector)` translates a further selector under the recorded
scheme, `fasta_chain_order` and `chain_sequences` of `conversion` give the chain order and
native sequences of the LigandMPNN FASTA.

### Raw native, placeholder and converted PDB

`read_placeholder_receipt(receipt, native=None, placeholder=None, verify=True)` reads the `placeholder.json` of BoltzGen (`boltzgen-atom14-UNK`) or PXDesign
(`pxdesign-xpb-backbone`), selects the producer from its `native_format`, rejects another
format or schema version (the version is the integer 1, not a bool or a float), and compares
the digests of the files it is given with those the receipt names. It returns a
`PlaceholderTrace`. Every document that is not a receipt, however malformed or deeply nested,
raises `ValueError`. `read_conversion` and `HandoffRecord.from_dict` raise `ValueError` for a
conversion record that is unreadable or deeply nested, of another kind or schema version,
lacks a field, holds a `source`, `output`, `policies` or `flags` that is not a mapping or a
list of text, or whose numbering table does not match its recorded digest. They do not judge
the content of the fields: a record read from an invocation, an artifact or a result is read
under the digest stated there. `structure_lineage` raises `ValueError` for a record whose
fields it cannot read.

`structure_lineage(result, record, *, verify=True, pdb=None)` joins a design `ToolResult`
with a conversion record.
The record's source must be an artifact of the result (role and digest) and the mode the
record states must equal the effective mode of that role in the result; a placeholder
recorded as native, or the reverse, raises. A placeholder needs the receipt and
`native_structure` of the result. The returned `StructureLineage` gives the digests of the
raw native structure, the placeholder (when the handed file is one) and the PDB, the roles
that share the handed file's digest, and the steps `derive_placeholder` and
`convert_to_pdb` with their source and result digests. A structure whose mode is `folded` or
`unknown` has no raw native digest.

The lineage states what backs its digests. `verified` lists the files that were hashed
again and hold the digest the result or record states, and `evidence` summarizes it:

| `evidence` | When | `verified` |
| --- | --- | --- |
| `current_file_verified` | `verify` (the default) hashed every file of the result that the lineage names (the handed structure, and for a placeholder `native_structure` and the receipt) and the converted PDB was compared too (`pdb` was given) | the roles, and `converted_pdb` when `pdb` was given |
| `partial_file_verified` | some file was hashed but not all: `verify` without `pdb` (the record does not locate the converted PDB, so its digest stays a statement), or `verify=False` with `pdb` | what was hashed |
| `frozen_receipt` | `verify=False` without `pdb`: the result and record are read as frozen statements for a receipt whose files are gone, and no artifact is hashed; the record is still compared with the result's recorded digests | empty |

A file that changed or is missing raises `ValueError`, as `Artifact.verify` does for the
same file, and `pdb` (an `Artifact` or a path) that differs from the record's output digest
raises in either mode. A consumer that requires `current_file_verified` passes `pdb`.
`to_dict` carries both fields. `read_placeholder_receipt(..., verify=False)` is the same
frozen read of a receipt.

A step that needs native coordinates passes `modes=["raw_native"]`; a step that needs a
sequence-ready placeholder passes `modes=["placeholder"]`. `export_backbones` takes native
coordinates only (see [Score where the prediction lives](#score-where-the-prediction-lives)).

### Fixture evidence

The offline tests build the four producers' results on CPU: BoltzGen and PXDesign run their
real `prepare` and `collect` on a synthetic native output directory, RFD4 and BindCraft2
results carry their declared raw native role. The fixtures cover multi-character chains,
negative author numbers, insertion codes, several chains with one sequence, fixed and
redesigned selectors, a ligand and magnesium, microheterogeneity, and BoltzGen with and
without replaced residues. They show that the stages connect and that the digests agree; no native tool ran
and they say nothing about model behavior.

### Sequence view of the designed draws

Call `sequence_view(result)` to read the checksum-verified FASTA artifacts.
The function dispatches on the tool of the result to the adapter function
`designed_sequences`, which the LigandMPNN package exports with the same
arguments; a result of a tool whose adapter exports none is refused with
`produces no designed sequences`. The result must hold exactly the FASTA roles
of its draw plan, each once.
Preparation records the input digest, chain order, residue mapping, draw plan
and base seed for both direct PDB and converted mmCIF backbones. If supplied,
`chain_order`, `designed_chains` and `seed` must agree with that evidence.
For a converted structure, include the `structure_conversion` role when
transporting the result.

Collection and readback apply the same checks. For each group the native
header and numbered draws must agree with the planned seed, temperature,
chain layout and draw count. IDs run from 1 through `count * batches`. The
validator places fixed and redesigned residues on the native record using the
prepared mapping. A mismatch that prevents placement fails collection. Each
draw must preserve the unreleased positions and the sequence of fixed chains.
Use `view.draw(group, draw_id).sequences[chain]` to read one sequence.

| Object | Content |
| --- | --- |
| `SequenceView` | `tool`, `member_id`, `chain_order`, `designed_chains`, `fixed_chains`, `source_chains` (FASTA chain and the chain name of the handed-over structure), `seed` (base seed), `backbone_sha256`, `record_sha256` (`None` for a PDB call) and `groups`. `draws` lists every draw in group and file order; `draw(group, draw_id)` returns one; `source_chain(chain)` the structure's chain name. |
| `GroupView` | `group` (position in the draw plan), `role`, `sha256` of the FASTA, `expected_draws`, `seed`, `temperature`, `native` and `draws`. |
| `DrawView` | `group`, `draw_id` (the native `id=` of the record), `index` (position over all groups), `seed` (the seed of the header), `temperature` (the temperature the request declared for the group), `chains`, `designed` and `fixed` as `(chain, sequence)` tuples in FASTA order, `native`, the native record of the group as `(chain, sequence)` (empty for a draw built by hand), and `observed_temperature`, the `T=` of the header (`None` for a header without one; a header that contradicts the declaration is refused, so a number equals `temperature`), and `fixed_positions`, per designed chain the `(index, residue name)` positions the request did not release (empty for a draw built by hand and for a call without residue selectors). `sequences` returns a new mapping. |

A converted structure renames chains that are not one letter or digit: author chain `TT`
mapped to PDB chain `T` is chain `T` in the FASTA, and `source_chain("T")` returns `TT`.

### Applying a draw to a molecule

`apply_draw(molecule, draw, instances)` takes the caller's
`Molecule`, one `DrawView` and an explicit map from FASTA chain to instance ID, and returns
a new `Molecule`. The designed protein instances carry the designed sequences; every other
component, including ligands, ions and proteins the design does not cover, is returned as
supplied, and the caller's object is not changed.

```python
from protrelay.pipeline import apply_draw, sequence_view

view = sequence_view(sequence_result)
draw = view.draw(group=1, draw_id=3)
molecule = apply_draw(base_molecule, draw, {"A": "binder", "T": "TT"})
prepared = fold_adapter.prepare({"molecule": molecule, "seed": 0}, workdir)
```

The map is the only link between chains and instances. Two chains with one sequence are
told apart by the map and by nothing else: no chain is matched by sequence value or by
name, so an instance whose ID equals a chain is still mapped explicitly. The map must name
every chain of the draw, designed and fixed, and nothing else; each target must be a distinct
protein instance of the molecule. A fixed chain must equal the sequence of its instance. A
designed chain must keep the length of its instance, and the instance must hold the native
sequence of that chain as the draw's `native` record states it, where an `X` of the record
(a residue LigandMPNN does not know) matches any residue. Two designed chains of one length
therefore cannot swap instances unless their native sequences are equal, and a molecule that
already holds the result of an earlier draw is refused: apply each draw to the base molecule.
A position of `draw.fixed_positions` must keep the residue of its instance, so a draw that
was changed after the view (`dataclasses.replace`) cannot reach a fixed residue. An unmapped
chain, an extra key, an unknown, non-protein or doubly claimed instance, a differing fixed
sequence, a length change, a designed chain whose instance is not its native sequence and a
changed fixed position (the error names the chain, the position and its residue) raise
`ValueError`.

The consuming repository decides whether the system is binary or ternary, which nucleotide,
ligand or ion it holds, and which MSA and template each instance uses. ProtRelay does not
branch on them. An alignment or template keyed to an instance describes the sequence it was
built for, so a consumer supplies the one that matches the designed sequence.

### Chain evidence

The offline tests run one chain end to end: a design result, LigandMPNN with the mmCIF
conversion, the sequence view, instance replacement, a Boltz, OpenDDE, Protenix or ESMFold2
fold through the public adapter API, and the ESM3dG and SaProtdG score of the folded
structure. Each stage runs the real `prepare` and `collect` and the native tools are
replaced by files they would leave. The chain runs three ways: direct adapter calls, the
shard worker with a CPU stand-in for the native launch, and a worker return checkpoint that is
moved and read through the transport views, including the stored `objects/<sha256>` files
without a suffix. The structure digest is the same at every hop, the same designed sequence
reaches the fold request in all three, and the sequence view, molecule and score are equal
across them. This is fixture evidence for the connections between stages; no model ran.

The [worker guide](execution.md#registering-a-validated-chain) describes shard registration for this chain.

## Collect and resume

`read_worker_results(path, relocated=...)` reads the shared worker's version 2
result JSON and verifies each file, optionally using a local digest-to-path
map. The envelope carries the attempt's site-independent shard, task and
protocol identities. Pass a globally unambiguous attempt ID to the store,
including the site if its native ID is local to a scheduler.

```python
from protrelay.pipeline import ResultStore

store = ResultStore(Path("campaign/returns.sqlite"))
record_id = store.ingest(
    designed, protocol={"seed": 12, "model": "ligandmpnn", "weight_sha256": weight_digest},
    sequence_id=sequence_id, parent_ids=["parent-17"], attempt_id="local-worker-3",
)
manifest = store.manifest(record_id)
```

The SQLite transaction publishes files, state, attempt and parent edges together.
A conflicting terminal result for one member and protocol raises an error.
A late failure preserves an existing terminal result. Verified duplicate
imports add any new parent edges and keep a single attempt per attempt ID.
The manifest carries schema version 2, tool and member, protocol, sequence
and prediction IDs, parent IDs, all attempts and the named file locators and
SHA-256 values. Import a verified file from its new location to update a
locator. Keep the original evidence for each execution attempt in the database.

## Score where the prediction lives

1. At the generation site, call `stage_parents({parent_id: design_structure}, directory)`.
   This atomically publishes the exact coordinate files and a parent-to-digest
   manifest. Transfer the directory with the configured backend. At the folding
   site `read_staged_parents(directory)` resolves its relative paths and verifies
   all bytes. If a reference spans multiple lossless files, stage the original
   complete structure or package and verify the maps together with it.
2. Read the prediction and native confidence once. Compute shared quantities
   once and each parent's registered pose measurements separately. Construct
   a `ParentOutcome` for each parent and attempted prediction, including
   negative decisions, missing evidence and native failures. Pass continuous
   scalar measurements and their units in the named quantities or evaluator
   parameters. Include input identities, evaluator version, scientifically
   relevant parameters and thresholds. Use `None` for an unavailable measure.
   Keep categorical observations, contact identifiers, decision flags and failure
   reasons in the optional `evidence` mapping. These observed values travel with
   the receipt and conflicts under one evaluator and input identity raise an error.
3. Publish the finite batch with `write_scores(outcomes, path)`. The compact
   receipt contains every disposition, scalar value and evaluation identity.
   Read it through `read_scores(Artifact(...))` after the checksummed transfer.
   Changing any effective evaluator parameters or inputs produces a different
   score identity. A changed batch requires a fresh path.
4. The consumer selects outcomes using its own nomination criteria. Pass those
   outcomes and their producing generation results to
   `export_backbones(outcomes, generation_results, directory)`. Each outcome
   names its parent and binds the expected native bytes in
   `inputs["parent_backbone"]`. The export checks the producing member,
   selects its raw native structure and verifies the digest. For a derived
   chain or another ordinary file, validate the derivation in the consumer
   and use `stage_parents` to transport the verified product.

## Read transported artifacts

A return checkpoint stores each artifact as `objects/<sha256>` with no suffix, and
`collect_returns` pulls those files. Tool readers and native loaders dispatch on the
suffix, so LigandMPNN, stability preparation and the fold confidence readers refuse the
stored path. Three readers return artifacts a consumer can use directly when given a
`views` directory:

- `read_checkpoint(directory, views=None)` verifies `SHA256SUMS`, checks that every
  artifact is a stored object of the bundle and returns `(provenance, results)` like
  `read_worker_results`.
- `collect_returns(client, assignment, location, views=None)` of
  `protrelay.integrations.sherlock_kit` returns rows whose artifacts are views.
- `read_staged_parents(directory, views=None)` replaces a staged member that has no
  suffix by a view; members that already carry one are used in place.

A view is a verified copy named `<sha256><suffix>` with the same role and the same
digest as the stored object, so identities, lineage and digest checks agree on the
direct path, from a checkpoint and from a Kit return. The suffix comes from the
artifact's declared `formats`, else from its content, else from its role; content that
contradicts the declaration raises. gzip, bzip2 and xz objects keep their bytes and a
compression suffix (`.cif.gz`). Roles that share one object share one view, and roles that
share one compressed object share one decompressed view when it is converted. Views
share a file in a given `views` or `directory`; without one, each view has its own
temporary directory.

A view is created exclusively and read only, from bytes hashed as they are copied. An existing
entry at the view name that is not a regular file (a symbolic link, dangling or not, or a directory)
raises `FileExistsError`, also when `reuse` is set, and nothing is written or changed through it.
A truncated or corrupt gzip, bzip2, xz or zstd object raises a `ValueError` that names the digest of
the stored object, whether the object is to be decompressed or only inspected for its inner
format. A decompressed view is built from the compressed bytes that were verified: the stream is
hashed as the decoder consumes it, and a different stream raises `ValueError`.

`read_checkpoint` requires `SHA256SUMS` to be UTF-8 text and to list `return.json`; an entry that
is absolute, contains `..`, repeats a name or names a symbolic link is refused. It reads
`return.json` once, checks those bytes against the listed digest and parses the document from the
same bytes; `read_scores` does the same for an `Artifact`. `view_result` closes the views it made
when a later artifact fails. A staged bundle names each member by its base name, and a member that
is a symbolic link or not a regular file is refused.

`view_result(result, directory=None, decompress=False)` applies the same views to any
`ToolResult` and returns a `ConsumableResult`. Decompression is a conversion:
`decompress` is true or a collection of roles or role templates, and each decompressed
artifact has the digest of the decompressed bytes and a `Conversion(role,
source_sha256, sha256, path, operation, compression)` record that names the stored
object. `view_artifact(artifact, tool=None, decompress=False, directory=None)` does it
for one artifact.

The offline tests use a supplied apo backbone with native-format sequence and
fold fixtures, repeated protein and ligand instances, independent parent poses,
relocated artifacts, repeated delivery, concurrent SQLite imports, and one
structure passed through the direct call, a local checkpoint and a Kit return
into LigandMPNN preparation, the fold confidence reader and stability
preparation with identical digests.

## Wire documents

Public worker and pipeline documents require an integer `schema_version` of
2 and a string `kind` matching the reader. The shared schema lives in
`protrelay.contracts.wire`. Nested artifact and result rows use the fields of
their containing document. Every result row carries `artifacts`, including
`[]` for a member without files. Schema errors identify the failing field.
A producer's native request, a runtime binding profile and a tool revision
lock each use their own format.

| Kind | Producer or reader |
| --- | --- |
| `shard` | Coordinator registration, worker entry |
| `worker_result` | Worker, partial return, checkpoint and Kit collection |
| `result_manifest` | ResultStore and verified result views |
| `score_batch` | write_scores and read_scores |
| `staged_parents` | stage_parents, export_backbones and read_staged_parents |
| `observation_summary` | observation_summary and read_observation_summary |
| `measurement_set` | measurement_document and read_measurement_document |
