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
roles consumed by that model's reader. The stages have ordinary Python
entry points and a researcher can start at any of them.

```python
from pathlib import Path
from protrelay.contracts import Artifact, Component, Molecule
from protrelay.pipeline import prediction_id, stage_inputs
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
apo = Molecule((Component("A", "protein", designed.metadata["draws"][0], "enzyme"),))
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
observation through JSON. Represent a missing observation with `value=None`.
The returned object counts the entire registered population and reports its
observed count separately.

## Handoff conversion libraries

These pure functions need no vendor environment and are not tied to a role or
worker. Each reports the digests of the bytes it consumed and produced, and
files are published atomically.

`protrelay.tools.sequence.ligandmpnn._structure.convert_to_pdb(source, destination,
model=1, altloc="highest-occupancy", chain_map=None)` writes a design-output
mmCIF, or a PDB, as the PDB form LigandMPNN reads and returns a
`StructureConversion`.

- Author chain IDs, author residue numbers, insertion codes and negative numbers
  are kept; nothing is renumbered. Numbers outside -999..9999, residue names over
  three characters, atom names over four, missing elements, non-finite or
  overflowing coordinates, more than 99999 records and residues that share a
  chain, number and insertion code raise `StructureConversionError`.
- A chain ID that is not one letter or digit is replaced through a reversible
  `chain_map` (source to PDB). Usable IDs keep their value and the others take the
  first unused letter or digit in file order; with more than 62 chains no map
  exists and the conversion fails. A `chain_map` argument pins assignments.
- Model and conformer policy are explicit. `model` selects one 1-based model; the
  conformer of each residue is chosen by `altloc` (`highest-occupancy`, ties to the
  lowest identifier, or `first`). `model_policy`, `altloc_policy`, atoms read, atoms
  written and atoms dropped by conformer selection are recorded.
- HETATM residues, ligands and metals are kept. Within a chain, ATOM residues
  precede a TER record and HETATM residues. A single-model PDB without conformers
  whose chains are letters or digits is published unchanged (`converted` is False).
- The rendered text is read back and compared residue by residue and atom by atom
  (names, elements, charges, coordinates within 0.0005 A) before the file is
  published. An existing destination with other bytes raises `FileExistsError`.
- The result carries `input_sha256`, `output_sha256`, `provenance`, the numbering
  table (`ResidueRecord`: author and label identifiers, residue kind, PDB chain,
  number and insertion code) and `fasta_chain_order`, the sorted PDB chains with
  protein residues, which is the chain order of every LigandMPNN FASTA record.
  `to_pdb_selector` translates `fixed_residues` and `redesigned_residues` entries
  written against the source (`A12`, `B-3`, `A12B`, or `chain:number` for
  multi-character chains; `scheme="label"` takes `asym:seq_id`), `pdb_chains`
  translates `chains_to_design`, and `to_source_selector` reverses a PDB
  selector. `to_dict` and `from_dict` round-trip the record as JSON.

`protrelay.tools.sequence.ligandmpnn._fasta.read_fasta(path, chain_order=...,
designed_chains=..., expected_draws=..., seed=..., native_sequences=...)` reads one
LigandMPNN FASTA file and `read_groups(paths, groups, seed=..., ...)` reads every
file of a draw plan. The first record is the native record; each later record
needs a unique `id`. Sequences are split by `:` along `chain_order`, designed
chains are separated from fixed chains, and each fixed chain must equal the
native record. Duplicate IDs, missing or surplus IDs (`first_id` selects zero-
indexed output), chain-count and length mismatches, seed mismatches and native
sequences that differ from the input structure raise `FastaError`. Chains with
identical sequences remain separate entries.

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
`directory`. `ObjectView.artifact()` wraps the view for `stage_inputs`, and `close()` (or
the context manager) removes the view and any directory the function created. The
readers of [Read transported artifacts](#read-transported-artifacts) apply it to whole
checkpoints and returns.

## Collect and resume

`read_worker_results(path, relocated=...)` reads the shared worker's version 1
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
The manifest carries schema version 1, tool and member, protocol, sequence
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
4. At the generation site, call `export_backbones(outcomes, backbones, directory)`
   with the generation owner's parent-to-native-binder-backbone map. A map value is
   an `Artifact` of role `backbone`, or a `Selected` raw artifact from
   `select_artifact(result, kind="structure", mode="raw_native")`. Include each
   known binder backbone digest under `inputs["parent_backbone"]` to bind a score
   directly to that native file: the export refuses a file whose digest differs, and
   an explicit selection requires the score to record the digest. A selection must be
   native coordinates; a sequence-ready placeholder (the BoltzGen or PXDesign
   `backbone` role when residues were replaced), a folded structure, a receipt or an
   undeclared role raises. An `Artifact` carries no mode, so only a selection can
   tell a placeholder from a native file. The export contains a manifest and the
   native files for parents whose disposition is `pass`. Pass that bundle to the
   downstream structural comparison. Raw confidence arrays stay at the folding site
   under the consuming campaign's retention policy.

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
compression suffix (`.cif.gz`). Roles that share one object share one view.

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

Every persisted or transported document has a kind. `protrelay.contracts.wire` (standard
library only; `WireError` and `Wire` are also exported by `protrelay.contracts`) holds the
reader of each kind. `wire.check(document, kind)` and `wire.loads(text, kind)` validate a
document and return the accepted form (`Wire(kind, version, tagged)`); `wire.tag(document,
kind)` returns the explicit form.

### Inventory

| Kind | Document | Written by | Read by | Tag today |
| --- | --- | --- | --- | --- |
| `shard` | Registered shard, worker `request.json`, `Coordinator` shard row | the consumer, `Coordinator.register` | `members_of`, `run_worker`, `Coordinator` | `schema_version` 1; `kind` only in the explicit form |
| `worker_result` | Worker `results.json`, `partial_return`, checkpoint `return.json`, Kit return, local failure envelope | worker, `checkpoint_return`, `collect_returns`, local backend | `read_worker_results`, `read_checkpoint`, `Coordinator.accept_return` | `schema_version` 1; `kind` when the worker's request is explicit (Kit and local failure envelopes are untagged) |
| `tool_result` (row) | Member record `members/<member>.json`, rows of every envelope, `Coordinator` return record | worker, `checkpoint_return` | `read_result`, readers of `worker_result` | none; a row inside a document |
| `score_batch` | Score receipt | `write_scores` | `read_scores` | `schema_version` 1; `kind` with `tagged=True` |
| `staged_parents` | Staged bundle `manifest.json` | `stage_parents`, `export_backbones` | `read_staged_parents` | `schema_version` 1; `kind` with `tagged=True` |
| `observation_summary` | Observation denominators | `observation_summary` | `read_observation_summary` | `schema_version` 1; `kind` with `tagged=True` |
| `measurement_set` | Sidecar of Measurement records | `measurement_document` | `read_measurement_document` | `kind` always (a new document; an untagged one is refused) |
| `result_manifest` | `ResultStore` result and attempt manifest | `ResultStore.ingest` | `ResultStore.manifest`, `view` | `schema_version` 1; `kind` only in `view` |

Documents outside these kinds keep their own readers. Prepared records
(`prepared/<member>.json`), the worker lifecycle file, `SHA256SUMS` and the `Coordinator`
attempt columns carry no version. The binding profile, the provisioning record, the MSA
provenance, the structure conversion record, the BoltzGen and PXDesign placeholder receipts
and the native driver requests carry `schema_version` and are read by their own family.
`prediction_id` and `score_id` hash a preimage with an embedded `schema_version` 1; the preimage
is an identity input, not a document, and does not change.

### Reading

A reader accepts exactly two forms of its kind:

- An untagged document whose `schema_version` is the integer 1 and whose members have the
  declared types. Such a document is read by the context of the reader and by its shape.
  Archived data stays readable in this form.
- A document with `kind` equal to the kind of the reader and an integer `schema_version` that
  the kind supports (1).

Everything else is a `WireError`, a `ValueError` whose message names the kind, the version and the
field. The refused cases are:

- a `kind` that is not a string, names no kind, or names another kind;
- a `schema_version` that is missing, not an integer (a bool, string, float or null), or not
  supported, tagged or not;
- a required member that is missing, or a member of the wrong type;
- a member that belongs to another kind (a tagged score receipt that carries `members`, or
  a staged manifest handed to `read_scores`);
- a duplicate member in the JSON text, or a repeated `member_id` or `score_id` in a list of rows;
- an unexpected member in a closed row (an artifact, a tool result, a score outcome).

A reader may lead the tag and version errors with its own sentence (`refusal`), which the
readers above use for their existing messages (`Unsupported score manifest schema`,
`Unsupported staged parent schema`, `Unsupported worker result schema`, `Unsupported shard
schema`, `Unknown result manifest schema`). `read_observation_summary` also checks that the
total and the observed count agree with the rows and that every row names known instances once.
Documents built in memory may hold tuples where parsed JSON holds lists.

### Writing

A frozen path keeps writing untagged version 1 bytes. The explicit form is written only to a path
the caller chooses for it:

- `write_scores`, `stage_parents`, `export_backbones` and `observation_summary` take
  `tagged=True`. A bundle or receipt that exists at a path is compared byte for byte, so an
  explicit document at the path of an untagged one is a conflict, as any changed receipt is.
- A worker writes `results.json`, the partial return and the checkpoint envelope in the form of
  its request: a shard with `kind: "shard"` returns `kind: "worker_result"`; an untagged shard
  returns untagged bytes. `task_id`, `protocol_id` and the return digest that `Coordinator` keeps
  do not depend on the tag.
- `ResultStore` never writes a tag into a row. `ResultStore.view(result_id)` returns the manifest
  in the explicit form with a `wire` member that reports the stored form; the rows, the content
  digests and the conflict rules are the same for a database written in either form.

New provenance belongs in such a view or in an independent file next to the document, never in a
terminal row that was already published. A repeated ingest of the same evidence leaves the stored
bytes alone, and different artifact bytes, roles or scientific metadata for the same member and
protocol still raise `Conflicting terminal results`.
