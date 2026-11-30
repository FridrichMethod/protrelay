# Workflow lineage and verified returns

Import the composition operations from `protrelay.pipeline`. An adapter's
`collect(invocation, member_id)` yields a `ToolResult`. The pipeline can also
consume files prepared by another application. Create an `Artifact` from each
declared file role and its known digest, or compute the digest at intake with
`Artifact.from_path(role, path)`. Keep an independently supplied digest when
verifying a transport.

## Enter an existing stage

Use `stage_inputs(artifacts, required_roles)` to resolve exactly one verified
file per named input. For sequence design, supply a native backbone to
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
   with the generation owner's parent-to-native-binder-backbone map. Include
   each known binder backbone digest under `inputs["parent_backbone"]` to bind
   a score directly to that native file. The export contains a manifest and
   the native files for parents whose disposition is `pass`. Pass that bundle
   to the downstream structural comparison. Raw confidence arrays stay at the
   folding site under the consuming campaign's retention policy.

The offline tests use a supplied apo backbone with native-format sequence and
fold fixtures, repeated protein and ligand instances, independent parent poses,
relocated artifacts, repeated delivery, and concurrent SQLite imports.
