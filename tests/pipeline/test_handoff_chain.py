"""Design result to LigandMPNN, sequence view, instance replacement, fold and stability.

One chain, three ways of running it: direct adapter calls, the shard worker with a CPU
stand-in for the native launch, and the worker with a return checkpoint that is moved and read
back through the transport views. Every stage uses the real adapter `prepare` and `collect`;
only the native tools are replaced by `handoff_support`, which writes the files they would
leave. Fixture evidence for the connections between stages: no model ran.

The chain starts at the RFD4 fixture result (binder A, target B with a ligand and magnesium)
and ends at the ESM3dG and SaProtdG score of the folded structure.
"""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from protrelay import runtime, tools
from protrelay.contracts import Component, Molecule
from protrelay.execution import model_asset_fingerprint, run_worker
from protrelay.execution.worker import write_json
from protrelay.pipeline import (
    declared_roles,
    read_checkpoint,
    read_worker_results,
    select_artifact,
)
from protrelay.pipeline.handoff import backbone_input, structure_lineage
from protrelay.pipeline.sequences import apply_draw, sequence_view
from protrelay.runtime import Run
from protrelay.tools.sequence import ligandmpnn

INSTANCES = {"A": "A", "B": "B"}
FOLD_SETTINGS = {"dtype": "fp32"}


class Direct:
    """Call the adapters in this process."""

    def __init__(self, root, support, opendde_binding=None):
        self.root, self.support = root, support
        self.opendde_binding = opendde_binding
        self.runtime = {
            "source_dir": str(root / "src"),
            "assets": {"checkpoint": str(root / "ligandmpnn.pt")},
        }

    def sequence(self, selected, tool="rfd4", modes=("raw_native",), **extra):
        invocation = ligandmpnn.prepare(
            {
                **backbone_input(selected, tool=tool, modes=list(modes)),
                "chains_to_design": ["A"],
                "seed": self.support.SEED,
                "draw_plan": self.support.PLAN,
                "runtime": self.runtime,
                **extra,
            },
            self.root / "lm",
        )
        self.support.native_stub(invocation)
        return ligandmpnn.collect(invocation, "m")

    def fold(self, label, molecule):
        adapter = tools.adapter(label)
        spec = {"molecule": molecule, "name": "fold", "seed": 0, "settings": FOLD_SETTINGS}
        if label == "opendde" and self.opendde_binding:
            spec["runtime"] = self.opendde_binding["native"]
        elif label == "esmfold2-full":
            spec["runtime"] = self.support.esmfold2_full_runtime(self.root / "snapshots")
        invocation = adapter.prepare(spec, self.root / "fold")
        request = Path(invocation.settings["resident"]["request"]["input"]).read_text()
        self.support.native_stub(invocation)
        return adapter.collect(invocation, "m"), request

    def stability(self, label, selected):
        adapter = tools.adapter(label)
        invocation = adapter.prepare(
            {
                "structure": str(selected.path),
                "chain": "A",
                "weights": str(self.root),
                "cache": str(self.root),
                "foldseek": "/bin/true",
            },
            self.root / label,
        )
        self.support.native_stub(invocation)
        return adapter.collect(invocation, "m")


class Worker:
    """Run each stage as a shard of `execution.worker` with a CPU stand-in native launch."""

    def __init__(self, root, support, monkeypatch, opendde_binding):
        self.root, self.support = root, support
        self.opendde_binding = opendde_binding
        self.binding = {
            "native": {
                "source_dir": str(root / "src"),
                "assets": {"checkpoint": str(root / "ligandmpnn.pt")},
                "weights": str(root),
                "cache": str(root),
                "foldseek": "/bin/true",
            }
        }

        def launch(binding, invocations, **kwargs):
            for invocation in invocations:
                support.native_stub(invocation)
            return [Run(0, "", "", {}) for _ in invocations]

        monkeypatch.setattr(runtime, "run_resident", launch)

    def shard(self, name, tool, spec, inputs=(), roles=None):
        binding = self.opendde_binding if tool == "opendde" else self.binding
        if tool == "esmfold2-full":
            binding = {"native": self.support.esmfold2_full_runtime(self.root / "snapshots")}
        protocol = {"dtype": "fp32"} if tool in self.support.FOLDS else {}
        if tool == "opendde":
            protocol["model_assets"] = model_asset_fingerprint(binding)
        shard = {
            "kind": "shard",
            "schema_version": 2,
            "shard_id": name,
            "attempt": name,
            "tool": tool,
            "protocol": protocol,
            "binding": binding,
            "members": [{"member_id": "m", "spec": spec}],
            "inputs": [asdict(a) for a in inputs],
            "requirements": {"size": 1, "stageable_sites": ["local"]},
            "output_dir": str(self.root / "out"),
            "timeout": 20,
        }
        if roles is not None:
            shard["return_checkpoint"] = {"directory": str(self.root / "ck" / name), "roles": roles}
        return shard

    def run(self, name, tool, spec, inputs=(), roles=None):
        manifest = self.root / f"{name}.json"
        write_json(manifest, self.shard(name, tool, spec, inputs, roles))
        run_worker(manifest)
        return self.read(name)

    def read(self, name):
        _, (result,) = read_worker_results(self.root / "out" / name / "results.json")
        assert result.state == "complete", result.metadata
        return result

    def request(self, name):
        journal = json.loads((self.root / "out" / name / "prepared" / "m.json").read_text())
        return Path(journal["invocation"]["settings"]["resident"]["request"]["input"]).read_text()

    def sequence(self, selected):
        spec = {
            **backbone_input(selected, tool="rfd4", modes=["raw_native"]),
            "backbone": {"$artifact": "backbone"},
            "chains_to_design": ["A"],
            "seed": self.support.SEED,
            "draw_plan": self.support.PLAN,
        }
        roles = declared_roles("ligandmpnn", kind="sequence") + ["structure_conversion"]
        return self.run("sequence", "ligandmpnn", spec, [selected.artifact], roles)

    def fold(self, label, molecule):
        spec = {
            "molecule": molecule.to_dict(),
            "name": "fold",
            "seed": 0,
            "settings": FOLD_SETTINGS,
        }
        roles = declared_roles(label, kind="structure")
        return self.run("fold", label, spec, roles=roles), self.request("fold")

    def stability(self, label, selected):
        spec = {"structure": {"$artifact": "structure"}, "chain": "A"}
        artifact = replace(selected.artifact, role="structure")
        return self.run(label, label, spec, [artifact], ["score"])


class Checkpointed(Worker):
    """The worker publishes a return checkpoint; the stage is read from a moved copy of it."""

    def __init__(self, *args):
        super().__init__(*args)
        self.suffixless = {}

    def read(self, name):
        directory = self.root / "ck" / name
        moved = self.root / "moved" / name
        shutil.copytree(directory.resolve(), moved)
        shutil.rmtree(self.root / "ck")
        shutil.rmtree(self.root / "out" / name / "objects", ignore_errors=True)
        _, (stored,) = read_checkpoint(moved)
        assert all(Path(a.path).name == a.sha256 for a in stored.artifacts)
        self.suffixless[name] = stored
        _, (result,) = read_checkpoint(moved, views=self.root / "views" / name)
        assert result.state == "complete"
        return result

    def run(self, name, tool, spec, inputs=(), roles=None):
        shutil.rmtree(self.root / "ck", ignore_errors=True)
        return super().run(name, tool, spec, inputs, roles)


def run_chain(stage, design, support, fold):
    """Run every stage and return what must be identical in every mode."""
    selected = select_artifact(design, kind="structure", mode="raw_native")
    sequence = stage.sequence(selected)
    record = ligandmpnn.read_conversion(sequence)
    assert record.source["sha256"] == selected.artifact.sha256
    assert sequence.metadata["backbone_sha256"] == record.output["sha256"]
    lineage = structure_lineage(design, record)
    assert lineage.raw_native_sha256 == selected.artifact.sha256
    assert lineage.pdb_sha256 == record.output["sha256"]
    assert dict(record.conversion.chain_sequences) == {"A": "GGGG", "B": "SLVT"}

    view = sequence_view(sequence)
    assert view.chain_order == ("A", "B") and view.designed_chains == ("A",)
    assert [len(g.draws) for g in view.groups] == [2, 1]
    designed = support.designed_sequence(1, 1, 0, 4)
    draw = view.draw(1, 1)
    assert draw.sequences == {"A": designed, "B": "SLVT"} and draw.index == 2
    base = support.binder_target()
    molecule = apply_draw(base, draw, INSTANCES)
    assert [c.value for c in molecule.components] == [designed, "SLVT", "MG"]
    assert [c.value for c in base.components] == ["GGGG", "SLVT", "MG"]

    folded, request = stage.fold(fold, molecule)
    assert f'"{designed}"' in request and '"GGGG"' not in request
    assert folded.metadata["molecule"] == molecule.to_dict()
    structure = select_artifact(folded, kind="structure")
    scores = {}
    for label in support.STABILITY:
        score = stage.stability(label, structure)
        consumed = score.metadata["consumed"]["structure"]["sha256"]
        assert consumed == structure.artifact.sha256
        scores[label] = (score.metadata["model"], consumed, select_artifact(score, role="score"))
    return {
        "design": selected.artifact.sha256,
        "pdb": record.output["sha256"],
        "record": record.sha256,
        "view": view,
        "molecule": molecule.to_dict(),
        "structure": structure.artifact.sha256,
        "scores": {k: (m, c, s.artifact.sha256) for k, (m, c, s) in scores.items()},
        "fasta": [g.sha256 for g in view.groups],
    }


@pytest.mark.parametrize("fold", ["boltz", "opendde", "protenix", "esmfold2-full"])
def test_the_chain_agrees_in_direct_worker_and_checkpoint_modes(
    tmp_path, producers, support, fold, monkeypatch, opendde_binding
):
    design = producers.rfd4()
    stages = {
        "direct": Direct(tmp_path / "direct", support, opendde_binding),
        "worker": Worker(tmp_path / "worker", support, monkeypatch, opendde_binding),
        "checkpoint": Checkpointed(tmp_path / "checkpoint", support, monkeypatch, opendde_binding),
    }
    traces = {}
    for name, stage in stages.items():
        stage.root.mkdir()
        traces[name] = run_chain(stage, design, support, fold)
    assert traces["worker"] == traces["direct"]
    assert traces["checkpoint"] == traces["direct"]
    # The suffixless objects of the moved checkpoint hold the same sequences.
    stored = stages["checkpoint"].suffixless["sequence"]
    assert all(Path(a.path).suffix == "" for a in stored.artifacts)
    assert sequence_view(stored) == traces["direct"]["view"]


def test_repeated_target_chains_follow_the_instance_map_through_a_fold(
    tmp_path, producers, support
):
    design = producers.bindcraft2()
    selected = select_artifact(design, kind="structure", index=1)
    stage = Direct(tmp_path, support)
    view = sequence_view(stage.sequence(selected, tool="bindcraft2"))
    assert view.chain_order == ("A", "B", "C") and view.fixed_chains == ("B", "C")
    draw = view.draw(0, 2)
    assert draw.fixed == (("B", "SL"), ("C", "SL"))
    target = Molecule(
        (
            Component("A", "protein", "YLE", "binder"),
            Component("B", "protein", "SL", "target"),
            Component("C", "protein", "SL", "target"),
        )
    )
    molecule = apply_draw(target, draw, {"A": "A", "B": "B", "C": "C"})
    designed = support.designed_sequence(0, 2, 0, 3)
    assert [c.value for c in molecule.components] == [designed, "SL", "SL"]
    folded, request = stage.fold("boltz", molecule)
    assert request.count('"SL"') == 2 and f'"{designed}"' in request
    assert folded.metadata["molecule"] == molecule.to_dict()


def test_a_placeholder_design_with_a_multi_character_chain_needs_the_explicit_map(
    tmp_path, producers, support
):
    design = producers.boltzgen(replaced=True)
    selected = select_artifact(design, kind="structure", mode="placeholder")
    stage = Direct(tmp_path, support)
    result = stage.sequence(
        selected,
        tool="boltzgen",
        modes=("placeholder",),
        structure={"chain_map": {"TT": "T"}},
    )
    view = sequence_view(result)
    assert view.chain_order == ("A", "T") and view.designed_chains == ("A",)
    assert [view.source_chain(c) for c in view.chain_order] == ["A", "TT"]
    draw = view.draw(1, 1)
    molecule = Molecule(
        (
            Component("A", "protein", "AAA", "binder"),
            Component("TT", "protein", "KD", "target"),
            Component("M", "ligand", "MG", "cofactor"),
        )
    )
    # The FASTA chain T is not an instance name; only the map links it to TT.
    with pytest.raises(ValueError, match="not mapped"):
        apply_draw(molecule, draw, {"A": "A", "TT": "TT"})
    replaced = apply_draw(molecule, draw, {"A": "A", "T": "TT"})
    assert [c.value for c in replaced.components] == [
        support.designed_sequence(1, 1, 0, 3),
        "KD",
        "MG",
    ]
    folded, _ = stage.fold("boltz", replaced)
    assert select_artifact(folded, kind="structure").artifact.role == "structure"
