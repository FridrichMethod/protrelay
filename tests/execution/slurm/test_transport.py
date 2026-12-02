"""One structure reaches three consumers by three paths with one digest.

The paths are the direct call, a local return checkpoint and a Kit return pulled to another
filesystem. Fixture evidence only: the fold files are the CPU fixtures of the compat suite and
no native tool ran.
"""

import importlib.util
import shutil
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay.contracts import Artifact, Molecule, ToolResult, identity
from protrelay.execution.checkpoints import checkpoint_return
from protrelay.execution.coordinator import Assignment
from protrelay.integrations.sherlock_kit import ReturnLocation, collect_returns
from protrelay.pipeline import read_checkpoint, select_artifact
from protrelay.tools import adapter
from protrelay.tools.fold import read_confidence
from protrelay.tools.sequence import ligandmpnn
from protrelay.tools.stability import absolute_stability as stability

TESTS = Path(__file__).resolve().parents[2]
PDB = TESTS / "fixtures" / "handoff" / "design_clean.pdb"


def _probes():
    name = "protrelay_compat_probes"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, TESTS / "compat" / "probes.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def results(tmp_path):
    """A collected Protenix draw and a design result that carries one PDB structure."""
    probes = _probes()
    module = adapter("protenix")
    inv = module.prepare({"molecule": probes.molecule(), "seed": 23}, tmp_path / "fold")
    probes.fold_sidecars(inv.expected)
    fold = module.collect(inv, "fold-member")
    assert fold.state == "complete"
    design = tmp_path / "design" / "backbone.pdb"
    design.parent.mkdir()
    shutil.copyfile(PDB, design)
    pdb = ToolResult(
        "design-member", "site-design", "complete", (Artifact.from_path("backbone_pdb", design),)
    )
    return fold, pdb


def head(token, tool, member):
    protocol = {"dtype": "fp32"}
    return Assignment(
        token, "local", "s-" + tool, "task-" + tool, {"tool": tool, "protocol": protocol}, (member,)
    ), {
        "schema_version": 1,
        "shard_id": "s-" + tool,
        "task_id": "task-" + tool,
        "attempt": token,
        "protocol_id": identity(protocol),
    }


def pull(address, destination):
    """Transfer only the declared payload, as between independent filesystems."""
    source = Path(address)
    files = {}
    for line in (source / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / name, target)
        assert sha256(target.read_bytes()).hexdigest() == digest
        files[name] = digest
    return {"files": files}


def through_checkpoint(result, tmp_path, name):
    destination = tmp_path / "checkpoints" / name
    envelope = {
        "schema_version": 1,
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": [asdict(result)],
    }
    checkpoint_return(
        envelope, {"directory": str(destination), "roles": [a.role for a in result.artifacts]}
    )
    return destination


def through_kit(result, tmp_path, views):
    assignment, envelope = head("kit-" + result.tool, result.tool, result.member_id)
    location = ReturnLocation(str(tmp_path / "cluster"), tmp_path / "workstation")
    ((remote, _),) = location.dirs(assignment)
    roles = [a.role for a in result.artifacts]
    checkpoint_return(
        envelope | {"results": [asdict(result)]}, {"directory": remote, "roles": roles}
    )
    client = SimpleNamespace(pull=pull)
    returned = collect_returns(client, assignment, location, views=views)
    (row,) = returned["results"]
    return ToolResult(
        row["member_id"],
        row["tool"],
        row["state"],
        tuple(Artifact(**a) for a in row["artifacts"]),
        row["metadata"],
    )


def consume(fold, design, tmp_path, molecule):
    """The three consumers; return what each saw of the structures."""
    pdb = select_artifact(design, role="backbone_pdb")
    sequence = ligandmpnn.prepare(
        {
            "backbone": str(pdb.path),
            "seed": 3,
            "chains_to_design": ["A"],
            "source_dir": str(tmp_path),
            "checkpoint": str(tmp_path / "c"),
        },
        tmp_path / "mpnn" / pdb.path.parent.name,
    )
    reading = read_confidence(fold, 0, instances=molecule)
    cif = select_artifact(fold, kind="structure", mode="folded")
    seen = {}
    for name, structure in (("design", pdb), ("fold", cif)):
        invocation = stability.prepare(
            {
                "structure": str(structure.path),
                "variant": "esm3dg",
                "weights": str(tmp_path),
                "cache": str(tmp_path),
                "chain": "A",
            },
            tmp_path / "stability" / pdb.path.parent.name / name,
        )
        seen[name] = invocation.settings["structure_sha256"]
    return {
        "mpnn_backbone": sequence.settings["backbone_sha256"],
        "mpnn_path_suffix": Path(pdb.path).suffix,
        "confidence_group": reading.group_digest,
        "stability": seen,
    }


def fingerprint(result):
    return [(a.role, a.sha256) for a in result.artifacts]


def test_the_stored_objects_cannot_be_consumed_without_a_view(tmp_path):
    fold, design = results(tmp_path)
    molecule = Molecule.from_dict(fold.metadata["molecule"])
    _, stored_design = read_checkpoint(through_checkpoint(design, tmp_path, "design"))
    _, stored_fold = read_checkpoint(through_checkpoint(fold, tmp_path, "fold"))
    stored_fold, stored_design = stored_fold[0], stored_design[0]
    assert Path(stored_design.artifacts[0].path).suffix == ""
    with pytest.raises(ValueError, match="requires a supplied PDB"):
        ligandmpnn.prepare(
            {
                "backbone": stored_design.artifacts[0].path,
                "seed": 3,
                "chains_to_design": ["A"],
                "source_dir": str(tmp_path),
                "checkpoint": str(tmp_path / "c"),
            },
            tmp_path / "w1",
        )
    with pytest.raises(ValueError, match="PDB or CIF"):
        stability.prepare(
            {
                "structure": stored_design.artifacts[0].path,
                "variant": "esm3dg",
                "weights": str(tmp_path),
                "cache": str(tmp_path),
                "chain": "A",
            },
            tmp_path / "w2",
        )
    with pytest.raises(ValueError, match="original, unmodified mmCIF"):
        read_confidence(stored_fold, 0, instances=molecule)


def test_the_same_structure_has_one_digest_on_the_direct_checkpoint_and_kit_paths(tmp_path):
    fold, design = results(tmp_path)
    molecule = Molecule.from_dict(fold.metadata["molecule"])
    direct = consume(fold, design, tmp_path / "direct", molecule)
    assert direct["mpnn_path_suffix"] == ".pdb"
    assert direct["mpnn_backbone"] == design.artifacts[0].sha256
    assert direct["stability"] == {
        "design": design.artifacts[0].sha256,
        "fold": next(a.sha256 for a in fold.artifacts if a.role == "structure"),
    }

    views = tmp_path / "views"
    _, (ck_design,) = read_checkpoint(through_checkpoint(design, tmp_path, "design"), views=views)
    _, (ck_fold,) = read_checkpoint(through_checkpoint(fold, tmp_path, "fold"), views=views)
    kit_design = through_kit(design, tmp_path, tmp_path / "kit-views")
    kit_fold = through_kit(fold, tmp_path, tmp_path / "kit-views")

    for stored, original in (
        (ck_design, design),
        (ck_fold, fold),
        (kit_design, design),
        (kit_fold, fold),
    ):
        assert fingerprint(stored) == fingerprint(original)
        assert all(Path(a.path).suffix for a in stored.artifacts)
        assert all(Path(a.path).name.startswith(a.sha256) for a in stored.artifacts)
    for label, (d, f) in {
        "checkpoint": (ck_design, ck_fold),
        "kit": (kit_design, kit_fold),
    }.items():
        assert consume(f, d, tmp_path / label, molecule) == direct, label
