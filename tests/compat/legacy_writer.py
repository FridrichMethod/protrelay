"""Write one set of ProtRelay wire documents with whichever build is first on ``sys.path``.

The committed samples under ``tests/compat/legacy`` come from the 75cc0f72 wheel::

    python tests/compat/legacy_writer.py --wheel PATH/protrelay-0.1.1-py3-none-any.whl \\
        --out tests/compat/legacy

The wheel digest is checked against ``WHEEL_SHA256`` and the wheel is unpacked below the
scratch root, so every path recorded in the samples lies below one fixed logical root
(``LOGICAL_ROOT`` by default) and no host path leaks into them. ``--site DIR`` uses an existing
old install instead (a live replay), and with neither option the installed package writes the
samples, which is how the vocabulary snapshots observe the candidate.

One sample set holds a worker envelope with member artifacts, a checkpoint bundle, a score
receipt, a staged-parent bundle, a ResultStore SQLite file with ingested results and a repeated
attempt, and Coordinator register, attempt and return state. ``manifest.json`` records the
writer revision, the wheel digest, the digest of every file and the identities the writer
computed, as data.

``--extension`` writes the same set with a shard that also carries top-level members of a
consumer (``EXTENSION_MEMBERS``), the historical form of a shard with an extension field. The
committed set is ``tests/compat/legacy_extension``::

    python tests/compat/legacy_writer.py --extension --wheel PATH/protrelay-0.1.1-py3-none-any.whl \\
        --out tests/compat/legacy_extension

``--extension-members JSON`` replaces those members by name (``'{"kind": 7}'``), for the
tests that vary one value. It implies ``--extension``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import types
import uuid
import zipfile
from pathlib import Path

SOURCE_SHA = "75cc0f72264754cf9bb6e29a8a85395b436c04ee"
WHEEL_SHA256 = "e9875fdb22598c0b0a6445b199d060e8f7236d3adea266047d822fee713dae00"
LOGICAL_ROOT = "/tmp/protrelay-compat-legacy"
MANIFEST_FORMAT = 1
HERE = Path(__file__).resolve().parent

PROTOCOL = {"dtype": "cpu", "mode": "query-only"}
FIXED_CLOCK = 1_700_000_000.0

#: Top-level members a consumer added to its shard. Each name is also a member that another
#: document kind declares (a result manifest, a worker return, a score receipt); the 75cc0f72
#: readers ignored them, so a shard that carries them is a valid historical document.
EXTENSION_MEMBERS = {
    "metadata": {"assay_id": "example-1"},
    "state": "queued",
    "artifacts": [],
    "results": [],
    "outcomes": [],
    # `kind` is the tag member of an explicit document; a consumer that kept something else
    # under that name wrote an untagged shard, which the old readers took.
    "kind": None,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_wheel(wheel: Path, site: Path) -> None:
    if sha256_file(wheel) != WHEEL_SHA256:
        raise SystemExit(f"{wheel} is not the pinned 75cc0f72 wheel")
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)


def interpreter_wrapper(path: Path) -> None:
    """A fixed-path executable so no host interpreter path enters the samples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    path.chmod(0o755)


def shard_document(work: Path, extension: dict | None = None) -> dict:
    ok = {"mode": "query-only", "chains": [{"id": "A", "sequence": "AGT"}]}
    bad = {"mode": "query-only", "chains": [{"id": "A", "sequence": "AXT"}]}
    document = {
        "schema_version": 1,
        "shard_id": "compat-shard",
        "tool": "colabfold",
        "protocol": PROTOCOL,
        "members": [
            {"member_id": "ok", "spec": ok},
            {"member_id": "bad", "spec": bad},
            {"member_id": "late", "spec": ok},
        ],
        "requirements": {"size": 3, "stageable_sites": ["local"]},
        "output_dir": str(work / "worker"),
        "timeout": 60,
        "max_attempts": 2,
    }
    return document | extension if extension else document


class _FixedUuid(types.SimpleNamespace):
    """Deterministic attempt tokens for the Coordinator."""


def deterministic_environment():
    """Fix attempt tokens, clock and native scratch names so a rerun repeats every document.

    SQLite free-page bytes can still differ between runs.
    """
    import tempfile as tempfile_module

    from protrelay.execution import coordinator

    counter = iter(range(1, 1000))
    coordinator.uuid = _FixedUuid(uuid4=lambda: uuid.UUID(int=next(counter)))
    coordinator.time = types.SimpleNamespace(time=lambda: FIXED_CLOCK)
    original = tempfile_module.mkdtemp
    names = iter(range(1, 1000))

    def mkdtemp(suffix=None, prefix=None, dir=None):
        if prefix != "native-":
            return original(suffix, prefix, dir)
        path = Path(dir) / f"native-{next(names):02d}"
        path.mkdir()
        return str(path)

    tempfile_module.mkdtemp = mkdtemp


def write_sample(root: Path, out: Path | None, extension: dict | None = None) -> dict:
    """Write every sample below ``root/work`` and copy the result tree to ``out``.

    With ``extension`` (a mapping of member names to values) the registered shard also carries
    those top-level members.
    """

    from protrelay.contracts import Artifact, Component, Molecule, identity
    from protrelay.contracts import Observation as AttemptObservation
    from protrelay.execution import run_worker
    from protrelay.execution.checkpoints import checkpoint_return
    from protrelay.execution.coordinator import Coordinator, Resource
    from protrelay.execution.worker import task_identity, write_json
    from protrelay.pipeline import (
        Observation,
        ParentOutcome,
        ResultStore,
        observation_summary,
        prediction_id,
        read_scores,
        read_staged_parents,
        read_worker_results,
        stage_parents,
        write_scores,
    )
    from protrelay.tools import adapter

    deterministic_environment()
    work = root / "work"
    work.mkdir(parents=True)
    wrapper = root / "bin" / "python"
    interpreter_wrapper(wrapper)
    binding = {"kind": "executable", "entrypoint": str(wrapper)}
    shard = shard_document(work, extension)
    write_json(work / "shard.json", shard)
    protocol_id = identity(PROTOCOL)

    # Coordinator state: two attempts, the second admitting what the first left outstanding.
    coordinator = Coordinator(work / "coordinator.sqlite")
    coordinator.register(shard)
    resource = Resource(
        "local",
        {"colabfold": binding},
        frozenset({protocol_id}),
        slots=1,
        max_size=10,
    )
    envelopes = {}
    for index, subset in enumerate((("ok", "bad"), ("bad", "late")), 1):
        (assignment,) = coordinator.reserve([resource])
        document = assignment.worker_document() | {"admit": list(subset)}
        path = work / "attempts" / f"{assignment.token}.json"
        write_json(path, document)
        envelope = run_worker(path)
        coordinator.observe(assignment.token, AttemptObservation("terminal", restartable=False))
        coordinator.accept_return(assignment.token, envelope, reconciled=True)
        envelopes[index] = (assignment.token, envelope)
    population = coordinator.population("compat-shard")
    (token1, first), (token2, second) = envelopes[1], envelopes[2]
    rows = {1: first["results"], 2: second["results"]}

    # Result store: complete, repeated failure, repeated attempt and a missing member.
    def molecule_for(sequence):
        return Molecule((Component("A", "protein", sequence, "sample"),))

    prediction_ids = {
        "ok": prediction_id(molecule_for("AGT"), PROTOCOL),
        "bad": prediction_id(molecule_for("AXT"), PROTOCOL),
        "late": prediction_id(molecule_for("AGT"), PROTOCOL, ()),
        "ghost": prediction_id(molecule_for("AGT"), PROTOCOL | {"ghost": 1}),
    }
    sequences = {"ok": "AGT", "bad": "AXT", "late": "AGT", "ghost": "AGT"}
    _, results1 = read_worker_results(Path(work / "worker" / token1 / "results.json"))
    _, results2 = read_worker_results(Path(work / "worker" / token2 / "results.json"))
    by_member = {1: {r.member_id: r for r in results1}, 2: {r.member_id: r for r in results2}}
    module = adapter("colabfold")
    ghost = module.collect(module.prepare(shard["members"][0]["spec"], work / "ghost"), "ghost")
    store = ResultStore(work / "store.sqlite")
    result_ids = {}
    ingests = [
        ("ok", by_member[1]["ok"], token1, ["p-pass"]),
        ("bad", by_member[1]["bad"], token1, ["p-negative"]),
        ("bad", by_member[2]["bad"], token2, ["p-negative"]),
        ("late", by_member[2]["late"], token2, ["p-pass", "p-late"]),
        ("ghost", ghost, token2, []),
    ]
    for member, result, attempt, parents in ingests:
        result_ids[member] = store.ingest(
            result,
            protocol=PROTOCOL,
            sequence_id=sequences[member],
            prediction_id=prediction_ids[member],
            parent_ids=parents,
            attempt_id=attempt,
        )
    manifests = {m: store.manifest(i) for m, i in result_ids.items()}

    # Scores: a pass, a negative and a missing measurement, all kept in one receipt.
    ok_a3m = next(a for a in by_member[1]["ok"].artifacts if a.role == "a3m_A")
    ok_provenance = next(a for a in by_member[1]["ok"].artifacts if a.role == "provenance")
    outcomes = [
        ParentOutcome(
            "p-pass",
            prediction_ids["ok"],
            "pass",
            {"fixture": 1.0, "other": 0.5},
            "compat-fixture",
            {"cutoff": 0.5},
            {"alignment": ok_a3m.sha256},
            {"note": "pass"},
        ),
        ParentOutcome(
            "p-negative",
            prediction_ids["bad"],
            "negative",
            {"fixture": 0.0, "other": -1.0},
            "compat-fixture",
            {"cutoff": 0.5},
            {"alignment": ok_a3m.sha256},
            {},
        ),
        ParentOutcome(
            "p-missing",
            prediction_ids["ghost"],
            "missing",
            {"fixture": None, "other": None},
            "compat-fixture",
            {"cutoff": 0.5},
            {"alignment": ok_a3m.sha256},
            {},
        ),
    ]
    receipt = write_scores(outcomes, work / "scores" / "scores.json")
    assert read_scores(receipt) == sorted(outcomes, key=lambda o: o.score_id)
    summary = observation_summary(
        Molecule(
            (Component("A", "protein", "AGT", "sample"), Component("B", "protein", "AGT", "x"))
        ),
        [
            Observation("ipsae", ("A", "B"), 0.75),
            Observation("ipsae", ("B", "A"), None),
            Observation("plddt", ("A",), -1.5),
        ],
    )
    (work / "scores" / "observations.json").write_text(
        json.dumps(summary, sort_keys=True, allow_nan=False) + "\n"
    )

    # Staged parents: two parents, two distinct files with different native suffixes.
    staged = stage_parents({"p-pass": ok_a3m, "p-negative": ok_provenance}, work / "staged")
    assert read_staged_parents(work / "staged").keys() == staged.keys()

    # Checkpoint bundle: the second attempt, with a site score attached to one member.
    scores_artifact = Artifact.from_path("scores", work / "scores" / "scores.json")
    checkpoint_return(
        second,
        {"directory": str(work / "export"), "roles": ["a3m_A"], "requires_score": True},
        derived={"late": [scores_artifact]},
    )
    bundle = (work / "export").resolve()

    expected = {
        "task_id": first["task_id"],
        "task_id_recomputed": task_identity(shard),
        "protocol_id": protocol_id,
        "shard_id": shard["shard_id"],
        "attempts": [token1, token2],
        "prediction_ids": prediction_ids,
        "result_ids": result_ids,
        "score_ids": {o.parent_id: o.score_id for o in outcomes},
        "score_receipt_sha256": receipt.sha256,
        "a3m_sha256": ok_a3m.sha256,
        "provenance_sha256": ok_provenance.sha256,
        "member_states": {
            str(index): {r["member_id"]: r["state"] for r in rows[index]} for index in rows
        },
        "population": {
            "total": population["total"],
            "accepted": [r["member_id"] for r in population["accepted"]],
            "outstanding": population["outstanding"],
        },
        "result_attempts": {
            m: [a["attempt_id"] for a in v["attempts"]] for m, v in manifests.items()
        },
        "store_states": {m: v["state"] for m, v in manifests.items()},
        "observation_summary": summary,
    }
    assert expected["task_id"] == expected["task_id_recomputed"]
    if extension:
        expected["shard_extension"] = extension
    layout = {
        "worker": work / "worker",
        "checkpoint": bundle,
        "scores": work / "scores",
        "staged": work / "staged",
    }
    files = {"shard.json": work / "shard.json"}
    for name in ("store.sqlite", "coordinator.sqlite"):
        files[name] = work / name
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, source in files.items():
            shutil.copyfile(source, out / name)
        for name, source in layout.items():
            shutil.copytree(
                source,
                out / name,
                ignore=shutil.ignore_patterns(".lock", ".protrelay-*", "__pycache__"),
            )
    return {"work": str(work), "expected": expected, "bundle": str(bundle)}


def file_table(out: Path) -> dict[str, str]:
    return {
        path.relative_to(out).as_posix(): sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file()
        and path.relative_to(out).as_posix() not in {"manifest.json", ".gitattributes"}
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--wheel", help="the pinned 75cc0f72 wheel to unpack and import first")
    source.add_argument("--site", help="directory with an old protrelay package to import first")
    parser.add_argument(
        "--extension",
        action="store_true",
        help="register a shard that also carries the consumer members of EXTENSION_MEMBERS",
    )
    parser.add_argument(
        "--extension-members",
        help="JSON object whose members replace those of EXTENSION_MEMBERS by name; implies "
        "--extension",
    )
    parser.add_argument("--root", default=LOGICAL_ROOT, help="scratch root, must not exist")
    parser.add_argument("--out", required=True, help="directory that receives the sample files")
    args = parser.parse_args(argv)
    root, out = Path(args.root), Path(args.out)
    if root.exists():
        raise SystemExit(f"Remove the scratch root first: {root}")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}")
    root.mkdir(parents=True)
    writer = {"kind": "installed"}
    if args.wheel:
        install_wheel(Path(args.wheel), root / "site")
        sys.path.insert(0, str(root / "site"))
        writer = {
            "kind": "wheel",
            "source_sha": SOURCE_SHA,
            "wheel_sha256": WHEEL_SHA256,
            "wheel_name": Path(args.wheel).name,
        }
    elif args.site:
        sys.path.insert(0, args.site)
        writer = {"kind": "site"}
    import protrelay

    if args.wheel and not Path(protrelay.__file__).resolve().is_relative_to(root / "site"):
        raise SystemExit(f"Imported {protrelay.__file__}, not the unpacked wheel")
    extension = None
    if args.extension or args.extension_members:
        extension = EXTENSION_MEMBERS | json.loads(args.extension_members or "{}")
    summary = write_sample(root, out, extension)
    manifest = {
        "format": MANIFEST_FORMAT,
        "writer": writer,
        "logical_root": summary["work"],
        "files": file_table(out),
        "expected": summary["expected"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (out / ".gitattributes").write_text("* -text\n")
    print(f"wrote {len(manifest['files'])} files to {out} with {protrelay.__file__}")


if __name__ == "__main__":
    main()
