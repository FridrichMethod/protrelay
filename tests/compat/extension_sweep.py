"""Read each legacy document with one extra top-level member, using whichever build is imported.

The sweep adds, one at a time, a member name that another document kind declares to a document
written by the 75cc0f72 wheel, and reads the result through the public reader of its kind. The
75cc0f72 readers took every such document. The module runs in two ways:

- imported by a test, to sweep the installed build in process, and
- as ``python extension_sweep.py --site DIR --sample DIR --names JSON``, to sweep an old
  install (``DIR`` holds its ``protrelay`` package) and print one JSON object that maps each
  case to ``"ok"`` or to the refusal.

``sweep_kind`` does the same for a top-level ``kind`` member, whose name is the tag of an
explicit document: a value that is not a string is an extension of an untagged document, and a
string names a document kind.

The readers named here exist in both builds. ``observation_summary`` has no reader in the old
install, so the old run reports ``"no reader"`` for it.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

#: Extension values of a consumer: a mapping, text, and an empty collection of each kind.
VALUES = {
    "mapping": {"assay_id": "example-1"},
    "text": "legacy",
    "empty_list": [],
    "empty_mapping": {},
}

#: Values of a top-level ``kind`` member that is not a tag (the label is part of the case name).
NOT_A_TAG = {
    "null": None,
    "number": 7,
    "float": 1.5,
    "bool": True,
    "list": ["sweep"],
    "empty_list": [],
    "mapping": {"assay_id": "example-1"},
    "empty_mapping": {},
}

#: Strings are tags: one that names no kind, and one that names another document kind.
A_TAG = {"unknown_text": "sweep", "empty_text": ""}

KINDS = (
    "shard",
    "worker_result",
    "score_batch",
    "staged_parents",
    "observation_summary",
    "result_manifest",
)


def documents(sample: Path) -> dict:
    """The legacy document of each kind below the sample directory ``sample``."""
    first = json.loads((sample / "manifest.json").read_text())["expected"]["attempts"][0]
    with closing(sqlite3.connect(sample / "store.sqlite")) as db:
        result_id, text = db.execute("SELECT id, manifest FROM result LIMIT 1").fetchone()
    return {
        "shard": json.loads((sample / "shard.json").read_text()),
        "worker_result": json.loads((sample / "worker" / first / "results.json").read_text()),
        "score_batch": json.loads((sample / "scores" / "scores.json").read_text()),
        "staged_parents": json.loads((sample / "staged" / "manifest.json").read_text()),
        "observation_summary": json.loads((sample / "scores" / "observations.json").read_text()),
        "result_manifest": json.loads(text) | {"_result_id": result_id},
    }


def read(kind: str, document: dict, sample: Path, scratch: Path):
    """Read ``document`` through the public reader of ``kind``; the value is what it returned."""
    scratch.mkdir(parents=True, exist_ok=True)
    if kind == "shard":
        from protrelay.execution.worker import members_of, task_identity

        return [members_of(document), task_identity(document)]
    if kind == "worker_result":
        from protrelay.pipeline import read_worker_results

        path = scratch / "results.json"
        path.write_text(json.dumps(document))
        by_digest = {}
        for name in sorted((sample / "worker").rglob("*")):
            if name.is_file() and name.suffix in (".a3m", ".json"):
                import hashlib

                by_digest.setdefault(hashlib.sha256(name.read_bytes()).hexdigest(), name)
        _, results = read_worker_results(path, relocated=by_digest)
        return sorted((r.member_id, r.state) for r in results)
    if kind == "score_batch":
        from protrelay.pipeline import read_scores

        path = scratch / "scores.json"
        path.write_text(json.dumps(document))
        return sorted(o.score_id for o in read_scores(path))
    if kind == "staged_parents":
        from protrelay.pipeline import read_staged_parents

        bundle = scratch / "staged"
        shutil.copytree(sample / "staged", bundle)
        (bundle / "manifest.json").write_text(json.dumps(document))
        return sorted(read_staged_parents(bundle))
    if kind == "result_manifest":
        from protrelay.pipeline import ResultStore

        database = scratch / "store.sqlite"
        shutil.copyfile(sample / "store.sqlite", database)
        document = dict(document)
        result_id = document.pop("_result_id")
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("UPDATE result SET manifest=? WHERE id=?", (json.dumps(document), result_id))
        manifest = ResultStore(database).manifest(result_id)
        return [manifest["member_id"], manifest["state"]]
    from protrelay.pipeline import lineage

    reader = getattr(lineage, "read_observation_summary", None)
    if reader is None:
        return "no reader"
    path = scratch / "observations.json"
    path.write_text(json.dumps(document))
    reader(path)
    return "ok"


def sweep(sample: Path, scratch: Path, names: dict[str, list[str]]) -> dict:
    """Read every document of every kind with each name of ``names[kind]`` added in turn."""
    base = documents(sample)
    outcome = {}
    for kind, document in base.items():
        expected = read(kind, document, sample, scratch / f"{kind}-base")
        outcome[f"{kind}|-|-"] = "ok" if expected != "no reader" else expected
        for name in names[kind]:
            for label, value in VALUES.items():
                key = f"{kind}|{name}|{label}"
                try:
                    got = read(
                        kind, document | {name: value}, sample, scratch / key.replace("|", "_")
                    )
                except (ValueError, TypeError, KeyError, OSError, sqlite3.Error) as exc:
                    outcome[key] = f"{type(exc).__name__}: {exc}"
                    continue
                if got != expected and got != "no reader":
                    outcome[key] = "changed result"
                else:
                    outcome[key] = "ok" if got != "no reader" else got
    return outcome


def sweep_kind(sample: Path, scratch: Path) -> dict:
    """Read every document of every kind with each value of ``NOT_A_TAG`` and ``A_TAG`` as ``kind``.

    The outcome is ``"ok"`` for a document that reads with the result of the plain document and
    the refusal otherwise.
    """
    base = documents(sample)
    outcome = {}
    for kind, document in base.items():
        expected = read(kind, document, sample, scratch / f"{kind}-base")
        values = dict(NOT_A_TAG) | dict(A_TAG)
        # A tag of another document kind (not the reader's own, which would read as explicit).
        values["other_kind"] = "staged_parents" if kind != "staged_parents" else "shard"
        for label, value in values.items():
            key = f"{kind}|kind|{label}"
            try:
                got = read(
                    kind, document | {"kind": value}, sample, scratch / key.replace("|", "_")
                )
            except (ValueError, TypeError, KeyError, OSError, sqlite3.Error) as exc:
                outcome[key] = f"{type(exc).__name__}: {exc}"
                continue
            if got != expected and got != "no reader":
                outcome[key] = "changed result"
            else:
                outcome[key] = "ok" if got != "no reader" else got
    return outcome


def main(argv=None) -> None:
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--site", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--names", help="JSON object: kind -> member names")
    parser.add_argument(
        "--kind-member", action="store_true", help="sweep a top-level `kind` member instead"
    )
    args = parser.parse_args(argv)
    if not args.kind_member and not args.names:
        parser.error("--names is required unless --kind-member is given")
    sys.path.insert(0, args.site)
    import protrelay

    if not Path(protrelay.__file__).resolve().is_relative_to(Path(args.site).resolve()):
        raise SystemExit(f"Imported {protrelay.__file__}, not the install under {args.site}")
    with tempfile.TemporaryDirectory() as scratch:
        if args.kind_member:
            outcome = sweep_kind(Path(args.sample), Path(scratch))
        else:
            outcome = sweep(Path(args.sample), Path(scratch), json.loads(args.names))
    print(json.dumps(outcome, sort_keys=True))


if __name__ == "__main__":
    main()
