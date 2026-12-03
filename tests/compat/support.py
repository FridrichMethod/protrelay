"""Read access to a written sample set and the checks that replay it with the installed build."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path


class Sample:
    """One directory written by ``legacy_writer.py`` together with its manifest."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.expected = self.manifest["expected"]
        self.logical_root = self.manifest["logical_root"]

    # -- files ---------------------------------------------------------------------------------

    def path(self, *parts: str) -> Path:
        return self.directory.joinpath(*parts)

    def verify_files(self) -> None:
        listed = self.manifest["files"]
        found = {
            p.relative_to(self.directory).as_posix()
            for p in self.directory.rglob("*")
            if p.is_file()
        } - {"manifest.json", ".gitattributes"}
        assert found == set(listed), sorted(found ^ set(listed))
        for name, digest in listed.items():
            assert hashlib.sha256(self.path(name).read_bytes()).hexdigest() == digest, name

    def by_digest(self) -> dict[str, Path]:
        """Every non-database file by content digest, for relocated readback."""
        table = {}
        for name, digest in sorted(self.manifest["files"].items()):
            if not name.endswith(".sqlite"):
                table.setdefault(digest, self.path(name))
        return table

    def logical(self, text: str) -> str:
        """Express a path that lies below this sample as a path of the writer's host."""
        return text.replace(str(self.directory), self.logical_root)

    # -- documents -----------------------------------------------------------------------------

    @property
    def tokens(self) -> list[str]:
        return self.expected["attempts"]

    def shard(self) -> dict:
        return json.loads(self.path("shard.json").read_text())

    def results_path(self, index: int) -> Path:
        return self.path("worker", self.tokens[index], "results.json")

    def envelope(self, index: int, relocated: dict | None = None) -> dict:
        """The verified return of one attempt as ``Coordinator.accept_return`` takes it."""
        from protrelay.pipeline import read_worker_results

        provenance, results = read_worker_results(
            self.results_path(index), relocated=relocated or self.by_digest()
        )
        return {"schema_version": 1, **provenance, "results": [asdict(r) for r in results]}

    def results(self, index: int) -> dict:
        from protrelay.pipeline import read_worker_results

        _, results = read_worker_results(self.results_path(index), relocated=self.by_digest())
        return {r.member_id: r for r in results}

    def copy(self, destination: Path) -> Sample:
        shutil.copytree(self.directory, destination)
        return Sample(destination)

    def relocate(self) -> None:
        """Rewrite the host paths of the worker documents to this directory.

        A worker document names its files by absolute path below the writer's root. After
        the rewrite a worker reads its receipts, and the artifacts they name, in place.
        Call it on a scratch copy only.
        """
        for path in self.path("worker").rglob("*.json"):
            text = path.read_text()
            if self.logical_root in text:
                path.write_text(text.replace(self.logical_root, str(self.directory)))


def message(exc_info) -> str:
    return str(exc_info.value)


def keys(value) -> list[str]:
    return sorted(value)


def document_keysets(directory: Path) -> dict:
    """The key sets and schema versions of every document kind in one sample directory.

    Reads JSON and SQLite files only, so it describes what the writer emitted and needs no
    ProtRelay import.
    """
    import sqlite3
    from contextlib import closing

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    tokens = manifest["expected"]["attempts"]
    first = directory / "worker" / tokens[0]

    def load(path):
        return json.loads(Path(path).read_text())

    def result_shape(document):
        row = document["results"][0]
        return {
            "schema_version": document["schema_version"],
            "keys": keys(document),
            "row": keys(row),
            "artifact": keys(
                next(r["artifacts"][0] for r in document["results"] if r["artifacts"])
            ),
        }

    shapes = {
        "shard_request": {
            "schema_version": load(first / "request.json")["schema_version"],
            "keys": keys(load(first / "request.json")),
        },
        "worker_results": result_shape(load(first / "results.json")),
        "member_record": {"keys": keys(load(first / "members" / "ok.json"))},
        "prepared_record": {"keys": keys(load(first / "prepared" / "ok.json"))},
        "checkpoint_return": result_shape(load(directory / "checkpoint" / "return.json")),
    }
    scores = load(directory / "scores" / "scores.json")
    shapes["scores"] = {
        "schema_version": scores["schema_version"],
        "keys": keys(scores),
        "outcome": keys(scores["outcomes"][0]),
    }
    staged = load(directory / "staged" / "manifest.json")
    shapes["staged_manifest"] = {
        "schema_version": staged["schema_version"],
        "keys": keys(staged),
        "member": keys(next(iter(staged["members"].values()))),
    }
    summary = load(directory / "scores" / "observations.json")
    shapes["observation_summary"] = {
        "schema_version": summary["schema_version"],
        "keys": keys(summary),
        "observation": keys(summary["observations"][0]),
    }
    sums = (directory / "checkpoint" / "SHA256SUMS").read_text().splitlines()
    shapes["checkpoint_sums"] = {
        "line": "<sha256>  <relative path>",
        "paths": sorted({line.split("  ", 1)[1].split("/")[0] for line in sums}),
    }
    with closing(sqlite3.connect(directory / "store.sqlite")) as db:
        columns = {
            table: [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
            for table in ("result", "parent", "attempt")
        }
        stored = json.loads(db.execute("SELECT manifest FROM result LIMIT 1").fetchone()[0])
        shapes["store_tables"] = columns
        shapes["store_manifest"] = {
            "schema_version": stored["schema_version"],
            "keys": keys(stored),
        }
    with closing(sqlite3.connect(directory / "coordinator.sqlite")) as db:
        names = [
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        ]
        shapes["coordinator_tables"] = {
            table: [r[1] for r in db.execute(f"PRAGMA table_info({table})")] for table in names
        }
        shapes["coordinator_shard_spec"] = keys(
            json.loads(db.execute("SELECT spec FROM shards").fetchone()[0])
        )
        shapes["coordinator_return_record"] = keys(
            json.loads(db.execute("SELECT record FROM returns LIMIT 1").fetchone()[0])
        )
    return shapes
