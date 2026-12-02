"""Collect verified worker returns and their lineage across execution attempts."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from protrelay.contracts import Artifact, ToolResult, identity, wire

_STATES = {"complete", "rejected", "failed", "missing"}


def _decode_result(row: dict) -> ToolResult:
    return ToolResult(
        **{**row, "artifacts": tuple(Artifact(**entry) for entry in row["artifacts"])}
    )


def read_worker_results(
    path: Path, *, relocated: Mapping[str, Path] | None = None
) -> tuple[dict, list[ToolResult]]:
    """Read a versioned shard return and verify each declared artifact.

    Relocated files may be supplied by SHA-256 after a verified transport.
    Return the attempt envelope separately from its per-member results.
    """
    document = wire.loads(
        Path(path).read_bytes(), "worker_result", refusal="Unsupported worker result schema"
    )
    return worker_results(document, relocated=relocated)


def worker_results(
    document: Mapping, *, relocated: Mapping[str, Path] | None = None
) -> tuple[dict, list[ToolResult]]:
    """The envelope and verified results of a parsed ``worker_result`` document.

    ``document`` has passed ``wire.loads`` or ``wire.check`` as ``worker_result``. A reader
    that verified the bytes of the file passes the document parsed from those same bytes.
    """
    provenance = {key: document[key] for key in ("shard_id", "protocol_id", "task_id", "attempt")}
    results = []
    members = set()
    for row in document["results"]:
        result = _decode_result(row)
        if result.member_id in members or result.state not in _STATES:
            raise ValueError("Invalid or duplicate member in worker return")
        members.add(result.member_id)
        files = []
        for artifact in result.artifacts:
            path_hint = (relocated or {}).get(artifact.sha256, artifact.path)
            local = Artifact(artifact.role, str(path_hint), artifact.sha256)
            local.verify()
            files.append(local)
        results.append(
            ToolResult(result.member_id, result.tool, result.state, tuple(files), result.metadata)
        )
    return provenance, results


class ResultStore:
    """SQLite-backed collection keyed by member and effective protocol.

    Each import commits attempts, current result, and parent edges together.
    Conflicting terminal results require a new scientific identity. A late
    failed attempt cannot replace a terminal result.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS result (
                    id TEXT PRIMARY KEY, state TEXT NOT NULL, content TEXT NOT NULL,
                    manifest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS parent (
                    id TEXT NOT NULL REFERENCES result(id), parent_id TEXT NOT NULL,
                    PRIMARY KEY (id, parent_id));
                CREATE TABLE IF NOT EXISTS attempt (
                    id TEXT NOT NULL REFERENCES result(id), attempt_id TEXT NOT NULL,
                    content TEXT NOT NULL, manifest TEXT NOT NULL, PRIMARY KEY (id, attempt_id));
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def ingest(
        self,
        result: ToolResult,
        *,
        protocol: Mapping,
        parent_ids: Iterable[str] = (),
        sequence_id: str | None = None,
        prediction_id: str | None = None,
        attempt_id: str,
    ) -> str:
        """Publish one member after all declared outputs have passed digest verification."""
        if result.state not in _STATES or not all(
            (result.member_id, result.tool, attempt_id, protocol)
        ):
            raise ValueError("Expected member, tool, state, protocol and attempt identity")
        parents = set(parent_ids)
        if any(not isinstance(parent, str) or not parent for parent in parents):
            raise ValueError("Invalid parent identity")
        for asset in result.artifacts:
            asset.verify()
        key = {
            "member_id": result.member_id,
            "tool": result.tool,
            "protocol": dict(protocol),
            "sequence_id": sequence_id,
            "prediction_id": prediction_id,
        }
        result_id = identity(key)
        manifest = {
            "schema_version": 1,
            **key,
            "state": result.state,
            "artifacts": [asdict(asset) for asset in result.artifacts],
            "metadata": result.metadata,
            "attempt_id": attempt_id,
        }
        encoded = json.dumps(manifest, allow_nan=False, sort_keys=True)
        # Paths and execution diagnostics can differ on a second host.
        scientific_metadata = {k: v for k, v in result.metadata.items() if k != "execution"}
        content = identity(
            [
                result.state,
                sorted((a.role, a.sha256) for a in result.artifacts),
                scientific_metadata,
            ]
        )
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT state,content FROM result WHERE id=?", (result_id,)
            ).fetchone()
            old_attempt = db.execute(
                "SELECT content FROM attempt WHERE id=? AND attempt_id=?", (result_id, attempt_id)
            ).fetchone()
            if old_attempt and old_attempt[0] != content:
                raise ValueError("Conflicting evidence for a recorded member attempt")
            terminal = {"complete", "rejected"}
            if (
                previous
                and previous[0] in terminal
                and result.state in terminal
                and previous[1] != content
            ):
                raise ValueError("Conflicting terminal results for the same scientific identity")
            if previous is None or previous[0] not in terminal or previous[1] == content:
                db.execute(
                    """
                    INSERT INTO result VALUES (?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET
                        state=excluded.state, content=excluded.content, manifest=excluded.manifest
                """,
                    (result_id, result.state, content, encoded),
                )
            db.execute(
                "INSERT OR IGNORE INTO attempt VALUES (?,?,?,?)",
                (result_id, attempt_id, content, encoded),
            )
            db.executemany(
                "INSERT OR IGNORE INTO parent VALUES (?,?)",
                ((result_id, parent) for parent in parents),
            )
        return result_id

    def manifest(self, result_id: str) -> dict:
        """Read the current native files, provenance, attempts and parent links."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            row = db.execute("SELECT manifest FROM result WHERE id=?", (result_id,)).fetchone()
            if row is None:
                raise KeyError(result_id)
            manifest = wire.loads(row[0], "result_manifest")
            manifest["parent_ids"] = [
                r[0]
                for r in db.execute(
                    "SELECT parent_id FROM parent WHERE id=? ORDER BY parent_id", (result_id,)
                )
            ]
            manifest["attempts"] = [
                wire.loads(r[0], "result_manifest")
                for r in db.execute(
                    "SELECT manifest FROM attempt WHERE id=? ORDER BY attempt_id", (result_id,)
                )
            ]
        return manifest

    def view(self, result_id: str) -> dict:
        """The stored manifest in its explicit form, computed when it is read.

        The result carries ``kind`` and ``schema_version`` whether or not the stored row has a
        tag, and a ``wire`` member that reports the stored form. Nothing is written back, so
        the rows of a database written with the legacy writer, the content digests and the conflict
        rules stay as they are.
        """
        manifest = self.manifest(result_id)
        stored = wire.check(manifest, "result_manifest")
        return wire.tag(manifest, "result_manifest") | {
            "wire": {
                "kind": stored.kind,
                "version": stored.version,
                "stored_tagged": stored.tagged,
            }
        }
