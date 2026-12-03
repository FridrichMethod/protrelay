"""Durable shard ownership and placement across independent execution sites."""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from protrelay.contracts import Assignment, Observation, identity, wire
from protrelay.contracts.attempts import AttemptRecord, lifecycle_after

from .backends import batch_status, collector, require_backend
from .protocol import LEGACY, VALIDATED
from .worker import members_of, read_result, task_identity


@dataclass(frozen=True)
class Resource:
    """Observed available slots and installed protocols with per-submission cost bounds."""

    site: str
    bindings: dict[str, dict]
    protocols: frozenset[str]
    slots: int
    max_size: int
    window_seconds: float = 3600
    setup_seconds: float = 0
    transfer_seconds: float = 0
    queue_seconds: float = 0
    rates: dict[str, float] = field(default_factory=dict)
    billed: bool = False
    core_hours_per_attempt: float = 0
    gpu_hours_per_attempt: float = 0

    def __post_init__(self):
        if self.slots < 0 or self.max_size < 1 or not self.site:
            raise ValueError("Invalid capacity snapshot")
        timings = (
            self.window_seconds,
            self.setup_seconds,
            self.transfer_seconds,
            self.queue_seconds,
            self.core_hours_per_attempt,
            self.gpu_hours_per_attempt,
            *self.rates.values(),
        )
        if not all(math.isfinite(v) and v >= 0 for v in timings):
            raise ValueError("Resource estimates must be finite and nonnegative")
        if self.billed and self.core_hours_per_attempt <= 0:
            raise ValueError(
                "Billed allocations need a conservative core-hour estimate"
            )

    def accepts(self, shard: dict, queued: dict[str, int]):
        p = identity(shard["protocol"])
        requirements = shard["requirements"]
        if (
            shard["tool"] not in self.bindings
            or p not in self.protocols
            or self.site not in requirements["stageable_sites"]
            or requirements.get("requires_site", self.site) != self.site
            or requirements["size"] > self.max_size
        ):
            return False
        if p in self.rates:
            available = (
                self.window_seconds
                - self.queue_seconds
                - self.setup_seconds
                - self.transfer_seconds
            )
            # Admit one finite unit to refresh a stale rate estimate when a slot is idle.
            limit = max(
                len(shard["members"]), math.floor(max(0, available) * self.rates[p])
            )
            return queued.get(p, 0) + len(shard["members"]) <= limit
        return True


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS shards (
    shard_id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE, spec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS members (
    member TEXT PRIMARY KEY, shard_id TEXT NOT NULL REFERENCES shards(shard_id));
CREATE TABLE IF NOT EXISTS attempts (
    token TEXT PRIMARY KEY, shard_id TEXT NOT NULL REFERENCES shards(shard_id),
    site TEXT NOT NULL, binding TEXT NOT NULL, admit TEXT NOT NULL,
    state TEXT NOT NULL, active INTEGER NOT NULL, job_id TEXT, next TEXT,
    check_at REAL NOT NULL DEFAULT 0, restartable INTEGER NOT NULL DEFAULT 1,
    provenance TEXT NOT NULL DEFAULT '{}', core_hours REAL NOT NULL, gpu_hours REAL NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS active_owner ON attempts(shard_id) WHERE active = 1;
CREATE TABLE IF NOT EXISTS returns (
    token TEXT NOT NULL REFERENCES attempts(token), member TEXT NOT NULL,
    record TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(token, member));
CREATE TABLE IF NOT EXISTS accepted (
    shard_id TEXT NOT NULL REFERENCES shards(shard_id), member TEXT NOT NULL,
    token TEXT NOT NULL REFERENCES attempts(token), PRIMARY KEY(shard_id, member));
CREATE TABLE IF NOT EXISTS budgets (
    site TEXT PRIMARY KEY, core_hours REAL NOT NULL, gpu_hours REAL NOT NULL);
"""


class Coordinator:
    """One SQLite file on the coordinator host is the authoritative ownership ledger."""

    def __init__(self, database: Path, *, profile: str = LEGACY):
        """Open or create the ledger.

        ``profile="validated"`` enforces the backend protocol: every backend must provide
        callable ``submit`` and ``status`` and must return ``Observation`` instances,
        ``status_many`` must return a mapping of them and ``collect`` a dict. The default
        keeps duck-typed backends and observations.
        """
        if profile not in (LEGACY, VALIDATED):
            raise ValueError(f"Unknown execution profile: {profile}")
        self.profile = profile
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _transaction(self):
        conn = sqlite3.connect(self.database, isolation_level=None, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def register(self, shard: dict):
        """Freeze the scientific request, including its native replay unit and protocol."""
        members = members_of(shard)
        key = task_identity(shard)
        spec = _json(shard)
        if set(shard) & {"admit", "attempt", "binding"}:
            raise ValueError("Registration cannot preassign an attempt or binding")
        req = shard["requirements"]
        if (
            not req["stageable_sites"]
            or type(req["size"]) is not int
            or req["size"] < 1
        ):
            raise ValueError("Declare stageable sites and a positive native input size")
        if (
            type(shard.get("max_attempts", 2)) is not int
            or shard.get("max_attempts", 2) < 1
        ):
            raise ValueError("Invalid attempt bound")
        with self._transaction() as conn:
            previous = conn.execute(
                "SELECT spec FROM shards WHERE shard_id=?", (shard["shard_id"],)
            ).fetchone()
            if previous:
                if previous["spec"] != spec:
                    raise ValueError("Registered shard changed")
                return
            conn.execute(
                "INSERT INTO shards VALUES (?,?,?)", (shard["shard_id"], key, spec)
            )
            conn.executemany(
                "INSERT INTO members VALUES (?,?)",
                [(m, shard["shard_id"]) for m in members],
            )

    def authorize(self, site, *, core_hours, gpu_hours):
        """Set aggregate authorized bounds in site accounting units."""
        if not all(math.isfinite(v) and v >= 0 for v in (core_hours, gpu_hours)):
            raise ValueError("Invalid billing authorization")
        with self._transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO budgets VALUES (?,?,?)",
                (site, core_hours, gpu_hours),
            )

    @staticmethod
    def _assignment(conn, token):
        row = conn.execute(
            """SELECT a.*, s.task_id, s.spec FROM attempts a JOIN shards s
                              ON a.shard_id=s.shard_id WHERE a.token=?""",
            (token,),
        ).fetchone()
        if row is None:
            raise KeyError(token)
        shard = wire.parse(row["spec"], "shard") | {"binding": wire.parse(row["binding"], "binding")}
        return Assignment(
            token,
            row["site"],
            row["shard_id"],
            row["task_id"],
            shard,
            tuple(wire.parse(row["admit"], "admit")),
            row["job_id"],
            wire.parse(row["next"], "next"),
            row["check_at"],
            wire.parse(row["provenance"], "provenance"),
        )

    def assignment(self, token):
        with self._transaction() as conn:
            return self._assignment(conn, token)

    @staticmethod
    def _record(conn, token) -> AttemptRecord:
        row = conn.execute(
            """SELECT token,shard_id,site,state,active,restartable,job_id,check_at
            FROM attempts WHERE token=?""",
            (token,),
        ).fetchone()
        if row is None:
            raise KeyError(token)
        return AttemptRecord(
            row["token"],
            row["shard_id"],
            row["site"],
            row["state"],
            bool(row["active"]),
            bool(row["restartable"]),
            row["job_id"],
            row["check_at"],
        )

    def attempt(self, token) -> AttemptRecord:
        """The persisted lifecycle of one attempt, as distinct from its latest observation."""
        with self._transaction() as conn:
            return self._record(conn, token)

    def attempts(self, shard_id) -> list[AttemptRecord]:
        """Every attempt of a shard in creation order."""
        with self._transaction() as conn:
            return [
                self._record(conn, r["token"])
                for r in conn.execute(
                    "SELECT token FROM attempts WHERE shard_id=? ORDER BY rowid", (shard_id,)
                )
            ]

    def active(self):
        with self._transaction() as conn:
            return [
                self._assignment(conn, r["token"])
                for r in conn.execute(
                    "SELECT token FROM attempts WHERE active=1 ORDER BY rowid"
                )
            ]

    def reserve(self, resources: list[Resource]) -> list[Assignment]:
        """Atomically reserve disjoint units, round robin across eligible resources."""
        if len(set(r.site for r in resources)) != len(resources):
            raise ValueError("Expected one capacity snapshot per site")
        assignments = []
        with self._transaction() as conn:
            slots, queued, budget = {}, {}, {}
            for r in resources:
                n, core, gpu = conn.execute(
                    """SELECT COALESCE(SUM(active),0),
                    COALESCE(SUM(core_hours),0), COALESCE(SUM(gpu_hours),0)
                    FROM attempts WHERE site=? AND state != 'not_submitted'""",
                    (r.site,),
                ).fetchone()
                slots[r.site] = max(0, r.slots - n)
                queued[r.site] = {}
                limits = conn.execute(
                    "SELECT core_hours,gpu_hours FROM budgets WHERE site=?", (r.site,)
                ).fetchone()
                budget[r.site] = (
                    [limits[0] - core, limits[1] - gpu] if limits else [0, 0]
                )
            ready = list(
                conn.execute("""SELECT s.*, COUNT(a.token) AS attempts
                FROM shards s LEFT JOIN attempts a ON a.shard_id=s.shard_id
                GROUP BY s.shard_id HAVING COALESCE(SUM(a.active),0)=0 ORDER BY s.rowid""")
            )
            running = True
            while running:
                running = False
                for r in resources:
                    core, gpu = budget[r.site]
                    if slots[r.site] == 0 or (
                        r.billed
                        and (
                            core < r.core_hours_per_attempt
                            or gpu < r.gpu_hours_per_attempt
                        )
                    ):
                        continue
                    for row in ready:
                        shard = wire.parse(row["spec"], "shard")
                        if row["attempts"] >= shard.get(
                            "max_attempts", 2
                        ) or not r.accepts(shard, queued[r.site]):
                            continue
                        accepted = {
                            m[0]
                            for m in conn.execute(
                                "SELECT member FROM accepted WHERE shard_id=?",
                                (row["shard_id"],),
                            )
                        }
                        admit = [m for m in members_of(shard) if m not in accepted]
                        if not admit:
                            continue
                        token = uuid.uuid4().hex
                        conn.execute(
                            """INSERT INTO attempts(token,shard_id,site,binding,admit,state,active,next,core_hours,gpu_hours)
                            VALUES (?,?,?,?,?,'intent',1,'null',?,?)""",
                            (
                                token,
                                row["shard_id"],
                                r.site,
                                _json(r.bindings[shard["tool"]]),
                                _json(admit),
                                r.core_hours_per_attempt,
                                r.gpu_hours_per_attempt,
                            ),
                        )
                        reserved = {
                            "billed": r.billed,
                            "core_hours": r.core_hours_per_attempt,
                            "gpu_hours": r.gpu_hours_per_attempt,
                        }
                        conn.execute(
                            "UPDATE attempts SET provenance=?,check_at=? WHERE token=?",
                            (
                                _json({"reserved_cost": reserved}),
                                time.time() + 60,
                                token,
                            ),
                        )
                        assignments.append(self._assignment(conn, token))
                        slots[r.site] -= 1
                        budget[r.site] = [
                            core - r.core_hours_per_attempt,
                            gpu - r.gpu_hours_per_attempt,
                        ]
                        p = identity(shard["protocol"])
                        queued[r.site][p] = queued[r.site].get(p, 0) + len(
                            shard["members"]
                        )
                        ready.remove(row)
                        running = True
                        break
        return assignments

    def observe(self, token: str, observed: Observation):
        """Uncertain and restartable states retain the existing owner."""
        state, active = lifecycle_after(observed)
        if not math.isfinite(observed.check_after) or observed.check_after < 0:
            raise ValueError("Invalid check interval")
        with self._transaction() as conn:
            previous = self._assignment(conn, token)
            stored, owned, restartable = conn.execute(
                "SELECT state,active,restartable FROM attempts WHERE token=?", (token,)
            ).fetchone()
            if not owned or (stored == "terminal" and not restartable):
                return
            if previous.job_id and (
                observed.job_id not in (None, previous.job_id)
                or observed.state == "not_submitted"
            ):
                raise ValueError("Contradictory submission identity or disposition")
            if observed.state == "not_submitted" and observed.restartable:
                raise ValueError(
                    "A negative submission disposition needs definitive evidence"
                )
            next_args = previous.next if observed.next is None else observed.next
            conn.execute(
                """UPDATE attempts SET state=?, active=?,job_id=?,next=?,check_at=?,restartable=?,provenance=?
                WHERE token=?""",
                (
                    state,
                    int(active),
                    observed.job_id or previous.job_id,
                    _json(next_args),
                    time.time() + observed.check_after,
                    int(observed.restartable),
                    _json(previous.provenance | observed.provenance),
                    token,
                ),
            )

    def _enforce(self, backends):
        """Reject a backend that breaks the protocol when the validated profile is on."""
        if self.profile == VALIDATED:
            for site, backend in backends.items():
                require_backend(site, backend)

    def _observation(self, observed):
        if self.profile == VALIDATED and not isinstance(observed, Observation):
            raise ValueError("A backend must return an Observation")
        return observed

    def _call(self, assignments, backends, method):
        def invoke(a):
            try:
                observed = self._observation(getattr(backends[a.site], method)(a))
            except (
                ValueError,
                OSError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as exc:
                # A caller or transport failure cannot establish the fate of a submitted job.
                observed = Observation(
                    "unknown", check_after=60, provenance={"error": str(exc)}
                )
            self.observe(a.token, observed)

        if assignments:
            with ThreadPoolExecutor(max_workers=min(32, len(assignments))) as pool:
                list(pool.map(invoke, assignments))

    def dispatch(self, resources, backends):
        if any(r.site not in backends for r in resources):
            raise ValueError("A configured resource has no submission backend")
        self._enforce(backends)
        assignments = self.reserve(resources)
        self._call(assignments, backends, "submit")
        return assignments

    def reconcile(self, backends):
        """Probe due intents by their durable token, including an unanswered submission."""
        self._enforce(backends)
        by_site = {}
        now = time.time()
        with self._transaction() as conn:
            tokens = list(
                conn.execute(
                    """SELECT token FROM attempts WHERE active=1 AND check_at<=?
                   AND (state!='terminal' OR restartable=1) ORDER BY rowid""",
                    (now,),
                )
            )
            for row in tokens:
                assignment = self._assignment(conn, row["token"])
                if assignment.site in backends:
                    by_site.setdefault(assignment.site, []).append(assignment)
                    conn.execute(
                        "UPDATE attempts SET check_at=? WHERE token=?",
                        (now + 60, assignment.token),
                    )

        def probe(group):
            site, assignments = group
            batch = batch_status(backends[site])
            if batch is None:
                self._call(assignments, backends, "status")
                return
            try:
                observations = batch(assignments)
                if set(observations) != {a.token for a in assignments}:
                    raise ValueError("Incomplete batch status identity")
                for observed in observations.values():
                    self._observation(observed)
            except (
                ValueError,
                OSError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as exc:
                observations = {
                    a.token: Observation(
                        "unknown", check_after=60, provenance={"error": str(exc)}
                    )
                    for a in assignments
                }
            for token, observed in observations.items():
                self.observe(token, observed)

        if by_site:
            with ThreadPoolExecutor(max_workers=min(32, len(by_site))) as pool:
                list(pool.map(probe, by_site.items()))

    def advance(self, resources, backends, *, collectors=None):
        """Run one bounded reconciliation, return, and refill pass."""
        self.reconcile(backends)
        with self._transaction() as conn:
            terminal = [
                self._assignment(conn, r["token"])
                for r in conn.execute(
                    "SELECT token FROM attempts WHERE active=1 AND state='terminal' AND restartable=0"
                )
            ]
        transfer_errors = {}
        for a in terminal:
            collect = (collectors or {}).get(a.site) or collector(backends.get(a.site))
            if collect is not None:
                try:
                    envelope = collect(a)
                    if not isinstance(envelope, dict if self.profile == VALIDATED else Mapping):
                        raise ValueError("A collector must return a return envelope")
                    self.accept_return(a.token, dict(envelope), reconciled=True)
                except (KeyError, TypeError) as exc:
                    # A return envelope or member row missing a field or carrying an unknown one.
                    transfer_errors[a.token] = f"Malformed return envelope: {exc!r}"
                except (
                    ValueError,
                    OSError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as exc:
                    transfer_errors[a.token] = str(exc)
        return self.dispatch(resources, backends), transfer_errors

    def accept_return(self, token: str, envelope: dict, *, reconciled: bool = False):
        """Verify returns, then release a terminal owner only after complete reconciliation."""
        wire.check(envelope, "worker_result", refusal="Unknown result manifest schema")
        # All files must have arrived on the receiving filesystem before admission.
        results = [read_result(row) for row in envelope["results"]]
        ids = [r.member_id for r in results]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate member within a return")
        with self._transaction() as conn:
            a = self._assignment(conn, token)
            if (a.token, a.shard_id, a.task_id, identity(a.shard["protocol"])) != tuple(
                envelope[k] for k in ("attempt", "shard_id", "task_id", "protocol_id")
            ):
                raise ValueError(
                    "Return belongs to a different attempt, shard or scientific protocol"
                )
            state, restartable, active = conn.execute(
                "SELECT state,restartable,active FROM attempts WHERE token=?", (token,)
            ).fetchone()
            if reconciled and (state != "terminal" or restartable):
                raise ValueError("The current owner may still run")
            for result, row in zip(results, envelope["results"], strict=True):
                if result.member_id not in a.admit or result.tool != a.shard["tool"]:
                    raise ValueError("Unexpected tool or member")
                normalized = row | {
                    "artifacts": [
                        {"role": art.role, "sha256": art.sha256}
                        for art in result.artifacts
                    ]
                }
                digest = identity(normalized)
                old = conn.execute(
                    "SELECT digest FROM returns WHERE token=? AND member=?",
                    (token, result.member_id),
                ).fetchone()
                if old:
                    if old["digest"] != digest:
                        raise ValueError("Contradictory member return")
                    continue
                if not active:
                    raise ValueError("A reconciled attempt cannot acquire new returns")
                conn.execute(
                    "INSERT INTO returns VALUES (?,?,?,?)",
                    (token, result.member_id, _json(row), digest),
                )
                if result.state in ("complete", "rejected"):
                    conn.execute(
                        "INSERT INTO accepted VALUES (?,?,?)",
                        (a.shard_id, result.member_id, token),
                    )
            if reconciled:
                conn.execute("UPDATE attempts SET active=0 WHERE token=?", (token,))

    def results(self, shard_id):
        """Every returned disposition, including failed attempts, in admission order."""
        with self._transaction() as conn:
            return [
                wire.parse(r[0], "tool_result")
                for r in conn.execute(
                    """SELECT r.record FROM returns r
                    JOIN attempts a ON r.token=a.token WHERE a.shard_id=? ORDER BY r.rowid""",
                    (shard_id,),
                )
            ]

    def population(self, shard_id):
        """Return slot counts and unique admitted members independently of attempts."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT spec FROM shards WHERE shard_id=?", (shard_id,)
            ).fetchone()
            if row is None:
                raise KeyError(shard_id)
            members = members_of(wire.parse(row["spec"], "shard"))
            accepted = dict(
                conn.execute(
                    """SELECT a.member,r.record FROM accepted a JOIN returns r
                   ON a.member=r.member AND a.token=r.token WHERE a.shard_id=?""",
                    (shard_id,),
                )
            )
            return {
                "total": len(members),
                "accepted": [
                    wire.parse(accepted[m], "tool_result") for m in members if m in accepted
                ],
                "outstanding": [m for m in members if m not in accepted],
            }
