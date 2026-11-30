"""CPU/network-only ColabFold MSA preparation with restartable, verified caches.

Protocol: pinned Boltz ``data/msa/mmseqs2.py`` (89548dacc84a22186f061449c4562ddb9a2ebc44),
originally https://github.com/sokrypton/ColabFold/blob/main/colabfold/colabfold.py.
Paired responses are matched by their original server rows.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import io
import json
import os
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def utc_now():
    return datetime.now(UTC).isoformat()


def fsync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_bytes(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + uuid4().hex)
    try:
        with temp.open("xb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        fsync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(path, json.dumps(value, sort_keys=True, allow_nan=False).encode())


class TaskError(RuntimeError):
    """A classified execution failure; scientific rejection belongs in a selection record."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "application",
        retryable: bool = False,
        status: str = "failed",
    ):
        """Store the operational disposition without conflating it with nonbinding."""
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status = status


PROTOCOL_VERSION = "colabfold-ticket-msa-v1"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_A3M_BYTES = 128 * 1024 * 1024
_ENV_A3M = "bfd.mgnify30.metaeuk30.smag30.a3m"


def _a3m_records(text: str) -> list[tuple[str, str]]:
    """Read FASTA records without changing alignment symbols or sequence identities."""
    if "\x00" in text:
        raise ValueError("A3M contains an unexpected query separator")
    records: list[tuple[str, str]] = []
    header: str | None = None
    fragments: list[str] = []
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(fragments)))
            header, fragments = line[1:], []
            if not header.strip():
                raise ValueError("A3M contains an empty sequence identifier")
        else:
            if header is None or not re.fullmatch(r"[A-Za-z.\-]+", line):
                raise ValueError("A3M contains malformed sequence data")
            fragments.append(line)
    if header is not None:
        records.append((header, "".join(fragments)))
    return records


def validate_a3m(text: str, sequence: str) -> str:
    """Require the exact query and an aligned backbone column for every residue."""
    records = _a3m_records(text)
    if not records or records[0][1] != sequence:
        raise ValueError("A3M query does not exactly match the requested sequence")
    for _, aligned in records:
        columns = re.sub(r"[a-z.]", "", aligned)
        if len(columns) != len(sequence):
            raise ValueError("A3M alignment column count differs from the query")
    return "".join(f">{name}\n{aligned}\n" for name, aligned in records)


def _search_identity(params: dict[str, Any]) -> dict[str, Any]:
    settings = {
        "use_env": True,
        "use_filter": True,
        **params.get("search_settings", {}),
    }
    if set(settings) != {"use_env", "use_filter"} or any(
        type(v) is not bool for v in settings.values()
    ):
        raise ValueError("search_settings supports only boolean use_env and use_filter")
    revision = params.get("db_revision")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError(
            "Search requires an explicit db_revision declaration; use unknown if unreported"
        )
    server = params.get("server_url", "https://api.colabfold.com")
    if not isinstance(server, str):
        raise ValueError("server_url must be a URL")
    url = urllib.parse.urlsplit(server)
    if (
        url.scheme not in {"https", "http"}
        or not url.netloc
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "MSA server URL must omit credentials, query parameters and fragments"
        )
    return {
        "server_url": server.rstrip("/"),
        "db_revision": revision,
        "search_settings": settings,
    }


def _check_deadline(context: Any, deadline: float) -> None:
    if context.draining:
        raise TaskError(
            "MSA worker draining; saved ticket can resume",
            kind="interrupted",
            status="interrupted",
        )
    if time.monotonic() >= deadline:
        raise TaskError(
            "MSA stage deadline reached; saved ticket can resume",
            kind="msa_timeout",
            retryable=True,
        )


def _pause(seconds: float, context: Any, deadline: float) -> None:
    until = time.monotonic() + max(0.0, seconds)
    if until > deadline:
        raise TaskError(
            "MSA retry delay exceeds this attempt deadline",
            kind="msa_rate_limit",
            retryable=True,
        )
    while time.monotonic() < until:
        _check_deadline(context, deadline)
        time.sleep(max(0.0, min(0.25, until - time.monotonic())))


@contextmanager
def _file_lock(path: Path, context: Any, deadline: float):
    """Wait interruptibly for a claim, keeping the same lock inode across owners."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        while True:
            _check_deadline(context, deadline)
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                _pause(0.25, context, deadline)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def retry_after_seconds(value: str | None, now: datetime | None = None) -> float | None:
    """Parse Retry-After seconds or an HTTP date without shortening server delays."""
    if value is None:
        return None
    if re.fullmatch(r"\d+", value.strip()):
        return float(value)
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return max(0.0, (date - (now or datetime.now(UTC))).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def _auth_headers(runtime: dict[str, Any], server: str) -> dict[str, str]:
    headers = {"User-Agent": "protrelay-msa/1", "Accept": "application/json"}
    auth = runtime.get("msa_auth", {})
    if not auth:
        return headers
    if not server.startswith("https://"):
        raise ValueError("MSA credentials require HTTPS")
    if set(auth) == {"token_env"}:
        token = os.environ.get(auth["token_env"])
        if not token:
            raise ValueError("MSA authentication environment variable is missing")
        headers["Authorization"] = "Bearer " + token
    elif set(auth) == {"username_env", "password_env"}:
        username, password = (
            os.environ.get(auth[key]) for key in ("username_env", "password_env")
        )
        if not username or not password:
            raise ValueError("MSA authentication environment variable is missing")
        headers["Authorization"] = (
            "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()
        )
    else:
        raise ValueError(
            "msa_auth supports token_env or username_env/password_env only"
        )
    if any("\n" in value or "\r" in value for value in headers.values()):
        raise ValueError("MSA authentication contains invalid header characters")
    return headers


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not forward authentication or protein sequences to a redirected server."""

    def redirect_request(self, _req, _fp, _code, _msg, _headers, _newurl):
        """Require users to configure the final server explicitly."""
        return None


class _ExpiredTicket(TaskError):
    """An explicit server 404/410 permits bounded submission of a replacement job."""


class _Client:
    def __init__(
        self,
        identity: dict[str, Any],
        runtime: dict[str, Any],
        context: Any,
        deadline: float,
        cache: Path,
    ):
        self.server = identity["server_url"]
        self.headers = _auth_headers(runtime, self.server)
        self.runtime, self.context, self.deadline, self.cache = (
            runtime,
            context,
            deadline,
            cache,
        )
        self.endpoint = cache / "endpoints" / fingerprint(self.server)
        self.opener = urllib.request.build_opener(_NoRedirect())
        self.retries = int(runtime.get("msa_http_retries", 3))
        self.timeout = float(runtime.get("msa_http_timeout", 30))
        if not 0 <= self.retries <= 8 or not 0 < self.timeout <= 120:
            raise ValueError(
                "MSA retries must be 0..8 and request timeout 0..120 seconds"
            )

    def _cooldown(self) -> float:
        until = 0.0
        now = time.time_ns()
        for marker in (self.endpoint / "cooldowns").glob("*.json"):
            expires = int(marker.stem)
            if expires <= now:
                marker.unlink(missing_ok=True)
            else:
                until = max(until, expires / 1e9)
        return until

    def _record_delay(self, delay: float) -> None:
        # Independent expiry markers preserve concurrent waits, even during drain.
        expires = time.time_ns() + int(delay * 1e9)
        atomic_json(
            self.endpoint / "cooldowns" / f"{expires}.json",
            {"until_epoch": expires / 1e9},
        )

    def request(
        self,
        endpoint: str,
        form: dict[str, str] | None = None,
        *,
        archive: bool = False,
    ) -> bytes:
        for attempt in range(self.retries + 1):
            _check_deadline(self.context, self.deadline)
            while (remaining := self._cooldown() - time.time()) > 0:
                _pause(remaining, self.context, self.deadline)
            request = urllib.request.Request(
                f"{self.server}/{endpoint}",
                data=urllib.parse.urlencode(form).encode() if form else None,
                headers=self.headers,
            )
            try:
                with self.opener.open(
                    request, timeout=min(self.timeout, self.deadline - time.monotonic())
                ) as response:
                    content = response.read(
                        (MAX_ARCHIVE_BYTES if archive else 1024 * 1024) + 1
                    )
                if len(content) > (MAX_ARCHIVE_BYTES if archive else 1024 * 1024):
                    raise ValueError("MSA response exceeds configured safety limit")
                return content
            except urllib.error.HTTPError as error:
                if error.code in {404, 410}:
                    raise _ExpiredTicket(
                        "MSA ticket is no longer available",
                        kind="msa_expired",
                        retryable=True,
                    ) from None
                if error.code not in {429, 500, 502, 503, 504}:
                    raise TaskError(
                        f"MSA HTTP {error.code}", kind="msa_http", retryable=False
                    ) from None
                delay = retry_after_seconds(error.headers.get("Retry-After"))
                delay = delay if delay is not None else min(60.0, 2.0**attempt)
                # Persist even when this attempt cannot wait, so another worker honors the limit.
                self._record_delay(delay)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                # Never expose transport exception text: it can contain auth/proxy credentials.
                delay = min(60.0, 2.0**attempt)
            if attempt == self.retries:
                raise TaskError(
                    "MSA transport retry limit reached",
                    kind="msa_transport",
                    retryable=True,
                ) from None
            _pause(delay, self.context, self.deadline)
        raise AssertionError("unreachable")

    def json(self, endpoint: str, form: dict[str, str] | None = None) -> dict[str, Any]:
        try:
            value = json.loads(self.request(endpoint, form))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise TaskError(
                "MSA server returned invalid JSON", kind="msa_protocol"
            ) from None
        if not isinstance(value, dict) or not isinstance(value.get("status"), str):
            raise TaskError(
                "MSA server returned an invalid ticket response", kind="msa_protocol"
            )
        return value


def _ticket_status(
    client: _Client, entry: Path, saved: dict[str, Any]
) -> dict[str, Any]:
    ticket = saved["ticket_id"]
    if not isinstance(ticket, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ticket):
        raise ValueError("Saved MSA ticket identifier is invalid")
    try:
        return client.json(f"ticket/{ticket}")
    except _ExpiredTicket:
        atomic_json(entry / "expired_ticket.json", saved)
        (entry / "ticket.json").unlink(missing_ok=True)
        raise


def _single_submission(identity: dict[str, Any]) -> tuple[str, dict[str, str]]:
    settings = identity["search_settings"]
    mode = (
        ("env" if settings["use_env"] else "all")
        if settings["use_filter"]
        else ("env-nofilter" if settings["use_env"] else "nofilter")
    )
    return "ticket/msa", {"q": f">101\n{identity['sequence']}\n", "mode": mode}


def _submit_ticket(
    client: _Client,
    identity: dict[str, Any],
    endpoint: str,
    form: dict[str, str],
    ticket_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result = client.json(endpoint, form)
    for _ in range(client.retries):
        if result["status"] not in {"UNKNOWN", "RATELIMIT"} or result.get("id"):
            break
        _pause(10.0, client.context, client.deadline)
        result = client.json(endpoint, form)
    ticket = result.get("id")
    if not isinstance(ticket, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ticket):
        raise TaskError(
            "MSA submission returned no usable ticket",
            kind="msa_server",
            retryable=True,
        )
    saved = {"identity": identity, "ticket_id": ticket, "submitted_at": utc_now()}
    atomic_json(ticket_path, saved)
    return saved, result


def _search(
    client: _Client, entry: Path, identity: dict[str, Any]
) -> tuple[bytes, str]:
    ticket_path = entry / "ticket.json"
    if identity.get("protocol") == "colabfold-ticket-pair-v1":
        endpoint, form = (
            "ticket/pair",
            {
                "mode": "pair"
                + identity["pairing_strategy"]
                + ("-env" if identity["search_settings"]["use_env"] else ""),
                "q": "".join(
                    f">{i}\n{seq}\n" for i, seq in enumerate(identity["sequences"], 101)
                ),
            },
        )
    else:
        endpoint, form = _single_submission(identity)
    if ticket_path.exists():
        saved = json.loads(ticket_path.read_text(encoding="utf-8"))
        if saved.get("identity") != identity:
            raise ValueError("Saved MSA ticket identity differs from requested search")
        ticket = saved["ticket_id"]
        result = _ticket_status(client, entry, saved)
    else:
        saved, result = _submit_ticket(client, identity, endpoint, form, ticket_path)
        ticket = saved["ticket_id"]
    while result["status"] in {"UNKNOWN", "RUNNING", "PENDING", "RATELIMIT"}:
        _pause(
            float(client.runtime.get("msa_poll_seconds", 10)),
            client.context,
            client.deadline,
        )
        result = _ticket_status(client, entry, saved)
    if result["status"] == "ERROR":
        atomic_json(entry / "failed_ticket.json", {**saved, "status": result["status"]})
        ticket_path.unlink(missing_ok=True)
    if result["status"] != "COMPLETE":
        raise TaskError(
            "MSA server did not complete the saved ticket",
            kind="msa_server",
            retryable=True,
        )
    # Completion is terminal remotely; a failed download can reuse the saved ticket safely.
    return client.request(f"result/download/{ticket}", archive=True), ticket


def _archive_a3m(content: bytes, sequence: str, use_env: bool) -> str:
    required = ["uniref.a3m", *([_ENV_A3M] if use_env else [])]
    outputs: dict[str, str] = {}
    # Only read named regular members into memory; never extract an archive to the filesystem.
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name not in required:
                continue
            if name in outputs or not member.isfile() or member.size > MAX_A3M_BYTES:
                raise ValueError("MSA archive contains an invalid alignment member")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("MSA archive alignment is unreadable")
            value = stream.read(MAX_A3M_BYTES + 1).decode("utf-8")
            # Single-query MMseqs databases can end the record with a NUL separator.
            blocks = [block for block in value.split("\x00") if block.strip()]
            if len(blocks) != 1:
                raise ValueError("MSA archive contains multiple query records")
            outputs[name] = validate_a3m(blocks[0], sequence)
    if set(outputs) != set(required):
        raise ValueError("MSA archive is missing a requested database alignment")
    merged = outputs[required[0]]
    for name in required[1:]:
        lines = outputs[name].splitlines(keepends=True)
        merged += "".join(
            lines[2:]
        )  # Canonical validation rewrites every record to two lines.
    return validate_a3m(merged, sequence)


def _public_endpoint(identity: dict[str, Any]) -> bool:
    host = urllib.parse.urlsplit(identity.get("server_url", "")).hostname or ""
    return host == "colabfold.com" or host.endswith(".colabfold.com")


def concurrency(runtime: dict[str, Any]) -> int:
    """Maximum simultaneous distinct searches in this manifest worker."""
    count = runtime.get("msa_concurrency", 1)
    if type(count) is not int or count < 1:
        raise ValueError("MSA concurrency must be a positive integer")
    return count


def read_pair(content, sequences):
    blocks = {str(i): [] for i in range(101, 101 + len(sequences))}
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        members = [m for m in archive if m.name.removeprefix("./") == "pair.a3m"]
        if (
            len(members) != 1
            or not members[0].isfile()
            or members[0].size > MAX_A3M_BYTES
        ):
            raise ValueError("Expected one regular pair.a3m in the response")
        raw = archive.extractfile(members[0]).read()
    for block in raw.decode().split("\x00"):
        if block.strip():
            entries = _a3m_records(block)
            query = entries[0][0].strip()
            if query not in blocks:
                raise ValueError("Unexpected query in paired archive")
            validate_a3m(block, sequences[int(query) - 101])
            blocks[query].append(entries)
    output = [f">query key=-1\n{seq}\n" for seq in sequences]
    index = []
    if any(not groups for groups in blocks.values()):
        raise ValueError("Paired archive is missing a query block")
    for block_no, group in enumerate(zip(*blocks.values(), strict=True)):
        for row, matched in enumerate(zip(*group, strict=True)):
            if row == 0:
                continue
            present = all(re.search("[A-Z]", s) for _, s in matched)
            key = len(index) + 1
            index.append(
                dict(
                    block=block_no,
                    row=row,
                    headers=[h for h, _ in matched],
                    retained=bool(present),
                )
            )
            if present:
                for n, (_, seq) in enumerate(matched):
                    output[n] += f">server_row_{key} key={key}\n{seq}\n"
    return output, index


def search(identity, runtime, cache, deadline):
    """Resume saved tickets and raw archives before issuing an external query."""
    key = fingerprint(identity)
    entry = cache / "entries" / key
    context = SimpleNamespace(draining=False)
    with _file_lock(entry / ".claim.lock", context, deadline):
        archive = entry / "response.tar.gz"
        if (entry / "archive.json").exists():
            info = json.loads((entry / "archive.json").read_text())
            if info["identity"] != identity or info["sha256"] != file_sha256(archive):
                raise ValueError("MSA search archive identity mismatch")
            data, ticket = archive.read_bytes(), info["ticket_id"]
        else:
            if runtime.get("offline"):
                raise ValueError("Offline MSA search cache miss")
            client = _Client(identity, runtime, context, deadline, cache)

            def download():
                data, ticket = _search(client, entry, identity)
                atomic_bytes(archive, data)
                atomic_json(
                    entry / "archive.json",
                    {
                        "identity": identity,
                        "ticket_id": ticket,
                        "sha256": hashlib.sha256(data).hexdigest(),
                    },
                )
                return data, ticket

            if _public_endpoint(identity):
                with _file_lock(client.endpoint / "active.lock", context, deadline):
                    data, ticket = download()
            else:
                data, ticket = download()
        if identity["protocol"] == "colabfold-ticket-pair-v1":
            alignments, pairs = read_pair(data, identity["sequences"])
        else:
            alignments = [
                _archive_a3m(
                    data, identity["sequence"], identity["search_settings"]["use_env"]
                )
            ]
            pairs = None
        return alignments, dict(
            ticket=ticket,
            identity=identity,
            archive=str(archive),
            sha256=hashlib.sha256(data).hexdigest(),
            pairing=pairs,
        )
