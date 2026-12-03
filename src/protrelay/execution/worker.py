"""Finite native shards with per-member receipts and deterministic replay."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, WireError, identity, wire
from .alignment import check_aligned, check_observation
from .checkpoints import checkpoint_return
from .protocol import (
    VALIDATED,
    bind_shard,
    check_binding,
    check_bound_spec,
    check_invocation,
    check_observed,
    check_source_revision,
    execution_mode,
    portable,
    validated_identity,
)


class PublicationError(Exception):
    """A verified native return could not be durably published."""


def write_json(path: Path, value) -> None:
    """Atomically publish an fsynced JSON document on the destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        pending.unlink(missing_ok=True)


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value
    ):
        raise ValueError("Invalid ID for local storage")
    return value


def members_of(shard: dict) -> list[str]:
    wire.check(shard, "shard", refusal="Unsupported shard schema")
    identifier(shard["shard_id"])
    ids = [identifier(entry["member_id"]) for entry in shard["members"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("A finite shard needs distinct ordered members")
    if not isinstance(shard["protocol"], dict) or not shard["protocol"].get("dtype"):
        raise ValueError("Protocol requires the effective dtype")
    if shard["tool"] == "rfd4" and (len(ids) > 1 or "unit_spec" in shard):
        unit = shard.get("unit_spec", {})
        if (
            [entry["member_id"] for entry in unit.get("members", [])] != ids
            or type(unit.get("seed")) is not int
            or type(unit.get("batch_size")) is not int
            or unit["batch_size"] <= 0
        ):
            raise ValueError(
                "RFD4 replay requires seed, ordered members and the frozen native width"
            )
    return ids


def task_identity(shard: dict) -> str:
    members_of(shard)
    if execution_mode(shard) == VALIDATED:
        return validated_identity(shard)
    inputs = [
        {"role": item["role"], "sha256": item["sha256"]}
        for item in shard.get("inputs", [])
    ]
    roles = [item["role"] for item in inputs]
    if len(set(roles)) != len(roles):
        raise ValueError("Duplicate input artifact roles")
    locators = {str(item["path"]): item["role"] for item in shard.get("inputs", [])}
    members = portable(shard["members"], locators, roles)
    unit = portable(shard.get("unit_spec"), locators, roles)
    return identity(
        {
            "tool": shard["tool"],
            "protocol": shard["protocol"],
            "members": members,
            "unit": unit,
            "inputs": sorted(inputs, key=lambda x: x["role"]),
        }
    )


def _member_record(path: Path) -> dict:
    """The member receipt at ``path``, parsed strictly as a ``tool_result`` row."""
    return wire.loads(path.read_text(), "tool_result")


def read_result(row: dict) -> ToolResult:
    wire.check(row, "tool_result")
    result = ToolResult(
        **(row | {"artifacts": tuple(Artifact(**a) for a in row["artifacts"])})
    )
    if result.state not in {"complete", "failed", "rejected", "missing"}:
        raise ValueError("Unknown native disposition")
    for artifact in result.artifacts:
        artifact.verify()
    return result


def _resolve(value, inputs):
    if isinstance(value, dict):
        if value.keys() == {"$artifact"}:
            return inputs[value["$artifact"]]
        return {k: _resolve(v, inputs) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, inputs) for v in value]
    return value


def _prepare(module, spec, inputs, binding, workdir, protocol, *, validated_tool=None):
    if validated_tool is not None:
        check_bound_spec(validated_tool, spec, inputs)
    spec = _resolve(spec, inputs)
    native = dict(binding.get("native", {}))
    if binding.get("assets") and isinstance(native.get("assets"), dict):
        # Verify once, before any member is prepared, that record-form assets match the
        # registered inventory. The launcher presents the records; the request keeps locators.
        from protrelay.runtime import Binding

        try:
            installation = Binding.parse(binding)
        except TypeError:
            # A structurally partial binding (no kind or entrypoint) is not an installation;
            # the launcher stays its authority. A complete binding that is invalid (a relative
            # locator, say) is refused here.
            installation = None
        if installation is not None:
            installation.asset_records()
    if binding.get("assets"):
        native["assets"] = binding["assets"]
    if receipt := binding.get("source", {}).get("asset_receipt"):
        native["asset_identity"] = receipt
    supplied = spec.get("runtime", {})
    if any(supplied[k] != native[k] for k in native.keys() & supplied.keys()):
        raise ValueError(
            "Adapter runtime option conflicts with the bound native installation"
        )
    prepared = spec | {"runtime": native | supplied}
    inv = module.prepare(prepared, workdir)
    check_invocation(inv, protocol, binding)
    if validated_tool is not None:
        check_aligned(validated_tool, prepared, protocol, binding, inv)
    return inv


def _failure(tool, member, exc):
    return ToolResult(
        member, tool, "failed", metadata={"error": str(exc), "kind": type(exc).__name__}
    )


def _collected(
    module, inv, member, run, tool, protocol, *, partial=False, validated_tool=None, policy=None
):
    try:
        result = module.collect(inv, member)
        check_observed(result, run, protocol)
        if validated_tool is not None:
            check_observation(validated_tool, result, run, protocol)
        if result.member_id != member or result.tool != inv.tool:
            raise ValueError("Adapter returned another tool or member")
        if (
            run.returncode
            and result.state != "rejected"
            and not (partial and result.state == "complete")
        ):
            result = _failure(
                tool,
                member,
                RuntimeError(f"native exit {run.returncode}: {run.stderr[-2000:]}"),
            )
        for artifact in result.artifacts:
            artifact.verify()
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        result = _failure(tool, member, exc)
    # The source policy report of a validated run lives in the execution provenance, which no
    # content digest covers; a legacy run records none.
    execution = run.provenance if policy is None else {**run.provenance, "policy": policy}
    return ToolResult(
        member,
        tool,
        result.state,
        result.artifacts,
        result.metadata | {"execution": execution, "returncode": run.returncode},
    )


def read_shard(path: Path) -> dict:
    """The frozen worker document at ``path``, read with the strict wire loader.

    Bytes that are no UTF-8 text, text that is not JSON and a document that is no shard are a
    located ``WireError`` of kind ``shard``; a file that cannot be opened is the ``OSError``.
    """
    try:
        text = Path(path).read_text()
    except UnicodeDecodeError as error:
        raise WireError(
            "shard", None, "<document>", f"not JSON: undecodable bytes ({error.reason})"
        ) from None
    return wire.loads(text, "shard", refusal="Unsupported shard schema")


def run_worker(path: Path) -> dict:
    """Run a frozen worker document locally or inside its allocation."""
    path = Path(path)
    return run_shard(read_shard(path), path.parent)


def run_shard(shard: dict, directory: Path) -> dict:
    """Run the shard read by ``read_shard``; ``directory`` holds the document and its lifecycle."""
    if not shard.get("local_lifecycle"):
        return _run(shard)
    from .local import process_identity

    lifecycle = Path(directory) / "worker.json"
    started = {"attempt": shard["attempt"], **process_identity(os.getpid())}
    write_json(lifecycle, started | {"state": "running"})
    try:
        result = _run(shard)
    except BlockingIOError:
        # Another live worker has the attempt lock.
        raise
    except Exception as exc:
        write_json(lifecycle, started | {"state": "terminal", "error": str(exc)})
        raise
    write_json(lifecycle, started | {"state": "terminal"})
    return result


def _run(shard):
    from protrelay.runtime import launch, run_resident
    from protrelay.runtime.policy import VALIDATED as PROFILE
    from protrelay.runtime.policy import check_policy
    from protrelay.tools import adapter

    task_id = task_identity(shard)
    members = members_of(shard)
    # A validated shard prepares the canonical, bound specifications its identity covers.
    bound = bind_shard(shard)[:2] if execution_mode(shard) == VALIDATED else None
    validated = shard["tool"] if bound else None
    attempt = identifier(shard["attempt"])
    admit = shard.get("admit", members)
    if not admit or len(set(admit)) != len(admit) or not set(admit) <= set(members):
        raise ValueError("Invalid admission subset")
    timeout = shard["timeout"]
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a finite positive timeout")
    root = Path(shard["output_dir"])
    if not root.is_absolute():
        raise ValueError("An absolute output directory is required")
    directory = root / attempt
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for item in shard.get("inputs", []):
        artifact = Artifact(**item)
        if artifact.role in inputs:
            raise ValueError("Duplicate input artifact role")
        inputs[artifact.role] = str(artifact.verify().resolve())
    meta = wire.follow(
        shard,
        {
            "schema_version": 1,
            "shard_id": shard["shard_id"],
            "attempt": attempt,
            "protocol_id": identity(shard["protocol"]),
            "task_id": task_id,
        },
        "worker_result",
    )
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = directory / "request.json"
        if (
            frozen.exists()
            and wire.loads(frozen.read_text(), "shard", refusal="Unsupported shard schema") != shard
        ):
            raise ValueError("Attempt token reused with changed request")
        write_json(frozen, shard)
        records = directory / "members"
        records.mkdir(exist_ok=True)
        rows = {}
        for member in admit:
            record = records / f"{member}.json"
            if record.exists():
                rows[member] = asdict(read_result(_member_record(record)))
        module = adapter(shard["tool"])
        binding = shard["binding"]
        check_binding(binding, shard["protocol"], deployed=True)
        check_source_revision(shard["tool"], binding, getattr(module, "ADAPTER_API", None))
        policy = check_policy(shard["tool"], binding, PROFILE) if validated else None
        journal = directory / "prepared"

        def checkpoint():
            if config := shard.get("return_checkpoint"):
                try:
                    checkpoint_return(meta | {"results": list(rows.values())}, config)
                except (OSError, ValueError, KeyError) as exc:
                    raise PublicationError("Cannot publish return checkpoint") from exc

        def remember(member, inv):
            write_json(journal / f"{member}.json", asdict(inv))

        checkpoint()

        def publish(result):
            row = asdict(result)
            write_json(records / f"{result.member_id}.json", row)
            rows[result.member_id] = row
            checkpoint()

        if journal.exists() and any(m not in rows for m in admit):
            for recovered in partial_return(directory)["results"]:
                if recovered["member_id"] not in rows and recovered["state"] in (
                    "complete",
                    "rejected",
                ):
                    publish(read_result(recovered))
        missing = [m for m in admit if m not in rows]
        native = (
            Path(tempfile.mkdtemp(prefix="native-", dir=directory))
            if missing
            else directory
        )
        errors = (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            subprocess.SubprocessError,
        )
        if missing and "unit_spec" in shard:
            try:
                inv = _prepare(
                    module,
                    bound[1] if bound else shard["unit_spec"],
                    inputs,
                    binding,
                    native,
                    shard["protocol"],
                    validated_tool=validated,
                )
                for member in missing:
                    remember(member, inv)
                run = launch(binding, inv, timeout=timeout)
                for member in missing:
                    publish(
                        _collected(
                            module,
                            inv,
                            member,
                            run,
                            shard["tool"],
                            shard["protocol"],
                            partial=True,
                            validated_tool=validated,
                            policy=policy,
                        )
                    )
            except errors as exc:
                for member in missing:
                    if member not in rows:
                        publish(_failure(shard["tool"], member, exc))
        elif missing:
            prepared = []
            for index, entry in enumerate(shard["members"]):
                member = entry["member_id"]
                if member in missing:
                    try:
                        workdir = native / member
                        workdir.mkdir()
                        inv = _prepare(
                            module,
                            bound[0][index] if bound else entry["spec"],
                            inputs,
                            binding,
                            workdir,
                            shard["protocol"],
                            validated_tool=validated,
                        )
                        remember(member, inv)
                        prepared.append((member, inv))
                    except errors as exc:
                        publish(_failure(shard["tool"], member, exc))
            if prepared:
                try:

                    def completed(index, run):
                        member, inv = prepared[index]
                        if member not in rows:
                            publish(
                                _collected(
                                    module,
                                    inv,
                                    member,
                                    run,
                                    shard["tool"],
                                    shard["protocol"],
                                    validated_tool=validated,
                                    policy=policy,
                                )
                            )

                    runs = run_resident(
                        binding,
                        [inv for _, inv in prepared],
                        timeout=timeout,
                        on_result=completed,
                    )
                    if len(runs) != len(prepared):
                        raise ValueError("Resident run count differs from member count")
                    for index, run in enumerate(runs):
                        completed(index, run)
                except errors as exc:
                    for member, _ in prepared:
                        if member not in rows:
                            publish(_failure(shard["tool"], member, exc))
        document = meta | {"results": [rows[m] for m in admit]}
        write_json(directory / "results.json", document)
        return document


def partial_return(directory: Path) -> dict:
    """Snapshot durable member receipts after a worker is confirmed terminal."""
    shard = wire.loads(
        (directory / "request.json").read_text(), "shard", refusal="Unsupported shard schema"
    )
    from protrelay.runtime import Run
    from protrelay.tools import adapter

    rows = []
    for member in shard.get("admit", members_of(shard)):
        record = directory / "members" / f"{member}.json"
        if record.exists():
            row = _member_record(record)
            read_result(row)
            rows.append(row)
            continue
        prepared = directory / "prepared" / f"{member}.json"
        if prepared.exists():
            inv = NativeInvocation(**wire.parse(prepared.read_text(), "prepared invocation"))
            evidence = {
                "recovered_after_interruption": True,
                "binding": identity(shard["binding"]),
                "settings": {k: v for k, v in inv.settings.items() if k != "resident"},
            }
            run = Run(None, "", "", evidence)
            result = _collected(
                adapter(shard["tool"]),
                inv,
                member,
                run,
                shard["tool"],
                shard["protocol"],
                partial=True,
                validated_tool=(shard["tool"] if execution_mode(shard) == VALIDATED else None),
            )
        else:
            result = ToolResult(
                member,
                shard["tool"],
                "missing",
                metadata={"reason": "No prepared invocation or member receipt"},
            )
        rows.append(json.loads(json.dumps(asdict(result))))
    return wire.follow(
        shard,
        {
            "schema_version": 1,
            "shard_id": shard["shard_id"],
            "attempt": shard["attempt"],
            "task_id": task_identity(shard),
            "protocol_id": identity(shard["protocol"]),
            "results": rows,
        },
        "worker_result",
    )
