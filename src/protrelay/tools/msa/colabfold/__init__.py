"""Local A3M preparation and restartable ColabFold ticket searches."""

from __future__ import annotations

import json
import re
from pathlib import Path

from protrelay.contracts import (
    Artifact,
    NativeInvocation,
    ToolResult,
    file_digest,
    identity,
)

from ._declaration import DECLARATION
from .transport import (
    PROTOCOL_VERSION,
    _a3m_records,
    _search_identity,
    atomic_json,
    validate_a3m,
)


def validate_paired_a3ms(alignments: list[str], sequences: list[str]) -> list[str]:
    """Check exact per-chain queries and positional correspondence via explicit keys."""
    if len(alignments) < 2:
        raise ValueError("Expected at least two paired A3Ms")
    normalized = []
    previous = None
    for alignment, sequence in zip(alignments, sequences, strict=True):
        normalized.append(validate_a3m(alignment, sequence))
        current = []
        for header, _ in _a3m_records(alignment)[1:]:
            match = re.search(r"(?:^|\s)key=(\S+)", header)
            if not match:
                raise ValueError("Supplied paired rows require explicit pair keys")
            current.append(match[1])
        if len(current) != len(set(current)) or (
            previous is not None and previous != current
        ):
            raise ValueError("Mismatch in per-chain pair keys")
        previous = current
    return normalized


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    DECLARATION.validate_spec(spec)
    mode = spec["mode"]
    if mode not in {"paired", "unpaired", "query-only"}:
        raise ValueError("Unknown MSA mode")
    chains = [dict(c) for c in spec["chains"]]
    ids = [c["id"] for c in chains]
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", c) for c in ids)
    ):
        raise ValueError("A3M requires distinct chain IDs")
    if any(not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", c["sequence"]) for c in chains):
        raise ValueError("Noncanonical MSA query")
    if mode == "paired" and len(chains) < 2:
        raise ValueError("Paired alignment needs at least two chains")
    queries = []
    alignments = []
    if spec.get("search"):
        if mode == "query-only" or any("a3m" in c for c in chains):
            raise ValueError("Conflicting search and local MSA settings")
        settings = _search_identity(spec)
        if mode == "paired":
            strategy = spec.get("pairing_strategy", "greedy")
            if len({c["sequence"] for c in chains}) != len(chains):
                raise ValueError(
                    "Remote pair searches require distinct sequence queries"
                )
            if strategy not in {"greedy", "complete"} or "use_filter" in spec.get(
                "search_settings", {}
            ):
                raise ValueError("Invalid paired search parameters")
            settings["search_settings"].pop("use_filter")
            queries.append(
                dict(
                    settings,
                    protocol="colabfold-ticket-pair-v1",
                    pairing_strategy=strategy,
                    sequences=[c["sequence"] for c in chains],
                )
            )
        else:
            queries = [
                dict(settings, protocol=PROTOCOL_VERSION, sequence=c["sequence"])
                for c in chains
            ]
    elif mode != "query-only":
        for chain in chains:
            path = Path(chain["a3m"]).resolve(strict=True)
            alignment = validate_a3m(path.read_text(), chain["sequence"])
            chain.update(a3m=str(path), sha256=file_digest(path))
            alignments.append(alignment)
        if mode == "paired":
            validate_paired_a3ms(alignments, [c["sequence"] for c in chains])
    elif any("a3m" in c for c in chains):
        raise ValueError("Query-only MSA cannot take supplied alignments")
    key = identity(
        {
            "mode": mode,
            "queries": queries,
            "chains": [{k: v for k, v in c.items() if k != "a3m"} for c in chains],
        }
    )
    directory = workdir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    request = directory / "request.json"
    atomic_json(
        request,
        dict(
            mode=mode,
            chains=chains,
            queries=queries,
            cache_key=key,
            runtime=spec.get("runtime", {}),
        ),
    )
    expected = {f"a3m_{c}": str(directory / f"{c}.a3m") for c in ids}
    expected["provenance"] = str(directory / "msa.json")
    return NativeInvocation(
        "colabfold",
        (str(Path(__file__).with_name("driver.py")), str(request)),
        str(directory),
        expected,
        dict(
            cache_key=key,
            mode=mode,
            chain_order=ids,
            sequences=[c["sequence"] for c in chains],
        ),
    )


def collect(invocation: NativeInvocation, member_id: str) -> ToolResult:
    settings = invocation.settings
    try:
        meta = json.loads(Path(invocation.expected["provenance"]).read_text())
        if (
            meta["schema_version"] != 1
            or meta["cache_key"] != settings["cache_key"]
            or meta["mode"] != settings["mode"]
        ):
            raise ValueError("Incorrect MSA protocol or request identity")
        depths = []
        for chain, sequence, record in zip(
            settings["chain_order"], settings["sequences"], meta["records"], strict=True
        ):
            path = Path(invocation.expected[f"a3m_{chain}"])
            records = _a3m_records(validate_a3m(path.read_text(), sequence))
            if (record["chain"], record["sha256"], record["depth"]) != (
                chain,
                file_digest(path),
                len(records),
            ):
                raise ValueError("MSA chain, file digest or depth mismatch")
            depths.append(len(records))
        artifacts = tuple(
            Artifact.from_path(role, Path(path))
            for role, path in invocation.expected.items()
        )
    except FileNotFoundError as error:
        return ToolResult(
            member_id, invocation.tool, "missing", metadata={"reason": str(error)}
        )
    except (KeyError, ValueError, TypeError) as error:
        return ToolResult(
            member_id, invocation.tool, "failed", metadata={"reason": str(error)}
        )
    return ToolResult(
        member_id,
        invocation.tool,
        "complete",
        artifacts,
        {**settings, "depths": depths},
    )
