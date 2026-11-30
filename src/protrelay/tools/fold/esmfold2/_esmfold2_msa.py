"""Standard-library-only ESMFold2 target MSA preparation and driver contract.

The isolated driver imports this sibling without importing the root environment.
Only an explicit paired source can supply keys; unpaired source headers never do.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROTOCOL = "esmfold2-target-msa-v1"
MAX_INPUT_DEPTH = 16384  # Pinned native max_total/max_seqs, including query.
MAX_PAIRED_DEPTH = 8192  # Pinned native max_pairs, including query.
DEFAULT_POLICY = {
    "mode": "unpaired_target_only",
    "input_max_depth": MAX_INPUT_DEPTH,
    "max_depth": 1024,
    "column_mask_rate": 0.1,
    "input_selection": "query_then_seeded_sha256_v1",
}


def normalize_policy(
    policy: Mapping[str, Any] | None = None, *, paired: bool = False
) -> dict[str, Any]:
    """Validate preparation bounds and native per-loop sampling controls."""
    if policy is not None and not isinstance(policy, Mapping):
        raise ValueError("ESMFold2 msa_policy must be a mapping")
    if policy and set(policy) - DEFAULT_POLICY.keys():
        raise ValueError("Unknown ESMFold2 msa_policy field")
    mode = "paired_target_only" if paired else "unpaired_target_only"
    result = {**DEFAULT_POLICY, "mode": mode, **(policy or {})}
    if (
        result["mode"] != mode
        or result["input_selection"] != DEFAULT_POLICY["input_selection"]
    ):
        raise ValueError(
            "ESMFold2 MSA mode/selection disagrees with explicit paired sources"
        )
    for key in ("input_max_depth", "max_depth"):
        if type(result[key]) is not int or not 1 <= result[key] <= MAX_INPUT_DEPTH:
            raise ValueError(f"ESMFold2 MSA {key} must be in [1, {MAX_INPUT_DEPTH}]")
    if result["max_depth"] > result["input_max_depth"]:
        raise ValueError("ESMFold2 MSA max_depth exceeds input_max_depth")
    rate = result["column_mask_rate"]
    if type(rate) not in {int, float} or not 0 <= rate <= 1:
        raise ValueError("ESMFold2 MSA column_mask_rate must be in [0, 1]")
    return result


def digest(data: bytes) -> str:
    """Return an artifact digest without importing the root package."""
    return hashlib.sha256(data).hexdigest()


def read_a3m(
    path: Path, query: str, *, sequence_only: bool = False
) -> tuple[list[str], list[str]]:
    """Validate the query and aligned lengths, preserving lowercase insertions.

    ESMFold2 consumes named records with the original insertion columns. Fold
    and PX sequence-only inputs allow anonymous records and drop dot padding.
    """
    headers: list[str] = []
    rows: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if not sequence_only and (len(line) == 1 or (rows and not rows[-1])):
                raise ValueError("Malformed ESMFold2 A3M header/empty row")
            headers.append(line[1:])
            rows.append("")
        elif not rows or not re.fullmatch(r"[A-Za-z.-]+", line):
            raise ValueError(
                f"malformed A3M: {path}"
                if sequence_only
                else "Malformed ESMFold2 A3M sequence row"
            )
        else:
            rows[-1] += line.replace(".", "") if sequence_only else line
    if not rows or rows[0] != query:
        if sequence_only:
            raise ValueError(
                f"MSA first query must exactly match the target construct: {path}"
            )
        raise ValueError("ESMFold2 MSA query must exactly match the target construct")
    if any(
        (not sequence_only and not row) or len(re.sub(r"[a-z.]", "", row)) != len(query)
        for row in rows
    ):
        if sequence_only:
            raise ValueError(f"MSA aligned lengths do not match exact query: {path}")
        raise ValueError("ESMFold2 A3M aligned lengths differ from the exact query")
    return headers, rows


def _keys(headers: list[str]) -> list[int]:
    keys = []
    for header in headers:
        matches = re.findall(r"(?:^|\s)key=(-?\d+)(?=\s|$)", header)
        if len(matches) != 1:
            raise ValueError("Paired A3M requires exactly one key=N per row")
        keys.append(int(matches[0]))
    return keys


def validate_paired_alignments(
    sources: Mapping[str, Path], queries: Mapping[str, str]
) -> dict[str, list[tuple[int, str]]]:
    """Require matching queries and identical ordered homolog keys in each paired alignment."""
    if len(sources) < 2 or set(sources) != set(queries):
        raise ValueError("Paired MSA needs at least two explicitly identified proteins")
    result = {}
    role_keys = []
    for role in sources:
        if sources[role].suffix.lower() != ".a3m":
            raise ValueError("Paired target MSA must be an A3M artifact")
        headers, rows = read_a3m(sources[role], queries[role])
        keys = _keys(headers[1:])
        if any(key <= 0 for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Paired A3M homolog keys must be unique positive integers")
        if any(set(re.sub(r"[a-z.]", "", row)) == {"-"} for row in rows[1:]):
            raise ValueError(
                "Paired A3M cannot claim a missing chain as a homolog pair"
            )
        role_keys.append(keys)
        result[role] = [(-1, rows[0]), *zip(keys, rows[1:], strict=True)]
    if any(keys != role_keys[0] for keys in role_keys):
        raise ValueError("Paired alignment keys and row order must agree exactly")
    return result


def _sample(indices: list[int], cap: int, seed: int, scope: str) -> list[int]:
    if len(indices) <= cap:
        return indices
    chosen = sorted(indices, key=lambda i: digest(f"{seed}:{scope}:{i}".encode()))[:cap]
    return sorted(chosen)


def prepare_alignment(
    source: Path,
    destination: Path,
    query: str,
    role: str,
    seed: int,
    policy: Mapping[str, Any],
    paired_sources: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Keep query, paired rows, then unpaired rows under explicit native caps."""
    _, rows = read_a3m(source, query)
    cap = normalize_policy(policy, paired=bool(paired_sources))["input_max_depth"]
    pair_indices: list[int] = []
    pair_lines = ""
    paired_record = {}
    if paired_sources and role in paired_sources:
        pair_source = paired_sources[role]
        headers, pairs = read_a3m(pair_source, query)
        # The caller validated shared keys; sample indices jointly with a shared scope.
        pair_indices = _sample(
            list(range(1, len(pairs))), min(cap, MAX_PAIRED_DEPTH) - 1, seed, "paired"
        )
        keys = _keys(headers[1:])
        pair_lines = "".join(
            f">{role}_paired_{i} key={keys[i - 1]}\n{pairs[i]}\n" for i in pair_indices
        )
        pair_bytes = pair_source.read_bytes()
        paired_record = {
            "paired_source_sha256": digest(pair_bytes),
            "paired_source_size": len(pair_bytes),
            "paired_source_depth": len(pairs),
            "paired_rows": len(pair_indices),
            "paired_indices_sha256": digest(
                json.dumps(pair_indices, separators=(",", ":")).encode()
            ),
        }
    indices = [
        0,
        *_sample(list(range(1, len(rows))), cap - 1 - len(pair_indices), seed, role),
    ]
    # Strip every unpaired source header, including any accidental taxonomy key.
    prepared = (
        f">{role}_0 key=-1\n{rows[0]}\n"
        + pair_lines
        + "".join(f">{role}_{i} key=-1\n{rows[i]}\n" for i in indices[1:])
    ).encode()
    destination.write_bytes(prepared)
    original = source.read_bytes()
    return {
        "source_sha256": digest(original),
        "source_size": len(original),
        "prepared_sha256": digest(prepared),
        "prepared_size": len(prepared),
        "query_sha256": digest(query.encode()),
        "source_depth": len(rows),
        "prepared_depth": len(indices) + len(pair_indices),
        "selected_indices_sha256": digest(
            json.dumps(indices, separators=(",", ":")).encode()
        ),
        **paired_record,
    }


def _validate_roles(
    chains: list[dict[str, Any]], targets: Mapping[str, Any]
) -> list[dict[str, Any]]:
    selected = [chain for chain in chains if "msa" in chain]
    if {c["id"] for c in selected} != set(targets) or any(
        c["type"] != "protein" for c in selected
    ):
        raise ValueError("MSA features must name a supplied protein instance")
    return selected


def _validate_alignment(chain, contract, paired):
    record = contract["targets"][chain["id"]]
    path = Path(chain["msa"])
    data = path.read_bytes()
    headers, rows = read_a3m(path, chain["sequence"])
    keys = _keys(headers)
    if (
        digest(data) != record["prepared_sha256"]
        or len(data) != record["prepared_size"]
        or digest(chain["sequence"].encode()) != record["query_sha256"]
        or len(rows) != record["prepared_depth"]
        or len(rows) > contract["policy"]["input_max_depth"]
        or keys[0] != -1
        or any(key < -1 or key == 0 for key in keys)
        or (not paired and any(key != -1 for key in keys))
    ):
        raise ValueError("ESMFold2 MSA artifact/role/depth/pairing identity mismatch")
    positive = [key for key in keys if key > 0]
    if len(set(positive)) != len(positive) or len(positive) >= MAX_PAIRED_DEPTH:
        raise ValueError("ESMFold2 MSA paired keys exceed native bounds or repeat")
    if paired and len(positive) != record["paired_rows"]:
        raise ValueError("ESMFold2 MSA paired row count mismatch")
    return positive


def validate_input(
    payload: Mapping[str, Any], *, backend: str | None = None
) -> dict[str, Any] | None:
    """Validate chain roles, query alignment, artifact hashes and pairing contract."""
    contract = payload.get("msa")
    chains = payload.get("chains", [])
    if contract is None:
        if any("msa" in chain for chain in chains):
            raise ValueError("ESMFold2 chain MSA requires the recorded MSA contract")
        return None
    if backend not in {None, "esmfold2-full"}:
        raise ValueError("ESMFold2 Fast does not support MSA; use esmfold2-full")
    if not isinstance(contract, dict) or set(contract) != {
        "protocol",
        "policy",
        "selection_seed",
        "targets",
    }:
        raise ValueError("Malformed ESMFold2 MSA contract")
    if type(contract["selection_seed"]) is not int or contract["selection_seed"] < 0:
        raise ValueError("Invalid ESMFold2 MSA selection seed")
    paired = contract["policy"].get("mode") == "paired_target_only"
    if (
        contract["protocol"] != PROTOCOL
        or normalize_policy(contract["policy"], paired=paired) != contract["policy"]
    ):
        raise ValueError("Invalid ESMFold2 MSA protocol/policy")
    if payload.get("templates") or payload.get("pocket"):
        raise ValueError("ESMFold2 MSA does not enable template/pocket input")
    targets = _validate_roles(chains, contract["targets"])
    pair_keys = []
    for chain in targets:
        is_paired = "paired_rows" in contract["targets"][chain["id"]]
        keys = _validate_alignment(chain, contract, is_paired)
        if is_paired:
            pair_keys.append(keys)
    if paired and (len(pair_keys) < 2 or any(k != pair_keys[0] for k in pair_keys)):
        raise ValueError("Paired keys must match across paired protein instances")
    return contract
