"""Alignment depth, coverage and effective sequence count."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np

from protrelay.contracts import file_digest
from protrelay.tools.a3m import a3m_records, validate_a3m

QUALITY_PROTOCOL = "a3m-gap-aware-neff-v1"
NEFF_IDENTITY = 0.8
NEFF_MAX_ROWS = 512


def _neff(rows: list[str]) -> dict[str, Any]:
    """Compute explicitly bounded, gap-aware inverse-neighbor sequence weights."""
    sampled = [
        rows[0],
        *sorted(rows[1:], key=lambda row: hashlib.sha256(row.encode()).digest()),
    ]
    sampled = sampled[:NEFF_MAX_ROWS]
    encoded = np.array([list(row) for row in sampled])
    occupied = np.isin(encoded, list("ACDEFGHIKLMNPQRSTVWY"))
    counts = occupied.sum(axis=1)
    effective = 0.0
    for index, row in enumerate(encoded):
        matches = ((encoded == row) & occupied & occupied[index]).sum(axis=1)
        denominator = np.maximum(counts, counts[index])
        identity = np.divide(
            matches, denominator, out=np.zeros(len(sampled)), where=denominator > 0
        )
        neighbors = int(np.count_nonzero(identity >= NEFF_IDENTITY))
        effective += 1.0 / max(1, neighbors)
    return {
        "value": effective,
        "identity_threshold": NEFF_IDENTITY,
        "rows_evaluated": len(sampled),
        "max_rows": NEFF_MAX_ROWS,
        "subsampled": len(rows) > NEFF_MAX_ROWS,
        "selection": "query_then_nonquery_rows_sorted_by_sha256",
        "definition": "positive-coverage unique rows only; sum_i 1/count_j(identity(i,j)>=0.8); identity=canonical matches/max(canonical residues in i,j); gaps and ambiguous residues never match; self counts at least once",
    }


def alignment_quality(source: Path, sequence: str) -> dict[str, Any]:
    """Describe exact-query A3M diversity; query-only is explicitly not informative."""
    if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", sequence):
        raise ValueError("MSA query must be a nonempty canonical amino-acid sequence")
    text = validate_a3m(source.read_text(encoding="utf-8"), sequence)
    records = a3m_records(text)
    rows = [re.sub(r"[a-z.]", "", row) for _, row in records]
    unique = list(dict.fromkeys(rows))
    covered = [
        sum(aa in "ACDEFGHIKLMNPQRSTVWY" for aa in row) / len(sequence)
        for row in unique
    ]
    nonquery = covered[1:]
    informative = any(coverage > 0 for coverage in nonquery)
    return {
        "protocol": QUALITY_PROTOCOL,
        "status": "informative" if informative else "not_informative",
        "query": sequence,
        "query_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
        "source": {"sha256": file_digest(source), "size": source.stat().st_size},
        "rows": len(rows),
        "unique_aligned_rows": len(unique),
        "nonquery_unique_rows": len(unique) - 1,
        "nonquery_rows_with_coverage": sum(value > 0 for value in nonquery),
        "coverage": {
            "definition": "canonical non-gap residues / exact query length, excluding lowercase insertions and dots",
            "nonquery_min": min(nonquery, default=0.0),
            "nonquery_mean": sum(nonquery) / len(nonquery) if nonquery else 0.0,
            "nonquery_max": max(nonquery, default=0.0),
        },
        "neff": _neff(
            [row for row, coverage in zip(unique, covered, strict=True) if coverage > 0]
        ),
        "interpretation": "descriptive alignment information only; not structural or binding validation",
    }
