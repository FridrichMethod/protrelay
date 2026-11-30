"""Translate keyed local pair rows into the folding programs' native features."""

from __future__ import annotations

import csv
from pathlib import Path

from .esmfold2._esmfold2_msa import read_a3m, validate_paired_alignments


def paired_rows(msa, mol):
    sources = {i: Path(m["paired"]) for i, m in msa.items() if m.get("paired")}
    if not sources:
        return {}
    queries = {
        c.instance_id: c.value for c in mol.components if c.instance_id in sources
    }
    return validate_paired_alignments(sources, queries)


def protenix_pair_file(path, rows):
    """Preserve the row-equality groups recognized by the native species parser."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f">query key=-1\n{rows[0][1]}\n"]
    for key, seq in rows[1:]:
        group = f"PAIR{key:09d}"
        lines.append(
            f">UniRef100_PROTRELAY_{group}/ synthetic_pair_group=true not_taxonomy=true key={key}\n{seq}\n"
        )
    path.write_text("".join(lines))
    return str(path.resolve())


def boltz_msa_file(path, query, unpaired, pairs):
    """Write paired rows before unpaired duplicates to preserve native keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = (
        read_a3m(Path(unpaired), query, sequence_only=True)[1][1:] if unpaired else []
    )
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("key", "sequence"))
        writer.writerow((-1, query))
        writer.writerows((key, seq.replace(".", "")) for key, seq in pairs[1:])
        writer.writerows((-1, seq) for seq in rows)
    return str(path.resolve())
