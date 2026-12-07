"""A3M records and the alignment checks of every tool that takes an alignment.

One rule set reads a record. Trailing whitespace is dropped from every line and blank lines
are skipped. A ``#`` line is skipped before the first record and refused after it. A NUL
character is refused. A record is a ``>`` line with a nonempty identifier and the sequence
lines after it, which hold letters, ``-`` and ``.`` only.

The first record is the query. It equals the requested sequence exactly, and every record
has one aligned column per query residue: uppercase letters and ``-`` are columns, lowercase
letters and ``.`` are insertions.

The module uses the standard library only and imports no ``protrelay`` module, so a driver
in a tool's own interpreter loads it by path.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

__all__ = [
    "a3m_records",
    "read_a3m",
    "validate_a3m",
    "validate_paired_a3ms",
    "validate_paired_alignments",
]

_SEQUENCE = re.compile(r"[A-Za-z.-]+")
_INSERTION = re.compile(r"[a-z.]")
_TOKEN_KEY = re.compile(r"(?:^|\s)key=(\S+)")
_INTEGER_KEY = re.compile(r"(?:^|\s)key=(-?\d+)(?=\s|$)")


def a3m_records(text: str, *, anonymous: bool = False) -> list[tuple[str, str]]:
    """Read ``(identifier, sequence)`` records without changing an alignment symbol.

    ``anonymous`` admits a record whose identifier is empty.
    """
    if "\x00" in text:
        raise ValueError("A3M contains an unexpected query separator")
    records: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("#"):
            if records:
                raise ValueError("A3M contains a # line after the first record")
        elif line.startswith(">"):
            if line == ">" and not anonymous:
                raise ValueError("A3M contains an empty sequence identifier")
            records.append((line[1:], ""))
        elif not records or not _SEQUENCE.fullmatch(line):
            raise ValueError("A3M contains malformed sequence data")
        else:
            name, sequence = records[-1]
            records[-1] = (name, sequence + line)
    return records


def _require_query(records: list[tuple[str, str]], query: str) -> None:
    if not records or records[0][1] != query:
        raise ValueError("A3M query does not exactly match the requested sequence")
    if any(len(_INSERTION.sub("", aligned)) != len(query) for _, aligned in records):
        raise ValueError("A3M alignment column count differs from the query")


def validate_a3m(text: str, query: str) -> str:
    """Return the canonical text, one identifier line and one sequence line per record."""
    records = a3m_records(text)
    _require_query(records, query)
    return "".join(f">{name}\n{aligned}\n" for name, aligned in records)


def read_a3m(path: Path, query: str, *, sequence_only: bool = False) -> tuple[list[str], list[str]]:
    """Read the identifiers and the aligned rows of a validated alignment file.

    ``sequence_only`` admits anonymous records and drops ``.`` from every row.
    """
    records = a3m_records(path.read_text(encoding="utf-8"), anonymous=sequence_only)
    if sequence_only:
        records = [(name, aligned.replace(".", "")) for name, aligned in records]
    _require_query(records, query)
    return [name for name, _ in records], [aligned for _, aligned in records]


def validate_paired_a3ms(alignments: list[str], sequences: list[str]) -> list[str]:
    """Validate one alignment per chain whose homolog rows carry the same ``key=<token>`` order.

    The keys are unique within an alignment. Returns the canonical text of every alignment.
    """
    if len(alignments) < 2:
        raise ValueError("Expected at least two paired A3Ms")
    normalized = []
    previous = None
    for alignment, sequence in zip(alignments, sequences, strict=True):
        normalized.append(validate_a3m(alignment, sequence))
        current = []
        for header, _ in a3m_records(alignment)[1:]:
            match = _TOKEN_KEY.search(header)
            if not match:
                raise ValueError("Supplied paired rows require explicit pair keys")
            current.append(match[1])
        if len(current) != len(set(current)) or (previous is not None and previous != current):
            raise ValueError("Mismatch in per-chain pair keys")
        previous = current
    return normalized


def _keys(headers: list[str]) -> list[int]:
    keys = []
    for header in headers:
        matches = _INTEGER_KEY.findall(header)
        if len(matches) != 1:
            raise ValueError("Paired A3M requires exactly one key=N per row")
        keys.append(int(matches[0]))
    return keys


def validate_paired_alignments(
    sources: Mapping[str, Path], queries: Mapping[str, str]
) -> dict[str, list[tuple[int, str]]]:
    """Validate one alignment file per protein whose homolog rows carry the same ``key=N`` order.

    Every homolog row states exactly one key, a positive integer that is unique within its
    file, and aligns at least one residue. Returns the ``(key, row)`` pairs of every protein,
    the query first under key -1.
    """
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
        if any(set(_INSERTION.sub("", row)) == {"-"} for row in rows[1:]):
            raise ValueError("Paired A3M cannot claim a missing chain as a homolog pair")
        role_keys.append(keys)
        result[role] = [(-1, rows[0]), *zip(keys, rows[1:], strict=True)]
    if any(keys != role_keys[0] for keys in role_keys):
        raise ValueError("Paired alignment keys and row order must agree exactly")
    return result
