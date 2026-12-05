"""Encode the values that the native RFD4 writer leaves undefined as CIF missing values.

The writer stores a float NaN as the token ``nan``, which is not a CIF number. A value is
undefined where the vendor defines it so:

- the B factor of an atom that the model added, which has no source component;
- a condition that is not specified for an atom, whose vendor default is NaN: a
  sequence-probability column of ``_atom_site`` or a row of a ``_condition_*`` category;
- the ideal coordinates of a chemical component that has none, such as a single ion.

B factors become ``.`` and ideal coordinates ``?``. Unspecified conditions are left out of
sparse categories, which the vendor loader reads back as unspecified. Every other token is
kept, and any other value that is not a finite number is an error. The writer's own bytes
stay next to the structure with the suffix ``.vendor``.

gemmi and biotite substitute a default (20.0 and 0.0) for a missing B factor: read the raw
token to tell a missing value from a number.

This module runs in the vendor environment, which cannot import protrelay.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import gemmi

# The writer spells a float that is not finite in lower case; names in a CIF are not these.
NONFINITE = {"nan", "inf", "-inf"}
SITE = "_atom_site."
B_FACTOR = SITE + "B_iso_or_equiv"
SOURCE = SITE + "annotation_src-component_1_atom"
GROUP = SITE + "condition_CoordinateGroup_1_atom"
PROBABILITY = SITE + "condition_sequence-probability-"
INTERNAL = "_condition_InternalCoordinate_1_atom."
COMPONENT = "_chem_comp_atom."
# A designed segment that the specification gives by its length.
LENGTH_RANGE = re.compile(r"\d+-\d+")


def _tokens(block):
    """Every (tag, token) of a block."""
    for item in block:
        if item.loop is not None:
            tags, values = item.loop.tags, item.loop.values
            for index, value in enumerate(values):
                yield tags[index % len(tags)], value
        elif item.pair is not None:
            yield item.pair[0], item.pair[1]


def _read(block, category):
    """The tags and the raw columns of a category, or None."""
    table = block.find_mmcif_category(category)
    if not table:
        return None
    tags = list(table.tags)
    rows = [[row[i] for i in range(len(tags))] for row in table]
    return tags, rows


def _write(block, category, tags, rows) -> None:
    loop = block.init_mmcif_loop(category, [tag[len(category) :] for tag in tags])
    loop.set_all_values([list(column) for column in zip(*rows, strict=True)])


def _without_source(token: str) -> bool:
    text = gemmi.cif.as_string(token)
    return text in ("", "False") or LENGTH_RANGE.fullmatch(text) is not None


def _atom_sites(block, counts: Counter) -> list[str] | None:
    """Encode the atom records; return the coordinate group of every atom."""
    found = _read(block, SITE)
    if found is None:
        return None
    tags, rows = found
    column = {tag: i for i, tag in enumerate(tags)}
    groups = [row[column[GROUP]] for row in rows] if GROUP in column else None
    if B_FACTOR in column:
        b = column[B_FACTOR]
        for index, row in enumerate(rows):
            if row[b] != "nan":
                continue
            if SOURCE not in column or not _without_source(row[column[SOURCE]]):
                raise ValueError(f"RFD4 atom {index} copied from the source has no B factor")
            row[b] = "."
            counts[B_FACTOR] += 1
    sparse = {}
    for tag, i in column.items():
        if not tag.startswith(PROBABILITY):
            continue
        missing = sum(row[i] == "nan" for row in rows)
        if missing:
            sparse[i] = [(str(n), row[i]) for n, row in enumerate(rows) if row[i] != "nan"]
            counts[tag] += missing
    kept = [i for i in range(len(tags)) if i not in sparse]
    if counts[B_FACTOR] or sparse:
        _write(block, SITE, [tags[i] for i in kept], [[row[i] for i in kept] for row in rows])
    for i, values in sparse.items():
        category = "_" + tags[i][len(SITE) :] + "."
        if block.find_mmcif_category(category):
            raise ValueError(f"RFD4 wrote {category} and its dense column")
        if values:
            _write(block, category, [category + "idx0", category + "val0"], values)
    return groups


def _conditions(block, groups, counts: Counter) -> None:
    """Drop the rows of sparse condition categories that specify nothing."""
    for category in list(block.get_mmcif_category_names()):
        if not category.startswith("_condition_"):
            continue
        tags, rows = _read(block, category)
        names = [tag[len(category) :] for tag in tags]
        values = [i for i, name in enumerate(names) if name.startswith("val")]
        kept = []
        for row in rows:
            missing = [row[i] == "nan" for i in values]
            if not any(missing):
                kept.append(row)
                continue
            if not all(missing):
                raise ValueError(f"RFD4 {category} specifies a row partly: {row}")
            if category == INTERNAL and (
                groups is None or groups[int(row[names.index("idx0")])] != "-1"
            ):
                raise ValueError(f"RFD4 {category} lacks a conditioned atom: {row}")
        if len(kept) == len(rows):
            continue
        counts[category[:-1]] += len(rows) - len(kept)
        if kept:
            _write(block, category, tags, kept)
        else:
            block.find_mmcif_category(category).erase()


def _ideal_coordinates(block, counts: Counter) -> None:
    """Mark the ideal coordinates of components that have none as unknown."""
    table = block.find_mmcif_category(COMPONENT)
    if not table:
        return
    tags = list(table.tags)
    ideal = [
        i
        for i, tag in enumerate(tags)
        if tag.startswith(COMPONENT + "pdbx_model_Cartn_") and tag.endswith("_ideal")
    ]
    if not ideal:
        return
    component = tags.index(COMPONENT + "comp_id")
    components = defaultdict(list)
    for row in table:
        components[row[component]].append(row)
    for name, rows in components.items():
        missing = [row[i] == "nan" for row in rows for i in ideal]
        if not any(missing):
            continue
        if not all(missing):
            raise ValueError(f"RFD4 component {name} has some ideal coordinates only")
        for row in rows:
            for i in ideal:
                row[i] = "?"
        counts[COMPONENT[:-1]] += len(missing)


def encode_missing_values(path: Path) -> dict | None:
    """Rewrite a native structure in place; return the record of it, or None if unchanged."""
    path = Path(path)
    vendor = path.read_bytes()
    document = gemmi.cif.read_string(vendor.decode("utf-8"))
    block = document.sole_block()
    if not any(token in NONFINITE for _, token in _tokens(block)):
        return None
    counts: Counter = Counter()
    groups = _atom_sites(block, counts)
    _conditions(block, groups, counts)
    _ideal_coordinates(block, counts)
    for tag, token in _tokens(block):
        if token in NONFINITE:
            raise ValueError(f"RFD4 wrote {token} for {tag}, which has no missing value")
    original = path.with_name(path.name + ".vendor")
    with original.open("xb") as stream:
        stream.write(vendor)
        stream.flush()
        os.fsync(stream.fileno())
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(document.as_string().encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return {
        "vendor_sha256": hashlib.sha256(vendor).hexdigest(),
        "values": {key: value for key, value in counts.items() if value},
    }
