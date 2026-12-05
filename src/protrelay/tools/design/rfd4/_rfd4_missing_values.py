"""Encode the values that the native RFD4 writer leaves undefined as CIF missing values.

The writer stores a float NaN as the token ``nan``, which is not a CIF number. A value is
undefined where the vendor defines it so:

- the B factor of an atom that is not coordinate-conditioned. The model computes none: an
  atom keeps the B factor of its input atom, and an atom that the model adds, to a designed
  or to a source residue, has no input atom;
- a condition that is not specified for an atom, whose vendor default is NaN: a
  sequence-probability column of ``_atom_site``, or a row of the ``coordinate``,
  ``InternalCoordinate`` or ``ChainCentroid`` condition category. An absolute coordinate
  target exists in coordinate group 0 only, internal coordinates in the positive groups only;
- the reference coordinates (``coords-with-insertion``) of an atom that is not
  coordinate-conditioned, or that belongs to an unindexed guide, whose conditioned atoms
  have none when the model maps only part of it;
- the centroid of a chain that is not conditioned on one, for every atom of that chain;
- the ideal coordinates of a chemical component that has none, such as a single ion.

B factors become ``.`` and ideal coordinates ``?``. Missing rows are left out of the sparse
categories, which the vendor loader reads back as unspecified. Every other token is kept,
and any other value that is not a finite number is an error. The writer's own bytes stay
next to the structure with the suffix ``.vendor``.

gemmi and biotite substitute a default (20.0 and 0.0) for a missing B factor, and the vendor
loader reads it as 0.0, so that a structure it writes again states 0.0: read the raw token to
tell a missing value from a number.

This module runs in the vendor environment, which cannot import protrelay.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

import gemmi

# The writer spells a float that is not finite in lower case; names in a CIF are not these.
NONFINITE = {"nan", "inf", "-inf"}
SITE = "_atom_site."
B_FACTOR = SITE + "B_iso_or_equiv"
GROUP = SITE + "condition_CoordinateGroup_1_atom"
UNINDEXED = SITE + "is_unindexed_insertion"
CHAIN = SITE + "label_asym_id"
PROBABILITY = SITE + "condition_sequence-probability-"
COORDINATE = "_condition_coordinate_1_atom."
CENTROID = "_condition_ChainCentroid_1_atom."
COMPONENT = "_chem_comp_atom."
UNKNOWN_GROUP, ABSOLUTE_GROUP = "-1", "0"
# When a row of a sparse category may specify nothing, from the coordinate group of its atom
# ("" without coordinate groups) and whether the atom belongs to an unindexed guide.
MISSING_ROW = {
    COORDINATE: lambda group, unindexed: group != ABSOLUTE_GROUP,
    "_condition_InternalCoordinate_1_atom.": lambda group, unindexed: group
    in (UNKNOWN_GROUP, ABSOLUTE_GROUP),
    CENTROID: lambda group, unindexed: True,
    "_annotation_coords-with-insertion_1_atom.": lambda group, unindexed: group
    == UNKNOWN_GROUP
    or unindexed,
}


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


def _atoms(block) -> list[tuple[str, bool, str]]:
    """The coordinate group, the unindexed flag and the chain of every atom."""
    found = _read(block, SITE)
    if found is None:
        return []
    tags, rows = found
    column = {tag: i for i, tag in enumerate(tags)}

    def values(tag):
        return [gemmi.cif.as_string(row[column[tag]]) if tag in column else "" for row in rows]

    return list(zip(values(GROUP), [f == "True" for f in values(UNINDEXED)], values(CHAIN)))


def _conditioned(block, atoms) -> set[int]:
    """The atoms whose coordinates the input conditions."""
    grouped = {i for i, (group, *_) in enumerate(atoms) if group not in ("", UNKNOWN_GROUP)}
    if any(group for group, *_ in atoms) or (found := _read(block, COORDINATE)) is None:
        return grouped
    tags, rows = found
    index = tags.index(COORDINATE + "idx0")
    return {int(row[index]) for row in rows if any(v != "nan" for v in row[index + 1 :])}


def _atom_sites(block, atoms, counts: Counter) -> None:
    """Encode the missing values of the atom records."""
    found = _read(block, SITE)
    if found is None:
        return
    tags, rows = found
    column = {tag: i for i, tag in enumerate(tags)}
    if B_FACTOR in column:
        b = column[B_FACTOR]
        conditioned = _conditioned(block, atoms)
        for index, row in enumerate(rows):
            if row[b] != "nan":
                continue
            if index in conditioned:
                raise ValueError(f"RFD4 coordinate-conditioned atom {index} has no B factor")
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


def _whole_chains(category: str, atoms, kept: list[int], missing: list[int]) -> None:
    """A chain either has the value of every one of its atoms or of none."""
    partial = {atoms[row][2] for row in missing} & {atoms[row][2] for row in kept}
    if partial:
        raise ValueError(f"RFD4 {category} gives a value for part of chain {min(partial)}")


def _sparse_categories(block, atoms, counts: Counter) -> None:
    """Drop the rows of sparse categories that specify nothing, where that is expected."""
    for category in list(block.get_mmcif_category_names()):
        may_be_missing = MISSING_ROW.get(category)
        if may_be_missing is None:
            continue
        tags, rows = _read(block, category)
        names = [tag[len(category) :] for tag in tags]
        values = [i for i, name in enumerate(names) if name.startswith("val")]
        index = names.index("idx0")
        kept, absent = [], []
        for row in rows:
            atom = int(row[index])
            missing = [row[i] == "nan" for i in values]
            if not any(missing):
                kept.append(row)
                continue
            if not all(missing):
                raise ValueError(f"RFD4 {category} specifies a row partly: {row}")
            if not may_be_missing(*atoms[atom][:2]):
                raise ValueError(f"RFD4 {category} lacks the value of a conditioned atom: {row}")
            absent.append(atom)
        if category == CENTROID:
            _whole_chains(category, atoms, [int(row[index]) for row in kept], absent)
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
    atoms = _atoms(block)
    _atom_sites(block, atoms, counts)
    _sparse_categories(block, atoms, counts)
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
