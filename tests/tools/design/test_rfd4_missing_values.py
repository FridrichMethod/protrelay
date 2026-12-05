"""Undefined values of a native RFD4 structure become CIF missing values, and nothing else."""

import hashlib

import gemmi
import pytest

from protrelay.tools.design.rfd4._rfd4_missing_values import encode_missing_values
from protrelay.tools.design.rfd4._rfd4_shard_observer import complete_example

ATOM_TAGS = (
    "group_PDB id type_symbol label_atom_id label_comp_id label_asym_id label_seq_id "
    "Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv annotation_src-component_1_atom "
    "condition_sequence_1_residue condition_CoordinateGroup_1_atom "
    "condition_sequence-probability-ALA_1_residue condition_sequence-probability-CYS_1_residue "
    "is_unindexed_insertion"
).split()
# Two source atoms (one with a true zero B factor), two designed atoms and one source ion.
ATOMS = [
    "ATOM 1 N N ALA A 1 1.000 2.000 3.000 1.00 12.34 A1 ALA 1 1.0 0.0 False",
    "ATOM 2 C CA ALA A 1 1.100 2.000 3.000 1.00 0.00 A1 ALA 1 1.0 0.0 False",
    "ATOM 3 N N GLY B 1 4.000 2.000 3.000 1.00 nan . <M> -1 nan 0.0 False",
    "ATOM 4 C CA GLY B 1 4.100 2.000 3.000 1.00 nan . <M> -1 nan 0.0 False",
    "HETATM 5 MG MG MG C . 7.000 2.000 3.000 1.00 8.00 A2 MG -1 0.0 0.0 False",
]
INTERNAL = ["0 1.5 2.5 3.5", "1 1.6 2.6 3.6", "2 nan nan nan", "3 nan nan nan", "4 nan nan nan"]
COMPONENTS = ["ALA N 1.2 0.3 0.0", "ALA CA 2.2 0.4 0.1", "MG MG nan nan nan"]
COORDINATE = "_condition_coordinate_1_atom"
REFERENCE = "_annotation_coords-with-insertion_1_atom"
# An atom that the model adds to a source residue: the writer spreads the source id over it.
ADDED = "ATOM 6 C CB ALA A 1 1.200 2.000 3.000 1.00 nan A1 ALA -1 nan 0.0 False"


def loop(category, tags, rows):
    return "\n".join(["loop_", *(f"{category}.{tag}" for tag in tags), *rows, "#"])


def structure(path, atoms=ATOMS, internal=INTERNAL, components=COMPONENTS, extra=""):
    text = [
        "data_native",
        "#",
        loop("_atom_site", ATOM_TAGS, atoms),
        loop("_condition_InternalCoordinate_1_atom", ["idx0", "val0", "val1", "val2"], internal),
        loop(
            "_chem_comp_atom",
            ["comp_id", "atom_id"] + [f"pdbx_model_Cartn_{a}_ideal" for a in "xyz"],
            components,
        ),
        extra,
    ]
    path.write_text("\n".join(text) + "\n")
    return path


def vectors(category, rows):
    return loop(category, ["idx0", "val0", "val1", "val2"], rows)


def rows(path, category):
    table = gemmi.cif.read(str(path)).sole_block().find_mmcif_category(category + ".")
    tags = [tag.split(".", 1)[1] for tag in table.tags]
    return [{tag: row[i] for i, tag in enumerate(tags)} for row in table]


def test_undefined_values_are_encoded_and_every_other_token_is_kept(tmp_path):
    path = structure(tmp_path / "x_generated.cif")
    before = path.read_bytes()
    atoms = rows(path, "_atom_site")

    record = encode_missing_values(path)

    assert record["vendor_sha256"] == hashlib.sha256(before).hexdigest()
    assert path.with_name(path.name + ".vendor").read_bytes() == before
    assert record["values"] == {
        "_atom_site.B_iso_or_equiv": 2,
        "_atom_site.condition_sequence-probability-ALA_1_residue": 2,
        "_condition_InternalCoordinate_1_atom": 3,
        "_chem_comp_atom": 3,
    }
    written = rows(path, "_atom_site")
    probability = "condition_sequence-probability-ALA_1_residue"
    for old, new in zip(atoms, written, strict=True):
        expected = {k: v for k, v in old.items() if k != probability}
        if expected["B_iso_or_equiv"] == "nan":
            expected["B_iso_or_equiv"] = "."
        assert new == expected
    assert rows(path, "_" + probability) == [
        {"idx0": "0", "val0": "1.0"},
        {"idx0": "1", "val0": "1.0"},
        {"idx0": "4", "val0": "0.0"},
    ]
    assert rows(path, "_condition_InternalCoordinate_1_atom") == [
        {"idx0": "0", "val0": "1.5", "val1": "2.5", "val2": "3.5"},
        {"idx0": "1", "val0": "1.6", "val1": "2.6", "val2": "3.6"},
    ]
    assert [r["pdbx_model_Cartn_x_ideal"] for r in rows(path, "_chem_comp_atom")] == [
        "1.2",
        "2.2",
        "?",
    ]
    assert "nan" not in path.read_text().split()


def test_a_structure_without_undefined_values_is_not_rewritten(tmp_path):
    path = structure(
        tmp_path / "x_generated.cif",
        atoms=[ATOMS[0], ATOMS[1]],
        internal=INTERNAL[:2],
        components=COMPONENTS[:2],
    )
    before = path.read_bytes()

    assert encode_missing_values(path) is None

    assert path.read_bytes() == before
    assert not path.with_name(path.name + ".vendor").exists()


def test_a_condition_unspecified_for_every_atom_leaves_no_category(tmp_path):
    internal = [f"{i} nan nan nan" for i in (2, 3, 4)]
    path = structure(tmp_path / "x_generated.cif", internal=internal)

    encode_missing_values(path)

    block = gemmi.cif.read(str(path)).sole_block()
    assert "_condition_InternalCoordinate_1_atom." not in block.get_mmcif_category_names()


def replaced(items, index, old, new):
    changed = list(items)
    assert old in changed[index]
    changed[index] = changed[index].replace(old, new, 1)
    return changed


@pytest.mark.parametrize(
    "change, message",
    [
        ({"atoms": replaced(ATOMS, 0, "12.34", "nan")}, "B factor"),
        ({"atoms": replaced(ATOMS, 2, "4.000", "nan")}, "Cartn_x"),
        ({"atoms": replaced(ATOMS, 0, "1.00 12.34", "nan 12.34")}, "occupancy"),
        ({"atoms": replaced(ATOMS, 2, "nan . <M>", "inf . <M>")}, "B_iso_or_equiv"),
        ({"atoms": replaced(ATOMS, 0, "1.0 0.0", "inf 0.0")}, "sequence-probability"),
        ({"internal": replaced(INTERNAL, 2, "nan nan nan", "nan 1.0 nan")}, "InternalCoordinate"),
        ({"internal": replaced(INTERNAL, 0, "1.5 2.5 3.5", "nan nan nan")}, "InternalCoordinate"),
        ({"components": replaced(COMPONENTS, 0, "1.2", "nan")}, "ALA"),
        ({"extra": loop("_other", ["value"], ["nan"])}, "_other.value"),
    ],
)
def test_any_other_nonfinite_value_is_an_error_and_changes_nothing(tmp_path, change, message):
    path = structure(tmp_path / "x_generated.cif", **change)
    before = path.read_bytes()

    with pytest.raises(ValueError, match=message):
        encode_missing_values(path)

    assert path.read_bytes() == before
    assert not path.with_name(path.name + ".vendor").exists()


def test_names_spelled_like_a_nonfinite_number_are_not_numbers(tmp_path):
    atoms = replaced(ATOMS, 4, "MG MG MG C", "C1 C1 NAN C")
    path = structure(tmp_path / "x_generated.cif", atoms=atoms, components=COMPONENTS[:2])

    encode_missing_values(path)

    assert rows(path, "_atom_site")[4]["label_comp_id"] == "NAN"


def test_the_observer_encodes_before_it_inspects_and_digests(tmp_path):
    folder = tmp_path / "native" / "m_job0"
    folder.mkdir(parents=True)
    path = structure(folder / "m_job0_generated.cif")
    vendor = path.read_bytes()
    stage = tmp_path / "stage"
    stage.mkdir()
    member = {"example": "m", "contract": "c", "spec": str(stage / "spec.json")}
    config = {"directory": str(tmp_path), "members": [member]}
    receipt = {"completed": {}}
    inspected = []

    def inspect(native, materialization, output):
        inspected.append(path.read_bytes())
        output.write_text("{}")

    complete_example(config, receipt, tmp_path / "batches.json", inspect, "m_job0", path)

    assert inspected == [path.read_bytes()] and path.read_bytes() != vendor
    assert receipt["completed"]["m"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt["missing_values"]["m"]["vendor_sha256"] == hashlib.sha256(vendor).hexdigest()


def categories(path):
    return gemmi.cif.read(str(path)).sole_block().get_mmcif_category_names()


def indices(path, category):
    return [int(row["idx0"]) for row in rows(path, category)]


def test_atoms_of_the_absolute_group_have_no_internal_coordinates(tmp_path):
    atoms = replaced(ATOMS, 4, "A2 MG -1", "A2 MG 0")
    path = structure(tmp_path / "x_generated.cif", atoms=atoms)

    encode_missing_values(path)

    assert indices(path, "_condition_InternalCoordinate_1_atom") == [0, 1]


def test_an_atom_added_to_a_source_residue_has_no_b_factor(tmp_path):
    path = structure(tmp_path / "x_generated.cif", atoms=[*ATOMS, ADDED])

    record = encode_missing_values(path)

    assert record["values"]["_atom_site.B_iso_or_equiv"] == 3
    assert rows(path, "_atom_site")[5]["B_iso_or_equiv"] == "."


def test_without_coordinate_groups_the_coordinate_condition_marks_the_conditioned_atoms(tmp_path):
    group = ATOM_TAGS.index("condition_CoordinateGroup_1_atom")
    tags = ATOM_TAGS[:group] + ATOM_TAGS[group + 1 :]

    def without_groups(path, conditioned_b):
        atoms = [row.split() for row in replaced(ATOMS, 0, "12.34", conditioned_b)]
        atoms = [" ".join(row[:group] + row[group + 1 :]) for row in atoms]
        condition = ["0 1.0 2.0 3.0", *(f"{i} nan nan nan" for i in (1, 2, 3, 4))]
        text = ["data_native", "#", loop("_atom_site", tags, atoms), vectors(COORDINATE, condition)]
        path.write_text("\n".join(text) + "\n")
        return path

    kept = without_groups(tmp_path / "x_generated.cif", "12.34")
    encode_missing_values(kept)
    assert indices(kept, COORDINATE) == [0]
    assert [row["B_iso_or_equiv"] for row in rows(kept, "_atom_site")][2:4] == [".", "."]
    with pytest.raises(ValueError, match="B factor"):
        encode_missing_values(without_groups(tmp_path / "y_generated.cif", "nan"))


def test_coordinate_targets_are_missing_outside_the_absolute_group(tmp_path):
    atoms = replaced(ATOMS, 4, "A2 MG -1", "A2 MG 0")
    condition = [*(f"{i} nan nan nan" for i in range(4)), "4 7.0 2.0 3.0"]
    path = structure(tmp_path / "x_generated.cif", atoms=atoms, extra=vectors(COORDINATE, condition))

    encode_missing_values(path)

    assert indices(path, COORDINATE) == [4]


def test_reference_coordinates_are_missing_without_an_indexed_condition(tmp_path):
    # Atom 4 is a conditioned atom of an unindexed guide, which has no reference.
    atoms = replaced(ATOMS, 4, "A2 MG -1 0.0 0.0 False", "A2 MG 0 0.0 0.0 True")
    reference = ["0 1.0 2.0 3.0", "1 1.1 2.0 3.0", *(f"{i} nan nan nan" for i in (2, 3, 4))]
    path = structure(tmp_path / "x_generated.cif", atoms=atoms, extra=vectors(REFERENCE, reference))

    record = encode_missing_values(path)

    assert indices(path, REFERENCE) == [0, 1]
    assert record["values"][REFERENCE] == 3


CENTROID = "_condition_ChainCentroid_1_atom"


def test_a_chain_without_a_centroid_leaves_no_row(tmp_path):
    # Chains A (atoms 0, 1) and B (2, 3) have one; chain C (the ion) has none.
    rows = ["0 1.0 2.0 3.0", "1 1.0 2.0 3.0", "2 4.0 2.0 3.0", "3 4.0 2.0 3.0", "4 nan nan nan"]
    path = structure(tmp_path / "x_generated.cif", extra=vectors(CENTROID, rows))

    record = encode_missing_values(path)

    assert record["values"][CENTROID] == 1
    assert indices(path, CENTROID) == [0, 1, 2, 3]


def test_a_centroid_of_part_of_a_chain_is_an_error(tmp_path):
    rows = ["0 1.0 2.0 3.0", "1 nan nan nan", "2 4.0 2.0 3.0", "3 4.0 2.0 3.0", "4 nan nan nan"]
    path = structure(tmp_path / "x_generated.cif", extra=vectors(CENTROID, rows))
    before = path.read_bytes()

    with pytest.raises(ValueError, match="part of chain A"):
        encode_missing_values(path)

    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "category, group, row",
    [
        (COORDINATE, "0", "4 nan nan nan"),
        ("_condition_InternalCoordinate_1_atom", "2", "4 nan nan nan"),
        (REFERENCE, "0", "4 nan nan nan"),
        (REFERENCE, "2", "4 nan nan nan"),
        (REFERENCE, "-1", "4 nan 1.0 nan"),
        ("_condition_other_1_atom", "-1", "4 nan nan nan"),
        ("_annotation_other_1_atom", "-1", "4 nan nan nan"),
    ],
)
def test_a_missing_row_needs_a_reason(tmp_path, category, group, row):
    atoms = replaced(ATOMS, 4, "A2 MG -1", f"A2 MG {group}")
    if category == "_condition_InternalCoordinate_1_atom":
        changes = {"internal": [*INTERNAL[:4], row]}
    else:
        changes = {"internal": INTERNAL[:4], "extra": vectors(category, [row])}
    path = structure(tmp_path / "x_generated.cif", atoms=atoms, **changes)
    before = path.read_bytes()

    with pytest.raises(ValueError, match=category):
        encode_missing_values(path)

    assert path.read_bytes() == before
