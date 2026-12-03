"""The recorded interface selection is canonical: one selection gives one serialized Measurement.

Fixture evidence: a Boltz draw written by hand on CPU is prepared, collected, read with
`read_confidence`, measured with `confidence_metrics_from_reading`, projected and serialized
with `measurement_document`. No model ran.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics_from_reading
from protrelay.analysis.measurement import measurement_document, project_confidence
from protrelay.contracts import Component, Molecule
from protrelay.tools.fold import boltz, read_confidence

HEAD = """data_fixture
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
"""
NRES = 12
SOURCE = Path(__file__).resolve()


def build_reading(workdir, nres=NRES):
    """Chains A (binder) and B (target) of `nres` residues each, collected and read as draw 0."""
    molecule = Molecule(
        (
            Component("A", "protein", "A" * nres, "binder"),
            Component("B", "protein", "A" * nres, "target"),
        )
    )
    inv = boltz.prepare({"molecule": molecule.to_dict(), "seed": 7}, Path(workdir))
    files = {role: Path(locator) for role, locator in inv.expected.items()}
    files["structure"].parent.mkdir(parents=True, exist_ok=True)
    plddt = [0.5 + 0.01 * k for k in range(2 * nres)]
    atoms = [
        f"ATOM {k + 1} C CA ALA {chain} {chain} {residue} {k} 2 3 {plddt[k] * 100.0:.2f}"
        for k, (chain, residue) in enumerate(
            (chain, residue) for chain in "AB" for residue in range(1, nres + 1)
        )
    ]
    files["structure"].write_text(HEAD + "\n".join(atoms) + "\n")
    files["confidence"].write_text(json.dumps({"pair_chains_iptm": {}}))
    size = 2 * nres
    pae = np.arange(size * size, dtype=float).reshape(size, size) % 7
    np.fill_diagonal(pae, 0.0)
    np.savez(files["plddt"], plddt=np.array(plddt))
    np.savez(files["pae"], pae=pae)
    result = boltz.collect(inv, "canonical-fixture")
    assert result.state == "complete", result.metadata
    return read_confidence(result, 0, instances=molecule)


def rows_of(reading, selection):
    metrics = confidence_metrics_from_reading(
        reading,
        binder_role="binder",
        target_role="target",
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
        interface_residues=selection,
    )
    return metrics, {row.name: row for row in project_confidence(metrics)}


def document_text(rows):
    return json.dumps(measurement_document(rows.values()), sort_keys=True, allow_nan=False)


@pytest.fixture(scope="module")
def reading(tmp_path_factory):
    return build_reading(tmp_path_factory.mktemp("canonical"))


def makers():
    return {
        "list": lambda: [1, 2],
        "reversed": lambda: [2, 1],
        "repeated": lambda: [1, 1, 2, 2, 1],
        "tuple": lambda: (2, 1),
        "strings": lambda: ["2", "1"],
        "set": lambda: {1, 2},
        "string set": lambda: {"2", "1"},
        "iterator": lambda: iter([2, 1, 2]),
        "generator": lambda: (r for r in (1, 2, 1)),
        "numpy array": lambda: np.array([2, 1, 1]),
    }


@pytest.mark.parametrize("name", list(makers()))
def test_one_selection_gives_one_record_whatever_the_order_repeats_or_container(reading, name):
    expected_metrics, expected = rows_of(reading, [1, 2])
    metrics, rows = rows_of(reading, makers()[name]())
    assert metrics["parameters"]["interface_residues"] == ["1", "2"]
    assert metrics["binder_interface_residue_count"] == 2
    for row in ("binder_interface_plddt", "binder_interface_residue_count"):
        assert rows[row].parameters["interface_residues"] == ["1", "2"], row
        assert rows[row].value == expected[row].value, row
    # The persisted documents are the same bytes.
    assert document_text(rows) == document_text(expected)
    assert metrics["parameters"] == expected_metrics["parameters"]


def test_integer_residue_ids_are_recorded_in_numeric_order_not_text_order(reading):
    metrics, rows = rows_of(reading, [10, 2, 1, 11, 2])
    assert metrics["parameters"]["interface_residues"] == ["1", "2", "10", "11"]
    assert rows["binder_interface_residue_count"].parameters["interface_residues"] == [
        "1",
        "2",
        "10",
        "11",
    ]
    assert rows["binder_interface_residue_count"].value == 4
    # An ascending selection keeps the list that it was given as.
    _, ascending = rows_of(reading, [1, 2, 9, 10])
    assert ascending["binder_interface_plddt"].parameters["interface_residues"] == [
        "1",
        "2",
        "9",
        "10",
    ]


def test_a_different_selection_is_still_a_different_record(reading):
    _, one = rows_of(reading, [1])
    _, two = rows_of(reading, [2])
    _, both = rows_of(reading, [1, 2])
    texts = {document_text(rows) for rows in (one, two, both)}
    assert len(texts) == 3
    assert one["binder_interface_plddt"].value != two["binder_interface_plddt"].value
    # An empty selection is not a missing one.
    _, empty = rows_of(reading, iter([]))
    _, missing = rows_of(reading, None)
    assert empty["binder_interface_residue_count"].parameters["interface_residues"] == []
    assert "interface_residues" in missing["binder_interface_residue_count"].parameters
    assert missing["binder_interface_residue_count"].parameters["interface_residues"] is None


def test_the_measured_selection_does_not_depend_on_its_spelling(reading):
    by_number = rows_of(reading, [3, 1])[1]
    by_text = rows_of(reading, ["1", "3", "1"])[1]
    assert by_number["binder_interface_plddt"].value == by_text["binder_interface_plddt"].value
    assert by_number["binder_interface_residue_count"].value == 2
    with pytest.raises(ValueError, match="absent protein residue"):
        rows_of(reading, [1, 99])


def child_document(seed):
    """The serialized Measurement of a set of residue IDs, produced by a fresh interpreter."""
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('canonical_fixture', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "import tempfile\n"
        "with tempfile.TemporaryDirectory() as work:\n"
        "    reading = module.build_reading(work)\n"
        "    selection = {str(r) for r in range(1, 9)}\n"
        "    _, rows = module.rows_of(reading, selection)\n"
        "    print(module.document_text(rows))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    done = subprocess.run(
        [sys.executable, "-c", code, str(SOURCE)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_set_of_strings_gives_the_same_document_under_every_hash_seed():
    documents = {seed: child_document(seed) for seed in (0, 1, 2, 3, 4, 5)}
    assert len(set(documents.values())) == 1, "the document depends on PYTHONHASHSEED"
    recorded = json.loads(documents[0])["measurements"]
    interface = next(m for m in recorded if m["name"] == "binder_interface_residue_count")
    assert interface["parameters"]["interface_residues"] == [str(r) for r in range(1, 9)]
    # The set of the child really is hash ordered: its own order differs between seeds.
    orders = set()
    for seed in (0, 1, 2, 3, 4, 5):
        probe = subprocess.run(
            [sys.executable, "-c", "print(list({str(r) for r in range(1, 9)}))"],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        )
        orders.add(probe.stdout)
    assert len(orders) > 1
