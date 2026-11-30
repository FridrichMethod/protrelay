from pathlib import Path
import subprocess
import sys

import pytest

from protrelay.tools.design import rfd4


SOURCE = """data_bound_ligand
loop_
_entity.id
_entity.type
protein polymer
ligand non-polymer

loop_
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.label_entity_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.pdbx_formal_charge
. . protein A 51 CYS SG S 1.000 2.000 3.000 1.0 ?
. . ligand L 90 LIG C1 C 2.800 2.000 3.000 1.0 0
. . ligand L 90 LIG O1 O 3.800 2.000 3.000 1.0 -1

loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG C1 O1 SING

loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_atom_id
link1 covale A 51 . . CYS SG L 90 . . LIG C1
"""


def test_verifies_bound_ligand_projection_in_memory(tmp_path):
    source = tmp_path / "ligand.cif"
    original = SOURCE.encode("ascii")
    source.write_bytes(original)

    assert rfd4.verify_source_projection(source) is None
    assert source.read_bytes() == original
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("partner", ["L 91 . . LIG C1", "L 90 . . LIG ?"])
def test_rejects_unresolved_ligand_endpoint(tmp_path, partner):
    source = tmp_path / "ligand.cif"
    original = SOURCE.replace("L 90 . . LIG C1", partner).encode("ascii")
    source.write_bytes(original)

    with pytest.raises(ValueError, match="struct_conn endpoint"):
        rfd4.verify_source_projection(source)
    assert source.read_bytes() == original


def test_rejects_ambiguous_connection_without_a_label_atom_column(tmp_path):
    # Only author chain and residue identify the ligand; either atom could be linked.
    source = tmp_path / "ligand.cif"
    original = SOURCE.replace("_struct_conn.ptnr2_label_atom_id\n", "").replace(
        "L 90 . . LIG C1\n", "L 90 . . LIG\n"
    ).encode("ascii")
    source.write_bytes(original)

    with pytest.raises(ValueError, match="struct_conn endpoint"):
        rfd4.verify_source_projection(source)
    assert source.read_bytes() == original


def test_standalone_driver_loads_without_an_installed_package(tmp_path):
    driver = Path(rfd4.__file__).with_name("_rfd4_driver.py")
    subprocess.run(
        [
            sys.executable,
            "-IS",
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])",
            str(driver),
        ],
        cwd=tmp_path,
        check=True,
    )
