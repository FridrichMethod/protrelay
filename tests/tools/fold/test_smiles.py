import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from protrelay.contracts import Component, Molecule
from protrelay.pipeline import prediction_id
from protrelay.tools.ensemble.bioemu2 import native_system
from protrelay.tools.fold import boltz, esmfold2, opendde, protenix
from protrelay.tools.fold.esmfold2._esmfold2_driver import consumption_receipt, native_inputs

SMILES = "N[C@@H](C)C(=O)[O-]"


def test_ccd_prediction_compatibility_and_representation_identity():
    legacy = {"components": [{"instance_id": "L", "kind": "ligand", "value": "CO", "role": "lig"}]}
    old = Molecule.from_dict(legacy)
    explicit = Molecule((Component("L", "ligand", "CO", "lig", encoding="ccd"),))
    smiles = Molecule((Component("L", "ligand", "CO", "lig", encoding="smiles"),))
    charged = Molecule((Component("L", "ligand", "C[O-]", "lig", encoding="smiles"),))
    assert old == explicit
    assert explicit.to_dict() == legacy
    assert prediction_id(old, {"seed": 1}) == (
        "6469291c621cc04d5eab34e094776ce7ba565875145fffec58e93997a626bafa"
    )
    assert len({prediction_id(m, {"seed": 1}) for m in [old, explicit, smiles, charged]}) == 3
    assert Molecule.from_dict(smiles.to_dict()) == smiles
    with pytest.raises(ValueError, match="requires a CCD"):
        native_system(smiles.to_dict()["components"])


@pytest.mark.parametrize(
    "kind,value,encoding",
    [
        ("protein", "A", "smiles"),
        ("protein", "A", "ccd"),
        ("ligand", "CO", "infer"),
        ("ligand", "   ", "smiles"),
    ],
)
def test_invalid_components(kind, value, encoding):
    with pytest.raises(ValueError):
        Component("A", kind, value, "lig", encoding=encoding)


def test_boltz_preserves_distinct_encodings_with_identical_literals(tmp_path):
    mol = Molecule(
        (
            Component("A", "ligand", "CO", "a"),
            Component("B", "ligand", "CO", "b", encoding="smiles"),
        )
    )
    inv = boltz.prepare({"molecule": mol}, tmp_path)
    rows = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert rows["sequences"] == [
        {"ligand": {"id": "A", "ccd": ["CO"]}},
        {"ligand": {"id": "B", "smiles": "CO"}},
    ]


def test_boltz_interleaved_copies_retain_native_asym_ids():
    mol = Molecule(
        (
            Component("A", "protein", "GA", "a"),
            Component("L", "ligand", "CO", "lig", "smiles"),
            Component("B", "protein", "F", "b"),
            Component("M", "ligand", "CO", "lig", "smiles"),
        )
    )
    assert boltz._native_chain_map(mol.to_dict()["components"]) == {
        "0": "A",
        "1": "L",
        "2": "M",
        "3": "B",
    }


def test_esm_consumed_checks_native_representation():
    payload = {"chains": [{"id": "B", "type": "ligand", "role": "lig", "smiles": SMILES}]}

    def ligand(**kwargs):
        return SimpleNamespace(ccd=None, **kwargs)

    sequences = native_inputs(payload, None, ligand, None)
    assert consumption_receipt(payload, sequences)["chains"] == payload["chains"]
    sequences[0].ccd = ["ALA"]
    with pytest.raises(ValueError, match="consumed SMILES"):
        consumption_receipt(payload, sequences)


def test_source_indices_retain_positions_across_explicit_h_removal(tmp_path):
    mol = Molecule((Component("B", "ligand", "[H][C@@](F)(Cl)C", "lig", "smiles"),))
    inv = protenix.prepare({"molecule": mol}, tmp_path)
    atoms = inv.settings["smiles_inputs"]["B"]["atoms"]
    assert {k: a["atom"] for k, a in atoms.items()} == {"1": "C1", "2": "F1", "3": "CL1", "4": "C2"}


@pytest.mark.parametrize("adapter", [boltz, protenix, opendde, esmfold2])
def test_charged_chiral_readback_per_instance(tmp_path, adapter):
    mol = Molecule(tuple(Component(chain, "ligand", SMILES, "lig", "smiles") for chain in "BD"))
    inv = adapter.prepare({"molecule": mol}, tmp_path)
    input_path = Path(inv.settings["resident"]["request"]["input"])
    native = json.loads(input_path.read_text())
    if adapter is boltz:
        assert native["sequences"] == [{"ligand": {"id": c, "smiles": SMILES}} for c in "BD"]
    elif adapter is esmfold2:
        assert native["chains"] == [
            {"id": c, "type": "ligand", "role": "lig", "smiles": SMILES} for c in "BD"
        ]
    else:
        assert native[0]["sequences"] == [
            {"ligand": {"id": [c], "count": 1, "ligand": SMILES}} for c in "BD"
        ]
    coords = Path(inv.expected["structure"])
    coords.parent.mkdir(parents=True)
    columns = "id type_symbol label_atom_id label_comp_id label_asym_id auth_asym_id auth_seq_id Cartn_x Cartn_y Cartn_z B_iso_or_equiv"
    lines = ["data_fixture", "loop_", *["_atom_site." + name for name in columns.split()]]
    tokens = []
    count = 12
    names = (
        ["N10", "C12", "C11", "C9", "O7", "O8"]
        if adapter in (boltz, esmfold2)
        else ["N1", "C1", "C2", "C3", "O1", "O2"]
    )
    for copy, chain in enumerate("BD"):
        residue = {boltz: "LIG1", esmfold2: "LIG"}.get(adapter, f"l{copy + 1:02d}")
        for name in names:
            index = len(tokens)
            lines.append(f"{index + 1} {name[0]} {name} {residue} {chain} {chain} 1 0 1 2 80")
            tokens.append(
                {
                    "chain": chain,
                    "role": "lig",
                    "ccd": residue,
                    "native_token_index": index,
                    "polymer": "ligand",
                    "residue": 1,
                    "atom_count": 1,
                }
            )
    coords.write_text("\n".join(lines) + "\n")
    confidence = Path(inv.expected["confidence"])
    if adapter is boltz:
        confidence.write_text(json.dumps({"pair_chains_iptm": {}}))
        np.savez(inv.expected["pae"], pae=np.ones((count, count)))
        np.savez(inv.expected["plddt"], plddt=np.full(count, 0.8))
    elif adapter is esmfold2:
        confidence.write_text(
            json.dumps(
                {
                    "token_schema": "esmfold2-native-chaininfo-v1",
                    "plddt_scale": "0-1",
                    "pae_units": "angstrom",
                    "tokens": tokens,
                    "consumed": {"chains": native["chains"]},
                }
            )
        )
        np.savez(inv.expected["confidence_arrays"], plddt=np.full(count, 0.8))
    else:
        confidence.write_text(json.dumps({"chain_pair_iptm": [[1, 1], [1, 1]]}))
        Path(inv.expected["full_confidence"]).write_text(
            json.dumps(
                {
                    "atom_to_token_idx": list(range(count)),
                    "token_asym_id": [0] * 6 + [1] * 6,
                    "atom_plddt": [0.8] * count,
                    "token_pair_pae": [[3.0] * count] * count,
                }
            )
        )
    result = adapter.collect(inv, "two")
    assert result.state == "complete", result.metadata
    maps = result.metadata["draws"][0]["smiles_atom_maps"]
    for offset, chain in enumerate("BD"):
        assert maps[chain]["5"] == {"atom": names[5], "element": "O", "token_index": offset * 6 + 5}
    original = coords.read_text()
    coords.write_text(original.replace(f"O {names[5]} ", f"C {names[5]} ", 1))
    assert adapter.collect(inv, "wrong-element").state == "failed"
    coords.write_text(original)
    input_path.write_text(input_path.read_text().replace("[O-]", "O"))
    assert adapter.collect(inv, "changed-chemistry").state == "failed"
