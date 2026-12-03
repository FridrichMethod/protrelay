import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from protrelay.tools.fold.opendde.confidence import read_opendde_native_confidence
from protrelay.contracts import Component, Molecule
from protrelay.tools.fold import boltz, esmfold2, opendde, protenix


def molecule():
    return Molecule(
        (
            Component("A", "protein", "A", "enzyme"),
            Component("B", "protein", "A", "enzyme"),
            Component("C", "ligand", "ATP", "substrate"),
            Component("D", "ligand", "ATP", "substrate"),
        )
    ).to_dict()


def write_cif(path):
    path.write_text("""data_fixture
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
ATOM 1 C CA ALA A A 1 1 2 3 80
ATOM 2 C CA ALA B B 1 1 3 3 80
HETATM 3 P P ATP C C 1 2 2 3 80
HETATM 4 P P ATP D D 1 2 3 3 80
""")


def protenix_sidecars(expected):
    coords, full, summary = (
        Path(expected[k]) for k in ("structure", "full_confidence", "confidence")
    )
    coords.parent.mkdir(parents=True, exist_ok=True)
    write_cif(coords)
    full.write_text(
        json.dumps(
            {
                "atom_to_token_idx": [0, 1, 2, 3],
                "token_asym_id": [3, 1, 5, 4],
                "atom_plddt": [0.8] * 4,
                "token_pair_pae": [[10] * 4] * 4,
                "token_has_frame": [True, True, True, False],
            }
        )
    )
    summary.write_text(json.dumps({"chain_pair_iptm": np.eye(4).tolist()}))


@pytest.mark.parametrize("adapter", [opendde, protenix, boltz, esmfold2])
def test_single_owner_and_packaged_driver(adapter, tmp_path):
    spec = {
        "molecule": molecule(),
        "seed": 23,
        "settings": {"samples_per_seed": 3, "dtype": "fp32"},
    }
    inv = adapter.prepare(spec, tmp_path)
    resident = inv.settings["resident"]
    assert resident["request"]["seed"] == 23
    assert resident["compatibility"]["dtype"] == "fp32"
    assert Path(resident["module"]).is_file()
    assert files(adapter).joinpath("lock.json").is_file()
    assert len(inv.expected) == (12 if adapter is boltz else 9)
    assert adapter.collect(inv, "m1").state == "missing"


@pytest.mark.parametrize("adapter", [opendde, protenix])
def test_duplicate_instances_survive_readback(adapter, tmp_path):
    spec = {"molecule": molecule(), "seed": 1}
    inv = adapter.prepare(spec, tmp_path)
    native = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert [next(iter(entity.values()))["id"] for entity in native[0]["sequences"]] == [
        ["A"],
        ["B"],
        ["C"],
        ["D"],
    ]
    protenix_sidecars(inv.expected)
    result = adapter.collect(inv, "sample1")
    assert result.state == "complete"
    assert result.metadata["molecule"] == molecule()
    assert [a.role for a in result.artifacts] == [
        "structure",
        "full_confidence",
        "confidence",
    ]
    for a in result.artifacts:
        a.verify()


def test_native_confidence_frames_axis_order_and_missing_pae(tmp_path):
    inv = opendde.prepare({"molecule": molecule()}, tmp_path)
    protenix_sidecars(inv.expected)
    args = [
        Path(inv.expected[k]) for k in ("structure", "full_confidence", "confidence")
    ]
    roles = {c["instance_id"]: c["instance_id"] for c in molecule()["components"]}
    data = read_opendde_native_confidence(*args, roles)
    assert [t["native_asym_id"] for t in data.tokens] == [3, 1, 5, 4]
    assert data.has_frame.tolist() == [True, True, True, False]
    assert data.pae[0, 1] == 10
    full = json.loads(args[1].read_text())
    full["token_pair_pde"] = full.pop("token_pair_pae")
    args[1].write_text(json.dumps(full))
    assert read_opendde_native_confidence(*args, roles).pae is None
    full["atom_plddt"][1] = 0.3
    args[1].write_text(json.dumps(full))
    assert opendde.collect(inv, "sample").state == "failed"


def test_declarative_input_modes_and_local_features(tmp_path):
    components = molecule()["components"]
    a3m = tmp_path / "a.a3m"
    a3m.write_text(">query\nA\n>homolog\nG\n")
    spec = {
        "molecule": {"components": components[:1]},
        "msa": {"A": {"unpaired": str(a3m)}},
    }
    for adapter in [opendde, boltz, protenix, esmfold2]:
        inv = adapter.prepare(spec, tmp_path / adapter.__name__.rsplit(".", 1)[1])
        assert Path(inv.settings["resident"]["request"]["input"]).is_file()
    with pytest.raises(ValueError, match="Full"):
        esmfold2.prepare({**spec, "variant": "fast"}, tmp_path / "fast")
    template = tmp_path / "template.json"
    template.write_text(
        json.dumps(
            [{"mmcif": "data_structure", "queryIndices": [0], "templateIndices": [10]}]
        )
    )
    inv = protenix.prepare(
        {**spec, "templates": {"A": str(template)}}, tmp_path / "templated"
    )
    assert inv.settings["settings"]["use_template"]
    with pytest.raises(ValueError, match="structural templates"):
        esmfold2.prepare(
            {**spec, "templates": {"A": str(template)}}, tmp_path / "esmtemplate"
        )


def test_esm_full_paired_input_for_arbitrary_instances(tmp_path):
    features = {}
    for name in ("A", "B"):
        p = tmp_path / (name + ".a3m")
        p.write_text(">query\nA\n>homolog key=3\nG\n")
        features[name] = {"paired": str(p)}
    inv = esmfold2.prepare({"molecule": molecule(), "msa": features}, tmp_path / "full")
    native = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert set(native["msa"]["targets"]) == {"A", "B"}
    assert native["msa"]["targets"]["B"]["paired_rows"] == 1
    assert native["chains"][0]["role"] == native["chains"][1]["role"]


def test_boltz_rank_is_mapped_to_diffusion_ordinal(tmp_path):
    inv = boltz.prepare(
        {
            "molecule": molecule(),
            "name": "ensemble",
            "seed": 7,
            "settings": {"samples_per_seed": 2},
        },
        tmp_path,
    )
    summary = {
        "pair_chains_iptm": {str(i): {str(j): 0.2 for j in range(4)} for i in range(4)}
    }
    for i in range(2):
        prefix = f"draw_{i}_"
        coords = Path(inv.expected[prefix + "structure"])
        coords.parent.mkdir(parents=True, exist_ok=True)
        write_cif(coords)
        Path(inv.expected[prefix + "confidence"]).write_text(json.dumps(summary))
        np.savez(inv.expected[prefix + "plddt"], plddt=np.full(4, 0.8))
        np.savez(inv.expected[prefix + "pae"], pae=np.full((4, 4), 2.5))
    assert boltz.collect(inv, "member").state == "missing"
    (tmp_path / "native/draw-ranks.json").write_text(
        json.dumps(
            {
                "record_id": "ensemble",
                "seed": 7,
                "samples_per_seed": 2,
                "draw_to_rank": [1, 0],
            }
        )
    )
    result = boltz.collect(inv, "member")
    assert result.state == "complete"
    assert [r["native_rank"] for r in result.metadata["draws"]] == [1, 0]
    assert {a.role: Path(a.path).name for a in result.artifacts}[
        "draw_0_structure"
    ] == "ensemble_model_1.cif"


@pytest.mark.parametrize("adapter", [protenix, opendde, boltz])
def test_pair_keys_survive_native_input_codec(adapter, tmp_path):
    a3m = tmp_path / "pair.a3m"
    a3m.write_text(">query\nA\n>row key=12\nG\n")
    msa = {i: {"paired": str(a3m), "unpaired": str(a3m)} for i in ("A", "B")}
    inv = adapter.prepare({"molecule": molecule(), "msa": msa}, tmp_path / "fold")
    payload = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    if adapter is boltz:
        for row in payload["sequences"][:2]:
            text = Path(row["protein"]["msa"]).read_text()
            assert text.splitlines()[2:] == ["12,G", "-1,G"]
    else:
        for row in payload[0]["sequences"][:2]:
            text = Path(row["proteinChain"]["pairedMsaPath"]).read_text()
            assert "UniRef100_PROTRELAY_PAIR000000012/" in text


def test_prediction_identity_is_verified_on_native_return(tmp_path):
    inv = opendde.prepare({"molecule": molecule()}, tmp_path)
    protenix_sidecars(inv.expected)
    coords = Path(inv.expected["structure"])
    coords.write_text(coords.read_text().replace("ALA B B", "GLY B B"))
    assert opendde.collect(inv, "m").state == "failed"


def test_native_invalid_marker_keeps_failed_draw_evidence(tmp_path):
    inv = esmfold2.prepare({"molecule": molecule()}, tmp_path)
    marker = Path(inv.expected["structure"]).with_name("invalid.json")
    marker.parent.mkdir(parents=True)
    marker.write_text('{"status": "invalid_confidence"}')
    result = esmfold2.collect(inv, "m")
    assert result.state == "failed"
    assert {a.role for a in result.artifacts} == {"native_invalid"}
