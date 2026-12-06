"""Draw-level confidence reading: identity, evidence and definitions on fixture files."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from protrelay.tools.fold.esmfold2.confidence import read_esmfold2_confidence
from protrelay.contracts import Component, Molecule, ToolResult
from protrelay.execution.checkpoints import checkpoint_return
from protrelay.pipeline import read_checkpoint, read_staged_parents, stage_parents
from protrelay.tools.fold import (
    _confidence,
    _request,
    boltz,
    describe_confidence,
    esmfold2,
    opendde,
    protenix,
    read_confidence,
)
from protrelay.tools.fold.esmfold2.confidence import _check_asym_ids
from protrelay.tools.fold.opendde.confidence import read_opendde_native_confidence
from protrelay.tools.fold.protenix.confidence import read_protenix_confidence


def two_proteins(binder="binder", target="target"):
    return Molecule(
        (
            Component("A", "protein", "A", binder),
            Component("B", "protein", "A", target),
        )
    )


def write_cif(path, plddt=0.8):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""data_fixture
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
ATOM 1 C CA ALA A A 1 1 2 3 {plddt * 100:.2f}
ATOM 2 C CA ALA B B 1 1 3 3 {plddt * 100:.2f}
""")


def esmfold2_sidecar(roles=("binder", "target"), chains=("A", "B")):
    return {
        "schema_version": 2,
        "token_schema": "esmfold2-native-chaininfo-v1",
        "plddt_scale": "0-1",
        "pae_units": "angstrom",
        "tokens": [
            {
                "chain": chain,
                "role": role,
                "polymer": "protein",
                "residue": 1,
                "ccd": "ALA",
                "native_token_index": index,
                "native_asym_id": index,
                "atom_start": index,
                "atom_count": 1,
            }
            for index, (chain, role) in enumerate(zip(chains, roles, strict=True))
        ],
        "ptm": 0.7,
        "iptm": 0.6,
        "pair_chains_iptm": None,
    }


def esmfold2_group(tmp_path, molecule, sidecar=None, pae=True):
    inv = esmfold2.prepare({"molecule": molecule.to_dict(), "name": "fold"}, tmp_path)
    write_cif(Path(inv.expected["structure"]))
    Path(inv.expected["confidence"]).write_text(json.dumps(sidecar or esmfold2_sidecar()))
    arrays = {"plddt": np.full(2, 0.8)}
    if pae:
        arrays["pae"] = np.array([[1.0, 5.0], [6.0, 2.0]])
    np.savez(inv.expected["confidence_arrays"], **arrays)
    return inv


@pytest.mark.parametrize(
    "exchange",
    [
        {"roles": ("target", "binder")},
        {"chains": ("B", "A")},
        {"roles": ("target", "binder"), "chains": ("B", "A")},
    ],
    ids=["roles", "chains", "both"],
)
def test_esmfold2_sidecar_with_exchanged_labels_is_not_complete(tmp_path, exchange):
    inv = esmfold2_group(tmp_path, two_proteins())
    assert esmfold2.collect(inv, "m").state == "complete"
    swapped = esmfold2_sidecar(**exchange)
    Path(inv.expected["confidence"]).write_text(json.dumps(swapped))
    result = esmfold2.collect(inv, "m")
    assert result.state == "failed"
    assert result.metadata["draws"][0]["error"]


def esmfold2_reader(inv, roles):
    return read_esmfold2_confidence(
        Path(inv.expected["structure"]),
        Path(inv.expected["confidence_arrays"]),
        Path(inv.expected["confidence"]),
        roles,
    )


@pytest.mark.parametrize("sequences", [("A", "A"), ("A", "G")], ids=["same", "distinct"])
def test_esmfold2_reader_itself_refuses_exchanged_or_unknown_role_labels(tmp_path, sequences):
    molecule = Molecule(
        (
            Component("A", "protein", sequences[0], "binder"),
            Component("B", "protein", sequences[1], "target"),
        )
    )
    roles = {"binder": "A", "target": "B"}
    inv = esmfold2_group(tmp_path, molecule)
    assert [t["role"] for t in esmfold2_reader(inv, roles).tokens] == ["binder", "target"]
    for sidecar in (
        esmfold2_sidecar(roles=("target", "binder")),
        esmfold2_sidecar(roles=("binder", "binder")),
        esmfold2_sidecar(roles=("binder", "someone")),
        esmfold2_sidecar(roles=("", "target")),
        esmfold2_sidecar(roles=(["binder"], "target")),
    ):
        Path(inv.expected["confidence"]).write_text(json.dumps(sidecar))
        with pytest.raises(ValueError, match="role label"):
            esmfold2_reader(inv, roles)
    # Instance-addressed reads (repeated roles) accept the molecular role as a label.
    Path(inv.expected["confidence"]).write_text(
        json.dumps(esmfold2_sidecar(roles=("enzyme", "enzyme")))
    )
    assert len(esmfold2_reader(inv, {"A": "A", "B": "B"}).tokens) == 2
    with pytest.raises(ValueError, match="role label"):
        esmfold2_reader(inv, roles)
    Path(inv.expected["confidence"]).write_text(json.dumps(esmfold2_sidecar(roles=("B", "A"))))
    with pytest.raises(ValueError, match="role label"):
        esmfold2_reader(inv, {"A": "A", "B": "B"})
    for label in ("", None, 3, True, 1.5, {"role": "enzyme"}):
        Path(inv.expected["confidence"]).write_text(
            json.dumps(esmfold2_sidecar(roles=("enzyme", label)))
        )
        with pytest.raises(ValueError, match="role label"):
            esmfold2_reader(inv, {"A": "A", "B": "B"})


@pytest.mark.parametrize("mode", ["role", "instance"])
@pytest.mark.parametrize("which", [(0,), (1,), (0, 1)], ids=["first", "second", "all"])
@pytest.mark.parametrize("label", ["null", "absent", "empty", "integer", "list"])
def test_esmfold2_reader_requires_a_string_label_on_every_token(tmp_path, mode, which, label):
    molecule = two_proteins() if mode == "role" else two_proteins("enzyme", "enzyme")
    keys = ("binder", "target") if mode == "role" else ("enzyme", "enzyme")
    roles = {"binder": "A", "target": "B"} if mode == "role" else {"A": "A", "B": "B"}
    sidecar = esmfold2_sidecar(roles=keys)
    for index in which:
        token = sidecar["tokens"][index]
        if label == "absent":
            del token["role"]
        else:
            token["role"] = {"null": None, "empty": "", "integer": 3, "list": ["x"]}[label]
    inv = esmfold2_group(tmp_path, molecule, sidecar)
    with pytest.raises(ValueError, match="role label"):
        esmfold2_reader(inv, roles)
    result = esmfold2.collect(inv, "m")
    assert result.state == "failed"
    assert result.metadata["draws"][0]["error"]


def test_esmfold2_native_asym_ids_name_one_chain_each(tmp_path):
    inv = esmfold2_group(tmp_path, two_proteins())
    shared = esmfold2_sidecar()
    for token in shared["tokens"]:
        token["native_asym_id"] = 0
    Path(inv.expected["confidence"]).write_text(json.dumps(shared))
    result = esmfold2.collect(inv, "m")
    assert result.state == "failed"
    assert "asym" in result.metadata["draws"][0]["error"]
    split = esmfold2_sidecar()
    split["tokens"].append({**split["tokens"][0], "native_asym_id": 9})
    with pytest.raises(ValueError, match="multiple native asym IDs"):
        _check_asym_ids(split["tokens"])


def test_esmfold2_sidecar_without_asym_ids_is_read(tmp_path):
    inv = esmfold2_group(tmp_path, two_proteins())
    plain = esmfold2_sidecar()
    for token in plain["tokens"]:
        del token["native_asym_id"]
    Path(inv.expected["confidence"]).write_text(json.dumps(plain))
    assert esmfold2.collect(inv, "m").state == "complete"


PAE = np.array([[1.0, 5.0], [6.0, 2.0]])


def protenix_group(adapter, tmp_path, molecule, *, frame=True, pae=True, **spec):
    """Two protein instances A and B, one token each, in the Protenix full-data layout."""
    inv = adapter.prepare({"molecule": molecule.to_dict(), "name": "fold", **spec}, tmp_path)
    count = inv.settings["settings"]["samples_per_seed"]
    for i in range(count):
        prefix = "" if count == 1 else f"draw_{i}_"
        write_cif(Path(inv.expected[prefix + "structure"]))
        full = {"atom_to_token_idx": [0, 1], "token_asym_id": [0, 1], "atom_plddt": [0.8, 0.8]}
        if pae:
            full["token_pair_pae"] = (PAE + i).tolist()
        if frame:
            full["token_has_frame"] = [True, False]
        Path(inv.expected[prefix + "full_confidence"]).write_text(json.dumps(full))
        summary = {"chain_pair_iptm": [[0.9, 0.3], [0.3, 0.8]], "ptm": 0.5, "iptm": 0.4}
        Path(inv.expected[prefix + "confidence"]).write_text(json.dumps(summary))
    return inv


def rewrite(path, change):
    document = json.loads(Path(path).read_text())
    change(document)
    Path(path).write_text(json.dumps(document))


def test_esmfold2_reading_names_producer_definition_and_availability(tmp_path):
    inv = esmfold2_group(tmp_path, two_proteins())
    result = esmfold2.collect(inv, "m")
    reading = read_confidence(result, 0, instances=two_proteins(), model="esmfold2-full")
    assert (reading.producer, reading.variant, reading.model) == (
        "esmfold2",
        "esmfold2-full",
        "esmfold2-full",
    )
    assert reading.revision is None
    assert reading.layout == "esmfold2-native-chaininfo-v1"
    assert (reading.plddt_definition, reading.plddt_scale) == ("native_token", "0-1")
    assert (reading.pae_unit, reading.pae_availability) == ("angstrom", "present")
    assert reading.pair_iptm_availability == "unavailable"
    assert reading.frame_availability == "unavailable"
    assert (reading.global_iptm, reading.global_ptm) == (0.6, 0.7)
    assert reading.addressing == "role"
    assert [t["role"] for t in reading.native.tokens] == ["binder", "target"]
    assert (reading.draw, reading.native_rank, reading.result_state) == (0, None, "complete")
    assert len(reading.group_digest) == 64
    np.testing.assert_array_equal(reading.native.pae, PAE)


def test_esmfold2_without_pae_reads_as_absent_not_zero(tmp_path):
    inv = esmfold2_group(tmp_path, two_proteins(), pae=False)
    reading = read_confidence(esmfold2.collect(inv, "m"), 0, instances=two_proteins())
    assert reading.native.pae is None
    assert (reading.pae_availability, reading.pae_unit) == ("absent", None)


def test_esmfold2_fast_variant_is_kept_and_checked(tmp_path):
    inv = esmfold2.prepare({"molecule": two_proteins().to_dict(), "variant": "fast"}, tmp_path)
    assert inv.tool == "esmfold2-fast"
    write_cif(Path(inv.expected["structure"]))
    Path(inv.expected["confidence"]).write_text(json.dumps(esmfold2_sidecar()))
    np.savez(inv.expected["confidence_arrays"], plddt=np.full(2, 0.8), pae=PAE)
    result = esmfold2.collect(inv, "m")
    reading = read_confidence(result, 0, instances=two_proteins(), variant="esmfold2-fast")
    assert (reading.producer, reading.variant) == ("esmfold2", "esmfold2-fast")
    with pytest.raises(ValueError, match="variant"):
        read_confidence(result, 0, instances=two_proteins(), variant="esmfold2-full")


def test_exchanged_role_is_rejected_by_read_confidence_even_on_a_forged_result(tmp_path):
    inv = esmfold2_group(tmp_path, two_proteins())
    result = esmfold2.collect(inv, "m")
    swapped = esmfold2_sidecar(roles=("target", "binder"))
    Path(inv.expected["confidence"]).write_text(json.dumps(swapped))
    forged = ToolResult(
        result.member_id,
        result.tool,
        "complete",
        tuple(type(a).from_path(a.role, Path(a.path)) for a in result.artifacts),
        result.metadata,
    )
    with pytest.raises(ValueError, match="role label"):
        read_confidence(forged, 0, instances=two_proteins())
    with pytest.raises(ValueError, match="Content changed"):
        read_confidence(result, 0, instances=two_proteins())


def test_a_sidecar_without_role_labels_is_not_read(tmp_path):
    inv = esmfold2_group(tmp_path, two_proteins())
    result = esmfold2.collect(inv, "m")
    assert result.state == "complete"
    sidecar = esmfold2_sidecar()
    for token in sidecar["tokens"]:
        del token["role"]
    Path(inv.expected["confidence"]).write_text(json.dumps(sidecar))
    failed = esmfold2.collect(inv, "m")
    assert failed.state == "failed"
    assert "role label" in failed.metadata["draws"][0]["error"]
    forged = ToolResult(
        result.member_id,
        result.tool,
        "complete",
        tuple(type(a).from_path(a.role, Path(a.path)) for a in result.artifacts),
        result.metadata,
    )
    with pytest.raises(ValueError, match="role label"):
        read_confidence(forged, 0, instances=two_proteins())


def test_repeated_protein_roles_are_addressed_by_instance(tmp_path):
    molecule = two_proteins("enzyme", "enzyme")
    inv = esmfold2_group(tmp_path / "esm", molecule, esmfold2_sidecar(roles=("enzyme", "enzyme")))
    reading = read_confidence(esmfold2.collect(inv, "m"), 0, instances=molecule)
    assert reading.addressing == "instance"
    assert [t["role"] for t in reading.native.tokens] == ["A", "B"]
    inv = protenix_group(protenix, tmp_path / "ptx", molecule)
    reading = read_confidence(protenix.collect(inv, "m"), 0, instances=molecule)
    assert reading.addressing == "instance"
    assert [t["role"] for t in reading.native.tokens] == ["A", "B"]
    assert reading.instances == {"A": "enzyme", "B": "enzyme"}


def test_opendde_keeps_its_producer_on_the_protenix_layout(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(opendde, tmp_path / "dde", molecule)
    reading = read_confidence(opendde.collect(inv, "m"), 0, instances=molecule)
    assert (reading.producer, reading.variant) == ("opendde", "opendde")
    assert reading.layout == "protenix-full-native-v1"
    assert (reading.plddt_definition, reading.plddt_scale) == ("atom_mean", "0-1")
    assert reading.frame_availability == "present"
    assert reading.pair_iptm_availability == "present"
    inv = protenix_group(protenix, tmp_path / "ptx", molecule)
    reading = read_confidence(protenix.collect(inv, "m"), 0, instances=molecule)
    assert (reading.producer, reading.layout) == ("protenix", "protenix-full-native-v1")
    assert (reading.global_iptm, reading.global_ptm) == (0.4, 0.5)


def test_missing_frame_mask_is_absent_for_the_protenix_layout(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule, frame=False)
    reading = read_confidence(protenix.collect(inv, "m"), 0, instances=molecule)
    assert reading.native.has_frame is None
    assert reading.frame_availability == "absent"


def test_opendde_plddt_only_layout_has_no_pae(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(opendde, tmp_path, molecule, pae=False)
    rewrite(
        inv.expected["full_confidence"],
        lambda d: [d.pop(k) for k in ("atom_to_token_idx", "token_asym_id", "token_has_frame")],
    )
    reading = read_confidence(opendde.collect(inv, "m"), 0, instances=molecule)
    assert reading.layout == "opendde-native-atom-plddt-v1"
    assert (reading.pae_availability, reading.pae_unit) == ("unavailable", None)
    assert reading.plddt_definition == "atom_mean"
    assert (reading.global_iptm, reading.global_iptm_availability) == (0.4, "present")
    assert reading.pair_iptm_availability == "unavailable"


def test_pde_is_never_read_as_pae(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(opendde, tmp_path, molecule)
    rewrite(inv.expected["full_confidence"], lambda d: d.update(token_pair_pde=d["token_pair_pae"]))
    result = opendde.collect(inv, "m")
    assert result.state == "failed"
    assert "PDE is not PAE" in result.metadata["draws"][0]["error"]
    with pytest.raises(ValueError, match="failed"):
        read_confidence(result, 0, instances=molecule)


def test_global_scores_are_unavailable_when_not_carried_and_checked_when_carried(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule)
    rewrite(inv.expected["confidence"], lambda d: (d.pop("ptm"), d.pop("iptm")))
    reading = read_confidence(protenix.collect(inv, "m"), 0, instances=molecule)
    assert (reading.global_ptm, reading.global_ptm_availability) == (None, "unavailable")
    assert (reading.global_iptm, reading.global_iptm_availability) == (None, "unavailable")
    rewrite(inv.expected["confidence"], lambda d: d.update(iptm=1.5))
    with pytest.raises(ValueError, match="global iptm"):
        read_confidence(protenix.collect(inv, "m"), 0, instances=molecule)


def boltz_group(tmp_path, ranks):
    molecule = two_proteins()
    inv = boltz.prepare(
        {
            "molecule": molecule.to_dict(),
            "name": "ens",
            "seed": 7,
            "settings": {"samples_per_seed": len(ranks)},
        },
        tmp_path,
    )
    summary = {
        "iptm": 0.45,
        "ptm": 0.55,
        "pair_chains_iptm": {"0": {"0": 0.9, "1": 0.2}, "1": {"0": 0.2, "1": 0.8}},
    }
    for rank in range(len(ranks)):
        prefix = "" if len(ranks) == 1 else f"draw_{rank}_"
        value = 0.6 + 0.1 * rank
        write_cif(Path(inv.expected[prefix + "structure"]), plddt=value)
        Path(inv.expected[prefix + "confidence"]).write_text(json.dumps(summary))
        np.savez(inv.expected[prefix + "plddt"], plddt=np.full(2, value))
        np.savez(inv.expected[prefix + "pae"], pae=PAE + rank)
    (tmp_path / "native" / "draw-ranks.json").write_text(
        json.dumps(
            {
                "record_id": "ens",
                "seed": 7,
                "samples_per_seed": len(ranks),
                "draw_to_rank": ranks,
            }
        )
    )
    return molecule, inv


def test_boltz_reads_the_draw_ordinal_not_the_native_rank(tmp_path):
    molecule, inv = boltz_group(tmp_path, [1, 0])
    result = boltz.collect(inv, "m")
    assert result.state == "complete"
    first = read_confidence(result, 0, instances=molecule)
    second = read_confidence(result, 1, instances=molecule)
    assert (first.native_rank, second.native_rank) == (1, 0)
    np.testing.assert_allclose(first.native.plddt, 0.7)
    np.testing.assert_allclose(second.native.plddt, 0.6)
    np.testing.assert_array_equal(first.native.pae, PAE + 1)
    assert first.group_digest != second.group_digest
    assert (first.producer, first.plddt_definition) == ("boltz", "native_token")
    assert first.pair_iptm_availability == "present"
    assert first.native.pair_iptm["A"]["B"] == 0.2
    assert (first.global_iptm, first.global_ptm) == (0.45, 0.55)
    assert first.frame_availability == "unavailable"


def test_boltz_rank_metadata_must_match_the_files_and_form_a_permutation(tmp_path):
    molecule, inv = boltz_group(tmp_path, [1, 0])
    result = boltz.collect(inv, "m")
    forged = copy_result(result)
    forged.metadata["draws"][0]["native_rank"] = 0
    with pytest.raises(ValueError, match="permutation"):
        read_confidence(forged, 0, instances=molecule)
    forged = copy_result(result)
    forged.metadata["draws"][0]["native_rank"] = 0
    forged.metadata["draws"][1]["native_rank"] = 1
    with pytest.raises(ValueError, match="native rank"):
        read_confidence(forged, 0, instances=molecule)


def renamed(result, directory):
    """The result with each file copied to <sha256><suffix>, as transport names verified files."""
    directory.mkdir(parents=True, exist_ok=True)
    moved = []
    for artifact in result.artifacts:
        target = directory / f"{artifact.sha256}{Path(artifact.path).suffix}"
        shutil.copy2(artifact.path, target)
        moved.append(replace(artifact, path=str(target)))
    return replace(result, artifacts=tuple(moved))


def same_reading(first, second):
    assert (first.draw, first.native_rank, first.group_digest) == (
        second.draw,
        second.native_rank,
        second.group_digest,
    )
    np.testing.assert_array_equal(first.native.plddt, second.native.plddt)
    np.testing.assert_array_equal(first.native.pae, second.native.pae)
    assert first.native.pair_iptm == second.native.pair_iptm


def transported(tmp_path, result):
    """A return checkpoint of the result, relocated, read back through suffixed views."""
    envelope = {
        "schema_version": 2,
        "kind": "worker_result",
        "shard_id": "s",
        "attempt": "a",
        "task_id": "t",
        "protocol_id": "p",
        "results": [asdict(result)],
    }
    roles = [a.role for a in result.artifacts]
    checkpoint_return(envelope, {"directory": str(tmp_path / "ck"), "roles": roles})
    shutil.copytree(tmp_path / "ck", tmp_path / "moved")
    _, (viewed,) = read_checkpoint(tmp_path / "moved", views=tmp_path / "views")
    return viewed


@pytest.mark.parametrize("ranks", [[0], [0, 1], [1, 0], [2, 0, 1]])
def test_boltz_reads_files_renamed_by_transport(tmp_path, ranks):
    molecule, inv = boltz_group(tmp_path / "native", ranks)
    result = boltz.collect(inv, "m")
    assert result.state == "complete"
    assert [d["native_rank"] for d in result.metadata["draws"]] == ranks
    views = {
        "renamed": renamed(result, tmp_path / "renamed"),
        "checkpoint": transported(tmp_path / "ckpt", result),
    }
    for name, viewed in views.items():
        assert {Path(a.path).stem for a in viewed.artifacts} == {a.sha256 for a in viewed.artifacts}
        for ordinal, rank in enumerate(ranks):
            reading = read_confidence(viewed, ordinal, instances=molecule)
            assert reading.native_rank == rank, name
            np.testing.assert_allclose(reading.native.plddt, 0.6 + 0.1 * rank)
            same_reading(reading, read_confidence(result, ordinal, instances=molecule))


def test_boltz_staged_draw_files_read_back(tmp_path):
    molecule, inv = boltz_group(tmp_path / "native", [1, 0])
    result = boltz.collect(inv, "m")
    staged = stage_parents({a.role: a for a in result.artifacts}, tmp_path / "bundle")
    again = read_staged_parents(tmp_path / "bundle", views=tmp_path / "views")
    assert {k: a.sha256 for k, a in again.items()} == {k: a.sha256 for k, a in staged.items()}
    moved = replace(result, artifacts=tuple(again[a.role] for a in result.artifacts))
    for ordinal in (0, 1):
        same_reading(
            read_confidence(moved, ordinal, instances=molecule),
            read_confidence(result, ordinal, instances=molecule),
        )


def test_boltz_wrong_rank_is_refused_for_renamed_files_too(tmp_path):
    molecule, inv = boltz_group(tmp_path / "native", [1, 0])
    result = boltz.collect(inv, "m")
    viewed = renamed(result, tmp_path / "renamed")
    for ranks in ([0, 0], [2, 0], [1, 1], [-1, 0], [True, 0]):
        forged = copy_result(viewed)
        for row, rank in zip(forged.metadata["draws"], ranks, strict=True):
            row["native_rank"] = rank
        with pytest.raises(ValueError, match="permutation"):
            read_confidence(forged, 0, instances=molecule)
    # A file that still names its rank must name the recorded one, role by role.
    structure = next(a for a in result.artifacts if a.role == "draw_0_structure")
    (one,) = renamed(replace(result, artifacts=(structure,)), tmp_path / "one").artifacts
    partial = replace(
        result, artifacts=tuple(one if a is structure else a for a in result.artifacts)
    )
    assert read_confidence(partial, 0, instances=molecule).native_rank == 1
    forged = copy_result(partial)
    forged.metadata["draws"][0]["native_rank"] = 0
    forged.metadata["draws"][1]["native_rank"] = 1
    with pytest.raises(ValueError, match="native rank"):
        read_confidence(forged, 0, instances=molecule)


def test_boltz_draw_without_a_structure_role_is_not_a_rank_match(tmp_path):
    molecule, inv = boltz_group(tmp_path / "native", [1, 0])
    result = boltz.collect(inv, "m")
    trimmed = replace(
        result, artifacts=tuple(a for a in result.artifacts if a.role != "draw_0_structure")
    )
    with pytest.raises(ValueError, match="native rank"):
        read_confidence(trimmed, 0, instances=molecule)


def copy_result(result):
    return ToolResult(
        result.member_id,
        result.tool,
        result.state,
        result.artifacts,
        json.loads(json.dumps(result.metadata)),
    )


def test_pair_iptm_without_an_axis_map_is_unavailable_not_empty_zero(tmp_path):
    from protrelay.tools.fold.boltz.confidence import read_boltz_confidence

    _, inv = boltz_group(tmp_path, [0])
    roles = {"binder": "A", "target": "B"}
    args = [Path(inv.expected[k]) for k in ("structure", "plddt", "pae", "confidence")]
    mapped = read_boltz_confidence(*args, roles, confidence_chain_map={"0": "A", "1": "B"})
    bare = read_boltz_confidence(*args, roles)
    assert describe_confidence(mapped).pair_iptm_availability == "present"
    reading = describe_confidence(bare)
    assert bare.pair_iptm == {}
    assert reading.pair_iptm_availability == "unavailable"
    assert reading.pae_availability == "present"


def test_single_and_multiple_draws_select_their_own_files(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path / "one", molecule)
    result = protenix.collect(inv, "m")
    assert {a.role for a in result.artifacts} == {"structure", "full_confidence", "confidence"}
    np.testing.assert_array_equal(read_confidence(result, 0, instances=molecule).native.pae, PAE)
    inv = protenix_group(protenix, tmp_path / "two", molecule, settings={"samples_per_seed": 2})
    result = protenix.collect(inv, "m")
    for ordinal in (0, 1):
        reading = read_confidence(result, ordinal, instances=molecule)
        np.testing.assert_array_equal(reading.native.pae, PAE + ordinal)
        assert reading.draw == ordinal
    for bad in (2, -1, True, "0"):
        with pytest.raises(ValueError):
            read_confidence(result, bad, instances=molecule)


def test_changed_or_missing_file_anywhere_in_the_draw_group_is_rejected(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule, settings={"samples_per_seed": 2})
    result = protenix.collect(inv, "m")
    rewrite(inv.expected["draw_1_confidence"], lambda d: d.update(ptm=0.1))
    with pytest.raises(ValueError, match="Content changed for draw_1_confidence"):
        read_confidence(result, 1, instances=molecule)
    assert read_confidence(result, 0, instances=molecule).global_ptm == 0.5
    Path(inv.expected["draw_0_full_confidence"]).unlink()
    with pytest.raises(ValueError, match="cannot be read"):
        read_confidence(result, 0, instances=molecule)


def test_state_and_instance_map_are_checked_first(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule)
    result = protenix.collect(inv, "m")
    for wrong in (
        {"A": "binder", "B": "binder"},
        {"A": "target", "B": "binder"},
        {"A": "binder"},
        {},
    ):
        with pytest.raises(ValueError):
            read_confidence(result, 0, instances=wrong)
    assert read_confidence(result, 0, instances={"A": "binder", "B": "target"}).draw == 0
    rejected = ToolResult("m", result.tool, "rejected", result.artifacts, result.metadata)
    with pytest.raises(ValueError, match="rejected"):
        read_confidence(rejected, 0, instances=molecule)
    missing = protenix.collect(
        protenix.prepare({"molecule": molecule.to_dict()}, tmp_path / "empty"), "m"
    )
    with pytest.raises(ValueError, match="missing"):
        read_confidence(missing, 0, instances=molecule)
    with pytest.raises(ValueError, match="Unknown tool"):
        read_confidence(ToolResult("m", "colabfold-x", "complete"), 0, instances=molecule)


def test_old_readers_keep_their_signatures_and_return_types(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(opendde, tmp_path, molecule)
    args = [Path(inv.expected[k]) for k in ("structure", "full_confidence", "confidence")]
    roles = {"binder": "A", "target": "B"}
    native = read_opendde_native_confidence(*args, roles)
    same = read_protenix_confidence(*args, roles)
    assert type(native) is type(same)
    assert native.schema == "protenix-full-native-v1"
    assert [t["role"] for t in native.tokens] == ["binder", "target"]


def test_a_legacy_native_object_describes_itself_without_guessing_its_producer(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(opendde, tmp_path, molecule)
    args = [Path(inv.expected[k]) for k in ("structure", "full_confidence", "confidence")]
    reading = describe_confidence(read_protenix_confidence(*args, {"binder": "A", "target": "B"}))
    assert (reading.producer, reading.variant) == ("unknown", "unknown")
    assert reading.plddt_definition == "atom_mean"
    assert (reading.draw, reading.group_digest, reading.result_state) == (None, None, None)
    assert (reading.model, reading.revision, reading.addressing) == (None, None, "unknown")
    legacy = type(reading.native)(
        reading.native.tokens,
        None,
        reading.native.plddt,
        {},
        {},
        "unrecorded-layout",
    )
    unknown = describe_confidence(legacy)
    assert unknown.plddt_definition == "unknown"
    assert unknown.layout == "unrecorded-layout"


def forged_complete(result):
    """The result re-hashed after its files changed, with every draw record marked complete."""
    metadata = json.loads(json.dumps(result.metadata))
    for row in metadata["draws"]:
        row["state"] = "complete"
    artifacts = tuple(type(a).from_path(a.role, Path(a.path)) for a in result.artifacts)
    return ToolResult(result.member_id, result.tool, "complete", artifacts, metadata)


def test_native_arrays_are_nonnegative_finite_and_on_the_declared_zero_one_scale():
    pae, plddt = np.ones((2, 2)), np.array([0.5, 0.5])
    assert all(a.shape == s for a, s in zip(_confidence._arrays(pae, plddt, 2), [(2, 2), (2,)]))
    with pytest.raises(ValueError, match="nonnegative"):
        _confidence._arrays(-pae, plddt, 2)
    with pytest.raises(ValueError, match="nonnegative"):
        _confidence._arrays(np.array([[1.0, np.nan], [1.0, 1.0]]), plddt, 2)
    for bad in ([90.0, 80.0], [1.0001, 0.5], [-0.1, 0.5], [np.nan, 0.5], [np.inf, 0.5]):
        with pytest.raises(ValueError, match="0-1"):
            _confidence._arrays(pae, np.array(bad), 2)
    # The closed ends of the declared units are values.
    _confidence._arrays(np.zeros((2, 2)), np.array([0.0, 1.0]), 2)
    with pytest.raises(ValueError, match="dimensions"):
        _confidence._arrays(pae, plddt, 3)


def test_a_boltz_draw_with_negative_pae_or_percent_plddt_is_failed_and_unreadable(tmp_path):
    for label, array, values in (
        ("pae", "pae", -PAE),
        ("plddt", "plddt", np.array([90.0, 80.0])),
    ):
        molecule, inv = boltz_group(tmp_path / label, [0])
        np.savez(inv.expected[array], **{array: values})
        result = boltz.collect(inv, "m")
        assert result.state == "failed"
        error = result.metadata["draws"][0]["error"]
        assert ("nonnegative" if label == "pae" else "0-1") in error
        with pytest.raises(ValueError, match="failed"):
            read_confidence(result, 0, instances=molecule)
        # A result forged complete over the same files meets the same check in the reader.
        with pytest.raises(ValueError, match="nonnegative|0-1"):
            read_confidence(forged_complete(result), 0, instances=molecule)


@pytest.mark.parametrize("bad", [True, False, "0.5", None, [0.5], {"a": 1}, 1.5, -0.1])
@pytest.mark.parametrize("key", ["iptm", "ptm"])
def test_a_global_score_must_be_a_number_in_zero_one_not_a_boolean(tmp_path, key, bad):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule)
    result = protenix.collect(inv, "m")
    rewrite(inv.expected["confidence"], lambda d: d.update({key: bad}))
    reading_of_result = forged_complete(result)
    if bad is None:
        reading = read_confidence(reading_of_result, 0, instances=molecule)
        assert getattr(reading, f"global_{key}_availability") == "unavailable"
        return
    with pytest.raises(ValueError, match=f"global {key} must be a number"):
        read_confidence(reading_of_result, 0, instances=molecule)


def test_a_pair_score_must_be_a_number_not_a_boolean_or_text():
    for bad in (True, False, "0.5", None, 1.5, float("nan")):
        with pytest.raises(ValueError, match="pair ipTM"):
            _confidence._score(bad)
    assert _confidence._score(0) == 0.0 and _confidence._score(np.float32(1.0)) == 1.0


def draws_of(*rows, **settings):
    metadata = {"draws": list(rows)}
    if settings:
        metadata["settings"] = settings
    return ToolResult("m", "protenix", "complete", (), metadata)


def test_draw_ordinals_are_integers_inside_the_recorded_draws():
    rows = [{"ordinal": 0, "state": "complete"}, {"ordinal": 1, "state": "complete"}]
    assert _request.draw_group(draws_of(*rows), 1)[0] is rows[1]
    for bad in (True, False, 1.0, 0.0, "1", None, 2, -1, -2):
        with pytest.raises(ValueError, match="Draw ordinal"):
            _request.draw_group(draws_of(*rows), bad)


def test_the_declared_draw_count_must_equal_the_recorded_draws():
    rows = [{"ordinal": 0, "state": "complete"}, {"ordinal": 1, "state": "complete"}]
    _request.draw_group(draws_of(*rows, samples_per_seed=2), 0)
    for declared in (1, 5, 3):
        with pytest.raises(ValueError, match="declared draw count"):
            _request.draw_group(draws_of(*rows, samples_per_seed=declared), 0)


def test_a_draw_record_must_carry_its_own_position_as_ordinal():
    rows = [{"ordinal": 1, "state": "complete"}, {"ordinal": 0, "state": "complete"}]
    for ordinal in (0, 1):
        with pytest.raises(ValueError, match="carries ordinal"):
            _request.draw_group(draws_of(*rows), ordinal)
    with pytest.raises(ValueError, match="carries ordinal"):
        _request.draw_group(draws_of({"state": "complete"}), 0)


def test_one_draw_cannot_list_the_same_artifact_role_twice(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule, settings={"samples_per_seed": 2})
    result = protenix.collect(inv, "m")
    read_confidence(result, 0, instances=molecule)
    again = next(a for a in result.artifacts if a.role == "draw_1_confidence")
    doubled = ToolResult(
        result.member_id, result.tool, result.state, (*result.artifacts, again), result.metadata
    )
    with pytest.raises(ValueError, match="draw_1_confidence|lists artifact role confidence twice"):
        read_confidence(doubled, 1, instances=molecule)
    assert read_confidence(doubled, 0, instances=molecule).draw == 0


def test_the_record_of_a_draw_must_agree_with_its_native_files(tmp_path):
    molecule = two_proteins()
    inv = protenix_group(protenix, tmp_path, molecule)
    result = protenix.collect(inv, "m")
    assert result.metadata["draws"][0]["schema"] == "protenix-full-native-v1"
    assert result.metadata["draws"][0]["has_pae"] is True
    read_confidence(result, 0, instances=molecule)
    for field, value in (("schema", "boltz-native-v1"), ("has_pae", False)):
        forged = copy_result(result)
        forged.metadata["draws"][0][field] = value
        with pytest.raises(ValueError, match="record differs from its native files"):
            read_confidence(forged, 0, instances=molecule)
    inv = esmfold2_group(tmp_path / "esm", molecule, pae=False)
    result = esmfold2.collect(inv, "m")
    assert result.metadata["draws"][0]["has_pae"] is False
    forged = copy_result(result)
    forged.metadata["draws"][0]["has_pae"] = True
    with pytest.raises(ValueError, match="record differs from its native files"):
        read_confidence(forged, 0, instances=molecule)


def native_tokens(*chains):
    roles = {"A": "binder", "B": "target"}
    return [
        {"chain": c, "residue": "1", "resname": "ALA", "polymer": "protein", "role": roles.get(c)}
        for c in chains
    ]


def test_native_chains_must_be_exactly_the_requested_instances():
    molecule = two_proteins()
    _request.validate_instances(native_tokens("A", "B"), molecule)
    for chains in (("A",), ("A", "B", "C"), ("A", "C"), ("C", "D")):
        with pytest.raises(ValueError, match="chain instances differ"):
            _request.validate_instances(native_tokens(*chains), molecule)


def with_record(result, model=None, revision=None):
    """The result with the record a worker writes of the run: binding source and checkout."""
    execution = {"source": {} if model is None else {"model_name": model}}
    if revision is not None:
        execution["source_revision"] = revision
    return ToolResult(
        result.member_id,
        result.tool,
        result.state,
        result.artifacts,
        {**result.metadata, "execution": execution},
    )


def test_a_boltz_record_names_the_boltz_model_and_no_other(tmp_path):
    molecule, inv = boltz_group(tmp_path, [0])
    result = boltz.collect(inv, "m")
    reading = read_confidence(with_record(result, "boltz2_conf", "a" * 40), 0, instances=molecule)
    assert (reading.model, reading.model_basis) == ("boltz2_conf", "binding")
    assert (reading.revision, reading.revision_basis) == ("a" * 40, "observed")
    for model in ("biohub/ESMFold2", "esmfold2-fast", "opendde_v1", "boltz"):
        with pytest.raises(ValueError, match=rf"model {model!r}.*not a model of boltz"):
            read_confidence(with_record(result, model), 0, instances=molecule)


def test_a_protenix_result_reads_the_model_name_from_the_binding(tmp_path):
    molecule = two_proteins()
    result = protenix.collect(protenix_group(protenix, tmp_path, molecule), "m")
    reading = read_confidence(with_record(result, "protenix-v2"), 0, instances=molecule)
    assert (reading.model, reading.model_basis) == ("protenix-v2", "binding")


def test_opendde_resolves_weight_identity_and_rejects_contradictory_evidence(tmp_path):
    molecule = two_proteins()
    result = opendde.collect(protenix_group(opendde, tmp_path, molecule), "m")
    prepared = {"name": "opendde_v2", "source_sha": "b" * 40, "checkpoint_sha256": "c" * 64}
    metadata = {**result.metadata, "resolved_model": prepared}
    def read(observation=None):
        execution = {"resident": {"ok": True, "metrics": {"resolved_model": observation or {}}}}
        return read_confidence(
            replace(result, metadata={**metadata, "execution": execution}), 0, instances=molecule,
        )
    assert read().checkpoint_basis == "declared"
    reading = read(prepared)
    assert (reading.model, reading.revision, reading.checkpoint_sha256) == tuple(prepared.values())
    assert (reading.model_basis, reading.revision_basis, reading.checkpoint_basis) == ("observed",) * 3
    for key, value in (("name", "opendde_v1"), ("source_sha", "c" * 40), ("checkpoint_sha256", "d" * 64)):
        with pytest.raises(ValueError, match="contradicts"):
            read({**prepared, key: value})


def read_pae(tmp_path, change, **group):
    """Read a one-draw group whose chain B has no frame, after `change` of its summary."""
    inv = protenix_group(protenix, tmp_path, two_proteins(), **group)

    def edit(summary):
        summary["gpde"] = 0.5
        summary["chain_pair_pae_mean"] = [[1.0, None], [None, None]]
        change(summary)

    rewrite(inv.expected["confidence"], edit)
    files = [Path(inv.expected[k]) for k in ("structure", "full_confidence", "confidence")]
    return read_protenix_confidence(*files, {"binder": "A", "target": "B"})


def test_missing_pae_of_undefined_chain_pairs_is_read(tmp_path):
    reading = read_pae(tmp_path / "null", lambda summary: None)
    assert reading.summary["chain_pair_pae_mean"] == [[1.0, None], [None, None]]
    legacy = [[1.0, float("nan")], [float("nan"), float("nan")]]
    reading = read_pae(tmp_path / "nan", lambda s: s.update(chain_pair_pae_mean=legacy))
    assert reading.summary["chain_pair_pae_mean"] == [[1.0, None], [None, None]]


@pytest.mark.parametrize(
    "change",
    [
        {"chain_pair_pae_mean": [[None, None], [None, None]]},
        {"chain_pair_pae_mean": [[1.0, 0.0], [None, None]]},
        {"chain_pair_pae_mean": [[-1.0, None], [None, None]]},
        {"chain_pair_pae_mean": [[1.0, None]]},
        {"gpde": None},
        {"gpde": float("nan")},
        {"chain_pair_iptm": [[0.9, None], [0.3, 0.8]]},
    ],
)
def test_other_missing_or_invented_values_are_refused(tmp_path, change):
    with pytest.raises(ValueError):
        read_pae(tmp_path, lambda summary: summary.update(change))


def test_missing_pae_needs_the_frame_mask(tmp_path):
    with pytest.raises(ValueError, match="token_has_frame"):
        read_pae(tmp_path, lambda summary: None, frame=False)


@pytest.mark.parametrize("matrix", [[[1.0]], [[1.0, -1.0], [2.0, 1.0]]])
def test_chain_pair_pae_without_frame_mask_checks_shape_and_values(tmp_path, matrix):
    with pytest.raises(ValueError, match="PAE|chain_pair_pae"):
        read_pae(tmp_path, lambda s: s.update(chain_pair_pae_mean=matrix), frame=False)


def test_complete_chain_pair_pae_without_frame_mask(tmp_path):
    matrix = [[1.0, 2.0], [3.0, 4.0]]
    reading = read_pae(tmp_path, lambda s: s.update(chain_pair_pae_mean=matrix), frame=False)
    assert reading.summary["chain_pair_pae_mean"] == matrix
