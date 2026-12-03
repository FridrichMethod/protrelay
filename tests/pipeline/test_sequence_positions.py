"""Fixed and redesigned positions through prepare, collect, the sequence view and apply_draw.

The calls are the real `ligandmpnn.prepare`, `ligandmpnn.collect`, `sequence_view` and
`apply_draw` on CPU; the native FASTA files are stand-ins written to the paths the call expects,
and the molecule is the caller's own. A draw that changes a residue the request did not release
(a `fixed_residues` entry, a residue outside `redesigned_residues`, a chain that is not designed)
must be refused at the earliest public point with the chain, the position and the residue named.
Fixture evidence for the readers only: no native tool ran.
"""

import dataclasses
from pathlib import Path

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.pipeline import apply_draw, sequence_view

ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]
BINDER = "GGGG"


class Call:
    """A binder `GGGG` (chain A) handed over as a PDB or as the RFD4 mmCIF fixture."""

    def __init__(self, selection, tmp_path, kind, **selectors):
        self.selection, self.tmp_path, self.kind = selection, tmp_path, kind
        if kind == "pdb":
            rows = [("A", i, "", "GLY") for i in range(1, 5)]
            backbone = str(selection.write_pdb(tmp_path / "binder.pdb", rows))
            self.tail, self.view_kwargs = "", {"chain_order": ["A"], "designed_chains": ["A"]}
        else:
            backbone = "producers/rfd4_backbone.cif"
            self.tail, self.view_kwargs = ":SLVT", {}
        self.invocation = selection.prepare(tmp_path, backbone, plan=ONE, **selectors)

    def collect(self, draw, native=BINDER):
        return self.selection.collect(
            self.invocation, native + self.tail, [[draw + self.tail]], temperature=0.1
        )

    def view(self, result):
        return sequence_view(result, **self.view_kwargs)

    def forge(self, result, draw):
        """The result with its FASTA replaced and registered again, as if collect had missed it."""
        seed = self.invocation.settings["seed"]
        text = self.selection.fasta_text(
            BINDER + self.tail, [draw + self.tail], temperature=0.1, seed=seed
        )
        forged = self.selection.reregister(result, self.tmp_path, {"sequences": text})
        metadata = {**forged.metadata, "draws": [draw + self.tail]}
        return dataclasses.replace(forged, metadata=metadata)

    def molecule(self):
        parts = [Component("A", "protein", BINDER, "binder")]
        if self.kind == "cif":
            parts.append(Component("B", "protein", "SLVT", "target"))
        return Molecule(tuple(parts))

    def apply(self, draw):
        instances = {"A": "A", "B": "B"} if self.kind == "cif" else {"A": "A"}
        return apply_draw(self.molecule(), draw, instances)


@pytest.fixture(params=["pdb", "cif"])
def kind(request):
    return request.param


def refused(result, *fragments):
    assert result.state == "failed", (result.state, result.metadata)
    for fragment in fragments:
        assert fragment in result.metadata["reason"], result.metadata["reason"]


def test_a_fixed_residue_that_a_draw_changes_is_refused_at_collect(tmp_path, selection, kind):
    call = Call(selection, tmp_path, kind, fixed_residues=["A1"])
    refused(call.collect("AGGG"), "chain A position 1 (A1)", "changed from G to A")


def test_a_residue_outside_the_redesigned_set_is_refused_at_collect(tmp_path, selection, kind):
    call = Call(selection, tmp_path, kind, redesigned_residues=["A2"])
    refused(call.collect("AGGG"), "chain A position 1 (A1)", "outside redesigned_residues")
    refused(call.collect("GGAG"), "chain A position 3 (A3)", "outside redesigned_residues")
    refused(call.collect("GAGA"), "chain A position 4 (A4)")


def test_the_unchanged_positive_controls_reach_the_molecule(tmp_path, selection, kind):
    fixed = Call(selection, tmp_path / "f", kind, fixed_residues=["A1"])
    result = fixed.collect("GAAS")
    assert result.state == "complete", result.metadata
    (draw,) = fixed.view(result).draws
    assert draw.sequences["A"] == "GAAS" and draw.fixed_positions == (("A", ((0, "A1"),)),)
    assert fixed.apply(draw).components[0].value == "GAAS"

    only = Call(selection, tmp_path / "r", kind, redesigned_residues=["A2", "A4"])
    result = only.collect("GCGW")
    assert result.state == "complete", result.metadata
    (draw,) = only.view(result).draws
    assert [i for i, _ in dict(draw.fixed_positions)["A"]] == [0, 2]
    assert only.apply(draw).components[0].value == "GCGW"

    plain = Call(selection, tmp_path / "p", kind)
    result = plain.collect("AAAA")
    assert result.state == "complete" and "fixed_positions" not in result.metadata
    (draw,) = plain.view(result).draws
    assert draw.fixed_positions == () and plain.apply(draw).components[0].value == "AAAA"


@pytest.mark.parametrize(
    ("selectors", "draw", "position"),
    [
        ({"fixed_residues": ["A1"]}, "AGGG", "chain A position 1 (A1)"),
        ({"redesigned_residues": ["A2"]}, "GGAG", "chain A position 3 (A3)"),
    ],
)
def test_the_view_refuses_a_result_that_collect_did_not_check(
    tmp_path, selection, kind, selectors, draw, position
):
    call = Call(selection, tmp_path, kind, **selectors)
    good = call.collect("GAGG")
    assert good.state == "complete", good.metadata
    with pytest.raises(ValueError, match=position.replace("(", r"\(").replace(")", r"\)")):
        call.view(call.forge(good, draw))


@pytest.mark.parametrize(
    ("selectors", "tampered", "position"),
    [
        ({"fixed_residues": ["A1"]}, "AGGG", "position 1 (A1)"),
        ({"redesigned_residues": ["A2"]}, "GGAG", "position 3 (A3)"),
    ],
)
def test_apply_draw_refuses_a_draw_changed_after_the_view(
    tmp_path, selection, kind, selectors, tampered, position
):
    call = Call(selection, tmp_path, kind, **selectors)
    result = call.collect("GAGG")
    assert result.state == "complete", result.metadata
    (draw,) = call.view(result).draws
    chains = (("A", tampered), *draw.chains[1:])
    bad = dataclasses.replace(draw, chains=chains, designed=(("A", tampered),))
    with pytest.raises(
        ValueError, match=r"Designed chain A .*" + position.replace("(", r"\(").replace(")", r"\)")
    ):
        call.apply(bad)
    assert call.apply(draw).components[0].value == "GAGG"


def test_a_pdb_result_states_the_positions_and_a_malformed_statement_is_refused(
    tmp_path, selection
):
    call = Call(selection, tmp_path, "pdb", fixed_residues=["A1", "A4"])
    result = call.collect("GAAG")
    assert result.metadata["fixed_positions"] == {"A": [[0, "A1"], [3, "A4"]]}
    for statement in ({"Z": [[0, "A1"]]}, {"A": [[0]]}, {"A": [["x", "A1"]]}, {"A": []}, [1]):
        broken = dataclasses.replace(
            result, metadata={**result.metadata, "fixed_positions": statement}
        )
        with pytest.raises(ValueError, match="fixed_positions"):
            call.view(broken)


def test_a_fixed_chain_that_a_draw_changes_is_refused_at_collect(tmp_path, selection):
    call = Call(selection, tmp_path, "cif")
    result = selection.collect(call.invocation, "GGGG:SLVT", [["GGGG:SLVA"]], temperature=0.1)
    refused(result, "fixed chain B differs from the native record")
    assert call.collect("AAAA").state == "complete"


@pytest.mark.parametrize("selectors", [{}, {"fixed_residues": ["A1"]}])
def test_a_pdb_call_compares_the_chains_it_does_not_design_whole(tmp_path, selection, selectors):
    """design_clean.pdb holds A (designed) and B: with or without selectors B stays native."""
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE, **selectors)
    view = {"chain_order": ["A", "B"], "designed_chains": ["A"]}
    refused(
        selection.collect(invocation, "AGS:AGS", [["AGS:ASS"]], temperature=0.1),
        "fixed chain B differs from the native record",
    )
    refused(
        selection.collect(invocation, "AGS:AGS", [["AGS:AG"]], temperature=0.1),
        "chain B length differs from the native record",
    )
    ok = selection.collect(invocation, "AGS:AGS", [["ASS:AGS"]], temperature=0.1)
    assert ok.state == "complete", ok.metadata
    assert sequence_view(ok, **view).draws[0].sequences == {"A": "ASS", "B": "AGS"}
    # the same draw in a FASTA that collect did not see is refused by the view as well
    forged = selection.reregister(
        ok,
        tmp_path,
        {"sequences": selection.fasta_text("AGS:AGS", ["AGS:ASS"], temperature=0.1, seed=111)},
    )
    forged = dataclasses.replace(forged, metadata={**forged.metadata, "draws": ["AGS:ASS"]})
    with pytest.raises(ValueError, match="fixed chain B"):
        sequence_view(forged, **view)


def test_the_whole_chain_comparison_leaves_a_record_that_is_not_the_pdb_to_the_stand_ins(
    tmp_path, selection
):
    """The native record is the reference, not the PDB: a stand-in with the PDB's chain count."""
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE)
    result = selection.collect(invocation, "WWWW:KK", [["AGSS:KK"]], temperature=0.1)
    assert result.state == "complete", result.metadata
    refused(
        selection.collect(invocation, "WWWW:KK", [["AGSS:KA"]], temperature=0.1),
        "fixed chain B differs from the native record",
    )
    # another number of chains than the PDB holds cannot be mapped to chains: left unchecked
    assert selection.collect(invocation, "AGSS", [["GGSS"]], temperature=0.1).state == "complete"


def test_a_pdb_call_without_its_input_at_hand_compares_nothing_whole(tmp_path, selection):
    path = selection.write_pdb(
        tmp_path / "two.pdb", [("A", 1, "", "GLY"), ("A", 2, "", "GLY"), ("B", 1, "", "GLY")]
    )
    invocation = selection.prepare(tmp_path, str(path), plan=ONE)
    path.unlink()
    result = selection.collect(invocation, "GG:G", [["GG:A"]], temperature=0.1)
    assert result.state == "complete", result.metadata


def test_the_numbering_of_multi_character_chains_names_the_source_residue(tmp_path, selection):
    call = {
        "chains": ("AA",),
        "structure": {"chain_map": {"AA": "B", "BB": "C"}},
        "plan": ONE,
        "fixed_residues": ["AA:2"],
    }
    invocation = selection.prepare(tmp_path, "multichar_chains.cif", **call)
    native = "VL:AGS:KD"
    bad = selection.collect(invocation, native, [["VL:ASS:KD"]], temperature=0.1)
    refused(bad, "chain B position 2 (B2, source AA:2)", "changed from G to S")
    other = selection.collect(invocation, native, [["VL:GGA:KD"]], temperature=0.1)
    assert other.state == "complete", other.metadata
    view = sequence_view(other)
    (draw,) = view.draws
    assert draw.fixed_positions == (("B", ((1, "B2, source AA:2"),)),)
    molecule = Molecule(
        (
            Component("A", "protein", "VL", "x"),
            Component("B", "protein", "AGS", "binder"),
            Component("C", "protein", "KD", "y"),
        )
    )
    placed = apply_draw(molecule, draw, {"A": "A", "B": "B", "C": "C"})
    assert [c.value for c in placed.components] == ["VL", "GGA", "KD"]
    forged = dataclasses.replace(
        draw, chains=(("A", "VL"), ("B", "ASS"), ("C", "KD")), designed=(("B", "ASS"),)
    )
    with pytest.raises(ValueError, match=r"Designed chain B position 2 \(B2, source AA:2\)"):
        apply_draw(molecule, forged, {"A": "A", "B": "B", "C": "C"})


def test_insertion_codes_and_negative_numbers_are_named_in_the_native_grammar(tmp_path, selection):
    native = "AGSVLIT"  # author numbers -2 -1 0 1 1A 1B 2
    fixed = selection.prepare(
        tmp_path / "f", "negative_insertion.cif", plan=ONE, fixed_residues=["A1A", "A-1"]
    )
    refused(
        selection.collect(fixed, native, [["AGSVAIT"]], temperature=0.1),
        "chain A position 5 (A1A)",
        "changed from L to A",
    )
    refused(selection.collect(fixed, native, [["AASVLIT"]], temperature=0.1), "(A-1)")
    ok = selection.collect(fixed, native, [["SGAVLVA"]], temperature=0.1)
    assert ok.state == "complete", ok.metadata
    (draw,) = sequence_view(ok).draws
    assert [label for _, label in dict(draw.fixed_positions)["A"]] == ["A-1", "A1A"]

    only = selection.prepare(
        tmp_path / "r", "negative_insertion.cif", plan=ONE, redesigned_residues=["A1B", "A0"]
    )
    refused(
        selection.collect(only, native, [["SGSVLIT"]], temperature=0.1), "chain A position 1 (A-2)"
    )
    refused(selection.collect(only, native, [["AGSAAIT"]], temperature=0.1), "position 4 (A1)")
    assert selection.collect(only, native, [["AGAVLVT"]], temperature=0.1).state == "complete"


def test_chains_with_one_sequence_are_told_apart_by_their_residues(tmp_path, selection):
    native = "AGS:AGS"
    invocation = selection.prepare(
        tmp_path, "identical_chains.cif", chains=("A", "B"), plan=ONE, fixed_residues=["B2"]
    )
    ok = selection.collect(invocation, native, [["ASS:AGA"]], temperature=0.1)
    assert ok.state == "complete", ok.metadata
    refused(
        selection.collect(invocation, native, [["AGS:ASS"]], temperature=0.1),
        "chain B position 2 (B2)",
    )
    forged = selection.reregister(
        ok,
        tmp_path,
        {"sequences": selection.fasta_text(native, ["AGS:ASS"], temperature=0.1, seed=111)},
    )
    forged = dataclasses.replace(forged, metadata={**forged.metadata, "draws": ["AGS:ASS"]})
    with pytest.raises(ValueError, match=r"chain B position 2 \(B2\)"):
        sequence_view(forged)

    pdb = selection.prepare(
        tmp_path / "pdb", "design_clean.pdb", chains=("A", "B"), plan=ONE, fixed_residues=["B2"]
    )
    result = selection.collect(pdb, native, [["AGS:ASS"]], temperature=0.1)
    refused(result, "chain B position 2 (B2)")


def test_a_changed_input_pdb_is_refused_at_collect(tmp_path, selection):
    path = selection.write_pdb(tmp_path / "binder.pdb", [("A", i, "", "GLY") for i in range(1, 5)])
    invocation = selection.prepare(tmp_path, str(path), plan=ONE, fixed_residues=["A1"])
    path.write_text(path.read_text() + "REMARK changed after prepare\n")
    refused(selection.collect(invocation, BINDER, [["GAAA"]], temperature=0.1), "changed after")


def test_a_pdb_call_whose_native_record_is_not_its_pdb_is_not_position_checked(tmp_path, selection):
    """The compat stand-ins pair a one-residue PDB with a two-residue record: no placement."""
    invocation = selection.prepare(tmp_path, "design_clean.pdb", plan=ONE, fixed_residues=["A1"])
    result = selection.collect(invocation, "AGSS:AGS", [["GGSS:AGS"]], temperature=0.1)
    assert result.state == "complete" and "fixed_positions" not in result.metadata


def test_a_protein_residue_without_ca_cannot_be_tracked_and_is_refused_at_prepare(
    tmp_path, selection
):
    source = (Path(selection.FIXTURES) / "shared_author_chain.cif").read_text()
    lines = [line for line in source.splitlines() if " CA . GLY " not in line]
    path = tmp_path / "no_ca.cif"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="cannot be checked in the draws.*numbering table"):
        selection.prepare(tmp_path / "a", str(path), plan=ONE, fixed_residues=["A1"])
    plain = selection.prepare(tmp_path / "b", str(path), plan=ONE)
    result = selection.collect(plain, "ASV", [["GSV"]], temperature=0.1)  # AGSV without the GLY CA
    assert result.state == "complete", result.metadata


def dropped_residue(selection, tmp_path, kind, how):
    """Chain A `ALA GLY SER VAL` and chain B `LEU GLY TRP`, B2 without a usable CA atom.

    LigandMPNN reads no residue for a CA atom of occupancy 0 or no CA atom, so the vendor
    writes `AGSV:LW`: the table of chain B holds one protein row more than its sequence.
    """
    rows = [("A", i, "", n) for i, n in enumerate(["ALA", "GLY", "SER", "VAL"], 1)]
    rows += [("B", i, "", n) for i, n in enumerate(["LEU", "GLY", "TRP"], 1)]
    write = selection.write_pdb if kind == "pdb" else selection.write_cif
    path = write(tmp_path / f"dropped.{'pdb' if kind == 'pdb' else 'cif'}", rows)
    return selection.edit_ca(path, "B", 2, 0.0 if how == "occupancy" else None)


@pytest.mark.parametrize("how", ["occupancy", "no_ca"])
@pytest.mark.parametrize(
    "selectors", [{"fixed_residues": ["A4"]}, {"redesigned_residues": ["A1", "A2"]}]
)
def test_a_residue_the_vendor_drops_in_a_chain_that_is_not_designed_does_not_refuse_the_call(
    tmp_path, selection, kind, how, selectors
):
    path = dropped_residue(selection, tmp_path, kind, how)
    invocation = selection.prepare(tmp_path, str(path), chains=("A",), plan=ONE, **selectors)
    native = "AGSV:LW"
    ok = selection.collect(invocation, native, [["WGSV:LW"]], temperature=0.1)  # A1 is designed
    assert ok.state == "complete", ok.metadata
    view_kwargs = {"chain_order": ["A", "B"], "designed_chains": ["A"]} if kind == "pdb" else {}
    (draw,) = sequence_view(ok, **view_kwargs).draws
    assert draw.sequences == {"A": "WGSV", "B": "LW"}
    molecule = Molecule(
        (Component("A", "protein", "AGSV", "binder"), Component("B", "protein", "LW", "target"))
    )
    placed = apply_draw(molecule, draw, {"A": "A", "B": "B"})
    assert [c.value for c in placed.components] == ["WGSV", "LW"]
    # the designed chain is still held to its positions, the other chain to its native sequence
    refused(
        selection.collect(invocation, native, [["AGSW:LW"]], temperature=0.1),
        "chain A position 4 (A4)",
        "is not released for design",
    )
    refused(
        selection.collect(invocation, native, [["WGSV:LA"]], temperature=0.1),
        "fixed chain B differs from the native record",
    )


def test_a_residue_the_vendor_drops_in_a_designed_chain_still_cannot_be_placed(
    tmp_path, selection, kind
):
    rows = [("A", i, "", n) for i, n in enumerate(["ALA", "GLY", "SER", "VAL"], 1)]
    write = selection.write_pdb if kind == "pdb" else selection.write_cif
    path = write(tmp_path / f"holey.{'pdb' if kind == 'pdb' else 'cif'}", rows)
    selection.edit_ca(path, "A", 2, 0.0)
    if kind == "cif":
        with pytest.raises(ValueError, match="cannot be checked in the draws.*Chain A has 4"):
            selection.prepare(tmp_path, str(path), plan=ONE, fixed_residues=["A4"])
    else:
        invocation = selection.prepare(tmp_path, str(path), plan=ONE, fixed_residues=["A4"])
        refused(
            selection.collect(invocation, "ASV", [["WSV"]], temperature=0.1),
            "Chain A has 4 protein residues in the numbering table but 3 in the native sequence",
        )
