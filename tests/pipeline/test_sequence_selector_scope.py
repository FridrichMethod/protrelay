"""A call places the chains its selectors name and decides the others by the native grammar.

LigandMPNN fixes the residues of `fixed_residues` and designs the rest of the designed chains;
with `redesigned_residues` it designs only the listed residues, so a designed chain that no
selector names is fixed whole. A residue without a CA atom is not a FASTA position, so a chain
that holds one cannot be placed on residues: a call is refused only when a selector names that
chain. A selector on another chain, or on a chain that is not designed, leaves it alone. The
calls are the real `prepare`, `collect`, `sequence_view` and `apply_draw` on CPU for a PDB and
for an mmCIF backbone; the native FASTA files are stand-ins. Fixture evidence for the readers
only: no native tool ran.
"""

import dataclasses

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.pipeline import apply_draw, sequence_view

ONE = [{"count": 1, "temperature": 0.1, "seed_offset": 0}]
ROWS = [("A", i, "", n) for i, n in enumerate(["ALA", "GLY", "SER", "VAL"], 1)] + [
    ("B", i, "", n) for i, n in enumerate(["LEU", "GLY", "TRP"], 1)
]
COUNT = "Chain A has 4 protein residues in the numbering table but 3 in the native sequence"


class Call:
    """Chains A (ALA GLY SER VAL) and B (LEU GLY TRP); `caless` removes the CA of A2."""

    def __init__(self, selection, tmp_path, kind, chains, *, caless=True, **selectors):
        self.selection, self.kind, self.chains = selection, kind, chains
        write = selection.write_pdb if kind == "pdb" else selection.write_cif
        path = write(tmp_path / f"s.{kind}", ROWS)
        if caless:
            selection.edit_ca(path, "A", 2)
        self.native = "ASV:LGW" if caless else "AGSV:LGW"
        self.invocation = selection.prepare(
            tmp_path, str(path), chains=chains, plan=ONE, **selectors
        )
        self.view_kwargs = (
            {"chain_order": ["A", "B"], "designed_chains": list(chains)} if kind == "pdb" else {}
        )

    def collect(self, draw):
        return self.selection.collect(self.invocation, self.native, [[draw]], temperature=0.1)

    def view(self, result):
        return sequence_view(result, **self.view_kwargs)

    def apply(self, draw):
        molecule = Molecule(
            (
                Component("A", "protein", self.native.split(":")[0], "binder"),
                Component("B", "protein", "LGW", "target"),
            )
        )
        return apply_draw(molecule, draw, {"A": "A", "B": "B"})


@pytest.fixture(params=["pdb", "cif"])
def kind(request):
    return request.param


def refused(result, *fragments):
    assert result.state == "failed", (result.state, result.metadata)
    for fragment in fragments:
        assert fragment in result.metadata["reason"], result.metadata["reason"]


def test_a_selector_on_one_designed_chain_leaves_the_other_chain_free(tmp_path, selection, kind):
    """A holds a residue without CA, the selector names B only: A may change at every position."""
    call = Call(selection, tmp_path, kind, ["A", "B"], fixed_residues=["B1"])
    result = call.collect("WWW:LGW")
    assert result.state == "complete", result.metadata
    (draw,) = call.view(result).draws
    assert draw.sequences == {"A": "WWW", "B": "LGW"}
    assert draw.fixed_positions == (("B", ((0, "B1"),)),)
    assert call.apply(draw).components[0].value == "WWW"
    refused(call.collect("ASV:WGW"), "chain B position 1 (B1)", "changed from L to W")


def test_a_selector_on_a_chain_that_is_not_designed_leaves_the_designed_chain_alone(
    tmp_path, selection, kind
):
    call = Call(selection, tmp_path, kind, ["A"], fixed_residues=["B1"])
    result = call.collect("WWW:LGW")
    assert result.state == "complete", result.metadata
    (draw,) = call.view(result).draws
    assert draw.fixed_positions == ()
    refused(call.collect("ASV:AGW"), "fixed chain B differs from the native record")


@pytest.mark.parametrize("chains", [["A", "B"], ["A"]])
def test_a_designed_chain_no_selector_names_is_fixed_whole_under_redesigned_residues(
    tmp_path, selection, kind, chains
):
    """`redesigned_residues` makes A fixed whole; its positions are not placed on residues."""
    call = Call(selection, tmp_path, kind, chains, redesigned_residues=["B2"])
    refused(
        call.collect("WSV:LGW"),
        "chain A position 1 (not placed) is not released for design",
        "changed from A to W",
    )
    refused(call.collect("ASW:LGW"), "chain A position 3 (not placed)")
    unchanged = call.collect("ASV:LGW")
    assert unchanged.state == "complete", unchanged.metadata
    (draw,) = call.view(unchanged).draws
    held = dict(draw.fixed_positions)
    assert held["A"] == ((0, "not placed"), (1, "not placed"), (2, "not placed"))
    if "B" in chains:
        assert held["B"] == ((0, "B1"), (2, "B3"))
        changed = call.collect("ASV:LAW")  # B2 is the one designed residue
        assert changed.state == "complete", changed.metadata
        (changed_draw,) = call.view(changed).draws
        assert call.apply(changed_draw).components[1].value == "LAW"
    tampered = dataclasses.replace(
        draw,
        chains=tuple((c, "WSV" if c == "A" else s) for c, s in draw.chains),
        designed=tuple((c, "WSV" if c == "A" else s) for c, s in draw.designed),
    )
    with pytest.raises(ValueError, match=r"Designed chain A position 1 \(not placed\)"):
        call.apply(tampered)


@pytest.mark.parametrize(
    ("chains", "selectors"),
    [
        (["A", "B"], {"fixed_residues": ["A1"]}),
        (["A", "B"], {"fixed_residues": ["A1", "B1"]}),
        (["A"], {"fixed_residues": ["A1"]}),
        (["A"], {"redesigned_residues": ["A3"]}),
        (["A", "B"], {"redesigned_residues": ["A3", "B1"]}),
    ],
)
def test_a_selector_that_names_the_chain_with_a_missing_ca_is_refused_by_prepare(
    tmp_path, selection, kind, chains, selectors
):
    """Positions of A cannot be placed on residues and a selector needs them: `prepare` refuses.

    The numbering table comes from the input structure, so a PDB call is refused before the
    native run as an mmCIF call is; the text of a PDB call says so.
    """
    with pytest.raises(ValueError, match="Residue selectors cannot be checked in the draws") as e:
        Call(selection, tmp_path, kind, chains, **selectors)
    assert COUNT in str(e.value)
    assert ("refused before the native run" in str(e.value)) == (kind == "pdb")


def test_the_unnamed_chains_keep_their_residue_names_when_they_can_be_placed(
    tmp_path, selection, kind
):
    """Without a missing CA the positions of an unnamed fixed chain carry residue names."""
    call = Call(selection, tmp_path, kind, ["A", "B"], caless=False, redesigned_residues=["B2"])
    refused(call.collect("WGSV:LGW"), "chain A position 1 (A1)", "changed from A to W")
    result = call.collect("AGSV:LAW")
    assert result.state == "complete", result.metadata
    (draw,) = call.view(result).draws
    assert dict(draw.fixed_positions)["A"] == ((0, "A1"), (1, "A2"), (2, "A3"), (3, "A4"))


def test_a_call_without_selectors_places_nothing(tmp_path, selection, kind):
    call = Call(selection, tmp_path, kind, ["A", "B"])
    result = call.collect("WWW:AAA")
    assert result.state == "complete" and not result.metadata.get("fixed_positions")
