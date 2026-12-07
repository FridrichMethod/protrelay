"""Apply one draw of a sequence view to the caller's molecule through an explicit map."""

import dataclasses
from pathlib import Path

import pytest

from protrelay.contracts import Component, Molecule
from protrelay.contracts.sequences import DrawView
from protrelay.pipeline.sequences import apply_draw, sequence_view
from protrelay.tools.sequence import ligandmpnn

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"


def draw(designed, fixed=(), *, order=None, native=()):
    pairs = (*designed, *fixed)
    chains = tuple(
        sorted(pairs) if order is None else (p for c in order for p in pairs if p[0] == c)
    )
    return DrawView(0, 1, 0, 111, 0.1, chains, tuple(designed), tuple(fixed), tuple(native))


def system():
    return Molecule(
        (
            Component("A", "protein", "GGGG", "binder"),
            Component("B", "protein", "SLVT", "target"),
            Component("MG1", "ligand", "MG", "cofactor"),
            Component("L", "ligand", "CC(=O)[O-]", "substrate", "smiles"),
        )
    )


def test_designed_instances_carry_the_designed_sequences_and_nothing_else_changes():
    molecule = system()
    snapshot = molecule.to_dict()
    replaced = apply_draw(molecule, draw([("A", "AWKD")], [("B", "SLVT")]), {"A": "A", "B": "B"})
    assert replaced is not molecule and isinstance(replaced, Molecule)
    assert [c.value for c in replaced.components] == ["AWKD", "SLVT", "MG", "CC(=O)[O-]"]
    for new, old in zip(replaced.components, molecule.components, strict=True):
        assert (new.instance_id, new.kind, new.role, new.encoding) == (
            old.instance_id,
            old.kind,
            old.role,
            old.encoding,
        )
    # Untouched components are the very objects the caller supplied.
    assert replaced.components[1:] == molecule.components[1:]
    assert molecule.to_dict() == snapshot
    assert molecule.components[0].value == "GGGG"
    assert replaced.to_dict()["components"][3]["encoding"] == "smiles"


def test_a_protein_that_the_design_does_not_cover_is_left_as_supplied():
    molecule = Molecule((*system().components, Component("C", "protein", "WWWW", "partner")))
    replaced = apply_draw(molecule, draw([("A", "AWKD")], [("B", "SLVT")]), {"A": "A", "B": "B"})
    assert replaced.components[-1] == molecule.components[-1]


def test_instance_ids_need_not_look_like_chains():
    molecule = Molecule(
        (Component("binder-1", "protein", "GGGG", "b"), Component("TT", "protein", "SLVT", "t"))
    )
    replaced = apply_draw(
        molecule, draw([("A", "AWKD")], [("B", "SLVT")]), {"A": "binder-1", "B": "TT"}
    )
    assert [c.value for c in replaced.components] == ["AWKD", "SLVT"]


def test_every_chain_of_the_draw_needs_a_mapped_instance():
    one = draw([("A", "AWKD")], [("B", "SLVT")])
    with pytest.raises(ValueError, match=r"Chains \['B'\] of the draw are not mapped"):
        apply_draw(system(), one, {"A": "A"})
    with pytest.raises(ValueError, match="not mapped"):
        apply_draw(system(), one, {})
    # Equal names are not a map: nothing is inferred.
    with pytest.raises(ValueError, match="not mapped"):
        apply_draw(system(), one, {"A": "A", "C": "B"})


def test_a_chain_the_draw_does_not_have_is_refused():
    one = draw([("A", "AWKD")], [("B", "SLVT")])
    with pytest.raises(ValueError, match=r"names chains \['C'\]"):
        apply_draw(system(), one, {"A": "A", "B": "B", "C": "MG1"})


def test_the_map_must_name_existing_distinct_protein_instances():
    one = draw([("A", "AWKD")], [("B", "SLVT")])
    with pytest.raises(ValueError, match="unknown instance 'Z'"):
        apply_draw(system(), one, {"A": "A", "B": "Z"})
    with pytest.raises(ValueError, match="instance 'MG1', a ligand"):
        apply_draw(system(), one, {"A": "A", "B": "MG1"})
    with pytest.raises(ValueError, match="mapped to instance 'A'"):
        apply_draw(system(), one, {"A": "A", "B": "A"})


def test_a_length_change_of_a_designed_chain_is_refused():
    with pytest.raises(ValueError, match="Designed chain A has 5 residues but instance 'A' has 4"):
        apply_draw(system(), draw([("A", "AWKDE")], [("B", "SLVT")]), {"A": "A", "B": "B"})
    with pytest.raises(ValueError, match="has 3 residues"):
        apply_draw(system(), draw([("A", "AWK")], [("B", "SLVT")]), {"A": "A", "B": "B"})


def test_a_fixed_chain_must_equal_the_sequence_of_its_instance():
    with pytest.raises(ValueError, match="Fixed chain B differs from the sequence of instance 'B'"):
        apply_draw(system(), draw([("A", "AWKD")], [("B", "SLVA")]), {"A": "A", "B": "B"})


def test_only_a_molecule_is_accepted():
    with pytest.raises(ValueError, match="takes a Molecule"):
        apply_draw(system().to_dict(), draw([("A", "AWKD")], [("B", "SLVT")]), {"A": "A"})


def identical_chain_draws(tmp_path, designed):
    """The draws of two chains with one native sequence, from a real call on CPU."""
    first, second = ("GGS:AAT", "SSS:WKD") if len(designed) == 2 else ("GGS:AGS", "SSS:AGS")
    text = ">d, T=0.1, seed=7, x=1\nAGS:AGS\n"
    text += f">d, id=1, T=0.1, seed=7, x=1\n{first}\n>d, id=2, T=0.1, seed=7, x=1\n{second}\n"
    invocation = ligandmpnn.prepare(
        {
            "backbone": str(FIXTURES / "identical_chains.cif"),
            "seed": 7,
            "chains_to_design": designed,
            "draw_plan": [{"count": 2, "temperature": 0.1, "seed_offset": 0}],
            "runtime": {"source_dir": str(tmp_path / "s"), "assets": {"checkpoint": {"path": "w"}}},
        },
        tmp_path / "lm",
    )
    Path(invocation.expected["sequences"]).parent.mkdir(parents=True)
    Path(invocation.expected["sequences"]).write_text(text)
    return sequence_view(ligandmpnn.collect(invocation, "m"))


def test_chains_with_one_sequence_follow_the_map_and_not_the_sequence(tmp_path):
    view = identical_chain_draws(tmp_path, ["A", "B"])
    molecule = Molecule(
        (Component("A", "protein", "AGS", "left"), Component("B", "protein", "AGS", "right"))
    )
    same = apply_draw(molecule, view.draw(0, 1), {"A": "A", "B": "B"})
    crossed = apply_draw(molecule, view.draw(0, 1), {"A": "B", "B": "A"})
    assert [c.value for c in same.components] == ["GGS", "AAT"]
    assert [c.value for c in crossed.components] == ["AAT", "GGS"]
    assert [c.role for c in crossed.components] == ["left", "right"]
    with pytest.raises(ValueError, match="not mapped"):
        apply_draw(molecule, view.draw(0, 1), {})


def test_a_fixed_copy_cannot_be_mapped_onto_a_designed_instance(tmp_path):
    view = identical_chain_draws(tmp_path, ["A"])
    assert view.fixed_chains == ("B",)
    assert view.draw(0, 1).native == (("A", "AGS"), ("B", "AGS"))
    molecule = Molecule(
        (Component("A", "protein", "AGS", "binder"), Component("B", "protein", "AGS", "copy"))
    )
    replaced = apply_draw(molecule, view.draw(0, 1), {"A": "A", "B": "B"})
    assert [c.value for c in replaced.components] == ["GGS", "AGS"]
    # The native sequence of A is AGS; an instance that already holds a design is refused, and
    # so is a fixed copy mapped onto it.
    designed = Molecule(
        (Component("A", "protein", "WWW", "binder"), Component("B", "protein", "AGS", "copy"))
    )
    with pytest.raises(ValueError, match="Designed chain A was designed from AGS but instance"):
        apply_draw(designed, view.draw(0, 1), {"A": "A", "B": "B"})
    with pytest.raises(ValueError, match="Fixed chain B differs from the sequence of instance 'A'"):
        apply_draw(designed, view.draw(0, 1), {"A": "B", "B": "A"})


NATIVE = (("A", "GGGG"), ("B", "SLVT"), ("C", "WWWW"))


def two_designed():
    return Molecule(
        (
            Component("A", "protein", "GGGG", "left"),
            Component("B", "protein", "SLVT", "right"),
            Component("C", "protein", "WWWW", "fixed"),
        )
    )


def test_two_equally_long_designed_chains_cannot_swap_instances():
    one = draw([("A", "AWKD"), ("B", "TTTT")], [("C", "WWWW")], native=NATIVE)
    molecule = two_designed()
    snapshot = molecule.to_dict()
    right = apply_draw(molecule, one, {"A": "A", "B": "B", "C": "C"})
    assert [c.value for c in right.components] == ["AWKD", "TTTT", "WWWW"]
    with pytest.raises(ValueError, match="Designed chain A was designed from GGGG but instance"):
        apply_draw(molecule, one, {"A": "B", "B": "A", "C": "C"})
    assert molecule.to_dict() == snapshot


def test_an_x_of_the_native_record_matches_any_residue_of_the_instance():
    molecule = Molecule(
        (Component("A", "protein", "GMGG", "b"), Component("B", "protein", "SL", "t"))
    )
    one = draw([("A", "AWKD")], [("B", "SL")], native=(("A", "GXGG"), ("B", "SL")))
    assert apply_draw(molecule, one, {"A": "A", "B": "B"}).components[0].value == "AWKD"
    other = Molecule((Component("A", "protein", "GMGA", "b"), Component("B", "protein", "SL", "t")))
    with pytest.raises(ValueError, match="designed from GXGG"):
        apply_draw(other, one, {"A": "A", "B": "B"})


def test_a_draw_without_a_native_record_is_checked_by_length_only():
    one = draw([("A", "AWKD")], [("B", "SLVT")])
    assert one.native == ()
    assert apply_draw(system(), one, {"A": "A", "B": "B"}).components[0].value == "AWKD"


def test_a_long_native_sequence_is_shortened_in_the_message():
    long = "A" * 300
    molecule = Molecule(
        (Component("A", "protein", "G" * 300, "b"), Component("B", "protein", "SL", "t"))
    )
    one = draw([("A", "W" * 300)], [("B", "SL")], native=(("A", long), ("B", "SL")))
    with pytest.raises(ValueError, match=r"AAAA\.\.\. \(300\)"):
        apply_draw(molecule, one, {"A": "A", "B": "B"})


def test_the_replaced_molecule_changes_the_prediction_identity(tmp_path):
    from protrelay.pipeline import prediction_id

    view = identical_chain_draws(tmp_path, ["A"])
    molecule = Molecule(
        (Component("A", "protein", "AGS", "binder"), Component("B", "protein", "AGS", "copy"))
    )
    first = apply_draw(molecule, view.draw(0, 1), {"A": "A", "B": "B"})
    second = apply_draw(molecule, view.draw(0, 2), {"A": "A", "B": "B"})
    protocol = {"model": "m", "seed": 0}
    ids = {prediction_id(m, protocol) for m in (molecule, first, second)}
    assert len(ids) == 3
    assert dataclasses.is_dataclass(first)
