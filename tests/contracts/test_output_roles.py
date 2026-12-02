"""Declared output roles: templates, aliases, modes and the per-adapter declarations."""

from dataclasses import replace

import pytest

from protrelay import tools
from protrelay.contracts.roles import (
    OUTPUT_KINDS,
    OUTPUT_MODES,
    Declaration,
    OutputRole,
    RoleAlias,
    per_draw,
)


def test_a_template_matches_its_names_and_captures_dimension_values():
    role = OutputRole(
        "draw_{draw}_a3m_{chain}",
        "alignment",
        "raw_native",
        cardinality="many",
        dimensions=("draw", "chain"),
    )
    assert role.match("draw_2_a3m_H") == {"draw": "2", "chain": "H"}
    assert role.match("draw_x_a3m_H") is None and role.match("a3m_H") is None
    assert role.name(draw=0, chain="A") == "draw_0_a3m_A"
    with pytest.raises(ValueError, match="exactly the dimensions"):
        role.name(draw=0)
    with pytest.raises(ValueError, match="Invalid dimension value"):
        role.name(draw="x", chain="A")
    plain = OutputRole("structure")
    assert plain.match("structure") == {} and plain.match("structure_0") is None
    # Regular expression characters in a role are literal text.
    assert OutputRole("a.b").match("axb") is None


@pytest.mark.parametrize(
    "bad",
    [
        {"role": ""},
        {"role": "x", "kind": "image"},
        {"role": "x", "mode": "guess"},
        {"role": "x", "cardinality": "many"},
        {"role": "x_{draw}"},
        {"role": "x_{draw}", "cardinality": "many", "dimensions": ("group",)},
        {"role": "x_{nope}", "cardinality": "many", "dimensions": ("nope",)},
        {"role": "x_{draw", "dimensions": ()},
        {"role": "x_{draw}_{draw}", "cardinality": "many", "dimensions": ("draw", "draw")},
        {"role": "x", "formats": ("pdb",)},
        {"role": "x", "aliases": (RoleAlias("y", "f"), RoleAlias("y", "f"))},
    ],
)
def test_invalid_output_roles_are_refused(bad):
    with pytest.raises(ValueError):
        OutputRole(**bad)


def test_roles_remain_arbitrary_strings():
    assert OutputRole("my site's role / 1").match("my site's role / 1") == {}


def test_per_draw_adds_the_drawn_variant_without_the_aliases():
    base = OutputRole("confidence", "confidence", "raw_native", aliases=(RoleAlias("c", "f"),))
    single, drawn = per_draw(base)
    assert single == base
    assert drawn.role == "draw_{draw}_confidence" and drawn.dimensions == ("draw",)
    assert drawn.cardinality == "many" and drawn.aliases == () and drawn.kind == "confidence"


def test_alias_rules():
    with pytest.raises(ValueError, match="name and a format"):
        RoleAlias("", "f")
    with pytest.raises(ValueError, match="direction"):
        RoleAlias("a", "f", "sideways")
    declared = (
        OutputRole("one", aliases=(RoleAlias("old", "doc/1"),)),
        OutputRole(
            "two", aliases=(RoleAlias("old", "doc/2"), RoleAlias("old", "doc/1", "from_emitted"))
        ),
    )
    declaration = Declaration("x", outputs=declared)
    assert declaration.resolve_alias("old", format="doc/1").role == "one"
    assert declaration.resolve_alias("old", format="doc/2").role == "two"
    assert declaration.resolve_alias("old", format="doc/1", direction="from_emitted").role == "two"
    for context in ({"format": "doc/3"}, {"format": "doc/1", "direction": "to_alias"}):
        with pytest.raises(KeyError):
            declaration.resolve_alias("old", **context)
    with pytest.raises(ValueError, match="two roles in one context"):
        Declaration(
            "x",
            outputs=(
                OutputRole("a", aliases=(RoleAlias("o", "f"),)),
                OutputRole("b", aliases=(RoleAlias("o", "f"),)),
            ),
        )
    with pytest.raises(ValueError, match="also an emitted role"):
        Declaration("x", outputs=(OutputRole("a", aliases=(RoleAlias("b", "f"),)), OutputRole("b")))


def test_a_declaration_owns_its_outputs():
    declaration = Declaration(
        "x",
        outputs=(
            OutputRole("a"),
            OutputRole("b_{index}", cardinality="many", dimensions=("index",)),
        ),
    )
    assert {o.producer for o in declaration.outputs} == {"x"}
    with pytest.raises(ValueError, match="another producer"):
        Declaration("x", outputs=(replace(OutputRole("a"), producer="y"),))
    with pytest.raises(ValueError, match="Duplicate output"):
        Declaration("x", outputs=(OutputRole("a"), OutputRole("a")))
    role, dims = declaration.output("b_3")
    assert (role.role, dims) == ("b_{index}", {"index": "3"})
    with pytest.raises(KeyError):
        declaration.output("c")
    overlapping = Declaration(
        "x",
        outputs=(
            OutputRole("a_{index}", cardinality="many", dimensions=("index",)),
            OutputRole("a_{group}", cardinality="many", dimensions=("group",)),
        ),
    )
    with pytest.raises(ValueError, match="more than one output"):
        overlapping.output("a_1")


def test_select_filters_declared_outputs_by_kind_and_mode():
    declaration = tools.declaration("boltzgen")
    assert [o.role for o in declaration.select(kind="structure")] == [
        "native_structure",
        "backbone",
    ]
    assert [o.role for o in declaration.select(mode="placeholder")] == ["backbone"]
    assert [o.role for o in declaration.select(kind="structure", mode="raw_native")] == [
        "native_structure"
    ]
    assert declaration.select(kind="sequence") == ()


def test_every_declared_output_is_classified_and_never_overlaps():
    for label in tools.TOOLS:
        declaration = tools.declaration(label)
        for output in declaration.outputs:
            assert output.kind in OUTPUT_KINDS and output.mode in OUTPUT_MODES, output.role
            assert output.formats, output.role
            sample = output.name(**{d: "0" for d in output.dimensions})
            assert declaration.output(sample)[0] is output


def test_the_two_structure_modes_of_design_and_fold_outputs_are_distinct():
    modes = {
        label: {o.mode for o in tools.declaration(label).select(kind="structure")}
        for label in tools.TOOLS
    }
    assert modes["rfd4"] == {"raw_native"}
    assert modes["boltzgen"] == modes["pxdesign"] == {"raw_native", "placeholder"}
    assert modes["boltz"] == modes["opendde"] == modes["protenix"] == {"folded"}
    assert modes["esmfold2-full"] == {"folded"}
    # The BoltzGen and PXDesign "placeholder" role is a receipt, not a structure.
    for label in ("boltzgen", "pxdesign"):
        role, _ = tools.declaration(label).output("placeholder")
        assert (role.kind, role.mode) == ("document", "receipt")
