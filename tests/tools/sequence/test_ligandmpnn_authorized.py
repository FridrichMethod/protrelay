"""The residues the native request lets LigandMPNN redesign are the residues the caller authorized.

LigandMPNN designs a residue when its chain is in `chains_to_design` and, if `redesigned_residues`
is given, the residue is listed there, or, if `fixed_residues` is given, it is not listed
(`run.py`: `chain_mask * (1 - redesigned_positions)` or `chain_mask * fixed_positions`). An
mmCIF label chain can be a part of an author chain, and the converted PDB has author chains only.
The calls are the real `ligandmpnn.prepare`; the designable set is computed from the request that
the call emits and the PDB it converts, independently of the numbering table. Fixture evidence
only: no native tool ran.
"""

from pathlib import Path

import gemmi
import pytest

from protrelay.tools.sequence import ligandmpnn

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "handoff"
LABEL = {"selectors": "label"}


def call(tmp_path, name="shared_author_chain.cif", chains=("A",), structure=LABEL, **extra):
    return ligandmpnn.prepare(
        {
            "backbone": str(FIXTURES / name),
            "seed": 7,
            "chains_to_design": list(chains),
            "structure": structure,
            "runtime": {"source_dir": str(tmp_path / "s"), "assets": {"checkpoint": "w"}},
            **extra,
        },
        tmp_path / "run",
    )


def native_designable(invocation):
    """Residues of the converted PDB that the request lets `run.py` design."""
    request = invocation.settings["resident"]["request"]
    chains = request["chains_to_design"].split(",")
    fixed, redesigned = request["fixed_residues"].split(), request["redesigned_residues"].split()
    found = []
    for chain in gemmi.read_structure(request["input"])[0]:
        for residue in chain:
            name = f"{chain.name}{residue.seqid.num}{residue.seqid.icode.strip()}"
            if chain.name not in chains:
                continue
            if redesigned and name not in redesigned:
                continue
            if not redesigned and fixed and name in fixed:
                continue
            found.append(name)
    return found


def authorized(name, chains, scheme="label", fixed=(), redesigned=()):
    """The same set read from the source CIF's own label and author identifiers."""
    found = []
    for chain in gemmi.read_structure(str(FIXTURES / name))[0]:
        for residue in chain:
            label = f"{residue.subchain}:{residue.label_seq}"
            auth = f"{chain.name}{residue.seqid.num}"
            carrier = residue.subchain if scheme == "label" else chain.name
            key = label if scheme == "label" else auth
            if carrier not in chains or (redesigned and key not in redesigned):
                continue
            if not redesigned and key in fixed:
                continue
            found.append(auth)
    return found


@pytest.mark.parametrize(
    ("chains", "fixed", "redesigned"),
    [
        (("A",), (), ()),
        (("Y",), (), ()),
        (("A", "Y"), (), ()),
        (("A",), ("A:2",), ()),
        (("Y",), ("Y:1",), ()),
        (("A",), (), ("A:1",)),
        (("A", "Y"), (), ("A:2", "Y:1")),
    ],
)
def test_the_native_request_designs_exactly_the_authorized_label_residues(
    tmp_path, chains, fixed, redesigned
):
    extra = {"fixed_residues": list(fixed), "redesigned_residues": list(redesigned)}
    invocation = call(tmp_path, chains=chains, **extra)
    assert sorted(native_designable(invocation)) == sorted(
        authorized("shared_author_chain.cif", chains, "label", fixed, redesigned)
    )


def test_a_label_chain_inside_an_author_chain_fixes_the_rest_of_that_author_chain(tmp_path):
    invocation = call(tmp_path)
    request = invocation.settings["resident"]["request"]
    assert request["chains_to_design"] == "A" and request["redesigned_residues"] == ""
    assert request["fixed_residues"] == "A3 A4"
    assert native_designable(invocation) == ["A1", "A2"]
    record = ligandmpnn.read_conversion(invocation)
    assert record.selectors["fixed_residues"] == []
    assert [r["pdb"] for r in record.selectors["added_fixed_residues"]] == ["A3", "A4"]
    assert [r["label"] for r in record.selectors["added_fixed_residues"]] == ["Y:1", "Y:2"]
    assert invocation.argv[invocation.argv.index("--fixed_residues") + 1] == "A3 A4"


def test_the_caller_fixed_residues_come_first_and_are_not_repeated(tmp_path):
    invocation = call(tmp_path, fixed_residues=["A:2", "Y:2"])
    request = invocation.settings["resident"]["request"]
    assert request["fixed_residues"] == "A2 A4 A3"
    record = ligandmpnn.read_conversion(invocation)
    assert [r["given"] for r in record.selectors["fixed_residues"]] == ["A:2", "Y:2"]
    assert [r["pdb"] for r in record.selectors["added_fixed_residues"]] == ["A3"]
    assert native_designable(invocation) == ["A1"]


def test_whole_author_chains_and_their_label_parts_need_no_restriction(tmp_path):
    for chains, scheme in ((("A", "Y"), "label"), (("A",), "auth")):
        invocation = call(
            tmp_path / f"{'-'.join(chains)}-{scheme}",
            chains=chains,
            structure={"selectors": scheme},
        )
        assert invocation.settings["resident"]["request"]["fixed_residues"] == ""
        assert "added_fixed_residues" not in ligandmpnn.read_conversion(invocation).selectors
        assert native_designable(invocation) == ["A1", "A2", "A3", "A4"]


def test_a_redesigned_residue_outside_the_label_chain_cannot_be_represented(tmp_path):
    with pytest.raises(
        ValueError, match=r"Label chain.*'Y'.*design A3, and redesigned_residues cannot exclude"
    ):
        call(tmp_path, redesigned_residues=["Y:1"])
    with pytest.raises(ValueError, match="A3"):
        call(tmp_path / "two", redesigned_residues=["A:1", "Y:1"])
    assert not (tmp_path / "run" / "backbone").exists() or not any(
        (tmp_path / "run" / "backbone").iterdir()
    )


def test_a_label_scheme_call_on_an_untouched_fixture_keeps_its_request(tmp_path):
    invocation = ligandmpnn.prepare(
        {
            "backbone": str(FIXTURES / "label_auth.cif"),
            "seed": 7,
            "chains_to_design": ["A"],
            "fixed_residues": ["A:2"],
            "structure": LABEL,
            "runtime": {"source_dir": str(tmp_path / "s"), "assets": {"checkpoint": "w"}},
        },
        tmp_path / "run",
    )
    request = invocation.settings["resident"]["request"]
    assert (request["chains_to_design"], request["fixed_residues"]) == ("P", "P11")
    assert "added_fixed_residues" not in ligandmpnn.read_conversion(invocation).selectors
