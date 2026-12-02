import ast
import subprocess
import sys
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts import file_digest
from protrelay.contracts.roles import Declaration, FileSlot, OutputRole

TOOLS_DIR = Path(tools.__file__).parent
# Preparation helpers an adapter package delegates to.
SHARED = {
    "boltz": ["fold/_request.py", "fold/_pairing.py"],
    "esmfold2": ["fold/_request.py", "fold/_pairing.py"],
    "opendde": ["fold/_request.py", "fold/_pairing.py", "fold/protenix/input.py"],
    "protenix": ["fold/_request.py", "fold/_pairing.py", "fold/protenix/input.py"],
    "rfd4": ["design/_products.py"],
    "bindcraft2": ["design/_products.py"],
    "boltzgen": ["design/_products.py"],
    "pxdesign": ["design/_products.py"],
}
VENDORS = (
    "torch",
    "jax",
    "boltz",
    "protenix",
    "bioemu",
    "esm",
    "transformers",
    "openfold",
    "pxdesign",
)


def packages():
    return sorted({module.rsplit(".", 1)[1] for module in set(tools.TOOLS.values())})


def test_every_execution_label_has_a_declaration():
    assert len(packages()) == 12
    for label in tools.TOOLS:
        declaration = tools.declaration(label)
        assert isinstance(declaration, Declaration)
        assert declaration.adapter == tools.TOOLS[label].rsplit(".", 1)[1]
        assert declaration.inputs
        assert declaration.outputs == ()
    assert tools.declaration("esm3dg") is tools.declaration("saprotdg")
    with pytest.raises(ValueError, match="Unknown tool"):
        tools.declaration("nope")


def test_declarations_import_without_any_vendor_environment():
    code = (
        "import sys\n"
        f"VENDORS = {VENDORS!r}\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in VENDORS:\n"
        "            raise ImportError('vendor import: ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "from protrelay import tools\n"
        "for label in tools.TOOLS:\n"
        "    tools.declaration(label)\n"
        "assert not [m for m in sys.modules if m.split('.')[0] in VENDORS]\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def constants(path):
    tree = ast.parse(path.read_text())
    strings = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.add(node.value)
    return strings


@pytest.mark.parametrize("package", packages())
def test_declared_fields_are_read_by_the_adapter_prepare_path(package):
    (directory,) = (p for p in TOOLS_DIR.glob(f"*/{package}") if p.is_dir())
    sources = [p for p in directory.rglob("*.py") if p.name != "_declaration.py"] + [
        TOOLS_DIR / name for name in SHARED.get(package, [])
    ]
    seen = set().union(*(constants(p) for p in sources))
    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    for slot in tools.declaration(label).inputs:
        for segment in slot.field.split("."):
            literal = segment.removesuffix("[]")
            if literal != "*":
                assert literal in seen, f"{package} never reads {literal!r} of {slot.field}"


def test_slot_validation_and_addressing():
    with pytest.raises(ValueError, match="content kind"):
        FileSlot("a", "image")
    with pytest.raises(ValueError, match="wildcards"):
        FileSlot("a.*", "alignment")
    with pytest.raises(ValueError, match="wildcards"):
        FileSlot("a", "alignment", cardinality="many")
    with pytest.raises(ValueError, match="path"):
        FileSlot("a..b", "alignment")
    with pytest.raises(ValueError, match="suffix"):
        FileSlot("a", "structure", ("pdb",))
    with pytest.raises(ValueError, match="Duplicate"):
        Declaration("x", inputs=(FileSlot("a", "structure"), FileSlot("a", "document")))
    spec = {
        "chains": [{"a3m": "x.a3m"}, {"id": "B"}, {"a3m": {"$artifact": "r"}}],
        "msa": {"A": {"paired": "p"}, "B": {"unpaired": "u"}},
    }
    assert FileSlot("chains[].a3m", "alignment", (), "many").locate(spec) == [
        (("chains", 0, "a3m"), "x.a3m"),
        (("chains", 2, "a3m"), {"$artifact": "r"}),
    ]
    assert FileSlot("msa.*.paired", "alignment", (), "many").locate(spec) == [
        (("msa", "A", "paired"), "p")
    ]
    assert FileSlot("absent", "structure").locate(spec) == []
    rewritten = FileSlot("msa.*.unpaired", "alignment", (), "many").rewrite(
        spec, lambda path, value: value.upper()
    )
    assert rewritten["msa"]["B"]["unpaired"] == "U" and spec["msa"]["B"]["unpaired"] == "u"
    assert OutputRole("backbone").kind is None


def test_reserved_containers_are_present_and_empty_capable():
    declaration = Declaration("x")
    assert declaration.inputs == declaration.model == declaration.settings == ()
    assert declaration.observed == declaration.outputs == ()


def test_declared_inputs_are_consumed_by_ligandmpnn_and_stability(tmp_path):
    from protrelay.tools.sequence import ligandmpnn
    from protrelay.tools.stability import absolute_stability as stability

    assert [s.field for s in tools.declaration("ligandmpnn")] == ["backbone"]
    pdb = tmp_path / "x.pdb"
    pdb.write_text("END\n")
    inv = ligandmpnn.prepare(
        dict(
            backbone=str(pdb),
            seed=3,
            chains_to_design=["A"],
            source_dir=str(tmp_path),
            checkpoint=str(tmp_path / "c"),
        ),
        tmp_path / "l",
    )
    assert inv.settings["backbone_sha256"] == file_digest(pdb)
    assert [s.field for s in tools.declaration("esm3dg")] == ["structure"]
    inv = stability.prepare(
        dict(
            structure=str(pdb),
            variant="esm3dg",
            weights=str(tmp_path),
            cache=str(tmp_path),
            chain="A",
        ),
        tmp_path / "s",
    )
    assert inv.settings["structure_sha256"] == file_digest(pdb)


def test_declared_alignments_are_consumed_by_colabfold_and_protenix(tmp_path):
    import json

    from protrelay.contracts import Component, Molecule
    from protrelay.tools.fold import protenix
    from protrelay.tools.msa import colabfold

    a3m = tmp_path / "a.a3m"
    a3m.write_text(">query\nAGT\n")
    inv = colabfold.prepare(
        {"mode": "unpaired", "chains": [{"id": "A", "sequence": "AGT", "a3m": str(a3m)}]},
        tmp_path / "c",
    )
    request = json.loads((Path(inv.cwd) / "request.json").read_text())
    assert request["chains"][0]["sha256"] == file_digest(a3m)
    molecule = Molecule((Component("A", "protein", "AGT", "monomer"),)).to_dict()
    inv = protenix.prepare(
        {"molecule": molecule, "msa": {"A": {"unpaired": str(a3m)}}}, tmp_path / "p"
    )
    job = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert job[0]["sequences"][0]["proteinChain"]["unpairedMsaPath"] == str(a3m.resolve())
