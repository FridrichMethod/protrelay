import builtins
import io
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts import file_digest
from protrelay.contracts.roles import Declaration, FileSlot, OutputRole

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
        assert bool(declaration.inputs) == (label != "esmfold2-fast")
        assert declaration.outputs
        assert {o.producer for o in declaration.outputs} == {declaration.adapter}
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


# (field, kind, formats, cardinality, optional, inline) of every slot, per adapter package.
# A declaration that gains, loses or changes a slot must change this table with it.
EXPECTED = {
    "rfd4": (
        ("annotated_cif", "structure", (".cif",), "one", True, False),
        ("source_spec", "document", (".json",), "one", True, True),
        ("contract", "document", (".json",), "one", True, True),
        ("source_spec.*.input", "structure", (".cif",), "many", True, False),
        ("members[].annotated_cif", "structure", (".cif",), "many", True, False),
        ("members[].source_spec", "document", (".json",), "many", True, True),
        ("members[].contract", "document", (".json",), "many", True, True),
        ("members[].source_spec.*.input", "structure", (".cif",), "many", True, False),
        ("kernel_selection", "document", (".json",), "one", True, False),
    ),
    "bindcraft2": (
        ("native", "document", (".json",), "one", False, True),
        ("native.targets[].target_path", "structure", (".pdb", ".cif"), "many", True, False),
        ("native.binder_scaffold", "structure", (".pdb", ".cif"), "one", True, False),
        *(
            (f"native.filters.{name}.params.scaffold", "structure", (".pdb", ".cif"), "one", True, False)
            for name in ("Scaffold_Framework_RMSD", "Scaffold_Sequence_Retained_Fraction")
        ),
    ),
    "boltzgen": (
        ("native", "document", (".yaml", ".yml", ".json"), "one", False, True),
        (
            "native.entities[].file.path",
            "structure",
            (".cif", ".mmcif", ".pdb", ".yaml", ".yml"),
            "many",
            True,
            False,
        ),
    ),
    "pxdesign": (
        ("native", "document", (".json",), "one", False, True),
        (
            "native[].condition.structure_file",
            "structure",
            (".cif", ".pdb", ".gz"),
            "many",
            True,
            False,
        ),
    ),
    "ligandmpnn": (("backbone", "structure", (".pdb", ".cif", ".mmcif"), "one", False, False),),
    "colabfold": (("chains[].a3m", "alignment", (".a3m",), "many", True, False),),
    "esmfold2": (
        ("msa.*.paired", "alignment", (".a3m",), "many", True, False),
        ("msa.*.unpaired", "alignment", (".a3m",), "many", True, False),
    ),
    "boltz": (
        ("msa.*.native", "alignment", (".a3m", ".csv"), "many", True, False),
        ("msa.*.paired", "alignment", (".a3m",), "many", True, False),
        ("msa.*.unpaired", "alignment", (".a3m",), "many", True, False),
        ("boltz_templates[].cif", "template", (".cif",), "many", True, False),
        ("boltz_templates[].pdb", "template", (".pdb",), "many", True, False),
        ("native.templates[].cif", "template", (".cif",), "many", True, False),
        ("native.templates[].pdb", "template", (".pdb",), "many", True, False),
    ),
    "protenix": (
        ("msa.*.paired", "alignment", (".a3m",), "many", True, False),
        ("msa.*.unpaired", "alignment", (".a3m",), "many", True, False),
        ("templates.*", "template", (".json", ".a3m", ".hhr"), "many", True, False),
    ),
    "opendde": (
        ("msa.*.paired", "alignment", (".a3m",), "many", True, False),
        ("msa.*.unpaired", "alignment", (".a3m",), "many", True, False),
    ),
    "bioemu2": (
        ("msa.*", "alignment", (".a3m",), "many", False, False),
        ("chemistry_contract", "document", (".json",), "one", False, False),
        ("reference_structure", "structure", (), "one", False, False),
    ),
    "absolute_stability": (("structure", "structure", (".pdb", ".cif"), "one", False, False),),
}


# How each adapter reads its document files, whatever the suffix: json.load, or YAML with unique
# explicit keys.
PARSE = {
    "rfd4": {"source_spec": "json", "contract": "json", "kernel_selection": "json"},
    "bindcraft2": {"native": "json"},
    "boltzgen": {"native": "yaml"},
    "pxdesign": {"native": "json"},
    "bioemu2": {"chemistry_contract": "json"},
}


@pytest.mark.parametrize("package", packages())
def test_every_document_slot_names_how_its_adapter_parses_it(package):
    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    observed = {
        s.field.removeprefix("members[]."): s.parse
        for s in tools.declaration(label).inputs
        if s.kind == "document"
    }
    assert observed == PARSE.get(package, {})


# The documents an adapter writes out again as JSON with allow_nan=False (``finite``) and the
# roots it takes beyond the default mapping (``shape``).
READ_RULES = {
    "bindcraft2": {"native": (True, "mapping")},
    "pxdesign": {"native": (True, "container")},
    "rfd4": {"source_spec": (True, "mapping"), "contract": (True, "mapping")},
}


@pytest.mark.parametrize("package", packages())
def test_each_declaration_states_how_its_documents_are_read(package):
    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    observed = {
        s.field.removeprefix("members[]."): (s.finite, s.shape)
        for s in tools.declaration(label).inputs
        if s.kind == "document" and (s.finite, s.shape) != (False, "mapping")
    }
    assert observed == READ_RULES.get(package, {})


def test_a_read_rule_belongs_to_a_json_document():
    from protrelay.contracts.roles import FileSlot

    with pytest.raises(ValueError, match="finite-number"):
        FileSlot("a", "document", parse="yaml", finite=True)
    with pytest.raises(ValueError, match="shape"):
        FileSlot("a", "document", parse="json", shape="scalar")


def test_only_a_document_slot_is_parsed():
    from protrelay.contracts.roles import FileSlot

    with pytest.raises(ValueError, match="only it, declares its decoder"):
        FileSlot("a.b", "structure", parse="json")
    with pytest.raises(ValueError, match="declares its decoder"):
        FileSlot("a", "document", parse="toml")
    with pytest.raises(ValueError, match="declares its decoder"):
        FileSlot("a", "document")


# The document fields whose value the tool joins into a path of its own installation: a name, never
# a path (``FileSlot.names``), and those of them that the tool also joins as a directory, where the
# bare ``..`` is the parent of that directory (``FileSlot.directories``).
CCD_CODES = ("params.required_ccds", "source_inventory.atoms[].residue_name")
NAMES = {
    "bindcraft2": {"native": ("core", "target", "modality", "mpnn_model")},
    "rfd4": {"contract": CCD_CODES},
}
DIRECTORIES = {"rfd4": {"contract": CCD_CODES}}


@pytest.mark.parametrize("package", packages())
def test_each_declaration_states_which_document_fields_are_names(package):
    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    observed = {
        s.field.removeprefix("members[]."): s.names
        for s in tools.declaration(label).inputs
        if s.names
    }
    assert observed == NAMES.get(package, {})
    directories = {
        s.field.removeprefix("members[]."): s.directories
        for s in tools.declaration(label).inputs
        if s.directories
    }
    assert directories == DIRECTORIES.get(package, {})


def test_a_document_slot_states_which_names_are_directories():
    from protrelay.contracts.roles import FileSlot

    slot = FileSlot(
        "doc",
        "document",
        parse="json",
        names=("stem", "group[].code"),
        directories=("group[].code",),
    )
    content = {"stem": "..", "group": [{"code": "ATP"}, {"code": ".."}, {"code": "."}]}
    assert slot.parents(content) == [("group", 1, "code")]
    assert slot.parents({"group": [{"code": ["..", "x", ".."]}]}) == [
        ("group", 0, "code", 0),
        ("group", 0, "code", 2),
    ]
    assert slot.parents({"group": [{"code": {"..": 1}}]}) == [("group", 0, "code", "..")]
    assert slot.parents({"stem": ".."}) == [] and slot.parents(["..", "x"]) == []
    assert FileSlot("doc", "document", parse="json", names=("stem",)).parents(content) == []
    with pytest.raises(ValueError, match="directory field"):
        FileSlot("doc", "document", parse="json", names=("stem",), directories=("other",))
    with pytest.raises(ValueError, match="directory field"):
        FileSlot("doc", "document", parse="json", directories=("stem",))


def test_a_document_slot_states_names_by_field_path():
    from protrelay.contracts.roles import FileSlot

    slot = FileSlot("doc", "document", parse="json", names=("core", "a.b", "group[].tier"))
    content = {
        "core": "x",
        "a": {"b": ["p", 3, "q"]},
        "group": [{"tier": {"k": 1}}, {"tier": "z"}],
    }
    assert slot.named(content) == [
        (("core",), "x"),
        (("a", "b", 0), "p"),
        (("a", "b", 2), "q"),
        (("group", 0, "tier", "k"), "k"),
        (("group", 1, "tier"), "z"),
    ]
    assert slot.named({"core": 5, "a": None}) == []
    assert slot.named(["not", "a", "mapping"]) == []
    with pytest.raises(ValueError, match="fields of its own"):
        FileSlot("a", "structure", names=("core",))
    with pytest.raises(ValueError, match="fields of its own"):
        FileSlot("a", "structure", mappings=("core",))
    with pytest.raises(ValueError, match="Invalid specification field"):
        FileSlot("a", "document", parse="json", names=("a..b",))


# The optional slots at which a null or an empty string is no file, and the document fields the tool
# takes as a mapping whenever they are present.
NULLABLE = {
    "bindcraft2": (
        "native.binder_scaffold",
        "native.filters.Scaffold_Framework_RMSD.params.scaffold",
        "native.filters.Scaffold_Sequence_Retained_Fraction.params.scaffold",
    ),
}
MAPPINGS = {"bindcraft2": {"native": ("filters.*", "filters.*.params")}}
# The top-level keys of a finite document that the adapter sets itself before it writes it out.
REPLACED = {"bindcraft2": {"native": ("campaign_seed", "project_folder")}}


@pytest.mark.parametrize("package", packages())
def test_each_declaration_states_which_values_are_no_file_and_which_fields_are_mappings(package):
    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    slots = tools.declaration(label).inputs
    assert tuple(s.field for s in slots if s.nullable) == NULLABLE.get(package, ())
    observed = {s.field: s.mappings for s in slots if s.mappings}
    assert observed == MAPPINGS.get(package, {})
    replaced = {s.field: s.replaced for s in slots if s.replaced}
    assert replaced == REPLACED.get(package, {})


def test_a_nullable_slot_selects_no_null_and_no_empty_string():
    from protrelay.contracts.roles import FileSlot

    slot = FileSlot("a.f[].p", "structure", (), optional=True, nullable=True)
    spec = {"a": {"f": [{"p": None}, {"p": ""}, {"p": "x.pdb"}, {"p": 0}, {"q": 1}]}}
    assert slot.locate(spec) == [(("a", "f", 2, "p"), "x.pdb"), (("a", "f", 3, "p"), 0)]
    seen = []
    assert slot.rewrite(spec, lambda path, value: seen.append(value) or "$") != spec
    assert seen == ["x.pdb", 0]
    assert slot.within("a").nullable
    with pytest.raises(ValueError, match="optional slot"):
        FileSlot("a", "structure", nullable=True)
    plain = FileSlot("a.f[].p", "structure", (), optional=True)
    assert [v for _, v in plain.locate(spec)] == [None, "", "x.pdb", 0]


def test_a_replaced_field_is_a_top_level_key_of_a_finite_document():
    from protrelay.contracts.roles import FileSlot

    slot = FileSlot("doc", "document", parse="json", finite=True, replaced=("seed",))
    assert slot.replaced == ("seed",)
    for bad in ("a.b", "a.*", "a[]", "a b"):
        with pytest.raises(ValueError, match="top-level key|Invalid"):
            FileSlot("doc", "document", parse="json", finite=True, replaced=(bad,))
    with pytest.raises(ValueError, match="finite document"):
        FileSlot("doc", "document", parse="json", replaced=("seed",))
    with pytest.raises(ValueError, match="fields of its own"):
        FileSlot("doc", "structure", replaced=("seed",))


def test_a_document_slot_states_the_fields_that_must_be_mappings():
    from protrelay.contracts.roles import FileSlot

    slot = FileSlot("doc", "document", parse="json", mappings=("f.*.params",))
    content = {"f": {"a": {"params": None}, "b": {"params": {}}, "c": {}, "d": {"params": [1]}}}
    assert slot.unmapped(content) == [(("f", "a", "params"), None), (("f", "d", "params"), [1])]
    assert slot.unmapped({"f": [{"params": None}]}) == []
    assert slot.unmapped(None) == []
    entries = FileSlot("doc", "document", parse="json", mappings=("f.*", "f.*.params"))
    content = {"f": {"a": None, "b": {"params": 3}, "c": [], "d": {}, "e": "x"}}
    assert entries.unmapped(content) == [
        (("f", "a"), None),
        (("f", "c"), []),
        (("f", "e"), "x"),
        (("f", "b", "params"), 3),
    ]
    assert entries.unmapped({"f": None}) == entries.unmapped({"f": []}) == []


# Declared inclusions: the slot whose files may themselves be specifications naming one more file.
INCLUDES = {"boltzgen": {"native.entities[].file.path": ((".yaml", ".yml"), "path")}}


@pytest.mark.parametrize("package", packages())
def test_each_declaration_states_which_slots_include_a_specification(package):
    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    observed = {
        s.field.removeprefix("members[]."): (s.include.suffixes, s.include.field)
        for s in tools.declaration(label).inputs
        if s.include is not None
    }
    assert observed == INCLUDES.get(package, {})


def test_an_included_specification_is_a_slot_of_its_own_root():
    from protrelay.contracts.roles import FileSlot, Include

    slot = FileSlot("doc.files[].path", "structure", (".cif",), include=Include())
    assert slot.included() == FileSlot("path", "structure", (".cif",), optional=True)
    assert slot.included().include is None
    assert slot.within("doc").include == slot.include
    with pytest.raises(ValueError, match="document slot"):
        FileSlot("a", "document", parse="yaml", include=Include())
    with pytest.raises(ValueError, match="suffixes"):
        Include((".YAML",))
    with pytest.raises(ValueError, match="one field"):
        Include(field="a[].path")
    with pytest.raises(ValueError, match="includes no"):
        FileSlot("a", "structure").included()


def test_expected_table_covers_every_adapter_package():
    assert set(EXPECTED) == set(packages())


@pytest.mark.parametrize("label", sorted(tools.TOOLS))
def test_each_declaration_matches_its_golden_slots(label):
    package = tools.TOOLS[label].rsplit(".", 1)[1]
    observed = tuple(
        (s.field, s.kind, s.formats, s.cardinality, s.optional, s.inline)
        for s in tools.declaration(label).inputs
    )
    assert observed == (() if label == "esmfold2-fast" else EXPECTED[package])


def leaf_spec(parts, leaf):
    """Build the nested specification whose path ``parts`` ends in ``leaf``."""
    if not parts:
        return leaf
    head, rest = parts[0], parts[1:]
    if head == "*":
        return {"instance": leaf_spec(rest, leaf)}
    if head.endswith("[]"):
        return {head[:-2]: [leaf_spec(rest, leaf)]}
    return {head: leaf_spec(rest, leaf)}


def merge(base, extra):
    if isinstance(base, dict) and isinstance(extra, dict):
        return {**base, **{k: merge(base.get(k), v) if k in base else v for k, v in extra.items()}}
    return extra


def slot_spec(declaration, target, leaf):
    """A specification with every required slot a reference and ``target`` set to ``leaf``."""
    spec = {}
    for slot in declaration.inputs:
        covered = target.field == slot.field or target.field.startswith(slot.field + ".")
        if not slot.optional and not covered:
            spec = merge(spec, leaf_spec(slot.field.split("."), {"$artifact": "ref"}))
    return merge(spec, leaf_spec(target.field.split("."), leaf))


def shard_for(label, spec, inputs=()):
    protocol = {"dtype": "fp32"}
    if label == "opendde":
        protocol["model_assets"] = sha256(b"fixture model inventory").hexdigest()
    shard = {
        "kind": "shard",
        "schema_version": 2,
        "shard_id": "s",
        "tool": label,
        "protocol": protocol,
        "members": [{"member_id": "m", "spec": spec}],
        "inputs": list(inputs),
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "timeout": 20,
    }
    if label == "rfd4" and "members" in spec:
        shard["members"] = [{"member_id": "m"}]
        shard["unit_spec"] = {
            **spec,
            "members": [dict(spec["members"][0], member_id="m")],
            "batch_size": 1,
            "seed": 0,
        }
    return shard


SLOT_CASES = [
    pytest.param(label, slot.field, id=f"{label}:{slot.field}")
    for label in sorted(tools.TOOLS)
    for slot in tools.declaration(label).inputs
]


@pytest.mark.parametrize(("label", "field"), SLOT_CASES)
def test_every_declared_slot_requires_a_reference_and_follows_its_digest(label, field):
    from protrelay.execution import task_identity
    from tests.input_evidence import input_evidence

    declaration = tools.declaration(label)
    slot = declaration.slot(field)
    for bare in ("model.dat", "sub/model.dat", "~/model.dat", "./model.dat", "/other/model.dat"):
        with pytest.raises(ValueError, match="Unbound|Undeclared"):
            task_identity(shard_for(label, slot_spec(declaration, slot, bare)))
    data = b"content\n"
    declared = [{"role": "ref", "path": "/staged/ref.dat", "sha256": sha256(data).hexdigest()}]
    by_locator = shard_for(label, slot_spec(declaration, slot, "/staged/ref.dat"), declared)
    by_reference = shard_for(label, slot_spec(declaration, slot, {"$artifact": "ref"}), declared)
    with pytest.raises(ValueError, match="Unbound scientific file input"):
        task_identity(by_locator)
    key = task_identity(by_reference)
    moved = [{**declared[0], "path": "/relocated/ref.dat"}]
    assert task_identity(by_reference | {"inputs": moved}) == key
    changed = [{**declared[0], "sha256": sha256(b"other").hexdigest()}]
    assert task_identity(by_reference | {"inputs": changed}) != key
    report = input_evidence(by_reference)
    assert report["content_verification"] == "declared file slots bound to input digests"
    assert any(row["state"] == "bound" and row["role"] == "ref" for row in report["slots"])
    assert {row["state"] for row in report["slots"]} <= {"bound", "inline"}


@pytest.mark.parametrize("package", packages())
def test_required_slots_must_be_present(package):
    from protrelay.execution import task_identity

    (label,) = [k for k, v in tools.TOOLS.items() if v.endswith("." + package)][:1]
    document = shard_for(label, {"seed": 1})
    if any(not slot.optional for slot in tools.declaration(label).inputs):
        with pytest.raises(ValueError, match="Missing declared file input"):
            task_identity(document)
    else:
        assert task_identity(document)


def test_slot_validation_and_addressing():
    with pytest.raises(ValueError, match="content kind"):
        FileSlot("a", "image")
    assert FileSlot("a.*", "alignment").cardinality == "many"
    assert FileSlot("a", "alignment").cardinality == "one"
    with pytest.raises(ValueError, match="path"):
        FileSlot("a..b", "alignment")
    with pytest.raises(ValueError, match="suffix"):
        FileSlot("a", "structure", ("pdb",))
    with pytest.raises(ValueError, match="Duplicate"):
        Declaration(
            "x", inputs=(FileSlot("a", "structure"), FileSlot("a", "document", parse="json"))
        )
    spec = {
        "chains": [{"a3m": "x.a3m"}, {"id": "B"}, {"a3m": {"$artifact": "r"}}],
        "msa": {"A": {"paired": "p"}, "B": {"unpaired": "u"}},
    }
    assert FileSlot("chains[].a3m", "alignment", ()).locate(spec) == [
        (("chains", 0, "a3m"), "x.a3m"),
        (("chains", 2, "a3m"), {"$artifact": "r"}),
    ]
    assert FileSlot("msa.*.paired", "alignment", ()).locate(spec) == [
        (("msa", "A", "paired"), "p")
    ]
    assert FileSlot("absent", "structure").locate(spec) == []
    rewritten = FileSlot("msa.*.unpaired", "alignment", ()).rewrite(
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
    pdb.write_bytes((Path(__file__).parents[1] / "fixtures/handoff/design_clean.pdb").read_bytes())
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


class Reads:
    """Record the files under ``root`` that a block of code opens."""

    def __init__(self, root, monkeypatch):
        self.root, self.seen = Path(root).resolve(), set()
        real = io.open

        def traced(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                path = Path(file).resolve()
                if path.is_relative_to(self.root):
                    self.seen.add(path)
            return real(file, *args, **kwargs)

        monkeypatch.setattr(io, "open", traced)
        monkeypatch.setattr(builtins, "open", traced)


def declared_files(label, spec):
    found = set()
    for slot in tools.declaration(label).inputs:
        for _, value in slot.locate(spec):
            if isinstance(value, str):
                found.add(Path(value).resolve())
    return found


def fold_spec(root):
    from protrelay.contracts import Component, Molecule

    root.mkdir()
    files = {}
    for name, text in {
        "pa": ">query\nA\n>homolog key=3\nG\n",
        "pb": ">query\nA\n>homolog key=3\nG\n",
        "ua": ">query\nA\n>homolog\nG\n",
    }.items():
        files[name] = root / f"{name}.a3m"
        files[name].write_text(text)
    components = Molecule(
        (Component("A", "protein", "A", "enzyme"), Component("B", "protein", "A", "enzyme"))
    ).to_dict()
    msa = {
        "A": {"paired": str(files["pa"]), "unpaired": str(files["ua"])},
        "B": {"paired": str(files["pb"])},
    }
    return {"molecule": components, "msa": msa}


@pytest.mark.parametrize("label", ["opendde", "protenix", "boltz", "esmfold2-full"])
def test_fold_prepare_reads_exactly_the_declared_alignments(label, tmp_path, monkeypatch):
    spec = fold_spec(tmp_path / "in")
    reads = Reads(tmp_path / "in", monkeypatch)
    tools.adapter(label).prepare(spec, tmp_path / "work")
    assert reads.seen == declared_files(label, spec)
    assert len(reads.seen) == 3


def test_protenix_prepare_reads_the_declared_template(tmp_path, monkeypatch):
    spec = fold_spec(tmp_path / "in")
    template = tmp_path / "in" / "t.json"
    template.write_text(
        json.dumps([{"mmcif": "data_x", "queryIndices": [0], "templateIndices": [10]}])
    )
    spec["templates"] = {"A": str(template)}
    reads = Reads(tmp_path / "in", monkeypatch)
    tools.adapter("protenix").prepare(spec, tmp_path / "work")
    assert reads.seen == declared_files("protenix", spec)
    assert template.resolve() in reads.seen


def test_single_file_adapters_read_exactly_their_declared_file(tmp_path, monkeypatch):
    from protrelay.tools.msa import colabfold
    from protrelay.tools.sequence import ligandmpnn
    from protrelay.tools.stability import absolute_stability as stability

    (tmp_path / "in").mkdir()
    pdb = tmp_path / "in" / "x.pdb"
    pdb.write_bytes((Path(__file__).parents[1] / "fixtures/handoff/design_clean.pdb").read_bytes())
    a3m = tmp_path / "in" / "c.a3m"
    a3m.write_text(">query\nAGT\n")
    cases = {
        "ligandmpnn": (
            ligandmpnn,
            dict(
                backbone=str(pdb),
                seed=3,
                chains_to_design=["A"],
                source_dir=str(tmp_path),
                checkpoint=str(tmp_path / "c"),
            ),
        ),
        "esm3dg": (
            stability,
            dict(
                structure=str(pdb),
                variant="esm3dg",
                weights=str(tmp_path),
                cache=str(tmp_path),
                chain="A",
            ),
        ),
        "colabfold": (
            colabfold,
            {"mode": "unpaired", "chains": [{"id": "A", "sequence": "AGT", "a3m": str(a3m)}]},
        ),
    }
    for label, (module, spec) in cases.items():
        reads = Reads(tmp_path / "in", monkeypatch)
        module.prepare(spec, tmp_path / f"w-{label}")
        assert reads.seen == declared_files(label, spec), label
        assert reads.seen
