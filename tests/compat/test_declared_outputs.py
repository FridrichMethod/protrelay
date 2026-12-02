"""The declared output vocabulary equals the emitted vocabulary and never touches identity.

Emitted roles come from three sources: the collect fixtures of ``vocabulary.json`` (observed
with the installed build), extra CPU collect fixtures built here for the fold draw layouts, and
the role literals and f-strings that the adapter sources pass to ``Artifact.from_path``. A role
is declared exactly when some source emits it, and every emitted name belongs to one declared
output.
"""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from protrelay import tools

HERE = Path(__file__).resolve().parent
TOOLS_DIR = Path(tools.__file__).resolve().parent


def _replay():
    qualified = "protrelay_compat_replay"
    if qualified not in sys.modules:
        spec = importlib.util.spec_from_file_location(qualified, HERE / "replay.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
    return sys.modules[qualified]


def packages():
    return sorted({module.rsplit(".", 1)[1] for module in set(tools.TOOLS.values())})


def package_directory(package):
    return next(
        TOOLS_DIR.joinpath(*module.split(".")[2:])
        for module in tools.TOOLS.values()
        if module.rsplit(".", 1)[1] == package
    )


# vocabulary.json fixture name -> adapter package
FIXTURE_PACKAGE = {
    "bindcraft2": "bindcraft2",
    "bioemu2": "bioemu2",
    "boltzgen": "boltzgen",
    "boltz": "boltz",
    "colabfold": "colabfold",
    "esm3dg": "absolute_stability",
    "esmfold2": "esmfold2",
    "ligandmpnn": "ligandmpnn",
    "opendde": "opendde",
    "protenix": "protenix",
    "pxdesign": "pxdesign",
    "rfd4": "rfd4",
    "saprotdg": "absolute_stability",
}


def fixture_roles(observation):
    found = {package: set() for package in packages()}
    for name, record in observation["roles"].items():
        package = FIXTURE_PACKAGE[name.split("-")[0]]
        found[package].update(record["roles"])
    return found


def draw_fixture_roles(probes, root):
    """Roles of fold collections whose files exist but need not be valid (names only)."""
    found = {}
    for label in ("opendde", "protenix", "boltz", "esmfold2-fast", "esmfold2-full"):
        module = tools.adapter(label)
        names = found.setdefault(tools.TOOLS[label].rsplit(".", 1)[1], set())
        for count in (1, 2):
            work = root / f"{label}-{count}"
            inv = module.prepare(
                {
                    "molecule": probes.molecule(),
                    "seed": 23,
                    "settings": {"samples_per_seed": count},
                },
                work,
            )
            for path in inv.expected.values():
                probes.write(Path(path), "unreadable but present")
            names.update(a.role for a in module.collect(inv, "m").artifacts)
        if label.startswith("esmfold2"):
            for count in (1, 2):
                invalid = module.prepare(
                    {
                        "molecule": probes.molecule(),
                        "seed": 3,
                        "settings": {"samples_per_seed": count},
                    },
                    root / f"{label}-invalid-{count}",
                )
                prefixes = [""] if count == 1 else [f"draw_{i}_" for i in range(count)]
                for prefix in prefixes:
                    marker = Path(invalid.expected[prefix + "structure"]).with_name("invalid.json")
                    probes.write(marker, "{}")
                    probes.write(marker.with_name("invalid-confidence.npz"), "x")
                names.update(a.role for a in module.collect(invalid, "m").artifacts)
    return found


def source_roles(package):
    """Role names that an adapter package's source passes to ``Artifact.from_path``.

    Literals are taken as they are and f-strings with every field replaced by ``0``.
    """
    roles = set()

    def name(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            parts = [v.value if isinstance(v, ast.Constant) else "0" for v in node.values]
            return "".join(parts)
        return None

    for path in package_directory(package).glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_path"
                and node.args
                and (value := name(node.args[0])) is not None
            ):
                roles.add(value)
            # ``for role, path in (("receipt", x), ...)`` and the same in a comprehension.
            loops = []
            if isinstance(node, ast.For):
                loops.append((node.target, node.iter))
            if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
                loops.extend((g.target, g.iter) for g in node.generators)
            for target, iterable in loops:
                if (
                    isinstance(target, ast.Tuple)
                    and isinstance(target.elts[0], ast.Name)
                    and target.elts[0].id == "role"
                    and isinstance(iterable, (ast.Tuple, ast.List))
                ):
                    for item in iterable.elts:
                        if isinstance(item, ast.Tuple) and (value := name(item.elts[0])):
                            roles.add(value)
    return roles


def test_declared_vocabulary_equals_emitted_vocabulary(observation, probes, tmp_path):
    emitted = fixture_roles(observation)
    for package, names in draw_fixture_roles(probes, tmp_path).items():
        emitted[package] |= names
    for package in packages():
        emitted[package] |= source_roles(package)
    # The probe collects write ColabFold alignments under their chain IDs; the source scan
    # sees the f-string. Together they show every declared output is emitted.
    for label in tools.TOOLS:
        package = tools.TOOLS[label].rsplit(".", 1)[1]
        declaration = tools.declaration(label)
        assert declaration.adapter == package
        names = emitted[package]
        unknown = sorted(n for n in names if not _declared(declaration, n))
        assert not unknown, f"{package} emits undeclared roles {unknown}"
        silent = sorted(
            o.role for o in declaration.outputs if not any(o.match(n) is not None for n in names)
        )
        assert not silent, f"{package} declares roles nothing emits {silent}"


def _declared(declaration, name):
    try:
        declaration.output(name)
    except KeyError:
        return False
    return True


def test_every_role_of_the_vocabulary_snapshot_is_declared(vocabulary):
    for fixture, record in vocabulary["roles"].items():
        declaration = tools.declaration(
            {
                "esmfold2": "esmfold2-full",
                "esm3dg": "esm3dg",
                "saprotdg": "saprotdg",
            }.get(fixture.split("-")[0], fixture.split("-")[0])
        )
        for role in record["roles"]:
            assert _declared(declaration, role), (fixture, role)


def test_receipt_vocabulary_is_reachable_only_through_a_stated_alias(vocabulary):
    """F-04: the receipts' own names resolve only for their producer, format and direction."""
    facts = vocabulary["known_discrepancies"]["F-04"]
    for fact in facts.values():
        assert fact["declared"]["prepared_structure"] == "placeholder_structure"
    for label in ("boltzgen", "pxdesign"):
        declaration = tools.declaration(label)
        role = declaration.resolve_alias("placeholder_structure", format="placeholder.json/1")
        assert role.role == "backbone" and role.mode == "placeholder"
        with pytest.raises(KeyError):
            declaration.resolve_alias("placeholder_structure", format="placeholder.json/2")
        with pytest.raises(KeyError):
            declaration.resolve_alias(
                "placeholder_structure", format="placeholder.json/1", direction="from_emitted"
            )
        assert not _declared(declaration, "placeholder_structure")
    assert (
        tools.declaration("boltzgen")
        .resolve_alias("boltzgen_native_metadata", format="placeholder.json/1")
        .role
        == "native_metadata"
    )
    for label in ("ligandmpnn", "opendde", "esm3dg"):
        with pytest.raises(KeyError):
            tools.declaration(label).resolve_alias(
                "placeholder_structure", format="placeholder.json/1"
            )


@pytest.mark.parametrize("name", [c.__name__ for c in _replay().CHECKS])
def test_legacy_identities_never_consult_a_declaration(name, sample, tmp_path, monkeypatch):
    """Task, prediction, score and result identities and the readers ignore declarations."""

    def refuse(label):
        raise AssertionError(f"declaration({label!r}) consulted by a legacy path")

    monkeypatch.setattr(tools, "declaration", refuse)
    check = next(c for c in _replay().CHECKS if c.__name__ == name)
    check(sample, tmp_path)


def test_hash_modules_do_not_import_declarations():
    """No identity-bearing module reads the output declarations."""
    package = Path(tools.__file__).resolve().parent.parent
    for relative in (
        "pipeline/manifests.py",
        "pipeline/lineage.py",
        "execution/coordinator.py",
        "execution/worker.py",
    ):
        source = (package / relative).read_text()
        assert ".outputs" not in source and "OutputRole" not in source, relative
