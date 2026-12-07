"""No module of the installed package imports a higher layer, a tool's modules or a sibling tool.

Every import is read from the source, including one inside a function or under ``TYPE_CHECKING``.
A layer is the second segment of a module name; a new top-level module raises ``KeyError`` until
it is given a rank here.
"""

import ast
from pathlib import Path

import protrelay

ROOT = Path(protrelay.__file__).resolve().parent
RANK = {
    "contracts": 0,
    "runtime": 1,
    "analysis": 1,
    "archive": 1,
    "tools": 2,
    "revisions": 2,
    "provision": 2,
    "execution": 3,
    "pipeline": 4,
    "integrations": 5,
    "cli": 6,
    "__main__": 6,
}


def is_module(name):
    path = ROOT.parent.joinpath(*name.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def imports():
    """``(importer, imported)`` for every import of a ``protrelay`` module by a module."""
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        if path == ROOT / "__init__.py":
            continue
        parts = path.relative_to(ROOT.parent).with_suffix("").parts
        package = ".".join(parts[:-1])
        importer = package if parts[-1] == "__init__" else ".".join(parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found += [(importer, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    anchor = package.split(".")[: len(package.split(".")) - node.level + 1]
                    base = ".".join([*anchor, *filter(None, [node.module])])
                for alias in node.names:
                    name = f"{base}.{alias.name}"
                    found.append((importer, name if is_module(name) else base))
    return [(a, b) for a, b in found if b.startswith("protrelay.")]


def layer(name):
    return RANK[name.split(".")[1]]


def family_tool(name):
    """``(family, tool)`` of a module under ``tools/<family>/``, tool None for a family module."""
    parts = name.split(".")
    if parts[1] != "tools" or len(parts) < 3 or not (ROOT / "tools" / parts[2]).is_dir():
        return None
    tool = parts[3] if len(parts) > 3 and (ROOT / "tools" / parts[2] / parts[3]).is_dir() else None
    return parts[2], tool


def test_no_module_imports_a_higher_layer():
    assert [(a, b) for a, b in imports() if layer(b) > layer(a)] == []


def test_no_module_outside_tools_imports_a_tool_module():
    assert [
        (a, b)
        for a, b in imports()
        if a.split(".")[1] != "tools" and b.split(".")[1] == "tools" and len(b.split(".")) > 3
    ] == []


def test_no_tool_imports_another_family_or_another_tool():
    found = []
    for a, b in imports():
        mine, theirs = family_tool(a), family_tool(b)
        if mine and theirs and (mine[0] != theirs[0] or theirs[1] not in (None, mine[1])):
            found.append((a, b))
    assert found == []
