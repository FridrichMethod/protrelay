"""The standard resolution set in examples/resolutions is valid for the installed registry.

Every directory examples/resolutions/<tool>/<revision id>/<label>/ is discovered, not listed:
<tool> is a tool that ``install_runtime`` builds, <revision id> names a registered revision of
it, <label> is the resolution's profile, and the directory holds exactly the resolution files.
Every built tool, and every registered revision of it, has at least one resolution.
Fixture evidence: it reads files and builds no environment.
"""

from importlib import import_module
from pathlib import Path

import pytest

from protrelay import provision, revisions
from protrelay.tools import TOOLS

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
RESOLUTIONS = EXAMPLES / "resolutions"
# The regular files beside the tool directories: the freezing script and its guide.
ROOT_FILES = ("README.md", "freeze.py")

if not EXAMPLES.is_dir():
    pytest.skip("no examples/ beside the tests", allow_module_level=True)


def subdirectories(path):
    return sorted(child for child in path.iterdir() if child.is_dir() and not child.is_symlink())


def discovered():
    """Every <tool>/<revision id>/<label> directory below examples/resolutions."""
    if not RESOLUTIONS.is_dir():
        return []
    return [
        label
        for tool in subdirectories(RESOLUTIONS)
        for identifier in subdirectories(tool)
        for label in subdirectories(identifier)
    ]


DIRECTORIES = discovered()


def name(directory):
    return directory.relative_to(RESOLUTIONS).as_posix()


def test_the_standard_set_is_not_empty():
    assert RESOLUTIONS.is_dir(), f"{RESOLUTIONS} is missing"
    assert DIRECTORIES, f"{RESOLUTIONS} holds no <tool>/<revision id>/<label> resolution"


def test_the_tree_has_no_stray_entries():
    """Above the label directories lie only tool and revision id directories, none empty.

    The root also holds the freezing script and its guide, ROOT_FILES, as regular files.
    """
    assert RESOLUTIONS.is_dir(), f"{RESOLUTIONS} is missing"
    tools = subdirectories(RESOLUTIONS)
    identifiers = [identifier for tool in tools for identifier in subdirectories(tool)]
    stray = []
    for parent in [RESOLUTIONS, *tools, *identifiers]:
        stray += [
            name(child)
            for child in parent.iterdir()
            if (child.is_symlink() or not child.is_dir())
            and not (
                parent == RESOLUTIONS
                and child.name in ROOT_FILES
                and child.is_file()
                and not child.is_symlink()
            )
        ]
        if not subdirectories(parent):
            stray.append(f"{name(parent)} (empty)")
    assert sorted(stray) == []


def test_the_tool_directories_are_the_built_tools():
    tools = sorted(tool.name for tool in subdirectories(RESOLUTIONS))
    assert tools == sorted(provision.BACKENDS)


def test_every_registered_revision_of_a_built_tool_has_a_resolution():
    covered = {tuple(directory.relative_to(RESOLUTIONS).parts[:2]) for directory in DIRECTORIES}
    registered = {
        (tool, revision.id)
        for tool in provision.BACKENDS
        for revision in revisions.lock(tool).revisions
    }
    assert sorted(registered - covered) == []


@pytest.mark.parametrize("directory", DIRECTORIES, ids=name)
def test_example_resolution_is_valid(directory):
    tool, identifier, label = directory.relative_to(RESOLUTIONS).parts
    members = sorted(directory.iterdir())
    assert [member.name for member in members] == sorted(provision.RESOLUTION_FILES)
    assert all(member.is_file() and not member.is_symlink() for member in members)
    assert tool in provision.BACKENDS
    revision = revisions.lock(tool).by_id(identifier)
    revision.require_api(import_module(TOOLS[tool]).ADAPTER_API)
    record = provision.validate_resolution(tool, directory)
    assert record["source_sha"] == revision.sha
    assert record["profile"] == label
    assert record["backend"] == provision.BACKENDS[tool].name
