"""Every prepared invocation survives translation into an Apptainer namespace.

A stand-in image file takes the place of a SIF; nothing runs, apptainer is never called.
"""

import hashlib
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.runtime import Binding, Mount, command
from protrelay.runtime.container import check_writable

LABELS = sorted(tools.TOOLS)
PACKAGE = Path(tools.__file__).resolve().parents[1]


def sif(tmp_path, root, **extra):
    image = tmp_path / "image.sif"
    image.write_bytes(b"stand-in image")
    return Binding(
        "sif",
        "python",
        image=str(image),
        image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        mounts=(Mount(str(root), str(root), True),),
        **extra,
    )


def common_root(recorded):
    paths = [Path(i.cwd) for log in recorded.values() for i in log["prepared"]]
    for parent in paths[0].parents:
        if all(path.is_relative_to(parent) for path in paths):
            return parent
    raise AssertionError("fixtures share no root")


def outside(word, root):
    path = Path(word)
    return path.is_absolute() and not path.is_relative_to(root) and not path.is_relative_to(PACKAGE)


@pytest.mark.parametrize("label", LABELS)
def test_prepared_invocation_translates_into_the_container_view(label, recorded, tmp_path):
    root = common_root(recorded)
    binding = sif(tmp_path, root)
    for invocation in recorded[label]["prepared"]:
        check_writable(binding, invocation)
        unmounted = [w for w in invocation.argv if outside(w, root)]
        if unmounted:
            # A vendor or site path that no mount covers is refused, never passed through.
            with pytest.raises(ValueError, match="no SIF mount"):
                command(binding, invocation)
            continue
        argv = command(binding, invocation)
        assert argv[:2] == ["apptainer", "exec"]
        tail = argv[argv.index(binding.image) + 1 :]
        # The wheel's packaged drivers are reached through the resource mount, never by the
        # host's site-packages path.
        assert not any(str(PACKAGE) in word for word in tail), tail
        for word in invocation.argv:
            if word.startswith(str(PACKAGE)):
                relative = Path(word).relative_to(PACKAGE)
                assert str(Path("/opt/protrelay-resources") / relative) in tail


def test_the_resource_mount_is_read_only_and_working_paths_are_writable(recorded, tmp_path):
    root = common_root(recorded)
    binding = sif(tmp_path, root)
    invocation = recorded["colabfold"]["prepared"][0]
    argv = command(binding, invocation)
    binds = [argv[i + 1] for i, word in enumerate(argv) if word == "--bind"]
    assert f"{PACKAGE}:/opt/protrelay-resources:ro" in binds
    assert f"{invocation.cwd}:{invocation.cwd}:rw" in binds or f"{root}:{root}:rw" in binds


def test_an_input_outside_every_mount_is_refused(recorded, tmp_path):
    root = common_root(recorded)
    binding = sif(tmp_path, root)
    invocation = recorded["colabfold"]["prepared"][0]
    outside = type(invocation)(
        invocation.tool, (invocation.argv[0], "/nowhere/else/input.json"), invocation.cwd
    )
    with pytest.raises(ValueError, match="no SIF mount"):
        command(binding, outside)
