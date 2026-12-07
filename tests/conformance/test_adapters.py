"""Every execution label conforms to its declared native interface facts.

Each scenario prepares a synthetic specification and collects fixture output files. No vendor process runs.
"""

import ast
from pathlib import Path

import pytest

from protrelay import revisions, tools
from protrelay.contracts import NativeInvocation, ToolResult, identity
from protrelay.execution.protocol import check_source_revision
from protrelay.runtime.native import capability

LABELS = sorted(tools.TOOLS)
RESULT_STATES = {"complete", "missing", "failed", "rejected"}


def package_dir(label):
    return Path(tools.__file__).resolve().parent.joinpath(*tools.TOOLS[label].split(".")[2:])


def test_fourteen_execution_labels_cover_twelve_adapter_packages():
    assert len(tools.TOOLS) == 14
    assert len({m for m in tools.TOOLS.values()}) == 12
    assert sum(revisions.lock(label) is None for label in LABELS) == 1
    assert revisions.lock("colabfold") is None
    assert len({m for label, m in tools.TOOLS.items() if revisions.lock(label) is not None}) == 11


def exported(source):
    """Names a module defines, imports or assigns at its top level."""
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


@pytest.mark.parametrize(
    ("source", "admitted"),
    [
        ("def prepare(spec, workdir): ...\ndef collect(inv, member): ...\n", True),
        ("from ._impl import prepare, collect\n", True),
        ("from ._impl import prepare as prepare, build as collect\n", True),
        ("from . import _impl\nprepare = _impl.prepare\ncollect = _impl.collect\n", True),
        ("from ._impl import prepare\n", False),
        ("from ._impl import _prepare as helper, collect_all\n", False),
        ("DECLARATION = None\n", False),
    ],
)
def test_the_admission_scan_sees_defined_and_re_exported_entry_points(source, admitted):
    assert ({"prepare", "collect"} <= exported(source)) is admitted


def test_a_new_adapter_package_is_admitted_only_when_every_table_names_it():
    """Scan the installed tool tree for packages that export prepare and collect."""
    root = Path(tools.__file__).resolve().parent
    found = set()
    for init in root.glob("*/*/__init__.py"):
        if {"prepare", "collect"} <= exported(init.read_text(encoding="utf-8")):
            found.add(init.parent.name)
    assert found == {module.rsplit(".", 1)[1] for module in tools.TOOLS.values()}
    for package in found:
        directory = next(
            package_dir(label) for label in LABELS if package_dir(label).name == package
        )
        assert (directory / "_declaration.py").is_file(), package
        assert (directory / "lock.json").is_file(), package
        assert package in capability.KERNELS and package in capability.GUARDS


@pytest.mark.parametrize("label", LABELS)
def test_prepare_and_collect_run_on_cpu_fixtures(label, recorded):
    log = recorded[label]
    assert log["prepared"] and log["collected"]
    for invocation in log["prepared"]:
        assert isinstance(invocation, NativeInvocation)
        assert invocation.tool == label
        assert Path(invocation.cwd).is_absolute()
        assert all(Path(path).is_absolute() for path in invocation.expected.values())
    for _, result in log["collected"]:
        assert isinstance(result, ToolResult)
        assert result.state in RESULT_STATES


@pytest.mark.parametrize("label", LABELS)
def test_every_label_completes_a_collect_with_artifacts(label, recorded):
    """The role checks below are vacuous for a label whose fixtures never emit artifacts."""
    complete = [r for _, r in recorded[label]["collected"] if r.state == "complete"]
    assert complete, f"no fixture collect completes for {label}"
    assert all(r.artifacts for r in complete), label


@pytest.mark.parametrize("label", LABELS)
def test_collected_roles_are_declared_roles(label, recorded):
    declaration = tools.declaration(label)
    emitted = set()
    for _, result in recorded[label]["collected"]:
        for artifact in result.artifacts:
            emitted.add(artifact.role)
            try:
                declaration.output(artifact.role)
            except KeyError:
                pytest.fail(f"{label} emitted the undeclared role {artifact.role!r}")
    assert emitted, f"{label} emitted no artifact on any fixture collect"


@pytest.mark.parametrize("label", LABELS)
def test_each_invocation_has_a_loadable_entry(label, recorded):
    folder = package_dir(label)
    for invocation in recorded[label]["prepared"]:
        resident = invocation.settings.get("resident")
        assert invocation.argv or resident, label
        if invocation.argv:
            entry = Path(invocation.argv[0])
            if label == "ligandmpnn":
                assert entry.name == "run.py"  # Loaded from the bound vendor checkout.
            else:
                assert entry.parent == folder and entry.is_file()
        if resident:
            module = Path(resident["module"])
            assert module.parent == folder and module.is_file()
            assert resident["engine"] in ("cpu", "jax", "torch")
            assert isinstance(resident["compatibility"], dict)
            assert type(resident["request"]["seed"]) is int and resident["request"]["seed"] >= 0


@pytest.mark.parametrize("label", LABELS)
def test_the_invocation_envelope_names_declared_fields_and_stays_out_of_results(label, recorded):
    declaration = tools.declaration(label)
    names = {setting.name for setting in declaration.settings}
    kinds = {{"name": "name", "revision": "source_sha"}[field.kind] for field in declaration.model}
    for invocation in recorded[label]["prepared"]:
        requested = invocation.settings["requested"]
        assert requested.keys() <= names, label
        # No setting is also written at the top level beside the envelope.
        assert not requested.keys() & invocation.settings.keys(), label
        assert invocation.settings.get("model", {}).keys() <= kinds, label
    for invocation, result in recorded[label]["collected"]:
        for key in ("requested", "model"):
            assert result.metadata.get(key) != invocation.settings.get(key, {}), (label, key)


@pytest.mark.parametrize("label", LABELS)
def test_ordered_replay_tracks_the_native_invocation(label, recorded):
    for invocation in recorded[label]["prepared"]:
        settings = invocation.settings
        if label == "rfd4":
            unit = settings["replay"]
            assert settings["replay_id"] == identity(unit)
            assert unit["seed"] == unit["ordered_members"][0]["requested_seed"]
            assert [m["member_id"] for m in unit["ordered_members"]] == [
                m["member_id"] for m in settings["members"]
            ]
        else:
            assert "replay" not in settings and "replay_id" not in settings


@pytest.mark.parametrize("label", LABELS)
def test_load_time_compatibility_follows_its_declaration(label):
    module = tools.adapter(label)
    lock = revisions.lock(label)
    served = getattr(module, "ADAPTER_API", None)
    assert (served is None) is (lock is None)
    if lock is None:
        return
    for revision in lock.revisions:
        revision.require_api(served)
        binding = {
            "source": {"checkout": "/vendor", "revision": revision.sha},
            "native": {"source_sha": revision.sha},
        }
        assert check_source_revision(label, binding, served) is revision
    with pytest.raises(revisions.UnregisteredRevision):
        check_source_revision(
            label,
            {"source": {"checkout": "/vendor", "revision": "0" * 40}},
            served,
        )


@pytest.mark.parametrize("label", LABELS)
def test_declared_capability_facts_are_consistent(label):
    declaration = tools.declaration(label)
    kernels = capability.kernel_facts(label)
    names = {s.name for s in declaration.settings}
    if kernels.policy == "none":
        assert "use_kernels" not in names or label == "ligandmpnn"
    assert capability.guard_facts(label) is capability.GUARDS[package_dir(label).name]
    for rule in declaration.capabilities:
        assert rule.setting in names


def test_variant_labels_pin_their_model_variant(tmp_path, adapter_scenarios):
    for label, variant in (("esmfold2-fast", "full"), ("esmfold2-full", "fast")):
        spec = {"molecule": adapter_scenarios.molecule(), "seed": 1, "variant": variant}
        with pytest.raises(ValueError, match="conflicts with the execution label"):
            tools.adapter(label).prepare(spec, tmp_path / label)
