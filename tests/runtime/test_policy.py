"""Tool kernel, precision and guard facts, and the source and offline policy a binding declares.

Fixture evidence only: kernel selection is run against a fake ``torch``; git runs on
repositories created by the test; no vendor process starts.
"""

import contextlib
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts.settings import capability
from protrelay.runtime import policy

TOOLS_DIR = Path(tools.__file__).resolve().parent
LABELS = {}
for _label, _module in tools.TOOLS.items():
    LABELS.setdefault(_module.rsplit(".", 1)[1], _label)


def sources(package):
    root = TOOLS_DIR.joinpath(*tools.TOOLS[LABELS[package]].split(".")[2:])
    return {p.name: p.read_text(encoding="utf-8") for p in root.glob("*.py")}


def git(root, *args):
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "vendor"
    root.mkdir()
    git(root, "init", "-q")
    (root / "tracked.py").write_text("x = 1\n")
    (root / ".gitignore").write_text("ignored.txt\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    return root


def head(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def binding(root, **capabilities):
    return {
        "kind": "executable",
        "entrypoint": sys.executable,
        "source": {"checkout": str(root), "revision": head(root), "capabilities": capabilities},
    }


def check_policy(label, binding):
    """The policy check the worker runs for a label, with the label's declared guards."""
    return policy.check_policy(label, binding, tools.declaration(label).guards)


# Kernel facts against the shared policy


def fake_torch(cc):
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda _: types.SimpleNamespace(
            name="stand-in", uuid="u", total_memory=2**30
        ),
        get_device_capability=lambda _: cc,
    )
    return types.SimpleNamespace(
        cuda=cuda, version=types.SimpleNamespace(cuda="12"), __version__="0"
    )


# How each adapter package takes part in kernel selection: ``policy`` is "shared" when the
# tool asks the shared decision (``_kernel_policy``), "own" when it selects its own kernels
# and "none" when it has no optional kernel path; ``optional`` is the fused family the
# shared probe runs (None when the optional path is not applicable); ``fp32_on_cc7`` is
# true when the shared decision selects fp32 on compute capability 7.
KERNELS = {
    "rfd4": ("shared", None, True),
    "bindcraft2": ("own", None, False),
    "boltzgen": ("shared", "cuequivariance", True),
    "pxdesign": ("shared", "layernorm", True),
    "ligandmpnn": ("shared", None, False),
    "colabfold": ("none", None, False),
    "esmfold2": ("shared", "esm", True),
    "boltz": ("shared", "cuequivariance", True),
    "protenix": ("shared", "cuequivariance", True),
    "opendde": ("shared", "cuequivariance", True),
    "bioemu2": ("none", None, False),
    "absolute_stability": ("none", None, False),
}
SHARED = sorted(p for p, (kernel_policy, _, _) in KERNELS.items() if kernel_policy == "shared")


@pytest.mark.parametrize("package", SHARED)
@pytest.mark.parametrize("cc", [(7, 5), (8, 0)])
def test_kernel_facts_equal_the_shared_decision(package, cc, tmp_path, monkeypatch):
    from protrelay.runtime.native import _kernel_policy

    fp32_on_cc7 = KERNELS[package][2]
    monkeypatch.setitem(sys.modules, "torch", fake_torch(cc))
    monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: _kernel_policy.allocated_device(fake_torch(cc)))
    monkeypatch.setattr(_kernel_policy, "_isolated_probe", lambda *a, **k: None)
    decision = _kernel_policy.decision(LABELS[package], "bf16", tmp_path / "receipt.json")
    assert decision["optional_path_applicable"] is (package not in {"ligandmpnn", "rfd4"})
    assert decision["selected_dtype"] == ("fp32" if cc[0] == 7 and fp32_on_cc7 else "bf16")


FAMILY_OF_PROBE = {"_cueq": "cuequivariance", "_esm": "esm", "_pxdesign": "layernorm"}


def probed_family(label, monkeypatch, tmp_path):
    """The optional family the shared probe runs for a label, or None when it runs none."""
    from protrelay.runtime.native import _kernel_policy

    called = []
    for name in FAMILY_OF_PROBE:
        monkeypatch.setattr(_kernel_policy, name, lambda *a, _n=name, **k: called.append(_n))
    torch = fake_torch((8, 0))
    torch.bfloat16, torch.float32 = "bf16", "fp32"
    torch.inference_mode = lambda: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(_kernel_policy.runpy, "run_path", lambda *a, **k: {"load": lambda b: None})
    binding = tmp_path / "binding.json"
    binding.write_text("{}")
    try:
        _kernel_policy.probe(label, "bf16", binding)
    except ValueError as error:
        assert "No optional primitive smoke" in str(error)
        return None
    families = {FAMILY_OF_PROBE[name] for name in called}
    assert len(families) == 1, (label, called)
    return families.pop()


@pytest.mark.parametrize("package", SHARED)
def test_optional_family_is_the_one_the_shared_probe_runs(package, monkeypatch, tmp_path):
    found = probed_family(LABELS[package], monkeypatch, tmp_path)
    assert found == KERNELS[package][1], package


def decide(backend, cc, dtype, tmp_path, monkeypatch, failing=(), context=None):
    """Run the shared decision on a stand-in device; ``failing`` routes fail their smoke."""
    from protrelay.runtime.native import _kernel_policy

    smoked = []

    def smoke(backend, dtype, uuid, binding=None, route=None):
        assert uuid == "GPU-u"
        smoked.append(route)
        return f"{route} failed" if route in failing else None

    monkeypatch.setitem(sys.modules, "torch", fake_torch(cc))
    monkeypatch.setattr(_kernel_policy, "_isolated_device", lambda: _kernel_policy.allocated_device(fake_torch(cc)))
    monkeypatch.setattr(_kernel_policy, "_isolated_probe", smoke)
    receipt = tmp_path / f"{backend}-{cc[0]}{cc[1]}-{dtype}.json"
    result = _kernel_policy.decision(backend, dtype, receipt, context)
    assert json.loads(receipt.read_text()) == result
    return result, smoked[1:]


@pytest.mark.parametrize(
    ("cc", "member"), [((8, 0), "sm80"), ((9, 0), "sm90"), ((12, 0), "sm120")]
)
def test_opendde_takes_opendde_kernel_where_a_native_member_serves(
    cc, member, tmp_path, monkeypatch
):
    from protrelay.runtime.native import _kernel_policy

    result, smoked = decide("opendde", cc, "bf16", tmp_path, monkeypatch)
    assert smoked == ["opendde_kernel"]
    assert result["selected_route"] == "opendde_kernel"
    assert result["selected_kernel_backend"] == "fused"
    assert result["selected_dtype"] == "bf16"
    assert _kernel_policy.OPENDDE_KERNEL_MEMBERS[cc] == member


@pytest.mark.parametrize("cc", [(8, 6), (8, 9), (10, 0)])
def test_opendde_takes_cuequivariance_where_no_native_member_serves(cc, tmp_path, monkeypatch):
    result, smoked = decide("opendde", cc, "bf16", tmp_path, monkeypatch)
    assert smoked == ["cuequivariance"]
    assert result["selected_route"] == "cuequivariance"
    assert [a["route"] for a in result["route_attempts"]] == ["opendde_kernel", "cuequivariance"]
    assert result["route_attempts"][0]["eligible"] is False


@pytest.mark.parametrize(
    ("dtype", "context"), [("fp32", None), ("bf16", {"model_name": "opendde_v1"})]
)
def test_opendde_kernel_serves_only_bf16_opendde_v2(dtype, context, tmp_path, monkeypatch):
    result, smoked = decide("opendde", (9, 0), dtype, tmp_path, monkeypatch, context=context)
    assert smoked == ["cuequivariance"]
    assert result["selected_route"] == "cuequivariance"


def test_a_failed_smoke_falls_through_to_the_next_route(tmp_path, monkeypatch):
    result, smoked = decide(
        "opendde", (8, 0), "bf16", tmp_path, monkeypatch, failing={"opendde_kernel"}
    )
    assert smoked == ["opendde_kernel", "cuequivariance"]
    assert result["selected_route"] == "cuequivariance"
    assert result["probe_errors"] == {"opendde_kernel": "opendde_kernel failed"}
    assert result["route_attempts"][0]["smoke"] == "failed"


def test_every_failed_smoke_keeps_the_reference_path(tmp_path, monkeypatch):
    result, smoked = decide(
        "opendde", (8, 0), "bf16", tmp_path, monkeypatch,
        failing={"opendde_kernel", "cuequivariance"},
    )
    assert smoked == ["opendde_kernel", "cuequivariance"]
    assert result["selected_route"] == "reference"
    assert result["selected_kernel_backend"] == "reference"


@pytest.mark.parametrize("backend", ["opendde", "boltz", "protenix", "esmfold2-fast"])
def test_compute_capability_7_keeps_the_reference_path_in_fp32(backend, tmp_path, monkeypatch):
    result, smoked = decide(backend, (7, 0), "bf16", tmp_path, monkeypatch)
    assert smoked == []
    assert result["selected_route"] == "reference"
    assert result["selected_dtype"] == "fp32"
    assert all(a["eligible"] is False for a in result["route_attempts"])


def test_a_tool_without_optional_routes_keeps_the_reference_path(tmp_path, monkeypatch):
    for backend in ("ligandmpnn", "rfd4"):
        result, smoked = decide(backend, (9, 0), "bf16", tmp_path, monkeypatch)
        assert smoked == [] and result["selected_route"] == "reference"
        assert result["optional_path_applicable"] is False


def test_pxdesign_records_why_it_kept_the_reference_layernorm(tmp_path, monkeypatch):
    result, smoked = decide("pxdesign", (9, 0), "bf16", tmp_path, monkeypatch)
    assert smoked == [] and result["selected_route"] == "reference"
    assert "no frozen PXDesign fast LayerNorm" in result["route_attempts"][0]["reason"]


@pytest.mark.parametrize(
    ("policy", "cc", "expected"),
    [
        ("false", (9, 0), "reference"),
        ("true", (9, 0), "opendde_kernel"),
        ("true", (8, 6), "cuequivariance"),
        ("auto", (7, 0), "reference"),
    ],
)
def test_select_route_follows_the_policy(policy, cc, expected):
    from protrelay.runtime.native import _kernel_policy

    smoked = []
    route, _ = _kernel_policy.select_route(
        policy, cc, "bf16", _kernel_policy.routes("opendde"), smoked.append
    )
    assert route == expected
    assert smoked == []


def test_the_opendde_kernel_probe_forces_the_native_member(monkeypatch):
    from protrelay.runtime.native import _kernel_policy

    seen = []
    monkeypatch.setattr(_kernel_policy, "_opendde_kernel", lambda torch: seen.append(torch))
    torch = fake_torch((9, 0))
    torch.bfloat16, torch.float32 = "bf16", "fp32"
    torch.inference_mode = lambda: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    _kernel_policy.probe("opendde", "bf16", None, "opendde_kernel")
    assert seen == [torch]
    with pytest.raises(ValueError, match="No OpenDDE-Kernel route"):
        _kernel_policy.probe("boltz", "bf16", None, "opendde_kernel")


@pytest.mark.parametrize("package", sorted(LABELS))
def test_a_tool_asks_the_shared_policy_exactly_when_its_facts_say_so(package):
    uses = any(
        re.search(r"(?<![A-Za-z0-9])_kernel_policy", text) for text in sources(package).values()
    )
    assert bool(uses) is (KERNELS[package][0] == "shared")


def test_driver_and_declaration_agree_on_which_tools_take_use_kernels():
    for label in tools.TOOLS:
        names = {s.name for s in tools.declaration(label).settings}
        assert ("use_kernels" in names) is (KERNELS[tools.package_name(label)][0] != "none")


def test_unsupported_kernel_value_is_a_declared_rule():
    declaration = tools.declaration("bindcraft2")
    rules = [r for r in declaration.capabilities if r.setting == "use_kernels"]
    assert [(r.value, r.result) for r in rules] == [(True, "unsupported")]
    assert KERNELS["bindcraft2"][0] == "own"


# Precision facts

NO_PRECISION = {"bindcraft2", "ligandmpnn", "colabfold", "esm3dg", "saprotdg"}


def test_dtype_is_declared_exactly_where_a_tool_applies_precision():
    for label in tools.TOOLS:
        declaration = tools.declaration(label)
        declared = any(s.name == "dtype" for s in declaration.settings)
        assert declared is (label not in NO_PRECISION)
        if declared:
            dtype = declaration.setting("dtype")
            assert dtype.default in dtype.values
            result = capability(declaration, "dtype", dtype.default, {})[0]
            assert result in {"supported", "unverifiable"}


def test_observed_precision_is_declared_only_where_a_receipt_reports_it():
    observed = {
        label
        for label in tools.TOOLS
        if any(o.setting == "dtype" for o in tools.declaration(label).observed)
    }
    assert observed == {"rfd4", "protenix", "opendde", "bioemu2"}


def test_boltzgen_precision_rules_follow_the_kernel_selection():
    declaration = tools.declaration("boltzgen")

    def result(dtype, **given):
        return capability(declaration, "dtype", dtype, given)[0]

    assert result("fp32", use_kernels="auto") == "supported"
    assert result("bf16", use_kernels="auto") == "unverifiable"
    assert result("fp32", use_kernels=False) == "unsupported"
    assert result("bf16", use_kernels=True) == "unverifiable"
    assert result("bf16") == "unverifiable"


# Guard facts against the native sources


# What each guard looks like in the native sources. A download mode is read from the strongest
# marker present: a replaced downloader, a recorded protocol, a local-file precheck, the
# offline variables, nothing.
DOWNLOAD_MARKERS = (
    ("hook", r"refuse_download|download_from_url = |download_inference_cache"),
    ("protocol", r"downloads_allowed"),
    ("precheck", r"missing local Protenix asset"),
    ("env", r"HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE"),
)
ASSET_MARKER = r"verify_bound_assets|verify_assets|item\[\"sha256\"\]"


def native_sources(package):
    """The modules that run inside the vendor environment (everything but ``__init__``)."""
    return {n: t for n, t in sources(package).items() if n != "__init__.py"}


def observed_download(package):
    text = "\n".join(sources(package).values())
    for mode, marker in DOWNLOAD_MARKERS:
        if re.search(marker, text):
            return mode
    return "none"


def guards(package):
    return tools.declaration(LABELS[package]).guards


@pytest.mark.parametrize("package", sorted(LABELS))
def test_guard_facts_match_the_native_sources(package):
    facts = guards(package)
    text = "\n".join(sources(package).values())
    assert ("is_relative_to(source)" in text) is facts.imports
    assert observed_download(package) == facts.download
    rehashes = any(re.search(ASSET_MARKER, t) for t in native_sources(package).values())
    # Verifying some model files cannot establish whole-inventory consumption.
    if facts.assets:
        assert rehashes
    assert ("offline" in text and "msa" in text.lower()) or not facts.network


@pytest.mark.parametrize("tool", ["esmfold2-fast", "esmfold2-full", "esm3dg", "saprotdg"])
def test_checkpoint_verification_does_not_claim_every_registered_asset_was_consumed(checkout, tool):
    report = check_policy(tool, binding(checkout, assets="consumed"))
    assert report["assets"] == "unverifiable"


def test_the_source_markers_tell_the_download_modes_apart():
    assert {guards(p).download for p in LABELS} == {
        "hook",
        "env",
        "precheck",
        "protocol",
        "none",
    }
    assert {p for p in LABELS if guards(p).assets} == {
        "bindcraft2",
        "pxdesign",
        "opendde",
        "bioemu2",
    }


def test_every_kernel_row_names_an_adapter_package():
    assert set(KERNELS) == set(LABELS)


def test_the_labels_of_one_package_share_its_guards():
    for label, module in tools.TOOLS.items():
        assert tools.declaration(label).guards == guards(module.rsplit(".", 1)[1]), label


# Source state


def test_source_state_separates_tracked_untracked_and_ignored(checkout):
    clean = policy.source_state(checkout)
    assert clean == policy.SourceState(head(checkout), (), ())
    (checkout / "ignored.txt").write_text("x")
    assert policy.source_state(checkout).untracked == ()
    (checkout / "new.py").write_text("y")
    assert policy.source_state(checkout).untracked == ("new.py",)
    (checkout / "tracked.py").write_text("x = 2\n")
    assert policy.source_state(checkout).modified == ("tracked.py",)
    git(checkout, "add", "tracked.py")
    assert policy.source_state(checkout).modified == ("tracked.py",)


def hide(root, flag):
    git(root, "update-index", flag, "tracked.py")
    (root / "tracked.py").write_text("x = 2\n")


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_a_modified_file_hidden_from_status_is_reported_not_verified(checkout, flag):
    hide(checkout, flag)
    assert policy.source_state(checkout).modified == ()
    assert policy.source_state(checkout).hidden == ("tracked.py",)
    report = check_policy("opendde", binding(checkout, clean="tracked"))
    assert report["clean"] == "unverifiable"


def test_a_clean_checkout_has_no_hidden_entries(checkout):
    assert policy.source_state(checkout).hidden == ()


def test_source_state_never_runs_the_checkouts_fsmonitor(checkout, tmp_path):
    marker = tmp_path / "ran"
    hook = tmp_path / "hook.sh"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\nprintf '\\0'\n")
    hook.chmod(0o755)
    git(checkout, "config", "core.fsmonitor", str(hook))
    (checkout / "tracked.py").write_text("x = 3\n")
    assert policy.source_state(checkout).modified == ("tracked.py",)
    assert not marker.exists()


def test_source_state_does_not_touch_the_index(checkout):
    index = checkout / ".git" / "index"
    # Stale the stat cache so that a plain `git status` would refresh and rewrite the index.
    os.utime(checkout / "tracked.py", (1, 1))
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    time.sleep(0.05)
    policy.source_state(checkout)
    check_policy("opendde", binding(checkout, clean="all"))
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before


def test_a_tracked_name_that_is_not_utf8_is_read(checkout):
    raw = os.fsencode(checkout) + b"/bad-\xff-name.txt"
    try:
        with open(raw, "w") as handle:
            handle.write("y\n")
    except OSError:
        pytest.skip("the file system refuses a name that is not UTF-8")
    git(checkout, "add", "-A")
    git(checkout, "commit", "-qm", "odd")
    assert policy.source_state(checkout).hidden == ()
    git(checkout, "update-index", "--assume-unchanged", os.fsdecode(b"bad-\xff-name.txt"))
    assert policy.source_state(checkout).hidden == (os.fsdecode(b"bad-\xff-name.txt"),)


FILTERS = {
    "clean": "sh -c 'touch {marker}; cat'",
    "smudge": "sh -c 'touch {marker}; cat'",
    "process": "sh -c 'touch {marker}; exit 1'",
}


@pytest.mark.parametrize("driver", sorted(FILTERS))
@pytest.mark.parametrize("required", [False, True])
def test_source_state_never_runs_a_configured_filter_driver(checkout, tmp_path, driver, required):
    marker = tmp_path / "ran"
    (checkout / ".gitattributes").write_text("*.py filter=probe\n")
    git(checkout, "add", ".gitattributes")
    git(checkout, "commit", "-qm", "attributes")
    git(checkout, "config", f"filter.probe.{driver}", FILTERS[driver].format(marker=marker))
    if required:
        git(checkout, "config", "filter.probe.required", "true")
    # Stale stat data make git read the file again, and reading applies the clean filter.
    os.utime(checkout / "tracked.py", (1, 1))
    state = policy.source_state(checkout)
    assert not marker.exists()
    assert state.modified == () and state.head == head(checkout)
    (checkout / "tracked.py").write_text("x = 5\n")
    assert policy.source_state(checkout).modified == ("tracked.py",)
    assert not marker.exists()


def test_the_filter_probe_would_run_without_the_neutralization(checkout, tmp_path):
    # Control for the test above: plain git status does run the configured clean filter.
    marker = tmp_path / "ran"
    (checkout / ".gitattributes").write_text("*.py filter=probe\n")
    git(checkout, "add", ".gitattributes")
    git(checkout, "commit", "-qm", "attributes")
    git(checkout, "config", "filter.probe.clean", FILTERS["clean"].format(marker=marker))
    os.utime(checkout / "tracked.py", (1, 1))
    git(checkout, "status", "--porcelain")
    assert marker.exists()


def test_a_missing_or_unversioned_checkout_is_a_value_error(tmp_path):
    for path in (tmp_path / "absent", tmp_path):
        with pytest.raises(ValueError, match="checkout") as caught:
            policy.source_state(path)
        assert str(path) in str(caught.value)
    absent = {
        "source": {"checkout": str(tmp_path / "absent"), "capabilities": {"clean": "tracked"}}
    }
    with pytest.raises(ValueError, match="checkout"):
        check_policy("opendde", absent)


def test_a_repository_without_a_commit_is_a_value_error(tmp_path):
    root = tmp_path / "unborn"
    root.mkdir()
    git(root, "init", "-q")
    with pytest.raises(ValueError, match="no commit") as caught:
        policy.source_state(root)
    assert isinstance(caught.value.__cause__, subprocess.CalledProcessError)


def test_a_subdirectory_of_another_repository_is_not_a_checkout(checkout):
    inner = checkout / "inner"
    inner.mkdir()
    (inner / "file.txt").write_text("z\n")
    with pytest.raises(ValueError, match="not the root") as caught:
        policy.source_state(inner)
    assert str(inner) in str(caught.value)
    nested = binding(checkout, clean="tracked")
    nested["source"]["checkout"] = str(inner)
    with pytest.raises(ValueError, match="not the root"):
        check_policy("opendde", nested)
    git(checkout, "add", "inner")
    git(checkout, "commit", "-qm", "inner")
    with pytest.raises(ValueError, match="not the root"):
        policy.source_state(inner)


def test_a_symlink_to_the_repository_root_is_a_checkout(checkout, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(checkout, target_is_directory=True)
    assert policy.source_state(link) == policy.source_state(checkout)


def test_source_state_ignores_inherited_git_environment(checkout, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q")
    expected = policy.SourceState(head(checkout), (), ())
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / "index"))
    assert policy.source_state(checkout) == expected


# Declared capabilities


def test_a_binding_without_capabilities_declares_nothing():
    assert policy.declared_capabilities({"source": {"checkout": "/x"}}) == policy.Capabilities()
    assert policy.declared_capabilities({}) == policy.Capabilities()


@pytest.mark.parametrize(
    "raw",
    [
        [],
        {"clean": "yes"},
        {"clean": True},
        {"imports": "site"},
        {"offline": "true"},
        {"caches": "ccd"},
        {"caches": ["ccd", "ccd"]},
        {"network": ["web"]},
        {"unknown": 1},
    ],
)
def test_malformed_capabilities_are_refused(raw):
    with pytest.raises(ValueError, match="capabilities"):
        policy.declared_capabilities({"source": {"capabilities": raw}})


def test_capabilities_round_trip_through_json():
    raw = {
        "clean": "all",
        "imports": "checkout",
        "assets": "consumed",
        "offline": True,
        "caches": ["ccd"],
    }
    found = policy.declared_capabilities(json.loads(json.dumps({"source": {"capabilities": raw}})))
    assert found == policy.Capabilities("all", "checkout", "consumed", True, ("ccd",), ())


def test_policy_verifies_cleanliness_by_policy(checkout):
    report = check_policy("opendde", binding(checkout, clean="all"))
    assert report["clean"] == "verified"
    (checkout / "new.py").write_text("y")
    assert check_policy("opendde", binding(checkout, clean="tracked"))["clean"] == "verified"
    with pytest.raises(ValueError, match="untracked"):
        check_policy("opendde", binding(checkout, clean="all"))
    (checkout / "tracked.py").write_text("x = 2\n")
    with pytest.raises(ValueError, match="tracked changes"):
        check_policy("opendde", binding(checkout, clean="tracked"))


def test_policy_reports_what_it_cannot_prove(checkout):
    report = check_policy("boltz", binding(checkout, imports="checkout", assets="consumed"))
    assert (report["imports"], report["assets"]) == ("unverifiable", "unverifiable")
    report = check_policy("opendde", binding(checkout, imports="checkout", assets="consumed"))
    assert (report["imports"], report["assets"]) == ("declared", "declared")


def test_policy_without_declarations_adds_no_requirement(checkout):
    report = check_policy("boltz", binding(checkout))
    assert set(report.values()) == {"not declared"}


def test_a_moved_head_fails_the_declared_cleanliness(checkout):
    pinned = binding(checkout, clean="tracked")
    (checkout / "tracked.py").write_text("x = 2\n")
    git(checkout, "commit", "-qam", "next")
    with pytest.raises(ValueError, match="revision changed"):
        check_policy("opendde", pinned)


def test_clean_needs_a_checkout():
    with pytest.raises(ValueError, match="checkout"):
        check_policy("opendde", {"source": {"capabilities": {"clean": "tracked"}}})


def test_the_msa_network_mode_is_intentional_and_exclusive_with_offline():
    msa = {"source": {"capabilities": {"network": ["msa"]}}}
    assert check_policy("colabfold", msa)["network"] == "declared"
    with pytest.raises(ValueError, match="no network mode"):
        check_policy("boltz", msa)
    both = {"source": {"capabilities": {"network": ["msa"], "offline": True}}}
    with pytest.raises(ValueError, match="not both"):
        check_policy("colabfold", both)


def test_an_offline_msa_binding_sets_the_cache_only_option():
    offline = {"source": {"capabilities": {"offline": True}}}
    with pytest.raises(ValueError, match="native.offline"):
        check_policy("colabfold", offline)
    ready = offline | {"native": {"offline": True}}
    assert check_policy("colabfold", ready)["offline"] == "declared"


def test_offline_caches_must_be_provided_by_the_binding():
    spec = {"source": {"capabilities": {"offline": True, "caches": ["ccd", "mols"]}}}
    ccd = {"path": "/c", "sha256": "0" * 64, "size": 0}
    with pytest.raises(ValueError, match=r"\['mols'\]"):
        check_policy("boltz", spec | {"assets": {"ccd": ccd}})
    provided = spec | {"assets": {"ccd": ccd}, "native": {"mols": 1}}
    assert check_policy("protenix", provided)["offline"] == "declared"


@pytest.mark.parametrize("package", sorted(LABELS))
def test_offline_is_declared_only_where_the_tool_guards_downloads(package):
    # Evidence honesty: the binding's word alone is "unverifiable" when the tool leaves
    # download prevention to the environment, as for imports and assets.
    label = LABELS[package]
    guarded = guards(package)
    offline = {"source": {"capabilities": {"offline": True}}}
    if guarded.network:
        offline = offline | {"native": {"offline": True}}
    report = check_policy(label, offline)
    expected = "declared" if guarded.download != "none" or guarded.network else "unverifiable"
    assert report["offline"] == expected, package


# End-to-end policy enforcement in the worker


def shard(tmp_path, root, **capabilities):
    spec = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "msa",
        "tool": "colabfold",
        "protocol": {"mode": "query-only"},
        "members": [
            {
                "member_id": "a",
                "spec": {"mode": "query-only", "chains": [{"id": "E", "sequence": "AGT"}]},
            }
        ],
        "requirements": {"size": 3, "stageable_sites": ["local"]},
        "output_dir": str(tmp_path / "results"),
        "timeout": 20,
        "attempt": "one",
        "binding": binding(root, **capabilities),
    }
    manifest = tmp_path / "shard.json"
    manifest.write_text(json.dumps(spec))
    return manifest


def test_worker_verifies_a_declared_clean_checkout(tmp_path, checkout):
    from protrelay.execution import run_worker

    (checkout / "tracked.py").write_text("x = 2\n")
    with pytest.raises(ValueError, match="tracked changes"):
        run_worker(shard(tmp_path, checkout, clean="tracked"))


def test_worker_accepts_a_dirty_checkout_without_a_cleanliness_claim(tmp_path, checkout):
    from protrelay.execution import run_worker

    (checkout / "tracked.py").write_text("x = 2\n")
    done = run_worker(shard(tmp_path, checkout))
    assert [r["state"] for r in done["results"]] == ["complete"]


def test_worker_accepts_a_verified_clean_checkout(tmp_path, checkout):
    from protrelay.execution import run_worker

    done = run_worker(shard(tmp_path, checkout, clean="all"))
    assert [r["state"] for r in done["results"]] == ["complete"]


def test_decision_coordinator_never_claims_the_probe_device(tmp_path, monkeypatch):
    from protrelay.runtime.native import _kernel_policy as policy

    torch = fake_torch((8, 0))
    device = policy.allocated_device(torch)
    held = []

    def claim():
        held.append(True)
        return True

    def smoke(*args, **kwargs):
        return "CUDA device busy" if held else None

    monkeypatch.setattr(torch.cuda, "is_available", claim)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(policy, "_isolated_device", lambda: device)
    monkeypatch.setattr(policy, "_isolated_probe", smoke)
    result = policy.decision("boltz", "bf16", tmp_path / "selection.json")
    assert result["selected_route"] == "cuequivariance"
    assert not held


def test_cold_decision_and_probes_use_serial_exclusive_cuda_contexts(tmp_path):
    """File locks implement one CUDA context at a time in real vendor subprocesses."""
    from protrelay.runtime.native import _kernel_policy as policy

    (tmp_path / "torch.py").write_text(
        "import fcntl, os\n"
        "from contextlib import nullcontext as inference_mode\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "root = Path(__file__).parent\n"
        "lock = (root / 'cuda.lock').open('a')\n"
        "def claim():\n"
        "    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "    with (root / 'contexts').open('a') as log: print(os.getpid(), file=log)\n"
        "    return True\n"
        "def properties(index):\n"
        "    return SimpleNamespace(uuid='fixture', name='stand-in', total_memory=2**30)\n"
        "cuda = SimpleNamespace(is_available=claim, device_count=lambda: 1,\n"
        "    get_device_properties=properties, get_device_capability=lambda index: (8, 0),\n"
        "    synchronize=lambda: None)\n"
        "__version__ = 'fixture'\n"
        "version = SimpleNamespace(cuda='12')\n"
        "float32 = 'float32'\n"
        "class Tensor:\n"
        "    shape = (16, 16)\n"
        "    is_cuda = True\n"
        "    def __matmul__(self, other): return self\n"
        "    def all(self): return self\n"
        "    def item(self): return True\n"
        "def eye(*args, **kwargs):\n"
        "    claim()\n"
        "    return Tensor()\n"
        "def isfinite(value): return value\n"
        "def equal(a, b): return a is b\n"
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    receipt = tmp_path / "selection.json"
    cli = [sys.executable, "-P", "-B", str(policy.HERE)]
    result = subprocess.run(
        [*cli, "decide", "rfd4", "bf16", receipt], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(receipt.read_text())["reference_smoke_ok"]
    assert len(set((tmp_path / "contexts").read_text().splitlines())) == 2
    mismatch = subprocess.run(
        [*cli, "probe", "reference", "fp32", "--device-uuid", "GPU-other"],
        env=env, capture_output=True, text=True,
    )
    assert mismatch.returncode != 0 and "Probe CUDA device differs" in mismatch.stderr
