"""The validated profile ties the protocol and the binding to what prepare produced.

Fixture evidence only: real adapters prepare on CPU, native runs are stand-ins.
"""

import json
from types import SimpleNamespace

import pytest

from protrelay import tools
from protrelay.contracts import NativeInvocation, ToolResult
from protrelay.execution import run_worker
from protrelay.execution.worker import _prepare, write_json
from protrelay.runtime import Run

MOLECULE = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}
OTHER = "protenix_base_default_v1.0.0"


def prepare(label, spec, protocol, binding, workdir, *, validated, inputs=None):
    workdir.mkdir(parents=True, exist_ok=True)
    return _prepare(
        tools.adapter(label),
        spec,
        inputs or {},
        binding,
        workdir,
        protocol,
        validated_tool=label if validated else None,
    )


def protenix_spec(**extra):
    return {"molecule": MOLECULE, "seed": 5, "settings": {"dtype": "fp32"}, **extra}


# -- model identity ---------------------------------------------------------------------------


def test_protenix_prepare_with_a_conflicting_model_passes_the_legacy_check(tmp_path):
    # The protocol and the binding agree on a checkpoint that the request does not select.
    binding = {"source": {"model_name": OTHER}}
    protocol = {"dtype": "fp32", "model": OTHER}
    inv = prepare("protenix", protenix_spec(), protocol, binding, tmp_path, validated=False)
    assert inv.settings["resident"]["request"]["model"]["name"] == "protenix-v2"


@pytest.mark.parametrize(
    ("spec", "protocol", "binding", "match"),
    [
        # Neither the specification nor the default names the model the protocol and binding do.
        (
            protenix_spec(),
            {"dtype": "fp32", "model": OTHER},
            {"source": {"model_name": OTHER}},
            "model",
        ),
        (protenix_spec(), {"dtype": "fp32"}, {"source": {"model_name": OTHER}}, "model"),
        (protenix_spec(), {"dtype": "fp32"}, {"native": {"model_name": OTHER}}, "model"),
        (protenix_spec(model="protenix-v2"), {"dtype": "fp32", "model": OTHER}, {}, "model"),
        (
            protenix_spec(model=OTHER),
            {"dtype": "fp32", "model": {"name": OTHER}},
            {"source": {"model_name": "protenix-v2"}},
            "model",
        ),
    ],
)
def test_validated_protenix_prepare_rejects_a_model_that_conflicts(
    spec, protocol, binding, match, tmp_path
):
    with pytest.raises(ValueError, match=match):
        prepare("protenix", spec, protocol, binding, tmp_path, validated=True)


def test_validated_protenix_prepare_accepts_one_model_everywhere(tmp_path):
    binding = {"source": {"model_name": OTHER}, "native": {"model_name": OTHER}}
    protocol = {"dtype": "fp32", "model": OTHER}
    inv = prepare(
        "protenix", protenix_spec(model=OTHER), protocol, binding, tmp_path, validated=True
    )
    assert inv.settings["resident"]["request"]["model"]["name"] == OTHER


def test_validated_esmfold2_accepts_the_registry_spelling_of_its_variant(tmp_path):
    binding = {"source": {"model_name": "biohub/ESMFold2-Fast"}}
    spec = {"molecule": MOLECULE, "settings": {"dtype": "fp32"}}
    prepare("esmfold2-fast", spec, {"dtype": "fp32"}, binding, tmp_path / "a", validated=True)
    with pytest.raises(ValueError, match="model"):
        prepare("esmfold2-full", spec, {"dtype": "fp32"}, binding, tmp_path / "b", validated=True)


# -- settings that prepare drops or rewrites ---------------------------------------------------


def test_rfd4_dtype_difference_escapes_the_legacy_check_and_not_the_validated_one(tmp_path):
    cif = tmp_path / "t.cif"
    cif.write_text("data_x\n")
    spec = {
        "seed": 7,
        "model_snapshot": "model",
        "members": [{"member_id": "m", "annotated_cif": {"$artifact": "cif"}}],
    }
    inputs = {"cif": str(cif)}
    protocol = {"dtype": "fp32", "seed": 7}
    # prepare applies its bf16 default; the legacy check never reads replay.requested_dtype.
    inv = prepare("rfd4", spec, protocol, {}, tmp_path / "legacy", validated=False, inputs=inputs)
    assert inv.settings["replay"]["requested_dtype"] == "bf16"
    with pytest.raises(ValueError, match="dtype"):
        prepare("rfd4", spec, protocol, {}, tmp_path / "validated", validated=True, inputs=inputs)
    prepare(
        "rfd4",
        spec | {"dtype": "fp32"},
        protocol,
        {},
        tmp_path / "ok",
        validated=True,
        inputs=inputs,
    )


def boltzgen_spec(tmp_path, **extra):
    assets = {}
    for role in ("checkpoint", "folding_checkpoint", "moldir"):
        path = tmp_path / "assets" / role
        path.parent.mkdir(exist_ok=True)
        path.write_text(role)
        assets[role] = str(path)
    return {
        "seed": 1,
        "member_id": "d",
        "binder_length": 2,
        "native": {"entities": [{"protein": {"id": "A", "sequence": "3"}}]},
        "runtime": {"assets": assets, **assets, "cache": str(tmp_path / "cache")},
        **extra,
    }


def test_a_declared_boltzgen_setting_that_prepare_leaves_out_is_an_error(tmp_path):
    protocol = {"dtype": "bf16", "settings": {"step_scale": 1.5}}
    spec = boltzgen_spec(tmp_path)
    inv = prepare("boltzgen", spec, protocol, {}, tmp_path / "legacy", validated=False)
    assert "--step_scale" not in inv.argv
    with pytest.raises(ValueError, match="step_scale"):
        prepare("boltzgen", spec, protocol, {}, tmp_path / "validated", validated=True)
    prepare(
        "boltzgen",
        boltzgen_spec(tmp_path, step_scale=1.5),
        protocol,
        {},
        tmp_path / "ok",
        validated=True,
    )


def merged_dtype_module(top, request):
    def make(spec, cwd):
        return NativeInvocation(
            "protenix",
            (),
            str(cwd),
            settings={
                "dtype": top,
                "settings": {"dtype": "fp32"},
                "resident": {"request": {"settings": {"dtype": request}}},
            },
        )

    return SimpleNamespace(prepare=make)


def test_check_invocation_merges_carriers_in_an_order_that_hides_a_conflict(tmp_path):
    # Three carriers disagree; the last merged mapping wins and equals the protocol.
    module = merged_dtype_module("bf16", "bf16")
    protocol = {"dtype": "fp32"}
    _prepare(module, {}, {}, {}, tmp_path, protocol)
    with pytest.raises(ValueError, match="carries"):
        _prepare(module, {}, {}, {}, tmp_path, protocol, validated_tool="protenix")


def test_unsupported_settings_are_reported_not_applied(tmp_path):
    protocol = {"dtype": "fp32", "settings": {"num_recycles": 3}}
    spec = protenix_spec()
    prepare("protenix", spec, protocol, {}, tmp_path / "legacy", validated=False)
    with pytest.raises(ValueError, match="num_recycles"):
        prepare("protenix", spec, protocol, {}, tmp_path / "validated", validated=True)


def test_the_validated_check_rejects_an_unsupported_boltzgen_precision(tmp_path):
    spec = boltzgen_spec(tmp_path, dtype="fp32")
    with pytest.raises(ValueError, match="dtype"):
        prepare("boltzgen", spec, {"dtype": "fp32"}, {}, tmp_path / "off", validated=True)
    auto = boltzgen_spec(tmp_path, dtype="fp32", use_kernels="auto")
    prepare("boltzgen", auto, {"dtype": "fp32"}, {}, tmp_path / "auto", validated=True)
    # bf16 cannot be proven but is not rejected: the diagnostic is reported, not raised.
    prepare(
        "boltzgen",
        boltzgen_spec(tmp_path),
        {"dtype": "bf16"},
        {},
        tmp_path / "bf16",
        validated=True,
    )


# -- observed values ---------------------------------------------------------------------------


def run_shard(tmp_path, monkeypatch, *, validated, provenance, protocol_dtype="fp32"):
    from protrelay import runtime

    real = tools.adapter("protenix")
    module = SimpleNamespace(
        prepare=real.prepare,
        collect=lambda inv, member: ToolResult(member, "protenix", "complete"),
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(
        runtime,
        "run_resident",
        lambda binding, invs, **kw: [Run(0, "", "", provenance) for _ in invs],
    )
    shard = {
        "schema_version": 1,
        "shard_id": "obs",
        "attempt": "a",
        "tool": "protenix",
        "protocol": {"dtype": protocol_dtype},
        "binding": {},
        "members": [{"member_id": "m", "spec": protenix_spec(settings={"dtype": protocol_dtype})}],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": str(tmp_path / "out"),
        "timeout": 20,
    }
    if validated:
        shard["execution_mode"] = "validated"
    manifest = tmp_path / "shard.json"
    write_json(manifest, shard)
    (row,) = run_worker(manifest)["results"]
    return row


def resident(dtype):
    return {"resident": {"ok": True, "metrics": {"effective_dtype": dtype}}}


def test_a_conflicting_resident_dtype_passes_the_legacy_check_and_fails_the_validated_one(
    tmp_path, monkeypatch
):
    legacy = run_shard(tmp_path / "l", monkeypatch, validated=False, provenance=resident("bf16"))
    assert legacy["state"] == "complete"
    row = run_shard(tmp_path / "v", monkeypatch, validated=True, provenance=resident("bf16"))
    assert row["state"] == "failed"
    assert "Observed dtype" in row["metadata"]["error"]


@pytest.mark.parametrize(
    "provenance",
    [
        resident("fp32"),
        resident("torch.float32"),
        resident("mixed"),
        {},
        {"resident": {"ok": True}},
    ],
)
def test_consistent_indeterminate_and_missing_observations_do_not_fail(
    provenance, tmp_path, monkeypatch
):
    row = run_shard(tmp_path, monkeypatch, validated=True, provenance=provenance)
    assert row["state"] == "complete"


def test_rfd4_precision_mismatch_is_caught_by_the_validated_check(tmp_path):
    from protrelay.execution import alignment

    result = ToolResult("m", "rfd4", "complete", metadata={"precision": "bf16-mixed"})
    with pytest.raises(ValueError, match="Observed dtype"):
        alignment.check_observation("rfd4", result, Run(0, "", "", {}), {"dtype": "fp32"})
    alignment.check_observation("rfd4", result, Run(0, "", "", {}), {"dtype": "bf16"})


def test_the_unit_shard_path_checks_the_observed_dtype(tmp_path, monkeypatch):
    # The legacy check reads only top-level resident keys, so the declared nested field is
    # what distinguishes the validated check on the unit path.
    from protrelay import runtime

    real = tools.adapter("protenix")
    module = SimpleNamespace(
        prepare=real.prepare, collect=lambda inv, member: ToolResult(member, "protenix", "complete")
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    rows = {}
    for label, dtype, mode in (
        ("legacy", "bf16", {}),
        ("conflict", "bf16", {"execution_mode": "validated"}),
        ("consistent", "fp32", {"execution_mode": "validated"}),
    ):
        run = Run(0, "", "", resident(dtype))
        monkeypatch.setattr(runtime, "launch", lambda *a, run=run, **kw: run)
        spec = protenix_spec()
        shard = {
            "schema_version": 1,
            "shard_id": "unit",
            "attempt": label,
            "tool": "protenix",
            "protocol": {"dtype": "fp32"},
            "binding": {},
            "unit_spec": spec,
            "members": [{"member_id": "m", "spec": spec}],
            "requirements": {"size": 1, "stageable_sites": ["local"]},
            "output_dir": str(tmp_path / "out"),
            "timeout": 20,
        } | mode
        manifest = tmp_path / f"{label}.json"
        write_json(manifest, shard)
        (rows[label],) = run_worker(manifest)["results"]
    assert rows["legacy"]["state"] == "complete"
    assert rows["consistent"]["state"] == "complete"
    assert rows["conflict"]["state"] == "failed"
    assert "Observed dtype" in rows["conflict"]["metadata"]["error"]


def recovered_row(tmp_path, monkeypatch, *, observed, mode):
    """Recover a prepared BioEmu2 member whose collector reports one nested precision."""
    from dataclasses import asdict

    from protrelay.execution import partial_return

    module = SimpleNamespace(
        collect=lambda inv, member: ToolResult(
            member,
            "bioemu2",
            "complete",
            metadata={"resolved_profile": {"precision": observed}},
        )
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    import hashlib

    tmp_path.mkdir(parents=True)
    files = {"msa": "a.a3m", "contract": "c.json", "reference": "r.pdb"}
    inputs = []
    for role, name in files.items():
        # The adapter reads the chemistry contract with json.loads.
        content = b"{}" if role == "contract" else role.encode()
        (tmp_path / name).write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        inputs.append({"role": role, "path": str(tmp_path / name), "sha256": digest})
    spec = {
        "msa": {"A": {"$artifact": "msa"}},
        "chemistry_contract": {"$artifact": "contract"},
        "reference_structure": {"$artifact": "reference"},
    }
    directory = tmp_path / "out" / "a"
    (directory / "prepared").mkdir(parents=True)
    shard = {
        "schema_version": 1,
        "shard_id": "obs",
        "attempt": "a",
        "tool": "bioemu2",
        "protocol": {"dtype": "bf16-mixed"},
        "binding": {},
        "inputs": inputs,
        "members": [{"member_id": "m", "spec": spec}],
    } | mode
    write_json(directory / "request.json", shard)
    invocation = NativeInvocation("bioemu2", (), str(tmp_path))
    write_json(directory / "prepared" / "m.json", asdict(invocation))
    (row,) = partial_return(directory)["results"]
    return row


def test_partial_return_checks_the_observed_dtype_of_a_recovered_run(tmp_path, monkeypatch):
    validated = {"execution_mode": "validated"}
    legacy = recovered_row(tmp_path / "l", monkeypatch, observed="32-true", mode={})
    assert legacy["state"] == "complete"
    row = recovered_row(tmp_path / "v", monkeypatch, observed="32-true", mode=validated)
    assert row["state"] == "failed"
    assert "Observed dtype" in row["metadata"]["error"]
    same = recovered_row(tmp_path / "s", monkeypatch, observed="bf16-mixed", mode=validated)
    assert same["state"] == "complete"
    assert same["metadata"]["execution"]["recovered_after_interruption"] is True


def test_json_documents_round_trip(tmp_path):
    # The diagnostics are plain data.
    from dataclasses import asdict

    from protrelay.execution import alignment

    found = alignment.align("protenix", protenix_spec(), {"dtype": "bf16"}, {})
    assert json.dumps([asdict(d) for d in found])
