"""The settings report is a read-time view: requested, applied, observed and unavailable.

Fixture evidence only: preparation is real, native observations are supplied by the test.
"""

import json

from protrelay import tools
from protrelay.contracts import ToolResult
from protrelay.execution import run_worker, settings_report
from protrelay.execution.worker import write_json
from protrelay.runtime import Run

MOLECULE = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}


def prepared(tmp_path, label="protenix", dtype="fp32", **spec):
    spec = {"molecule": MOLECULE, "seed": 5, "settings": {"dtype": dtype}} | spec
    return tools.adapter(label).prepare(spec, tmp_path)


def resident(dtype, key="effective_dtype"):
    return Run(0, "", "", {"resident": {"ok": True, "metrics": {key: dtype}}})


def row(report, name="dtype"):
    return report["settings"][name]


def test_an_applied_and_consistent_dtype(tmp_path):
    inv = prepared(tmp_path)
    report = settings_report("protenix", {"dtype": "fp32"}, inv, run=resident("fp32"))
    assert row(report)["requested"] == "fp32"
    assert row(report)["applied"] == {
        "state": "applied",
        "value": "fp32",
        "carrier": "settings.dtype",
    }
    assert row(report)["observed"]["state"] == "consistent"
    assert row(report)["capability"]["result"] == "supported"


def test_a_conflicting_observation_differs_from_unavailable_and_from_consistent(tmp_path):
    inv = prepared(tmp_path)
    conflict = row(settings_report("protenix", {"dtype": "fp32"}, inv, run=resident("bf16")))
    assert conflict["applied"]["state"] == "applied"
    assert conflict["observed"] == {
        "state": "conflict",
        "value": "bf16",
        "field": "resident:metrics.effective_dtype",
    }
    cold = row(settings_report("protenix", {"dtype": "fp32"}, inv, run=Run(0, "", "", {})))
    assert cold["observed"]["state"] == "unavailable"
    assert cold["observed"]["reason"] == "no_native_record"
    # No run at all is not_run, which differs from a run that left no native record.
    absent = settings_report("protenix", {"dtype": "fp32"}, inv)
    assert row(absent)["observed"]["reason"] == "not_run"
    states = {conflict["observed"]["state"], cold["observed"]["state"], "consistent"}
    assert len(states) == 3


def test_spellings_of_one_precision_are_consistent(tmp_path):
    inv = prepared(tmp_path, dtype="bf16")
    for spelling in ("bf16", "bfloat16", "torch.bfloat16", "bf16-mixed"):
        report = settings_report("protenix", {"dtype": "bf16"}, inv, run=resident(spelling))
        assert row(report)["observed"]["state"] == "consistent", spelling


def test_a_mixed_observation_is_indeterminate(tmp_path):
    inv = prepared(tmp_path)
    report = settings_report("protenix", {"dtype": "fp32"}, inv, run=resident("mixed"))
    assert row(report)["observed"]["state"] == "indeterminate"


def test_unavailable_has_a_reason_per_cause(tmp_path):
    inv = prepared(tmp_path / "a")
    recovered = Run(None, "", "", {"recovered_after_interruption": True})
    reasons = {
        "partial": row(settings_report("protenix", {"dtype": "fp32"}, inv, run=recovered)),
        "not reported": row(
            settings_report("protenix", {"dtype": "fp32"}, inv, run=resident(None))
        ),
        "no run": row(settings_report("protenix", {"dtype": "fp32"}, inv)),
        "producer": row(
            settings_report(
                "boltz", {"dtype": "fp32"}, prepared(tmp_path / "b", "boltz"), run=resident("fp32")
            )
        ),
        "unsupported": row(
            settings_report("ligandmpnn", {"dtype": "fp32"}, None, run=resident("fp32"))
        ),
    }
    assert {k: v["observed"].get("reason") for k, v in reasons.items()} == {
        "partial": "recovered_after_interruption",
        "not reported": "not_reported",
        "no run": "not_run",
        "producer": "producer_cannot_observe",
        "unsupported": "unsupported_setting",
    }
    assert reasons["unsupported"]["applied"] == {"state": "unsupported"}
    assert reasons["unsupported"]["capability"]["result"] == "unsupported"


def test_applied_states(tmp_path):
    inv = prepared(tmp_path)
    assert (
        row(settings_report("protenix", {"dtype": "bf16"}, inv))["applied"]["state"] == "conflict"
    )
    assert row(settings_report("protenix", {"dtype": "bf16"}))["applied"] == {
        "state": "unavailable"
    }
    dropped = settings_report("protenix", {"settings": {"num_cycles": 3}, "dtype": "fp32"}, inv)
    assert row(dropped, "num_cycles")["applied"]["state"] == "conflict"
    from protrelay.contracts import NativeInvocation

    empty = NativeInvocation("protenix", (), str(tmp_path))
    gone = settings_report("protenix", {"dtype": "fp32"}, empty)
    assert row(gone)["applied"] == {"state": "dropped"}


def test_a_metadata_observation_survives_a_partial_return(tmp_path):
    result = ToolResult("m", "rfd4", "complete", metadata={"precision": "bf16-mixed"})
    recovered = Run(None, "", "", {"recovered_after_interruption": True})
    report = settings_report("rfd4", {"dtype": "bf16"}, result=result, run=recovered)
    assert row(report)["observed"] == {
        "state": "consistent",
        "value": "bf16-mixed",
        "field": "metadata:precision",
    }


def test_a_metadata_observation_without_a_result_is_not_run(tmp_path):
    # rfd4 reports its precision in the result metadata; with no result nothing was run,
    # which differs from a result that omits the field.
    expected = {
        "state": "unavailable",
        "reason": "not_run",
        "field": "metadata:precision",
    }
    assert row(settings_report("rfd4", {"dtype": "bf16"}))["observed"] == expected
    cold = Run(0, "", "", {})
    assert row(settings_report("rfd4", {"dtype": "bf16"}, run=cold))["observed"] == expected
    silent = ToolResult("m", "rfd4", "complete")
    absent = row(settings_report("rfd4", {"dtype": "bf16"}, result=silent))["observed"]
    assert absent["reason"] == "not_reported"


def test_boltzgen_capability_is_in_the_report(tmp_path):
    report = settings_report("boltzgen", {"dtype": "fp32", "settings": {"use_kernels": False}})
    assert row(report)["capability"]["result"] == "unsupported"
    bf16 = settings_report("boltzgen", {"dtype": "bf16", "use_kernels": "auto"})
    assert row(bf16)["capability"]["result"] == "unverifiable"
    assert row(bf16)["observed"]["reason"] == "producer_cannot_observe"


def test_the_report_is_plain_data_and_never_enters_a_terminal_result(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from protrelay import runtime

    inv = prepared(tmp_path / "w")
    assert json.dumps(settings_report("protenix", {"dtype": "fp32"}, inv, run=resident("fp32")))
    real = tools.adapter("protenix")
    module = SimpleNamespace(
        prepare=real.prepare, collect=lambda i, member: ToolResult(member, "protenix", "complete")
    )
    monkeypatch.setattr(tools, "adapter", lambda _: module)
    monkeypatch.setattr(
        runtime, "run_resident", lambda b, invs, **kw: [resident("fp32") for _ in invs]
    )
    shard = {
        "schema_version": 1,
        "shard_id": "r",
        "attempt": "a",
        "tool": "protenix",
        "protocol": {"dtype": "fp32"},
        "binding": {},
        "execution_mode": "validated",
        "members": [
            {"member_id": "m", "spec": {"molecule": MOLECULE, "settings": {"dtype": "fp32"}}}
        ],
        "output_dir": str(tmp_path / "out"),
        "timeout": 20,
    }
    manifest = tmp_path / "shard.json"
    write_json(manifest, shard)
    (result,) = run_worker(manifest)["results"]
    assert result["state"] == "complete"
    assert set(result["metadata"]) == {"execution", "returncode"}
