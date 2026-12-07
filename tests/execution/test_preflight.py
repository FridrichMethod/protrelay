"""Preflight finds diagnosable errors from declarations, with or without a binding.

Fixture evidence only: nothing here opens an input file or starts a native process.
"""

import json
import subprocess
import sys

import pytest

from protrelay import revisions
from protrelay.execution import model_asset_fingerprint, preflight

SHA = "a" * 64
RECORDS = {"checkpoint": {"path": "/does/not/exist.pt", "sha256": SHA, "size": 1}}
MOLECULE = {"components": [{"instance_id": "A", "kind": "protein", "value": "A", "role": "e"}]}
OTHER = "protenix_base_default_v1.0.0"
FOLD = {"molecule": MOLECULE, "seed": 1, "settings": {"dtype": "fp32"}}


def shard(tool="protenix", spec=None, protocol=None, **extra):
    base = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "pre",
        "tool": tool,
        "protocol": (
            protocol
            if protocol is not None
            else ({} if tool == "ligandmpnn" else {"dtype": "fp32"})
        )
        | ({"model_assets": SHA} if tool == "opendde" else {}),
        "members": [{"member_id": "m", "spec": spec or FOLD}],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
        "timeout": 60,
    }
    if "unit_spec" in extra:
        base["members"] = [{"member_id": "m"}]
    return base | extra


def codes(found, severity=None):
    return {d.code for d in found if severity is None or d.severity == severity}


def errors(found):
    return [d for d in found if d.severity == "error"]


def test_a_clean_shard_reports_only_what_it_did_not_check():
    found = preflight(shard())
    assert errors(found) == []
    assert [d.subject for d in found if d.code == "not_checked"] == [
        "input_files",
        "mounts",
        "assets",
        "checkout",
        "prepare",
        "launch",
    ]
    assert {d.severity for d in found if d.code == "not_checked"} == {"info"}
    assert "binding_absent" in codes(found)


def test_preflight_needs_no_server_side_file():
    document = shard(
        "ligandmpnn",
        {"backbone": {"$artifact": "a"}, "seed": 4, "chains_to_design": ["A"]},
        inputs=[{"role": "a", "path": "/does/not/exist/a.pdb", "sha256": SHA}],
    )
    binding = {"source": {"checkout": "/nope"}, "assets": RECORDS}
    protocol = document["protocol"] | {"model_assets": model_asset_fingerprint(binding)}
    found = preflight(document | {"protocol": protocol}, binding)
    assert errors(found) == []
    assert any(d.code == "not_checked" and d.subject == "assets" for d in found)


def test_asset_records_are_compared_with_the_protocol_without_their_files():
    binding = {"assets": RECORDS}
    document = shard(protocol={"dtype": "fp32", "model_assets": "0" * 64})
    [error] = errors(preflight(document, binding))
    assert (error.code, error.message) == ("binding", "Bound model assets conflict with protocol")
    document["protocol"] = {"dtype": "fp32", "asset_digests": {"checkpoint": "b" * 64}}
    [error] = errors(preflight(document, binding))
    assert error.message == "Bound checkpoint digest conflicts with protocol"
    malformed = {"assets": {"checkpoint": RECORDS["checkpoint"] | {"size": -1}}}
    [error] = errors(preflight(document, malformed))
    assert error.message == "assets.checkpoint.size must be an integer >= 0"


@pytest.mark.parametrize(
    ("pins", "message"),
    [
        ({"asset_digests": 5}, "Protocol asset_digests must map roles to digests"),
        ({"weight_sha256": SHA, "weight_role": ["a"]}, "Protocol weight_role must be a role name"),
    ],
)
def test_a_malformed_protocol_asset_pin_is_a_binding_error(pins, message):
    found = preflight(shard(protocol={"dtype": "fp32"} | pins), {"assets": RECORDS})
    assert [(d.code, d.message) for d in errors(found)] == [("binding", message)]
    assert [d.code for d in found].count("not_checked") == 6


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("protocol"),
        lambda s: s["protocol"].pop("dtype"),
        lambda s: s.update(schema_version=1),
        lambda s: s.update(tool="nope"),
        lambda s: s.update(execution_mode="strict"),
        lambda s: s.update(timeout=-1),
        lambda s: s.update(output_dir="relative"),
        lambda s: s["members"].append(dict(s["members"][0])),
    ],
)
def test_schema_errors(mutate):
    document = shard()
    mutate(document)
    found = preflight(document)
    assert codes(errors(found)) == {"schema"}
    assert [d.code for d in found].count("not_checked") == 6


def test_preflight_rejects_an_unbound_locator():
    spec = {"backbone": "bare.pdb", "seed": 4, "chains_to_design": ["A"]}
    inputs = [{"role": "a", "path": "/staged/a.pdb", "sha256": SHA}]
    strict = preflight(shard("ligandmpnn", spec, inputs=inputs))
    assert "file_slot" in codes(errors(strict))


def test_an_input_digest_error_is_reported():
    spec = {"backbone": {"$artifact": "a"}, "seed": 4, "chains_to_design": ["A"]}
    bad = [{"role": "a", "path": "/staged/a.pdb", "sha256": "short"}]
    found = preflight(shard("ligandmpnn", spec, inputs=bad))
    assert "file_slot" in codes(errors(found))


def test_an_input_with_a_suffix_the_slot_does_not_read_is_a_warning():
    spec = {"backbone": {"$artifact": "a"}, "seed": 4, "chains_to_design": ["A"]}
    inputs = [{"role": "a", "path": "/staged/a.xyz", "sha256": SHA}]
    found = preflight(shard("ligandmpnn", spec, inputs=inputs))
    assert errors(found) == [] and "format" in codes(found, "warning")


def test_a_model_the_specification_cannot_select_is_found_without_prepare():
    found = preflight(shard(protocol={"dtype": "fp32", "model": OTHER}))
    assert any(d.code == "model_conflict" for d in errors(found))
    selected = FOLD | {"model": OTHER}
    assert errors(preflight(shard(spec=selected, protocol={"dtype": "fp32", "model": OTHER}))) == []


def test_a_binding_that_conflicts_with_the_protocol_is_found():
    binding = {"source": {"model_name": "protenix-v2"}}
    found = preflight(shard(protocol={"dtype": "fp32", "model": OTHER}), binding)
    assert "binding" in codes(errors(found))
    named = preflight(shard(), {"source": {"model_name": OTHER}})
    assert "model_conflict" in codes(errors(named))


def test_a_binding_at_an_unregistered_revision_is_found():
    registered = revisions.lock("opendde").sole().sha
    document = shard("opendde")
    document["protocol"]["model_assets"] = model_asset_fingerprint({"assets": RECORDS})
    good = {"source": {"checkout": "/v", "revision": registered}, "assets": RECORDS}
    assert "binding" not in codes(preflight(document, good))
    bad = {"source": {"checkout": "/v", "revision": "0" * 40}, "assets": RECORDS}
    assert "binding" in codes(errors(preflight(document, bad)))


def test_an_unbound_planning_protocol_is_found():
    found = preflight(shard(protocol={"dtype": "fp32", "binding_state": "unbound"}), {})
    assert "binding" in codes(errors(found))


def boltzgen(protocol_dtype, **spec):
    base = {"seed": 1, "member_id": "d", "binder_length": 2, "native": {"entities": [1]}}
    return shard("boltzgen", base | spec, protocol={"dtype": protocol_dtype})


def test_boltzgen_precision_combinations_carry_an_explicit_capability_result():
    unsupported = preflight(boltzgen("fp32", dtype="fp32", use_kernels=False))
    assert "capability_unsupported" in codes(errors(unsupported))
    for supported in (
        preflight(boltzgen("fp32", dtype="fp32", use_kernels="auto")),
        preflight(boltzgen("fp32", dtype="fp32")),  # auto is the default
    ):
        assert not {c for c in codes(supported) if c.startswith("capability_")}
    unverifiable = preflight(boltzgen("bf16"))
    assert errors(unverifiable) == []
    assert "capability_unverifiable" in codes(unverifiable, "warning")
    assert "capability_unverifiable" in codes(preflight(boltzgen("bf16", use_kernels="auto")))


def test_a_setting_the_adapter_does_not_declare_is_reported_as_unsupported():
    found = preflight(
        shard(
            "ligandmpnn",
            {"backbone": {"$artifact": "a"}, "seed": 4, "chains_to_design": ["A"]},
            protocol={"dtype": "fp32"},
            inputs=[{"role": "a", "sha256": SHA, "path": "x.pdb"}],
        )
    )
    assert {d.subject.split()[-1] for d in found if d.code == "setting_unsupported"} == {"dtype"}
    nested = preflight(shard(protocol={"dtype": "fp32", "settings": {"num_recycles": 3}}))
    assert any(d.code == "setting_unsupported" for d in errors(nested))


def test_a_setting_that_the_specification_would_not_apply_is_found():
    spec = {"molecule": MOLECULE, "seed": 1, "settings": {"dtype": "bf16"}}
    found = preflight(shard(spec=spec, protocol={"dtype": "fp32"}))
    assert any(d.code == "setting_conflict" and "selects" in d.message for d in errors(found))
    bare = {"molecule": MOLECULE, "seed": 1}
    default = preflight(shard(spec=bare, protocol={"dtype": "fp32"}))
    assert any(d.code == "setting_conflict" and "defaults" in d.message for d in errors(default))


def test_a_unit_shard_checks_its_unit_specification():
    unit = {"seed": 3, "batch_size": 1, "members": [{"member_id": "m"}]}
    document = shard(
        "rfd4", {"members": []}, protocol={"dtype": "fp32"}, unit_spec=unit | {"dtype": "bf16"}
    )
    found = preflight(document)
    assert any(d.subject.startswith("unit_spec") for d in errors(found))


def test_the_command_line_prints_diagnostics_and_fails_on_errors(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(shard()))
    bad.write_text(json.dumps(shard(protocol={"dtype": "fp32", "model": OTHER})))
    run = [sys.executable, "-m", "protrelay.cli", "preflight"]
    ok = subprocess.run([*run, str(good)], capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr
    assert {row["severity"] for row in json.loads(ok.stdout)} == {"info"}
    failed = subprocess.run([*run, str(bad)], capture_output=True, text=True, check=False)
    assert failed.returncode == 1
    assert any(row["code"] == "model_conflict" for row in json.loads(failed.stdout))
