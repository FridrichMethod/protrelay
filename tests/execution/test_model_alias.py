"""One function canonicalizes a model name for preflight, the worker and the settings report.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public ``preflight``, ``check_binding``, ``settings_report`` or the worker's preparation step.
"""

import pytest

from protrelay import tools
from protrelay.execution import preflight, settings_report
from protrelay.execution.protocol import canonical_model
from protrelay.execution.worker import _prepare

MOLECULE = {
    "components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]
}
FAST, FULL = "biohub/ESMFold2-Fast", "biohub/ESMFold2"


def shard(tool, spec, protocol):
    return {
        "schema_version": 1,
        "execution_mode": "validated",
        "tool": tool,
        "shard_id": "alias",
        "members": [{"member_id": "m", "spec": spec}],
        "protocol": protocol,
        "timeout": 1,
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
    }


def errors(found):
    return [d for d in found if d.severity == "error"]


def codes(found):
    return {d.code for d in errors(found)}


def test_one_function_canonicalizes_every_model_alias():
    assert canonical_model(FAST) == canonical_model("esmfold2-fast") == "esmfold2-fast"
    assert canonical_model(FULL) == canonical_model("esmfold2-full")
    assert canonical_model(FAST) != canonical_model(FULL)
    assert canonical_model("ESM3dG") == canonical_model("esm3dg") == canonical_model("esm3")
    assert canonical_model("ligandmpnn_v_32_020_25") == canonical_model("ligand_mpnn")
    assert canonical_model("unregistered-model") == "unregistered-model"
    assert canonical_model(None) is None


def test_alias_groups_of_different_adapters_never_share_a_spelling():
    owner = {}
    for label in tools.TOOLS:
        for field in tools.declaration(label).model:
            for group in field.equivalents:
                for spelling in group:
                    assert owner.setdefault(spelling, group) == group, spelling


def fast_shard(model, tool="esmfold2-fast"):
    protocol = {"dtype": "bf16", "model": model}
    return shard(tool, {"molecule": MOLECULE, "seed": 1}, protocol)


@pytest.mark.parametrize("model", ["esmfold2-fast", FAST])
def test_an_esmfold2_fast_alias_passes_preflight_and_the_worker_alike(model, tmp_path):
    request = fast_shard(model)
    assert errors(preflight(request)) == []
    invocation = _prepare(
        tools.adapter("esmfold2-fast"),
        request["members"][0]["spec"],
        {},
        {},
        tmp_path / "work",
        request["protocol"],
        validated_tool="esmfold2-fast",
    )
    assert invocation.settings["resident"]["request"]["model"]["name"] == "esmfold2-fast"


def test_the_other_variant_is_refused_by_preflight_and_the_worker_alike(tmp_path):
    request = fast_shard(FULL)
    assert "model_conflict" in codes(preflight(request))
    with pytest.raises(ValueError, match="model"):
        _prepare(
            tools.adapter("esmfold2-fast"),
            request["members"][0]["spec"],
            {},
            {},
            tmp_path / "work",
            request["protocol"],
            validated_tool="esmfold2-fast",
        )


def test_a_binding_that_names_the_alias_agrees_with_a_protocol_that_names_the_label(tmp_path):
    from protrelay.execution.protocol import check_binding

    check_binding({"source": {"model_name": FAST}}, {"model": "esmfold2-fast"})
    check_binding({"source": {"model_name": "esmfold2-fast"}}, {"model": {"name": FAST}})
    with pytest.raises(ValueError, match="model name"):
        check_binding({"source": {"model_name": FULL}}, {"model": "esmfold2-fast"})


def test_the_settings_report_states_the_model_through_the_same_canonicalizer(tmp_path):
    spec = {"molecule": MOLECULE, "seed": 1}
    inv = tools.adapter("esmfold2-fast").prepare(spec, tmp_path / "work")
    row = settings_report("esmfold2-fast", {"dtype": "bf16", "model": FAST}, inv)["model"]
    assert row["requested"] == FAST and row["canonical"] == "esmfold2-fast"
    assert row["applied"]["state"] == "applied" and row["applied"]["value"] == "esmfold2-fast"
    other = settings_report("esmfold2-fast", {"dtype": "bf16", "model": FULL}, inv)["model"]
    assert other["applied"]["state"] == "conflict"
    assert "model" not in settings_report("esmfold2-fast", {"dtype": "bf16"}, inv)
