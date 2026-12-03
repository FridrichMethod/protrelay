"""A precision spelling is judged the way the adapter judges it, in every entry.

Fixture evidence only: nothing here starts a native process. A value that a specification
selects for ``dtype`` is accepted exactly when it is one of the declared literal values; the
dtype normalizer only compares a protocol, carried or observed value with a declared one. Every
case enters through the public precision answer, ``align``, ``preflight``, ``settings_report``,
the adapter's own preparation or the worker's preparation step.
"""

from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts import file_digest
from protrelay.execution import alignment, preflight, settings_report
from protrelay.execution.worker import _prepare
from protrelay.runtime import policy

MOLECULE = {
    "components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]
}
SPELLINGS = (
    "bf16",
    "fp32",
    "bf16-mixed",
    "32-true",
    "32",
    "float32",
    "bfloat16",
    "bf16-true",
    "torch.bfloat16",
    "torch.float32",
    "fp16",
)
# The protocol states a precision as bf16 or fp32; an adapter that spells its specification
# value otherwise (BioEmu2 trainer precision) is matched through the normalizer.
PROTOCOL_VOCABULARY = ("bf16", "fp32")
TOOLS_WITH_DTYPE = sorted(label for label in tools.TOOLS if policy.precision_facts(label).declared)
# Adapters whose preparation validates the dtype themselves; the others leave it to the driver.
VALIDATING = ["boltz", "esmfold2-fast", "esmfold2-full", "protenix", "opendde"]


def declared_values(label):
    return tools.declaration(label).setting("dtype").values


def spec_with(label, dtype):
    path = tools.declaration(label).setting("dtype").spec[0]
    spec = {"molecule": MOLECULE, "seed": 1}
    node = spec
    *parents, leaf = path.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = dtype
    return spec


def shard(label, spec, protocol):
    return {
        "schema_version": 1,
        "execution_mode": "validated",
        "tool": label,
        "shard_id": "spelling",
        "members": [{"member_id": "m", "spec": spec}],
        "protocol": protocol,
        "timeout": 1,
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": "/scratch/out",
    }


def codes(found, severity="error"):
    return {d.code for d in found if d.severity == severity}


def protocol_equivalent(label, spelling):
    """The protocol vocabulary spelling of a declared value, or None."""
    if spelling in PROTOCOL_VOCABULARY:
        return any(alignment._same(spelling, v, "dtype") for v in declared_values(label))
    return False


# -- A specification value ----------------------------------------------------------------------


@pytest.mark.parametrize("label", TOOLS_WITH_DTYPE)
@pytest.mark.parametrize("spelling", SPELLINGS)
def protocol_for(spelling):
    """The protocol states the canonical spelling of the precision the specification names."""
    canonical = alignment._dtype(spelling)
    return {"dtype": canonical if canonical in PROTOCOL_VOCABULARY else "bf16"}


@pytest.mark.parametrize("label", TOOLS_WITH_DTYPE)
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_align_and_preflight_judge_a_specification_dtype_by_literal_membership(label, spelling):
    literal = spelling in declared_values(label)
    spec = spec_with(label, spelling)
    protocol = protocol_for(spelling)
    refused = [d for d in alignment.align(label, spec, protocol) if d.code == "value_unsupported"]
    assert bool(refused) == (not literal), (label, spelling)
    if refused:
        assert refused[0].subject == "dtype" and repr(spelling) in refused[0].message
        assert spec_path(label) in refused[0].message
    found = preflight(shard(label, spec, protocol))
    assert ("value_unsupported" in codes(found)) == (not literal), (label, spelling)


def spec_path(label):
    return tools.declaration(label).setting("dtype").spec[0]


@pytest.mark.parametrize("label", VALIDATING)
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_the_adapters_prepare_accepts_exactly_what_align_accepts(label, spelling, tmp_path):
    spec = spec_with(label, spelling)
    aligned = not [d for d in alignment.align(label, spec, {}) if d.code == "value_unsupported"]
    try:
        tools.adapter(label).prepare(spec, tmp_path / "work")
        prepared = True
    except ValueError as error:
        assert "dtype" in str(error)
        prepared = False
    assert aligned == prepared, (label, spelling)
    # The worker's preparation step gives the same answer.
    protocol = protocol_for(spelling)
    try:
        _prepare(
            tools.adapter(label),
            spec,
            {},
            {},
            tmp_path / "worker",
            protocol,
            validated_tool=label,
        )
        worker = True
    except ValueError:
        worker = False
    assert worker == prepared, (label, spelling)


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_the_pxdesign_and_bioemu2_validators_accept_exactly_what_align_accepts(spelling):
    from protrelay.tools.ensemble.bioemu2 import validate_profile

    profile = {
        "mode": "propagation",
        "batch_size": 1,
        "num_steps": 10,
        "seeds": [1],
        "lag_time_ns": 1.0,
        "trajectory_steps": 2,
        "precision": spelling,
    }
    spec = {"components": [], "profile": profile}
    aligned = not [d for d in alignment.align("bioemu2", spec, {}) if d.code == "value_unsupported"]
    try:
        validate_profile(profile)
        validated = True
    except ValueError:
        validated = False
    assert aligned == validated, spelling
    px = {"native": [{"name": "t"}], "member_id": "m", "seed": 1, "dtype": spelling}
    aligned = not [d for d in alignment.align("pxdesign", px, {}) if d.code == "value_unsupported"]
    try:
        tools.adapter("pxdesign").prepare(px, Path("/nonexistent"))
        validated = True
    except ValueError:
        validated = False
    except KeyError:
        validated = True  # past the dtype check: the specification has no bound runtime
    assert aligned == validated, spelling


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_the_worker_refuses_a_specification_spelling_that_rfd4_does_not_validate(
    spelling, tmp_path
):
    """RFD4 forwards the spelling to its driver, which compares it with the literal ``fp32``."""
    cif = tmp_path / "in.cif"
    cif.write_text("data_x\n#\n")
    spec = {"annotated_cif": {"$artifact": "cif"}, "member_id": "m", "seed": 1, "dtype": spelling}
    literal = spelling in declared_values("rfd4")
    protocol = protocol_for(spelling)
    try:
        _prepare(
            tools.adapter("rfd4"),
            spec,
            {"cif": str(cif)},
            {"native": {"bundle_dir": "/site/bundle"}},
            tmp_path / "work",
            protocol,
            validated_tool="rfd4",
        )
        accepted = True
    except ValueError as error:
        accepted = False
        assert "dtype" in str(error) and repr(spelling) in str(error)
    assert accepted == literal, spelling


def test_a_direct_rfd4_preparation_still_forwards_any_spelling(tmp_path):
    """The adapter's published preparation does not validate the dtype; only validated mode does."""
    cif = tmp_path / "in.cif"
    cif.write_text("data_x\n#\n")
    spec = {"annotated_cif": str(cif), "member_id": "m", "seed": 1, "dtype": "float32"}
    inv = tools.adapter("rfd4").prepare(spec | {"runtime": {"bundle_dir": "/b"}}, tmp_path / "w")
    assert inv.settings["replay"]["requested_dtype"] == "float32"
    assert file_digest(cif)


# -- A requested value ----------------------------------------------------------------------


@pytest.mark.parametrize("label", TOOLS_WITH_DTYPE)
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_the_precision_answer_and_the_settings_report_agree_with_the_adapter(label, spelling):
    literal = spelling in declared_values(label)
    result, reason = policy.precision_facts(label).result(spelling)
    row = settings_report(label, {"dtype": spelling})["settings"]["dtype"]["capability"]
    refused = reason.startswith("The adapter accepts dtype in")
    if literal or protocol_equivalent(label, spelling):
        # A capability rule may still make the value unverifiable or unsupported for a tool
        # and kernel policy, but the value itself is not refused.
        assert not refused and not row["reason"].startswith("The adapter accepts dtype in")
    else:
        assert (result, refused) == ("unsupported", True), (label, spelling)
        assert row == {"result": result, "reason": reason}
        assert repr(spelling) in reason


@pytest.mark.parametrize("label", [t for t in TOOLS_WITH_DTYPE if t != "bioemu2"])
def test_a_protocol_spelling_the_adapter_does_not_take_is_an_error_in_a_validated_shard(label):
    spec = spec_with(label, "bf16")
    found = alignment.align(label, spec, {"dtype": "bf16-mixed"})
    (refused,) = [d for d in found if d.code == "protocol_spelling"]
    assert refused.severity == "error" and refused.subject == "dtype"
    assert "'bf16-mixed'" in refused.message and "'bf16'" in refused.message
    # A legacy shard is only warned: its worker compares the spellings through the normalizer.
    legacy = {**shard(label, spec, {"dtype": "bf16-mixed"}), "execution_mode": "legacy"}
    mapped = [d for d in preflight(legacy) if d.code == "protocol_spelling"]
    assert [d.severity for d in mapped] == ["warning"]
    assert "protocol_spelling" in codes(preflight(shard(label, spec, {"dtype": "bf16-mixed"})))


def test_bioemu2_matches_the_protocol_vocabulary_to_its_trainer_precision():
    for protocol, trainer in (("fp32", "32-true"), ("bf16", "bf16-mixed")):
        spec = spec_with("bioemu2", trainer)
        assert not codes(alignment.align("bioemu2", spec, {"dtype": protocol}))
        # The specification must still spell the trainer value.
        wrong = spec_with("bioemu2", protocol)
        assert "value_unsupported" in codes(alignment.align("bioemu2", wrong, {"dtype": protocol}))
    # Comparing a protocol value with the carried one keeps the normalizer.
    assert "setting_conflict" in codes(
        alignment.align("bioemu2", spec_with("bioemu2", "bf16-mixed"), {"dtype": "fp32"})
    )


def test_the_normalizer_still_compares_an_observed_value_with_the_protocol():
    boltz = tools.declaration("boltz").setting("dtype")
    assert alignment._same("torch.bfloat16", "bf16", boltz.normalize)
    assert alignment._same("bf16-mixed", "bf16", boltz.normalize)
    assert not alignment.accepted(boltz, "bf16-mixed")
    assert alignment.accepted(boltz, "bf16")
