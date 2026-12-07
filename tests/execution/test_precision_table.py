"""One table answers every question about the precision a tool accepts.

Fixture evidence only: nothing here starts a native process. Every case enters through the
public precision answer, ``preflight``, ``settings_report`` or the worker's preparation step.
"""

import re
from pathlib import Path

import pytest

from protrelay import tools
from protrelay.contracts.settings import capability
from protrelay.execution import alignment, preflight, settings_report
from protrelay.execution.worker import prepare_member

MOLECULE = {
    "components": [{"instance_id": "A", "role": "sample", "kind": "protein", "value": "AGT"}]
}
BAD_DTYPES = ("fp16", "float64", "int8", "tf32")


def errors(found):
    return [d for d in found if d.severity == "error"]


def codes(found):
    return {d.code for d in errors(found)}


def declared_dtype_tools():
    return sorted(
        label
        for label in tools.TOOLS
        if any(s.name == "dtype" for s in tools.declaration(label).settings)
    )


def precision(label, dtype, **given):
    """The capability answer for a requested dtype and the other requested settings."""
    return capability(tools.declaration(label), "dtype", dtype, given)


# -- The public precision answer ------------------------------------------------------------


@pytest.mark.parametrize("label", declared_dtype_tools())
@pytest.mark.parametrize("dtype", BAD_DTYPES)
def test_the_precision_answer_refuses_a_dtype_the_declaration_does_not_accept(label, dtype):
    result, reason = precision(label, dtype)
    assert result == "unsupported"
    assert repr(dtype) in reason


@pytest.mark.parametrize("label", declared_dtype_tools())
def test_the_precision_answer_accepts_every_declared_value_and_only_those_spellings(label):
    values = tools.declaration(label).setting("dtype").values
    assert values
    for value in values:
        assert precision(label, value)[0] != "unsupported"
    # The adapters check literal membership, so a spelling the declaration does not list is
    # no value of it (tests/execution/test_precision_spellings.py covers every spelling).
    for spelling in ("bf16-mixed", "torch.bfloat16", "32-true", "float32"):
        if spelling not in values:
            assert precision(label, spelling)[0] == "unsupported"


def test_boltz_precision_answers_match_what_prepare_and_preflight_do(precision_shard):
    assert precision("boltz", "bf16")[0] == "supported"
    assert precision("boltz", "fp32")[0] == "supported"
    assert precision("boltz", "fp16")[0] == "unsupported"
    assert precision("boltz", "float64")[0] == "unsupported"
    # The same value is an error in preflight and in the worker's preparation.
    spec = {"molecule": MOLECULE, "seed": 1}
    refused = preflight(precision_shard("boltz", spec, {"dtype": "fp16"}))
    assert "value_unsupported" in codes(refused)
    with pytest.raises(ValueError, match="dtype"):
        prepare_member(
            tools.adapter("boltz"),
            spec | {"settings": {"dtype": "fp16"}},
            {},
            {},
            Path("/nonexistent"),
            {"dtype": "fp16"},
            validated_tool="boltz",
        )


def test_the_settings_report_states_the_same_capability_as_the_precision_answer():
    for dtype in ("bf16", "fp32", "fp16"):
        row = settings_report("boltz", {"dtype": dtype})["settings"]["dtype"]
        result, reason = precision("boltz", dtype)
        assert row["capability"] == {"result": result, "reason": reason}


def test_capability_rules_still_apply_to_an_accepted_value():
    assert precision("boltzgen", "fp32", use_kernels="auto")[0] == "supported"
    assert precision("boltzgen", "bf16", use_kernels="auto")[0] == "unverifiable"
    assert precision("boltzgen", "fp16", use_kernels="auto")[0] == "unsupported"


# -- A specification value outside the declared table ------------------------------------------

FOLD_SPEC = {"molecule": MOLECULE, "seed": 1}


def spec_with(label, dtype):
    declaration = tools.declaration(label)
    path = declaration.setting("dtype").spec[0]
    spec = {"molecule": MOLECULE, "seed": 1}
    node = spec
    *parents, leaf = path.split(".")
    for key in parents:
        node = node.setdefault(key, {})
    node[leaf] = dtype
    return spec


@pytest.mark.parametrize(
    "label",
    ["boltz", "esmfold2-fast", "protenix", "opendde", "rfd4", "boltzgen", "pxdesign", "bioemu2"],
)
def test_a_specification_dtype_outside_the_table_is_refused_before_launch(label, precision_shard):
    spec = spec_with(label, "fp16")
    protocol = {"dtype": "bf16"}
    refused = [
        d
        for d in errors(preflight(precision_shard(label, spec, protocol)))
        if d.code == "value_unsupported"
    ]
    assert [d.subject for d in refused] == ["members[0].spec dtype"]
    assert "'fp16'" in refused[0].message and "specification" in refused[0].message
    # The worker's alignment step raises on the same diagnostic.
    assert "value_unsupported" in codes(alignment.align(label, spec, protocol))


# A value the specification selects for a setting the protocol does not state.
UNSTATED = [
    ("bindcraft2", "endpoint", "endpoint", "everything"),
    ("boltz", "use_kernels", "settings.use_kernels", "never"),
    ("esmfold2-fast", "use_kernels", "settings.use_kernels", "never"),
    ("ligandmpnn", "use_side_chain_context", "use_side_chain_context", "yes"),
    ("bioemu2", "mode", "profile.mode", "stream"),
    ("esm3dg", "ensemble", "ensemble", "everything"),
    ("colabfold", "mode", "mode", "everything"),
]


@pytest.mark.parametrize(("label", "name", "path", "bad"), UNSTATED)
def test_a_specification_value_outside_its_table_is_refused_without_a_protocol_value(
    label, name, path, bad
):
    spec = {"molecule": MOLECULE} | nest(path, bad)
    refused = [d for d in alignment.align(label, spec, {}) if d.code == "value_unsupported"]
    assert [(d.subject, d.severity) for d in refused] == [(name, "error")]
    assert repr(bad) in refused[0].message and path in refused[0].message
    good = tools.declaration(label).setting(name).values[0]
    accepted = alignment.align(label, {"molecule": MOLECULE} | nest(path, good), {})
    assert [d for d in accepted if d.code == "value_unsupported"] == []


def nest(path, value):
    for key in reversed(path.split(".")):
        value = {key: value}
    return value


@pytest.mark.parametrize("label", ["boltz", "esmfold2-fast", "protenix", "opendde"])
def test_a_declared_specification_dtype_is_not_refused(label):
    for dtype in ("bf16", "fp32"):
        spec = spec_with(label, dtype)
        assert errors(alignment.align(label, spec, {})) == []


# -- Every prepare-side whitelist is the declared table --------------------------------------

PROBES = ("bf16", "fp32", "fp16", "float64", "int8", "bf16-mixed", "32-true", "torch.bfloat16")


@pytest.mark.parametrize(
    "label", ["boltz", "esmfold2-fast", "esmfold2-full", "protenix", "opendde"]
)
def test_the_fold_request_accepts_exactly_the_declared_dtype_values(label, tmp_path):
    declared = set(tools.declaration(label).setting("dtype").values)
    accepted = set()
    for dtype in PROBES:
        spec = {"molecule": MOLECULE, "seed": 1, "settings": {"dtype": dtype}}
        try:
            tools.adapter(label).prepare(spec, tmp_path / dtype)
        except ValueError as error:
            assert "dtype" in str(error)
        else:
            accepted.add(dtype)
    assert accepted == declared & set(PROBES)


def test_every_declaration_lists_the_one_precision_table():
    from protrelay.tools import _precision

    for label in ("boltz", "esmfold2-fast", "protenix", "opendde", "rfd4", "boltzgen", "pxdesign"):
        assert tools.declaration(label).setting("dtype").values == _precision.DTYPES
    assert tools.declaration("bioemu2").setting("dtype").values == _precision.TRAINER_PRECISIONS


def test_the_pxdesign_validator_accepts_exactly_the_declared_values(tmp_path):
    spec = {
        "native": [{"name": "t"}],
        "binder_length": 1,
        "member_id": "m",
        "seed": 1,
        "runtime": {"data_dir": str(tmp_path), "checkpoints": str(tmp_path)},
    }
    declared = set(tools.declaration("pxdesign").setting("dtype").values)
    accepted = set()
    for dtype in PROBES:
        try:
            tools.adapter("pxdesign").prepare(spec | {"dtype": dtype}, tmp_path / dtype)
        except ValueError as error:
            assert "dtype" in str(error)
        else:
            accepted.add(dtype)
    assert accepted == declared & set(PROBES)


def test_the_bioemu2_validator_accepts_exactly_the_declared_values():
    from protrelay.tools.ensemble.bioemu2 import validate_profile

    profile = {
        "mode": "propagation",
        "batch_size": 1,
        "num_steps": 10,
        "seeds": [1],
        "lag_time_ns": 1.0,
        "trajectory_steps": 2,
    }
    declared = set(tools.declaration("bioemu2").setting("dtype").values)
    accepted = set()
    for precision in PROBES:
        try:
            validate_profile(profile | {"precision": precision})
        except ValueError as error:
            assert "precision" in str(error)
        else:
            accepted.add(precision)
    assert accepted == declared & set(PROBES)


# Vendor-side residents run in the vendor environment and cannot import protrelay. Their own
# whitelists must still list the declared values.
VENDOR_SETS = {
    "protenix": "tools/fold/protenix/resident.py",
    "boltz": "runtime/native/_kernel_policy.py",
}


@pytest.mark.parametrize("label", sorted(VENDOR_SETS))
def test_a_vendor_side_dtype_whitelist_lists_the_declared_values(label):
    root = Path(tools.__file__).resolve().parent.parent
    text = (root / VENDOR_SETS[label]).read_text()
    sets = re.findall(r"dtype[^\n]*not in \{([^}]*)\}", text)
    assert sets
    declared = set(tools.declaration(label).setting("dtype").values)
    for body in sets:
        assert set(re.findall(r'"([^"]+)"', body)) == declared
