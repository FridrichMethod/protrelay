"""The array entry of confidence_metrics keeps the outputs and the defaults of release 20672cd.

legacy_array_matrix.json holds 135 cases: inputs and the outcome of `confidence_metrics` as
installed from the 20672cd wheel (sha256 of the wheel file:
360c4f88d63cf4b57cf7bd691fd9c5738526bb2598418631a17afeae573f3399).
The cases cover a grid of pLDDT vectors (fractions, percent, ties at the boundaries 1, 1 + 1e-9,
1 + 1e-6, 1 + 2e-6 and 100, zeros, negative and nonfinite values, a wrong length) against
the omitted and the declared scales, PAE and token-map variations, 36 seeded random draws over
the parameter space and refusals. A case is either a result or the message of its refusal.
"""

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics, confidence_metrics_from_reading

MATRIX = json.loads((Path(__file__).parent / "legacy_array_matrix.json").read_text())


def close(left, right, path=""):
    """Equal structure and type; floats equal to 1e-12 relative, NaN equal to NaN."""
    if isinstance(left, float) and isinstance(right, float):
        if math.isnan(left) or math.isnan(right):
            assert math.isnan(left) and math.isnan(right), path
        else:
            assert left == pytest.approx(right, rel=1e-12, abs=1e-12), path
    elif isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            close(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list) and isinstance(right, list):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            close(a, b, f"{path}[{index}]")
    else:
        assert left == right and type(left) is type(right), path


def current(case):
    tokens = json.loads(json.dumps(case["tokens"]))
    try:
        result = confidence_metrics(case["pae"], case["plddt"], tokens, **case["kwargs"])
    except ValueError as exc:
        return {"error": type(exc).__name__ + ": " + str(exc)}
    return {"result": json.loads(json.dumps(result))}


@pytest.mark.parametrize("case", MATRIX, ids=[case["id"] for case in MATRIX])
def test_the_array_entry_gives_the_outcome_of_20672cd(case):
    outcome = current(case)
    if "error" in case["outcome"]:
        assert outcome == case["outcome"]
    else:
        assert "result" in outcome, outcome
        close(outcome["result"], case["outcome"]["result"])


def test_the_matrix_covers_undeclared_fraction_vectors_and_every_kind_of_refusal():
    omitted = [c for c in MATRIX if "plddt_scale" not in c["kwargs"] and c["plddt"] is not None]
    fractions = [
        c
        for c in omitted
        if c["outcome"].get("result")
        and 0 < max(v for v in c["plddt"][:3] if not math.isnan(v)) <= 1.0 + 1e-6
    ]
    assert len(fractions) >= 8
    refusals = {
        c["outcome"]["error"].split(":")[1].strip()[:30] for c in MATRIX if "error" in c["outcome"]
    }
    assert len(refusals) >= 8


def tokens2():
    return [
        {"polymer": "protein", "role": "probe", "chain": "U", "residue": 1},
        {"polymer": "protein", "role": "site", "chain": "V", "residue": 1},
    ]


def test_a_percent_looking_pair_without_a_scale_is_read_as_percent():
    result = confidence_metrics(
        None, [0.5, 0.8], tokens2(), binder_role="probe", target_role="site"
    )
    assert result["binder_plddt"] == 0.5
    assert result["target_plddt"] == 0.8
    assert result["raw_plddt_units"] == "0-100"
    assert result["plddt_units"] == "0-100"
    assert result["availability"]["plddt"] == "available"
    declared = confidence_metrics(
        None, [0.5, 0.8], tokens2(), binder_role="probe", target_role="site", plddt_scale="0-1"
    )
    assert (declared["binder_plddt"], declared["target_plddt"]) == (50.0, 80.0)


def test_the_published_signature_and_default_scale_are_kept():
    parameter = inspect.signature(confidence_metrics).parameters["plddt_scale"]
    assert parameter.default == "0-100"
    for omitted in ({}, {"plddt_scale": "0-100"}):
        result = confidence_metrics(
            None, [0.5, 0.8], tokens2(), binder_role="probe", target_role="site", **omitted
        )
        assert (result["binder_plddt"], result["raw_plddt_units"]) == (0.5, "0-100")
    # A scale outside the three declarations is still an error.
    for bad in (None, "1", "", "percent", 100):
        with pytest.raises(ValueError, match="Invalid confidence scale"):
            confidence_metrics(
                None,
                [0.5, 0.8],
                tokens2(),
                binder_role="probe",
                target_role="site",
                plddt_scale=bad,
            )


def test_the_typed_entry_takes_the_scale_from_the_reading_and_stays_strict():
    from dataclasses import replace

    from protrelay.tools.fold import NativeConfidence, describe_confidence

    native = NativeConfidence(
        tokens=tokens2(),
        pae=None,
        plddt=np.asarray([0.9, 0.8]),
        pair_iptm={},
        summary={},
        schema="boltz-native-v1",
    )
    base = replace(
        describe_confidence(native, producer="boltz", variant="boltz"),
        addressing="role",
        instances={"U": "probe", "V": "site"},
        draw=0,
        group_digest="d" * 64,
        result_state="complete",
    )
    keywords = {
        "binder_role": "probe",
        "target_role": "site",
        "pae_cutoff": 10.0,
        "low_confidence_threshold": 70.0,
    }
    # A reading of fractions reports 0.9 as 90, whatever the array entry assumes.
    fractions = confidence_metrics_from_reading(base, **keywords)
    assert fractions["binder_plddt"] == pytest.approx(90.0)
    assert fractions["raw_plddt_units"] == "0-1"
    # A reading of unknown scale reports no pLDDT; it is never read as percent.
    unknown = confidence_metrics_from_reading(replace(base, plddt_scale="unknown"), **keywords)
    assert unknown["binder_plddt"] is None
    assert unknown["availability"]["plddt"] == "unknown_scale"
    # A scale that is not one of the three declarations is refused.
    for bad in ("", "1", None):
        with pytest.raises(ValueError, match="invalid pLDDT scale"):
            confidence_metrics_from_reading(replace(base, plddt_scale=bad), **keywords)
    # A 0-1 reading cannot hold a percent value.
    percent = replace(base, native=replace(native, plddt=np.asarray([90.0, 80.0])))
    with pytest.raises(ValueError, match="outside the declared scale"):
        confidence_metrics_from_reading(percent, **keywords)
