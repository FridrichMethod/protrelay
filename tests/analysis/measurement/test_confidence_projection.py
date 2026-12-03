"""Measurement records of a confidence result: values, units, scale, availability, slots."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics, confidence_metrics_from_reading
from protrelay.analysis.measurement import confidence_measurements, project_confidence
from protrelay.contracts import Measurement
from protrelay.tools.fold import NativeConfidence, describe_confidence

N = 8
PAE = np.array([[((5 * i + 3 * j) % 23) / 2 for j in range(N)] for i in range(N)])
# Exactly representable in binary, so the 0-1 and 0-100 forms convert without rounding.
PLDDT = [0.5, 0.75, 0.25, 0.5, 0.125, 0.875, 0.625, 0.375]
FRAMES = [True, False, True, True, True, False, True, True]
INSTANCES = {"B": "b", "L": "l", "T": "t"}
SLOTS = [
    "ipsae_forward",
    "ipsae_reverse",
    "ipsae_min",
    "ipsae_n0_forward",
    "ipsae_n0_reverse",
    "pair_pae_forward_A",
    "pair_pae_forward_p50_A",
    "pair_pae_forward_p95_A",
    "pair_pae_forward_coverage",
    "pair_pae_reverse_A",
    "pair_pae_reverse_p50_A",
    "pair_pae_reverse_p95_A",
    "pair_pae_reverse_coverage",
    "binder_plddt",
    "target_plddt",
    "binder_interface_plddt",
    "binder_interface_residue_count",
    "binder_low_confidence_fraction",
]


def tokens():
    rows = [("B", "b", "protein", i) for i in (1, 2, 3)] + [("L", "l", "ligand", "1")]
    rows += [("T", "t", "protein", i) for i in (1, 2, 3, 4)]
    return [
        {"chain": chain, "role": role, "polymer": polymer, "residue": residue}
        for chain, role, polymer, residue in rows
    ]


def reading_of(pae=PAE, plddt=PLDDT, frames=None, *, scale="0-1", **change):
    native = NativeConfidence(
        tokens=tokens(),
        pae=None if pae is None else np.asarray(pae, dtype=float),
        plddt=np.asarray(plddt, dtype=float),
        pair_iptm={},
        summary={},
        schema="boltz-native-v1",
        has_frame=None if frames is None else np.asarray(frames, dtype=bool),
    )
    base = describe_confidence(native, producer="boltz", variant="boltz")
    fields = {
        "plddt_scale": scale,
        "addressing": "role",
        "instances": INSTANCES,
        "draw": 0,
        "group_digest": "d" * 64,
        "result_state": "complete",
        **change,
    }
    return replace(base, **fields)


def measure(reading=None, **change):
    arguments = {
        "binder_role": "b",
        "target_role": "t",
        "pae_cutoff": 10.0,
        "low_confidence_threshold": 50.0,
        **change,
    }
    return confidence_metrics_from_reading(reading or reading_of(), **arguments)


def by_name(rows):
    return {row.name: row for row in rows}


def test_every_scalar_of_the_result_is_a_measurement_with_unit_and_evaluator():
    result = measure(interface_residues=[1, 3])
    rows = project_confidence(result)
    assert [row.name for row in rows] == SLOTS
    assert all(isinstance(row, Measurement) for row in rows)
    named = by_name(rows)
    for name in SLOTS:
        assert named[name].value == result[name]
        assert named[name].evaluator == "protrelay-confidence-metrics-v1"
    units = {name: named[name].units for name in SLOTS}
    assert units["ipsae_forward"] == units["ipsae_min"] == "dimensionless"
    assert units["ipsae_n0_reverse"] == "count"
    assert units["pair_pae_forward_A"] == units["pair_pae_reverse_p95_A"] == "angstrom"
    assert units["pair_pae_reverse_coverage"] == "fraction"
    assert units["binder_plddt"] == units["binder_interface_plddt"] == "plddt_0_100"
    assert units["binder_low_confidence_fraction"] == "fraction"
    assert units["binder_interface_residue_count"] == "count"
    assert all(row.availability == "measured" for row in rows)


def test_parameters_name_the_cutoff_comparator_frame_policy_scale_and_definition():
    result = measure(comparison="<=", frame_policy="valid_rows", reading=reading_of(frames=FRAMES))
    named = by_name(project_confidence(result))
    forward = named["ipsae_forward"].parameters
    assert forward["pae_cutoff_A"] == 10.0
    assert forward["comparison"] == "<="
    assert forward["frame_policy"] == "valid_rows"
    assert forward["formula"] == "dunbrack-d0res-min-v1"
    assert forward["pae_unit"] == "angstrom"
    assert (forward["row_role"], forward["column_role"]) == ("b", "t")
    assert named["ipsae_reverse"].parameters["row_role"] == "t"
    assert named["ipsae_reverse"].parameters["direction"] == "reverse"
    plddt = named["binder_plddt"].parameters
    assert plddt["plddt_scale_declared"] == "0-1"
    assert plddt["plddt_scale_reported"] == "0-100"
    assert plddt["plddt_definition"] == result["plddt_definition"]
    assert plddt["producer"] == "boltz"
    assert named["binder_low_confidence_fraction"].parameters["low_confidence_threshold"] == 50.0
    assert named["pair_pae_forward_coverage"].parameters["pae_cutoff_A"] == 10.0
    assert "pae_cutoff_A" not in named["binder_plddt"].parameters
    json.dumps({row.name: row.parameters for row in project_confidence(result)})


def test_inputs_carry_the_group_digest_and_the_evidence_label():
    rows = project_confidence(measure())
    assert {row.inputs for row in rows} == {("confidence_group_digest=" + "d" * 64,)}
    assert {row.parameters["content_verification"] for row in rows} == {"draw-files-verified"}
    bare = project_confidence(measure(reading_of(group_digest=None), instances=INSTANCES))
    assert {row.inputs for row in bare} == {()}
    assert {row.parameters["content_verification"] for row in bare} == {
        "no content-verification evidence"
    }


def test_zero_one_and_zero_hundred_pLDDT_give_identical_reports():
    ninety = [0.9] * 8
    for low, high in ((PLDDT, [100 * v for v in PLDDT]), (ninety, [90.0] * 8)):
        small = project_confidence(measure(reading_of(plddt=low), interface_residues=[1, 3]))
        large = project_confidence(
            measure(reading_of(plddt=high, scale="0-100"), interface_residues=[1, 3])
        )
        for left, right in zip(small, large, strict=True):
            assert (left.name, left.units, left.availability) == (
                right.name,
                right.units,
                right.availability,
            )
            assert right.value == pytest.approx(left.value, rel=1e-12, abs=0)
        scales = (
            by_name(small)["binder_plddt"].parameters,
            by_name(large)["binder_plddt"].parameters,
        )
        assert [p["plddt_scale_declared"] for p in scales] == ["0-1", "0-100"]
        assert {p["plddt_scale_reported"] for p in scales} == {"0-100"}
    assert by_name(project_confidence(measure(reading_of(plddt=ninety))))[
        "binder_plddt"
    ].value == pytest.approx(90.0)


def test_a_result_that_does_not_carry_its_scale_is_refused():
    # The array entry reads an undeclared vector above 1 as 0-100 and carries no reading.
    array_entry = confidence_metrics(
        PAE, [90.0] * 8, tokens(), binder_role="b", target_role="t", pae_cutoff=10.0
    )
    assert array_entry["binder_plddt"] == pytest.approx(90.0)
    with pytest.raises(ValueError, match="confidence_metrics_from_reading"):
        project_confidence(array_entry)


def test_a_result_whose_scale_disagrees_with_its_reading_is_refused():
    result = measure()
    forged = copy.deepcopy(result)
    forged["confidence_source"]["plddt_scale"] = "0-100"
    with pytest.raises(ValueError, match="scale"):
        project_confidence(forged)
    outside = copy.deepcopy(result)
    outside["binder_plddt"] = 190.0
    with pytest.raises(ValueError, match="plddt_0_100"):
        project_confidence(outside)
    del result["ipsae_forward"]
    with pytest.raises(ValueError, match="ipsae_forward"):
        project_confidence(result)


def test_a_report_without_the_reading_scale_cannot_be_projected():
    result = measure()
    del result["confidence_source"]["plddt_scale"]
    with pytest.raises(ValueError, match="pLDDT scale"):
        project_confidence(result)


def test_a_pLDDT_unit_other_than_0_100_is_refused_whatever_the_scale():
    # 0.9 for 90 must not pass even when the scale and the raw unit agree with the reading.
    declared = measure(reading_of(plddt=[0.9] * 8, scale="0-1"))
    assert by_name(project_confidence(declared))["binder_plddt"].value == pytest.approx(90.0)
    for result, unit in (
        (declared, "0-1"),
        (declared, None),
        (declared, "0-1 fraction"),
        (measure(reading_of(scale="unknown")), "0-100"),
    ):
        forged = copy.deepcopy(result)
        forged["plddt_units"] = unit
        with pytest.raises(ValueError, match="0-100"):
            project_confidence(forged)


def test_confidence_measurements_measures_and_projects_a_reading():
    reading = reading_of()
    rows = confidence_measurements(
        reading, binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=50.0
    )
    assert rows == project_confidence(measure(reading))


def test_missing_pae_makes_the_pae_measurements_unavailable_and_keeps_plddt():
    rows = by_name(project_confidence(measure(reading_of(pae=None))))
    assert list(rows) == SLOTS
    for name in SLOTS[:13]:
        assert rows[name].availability == "unavailable", name
        assert rows[name].reason == "pae_unavailable"
        assert rows[name].value is None
    assert rows["binder_plddt"].availability == "measured"


def test_an_unknown_scale_leaves_plddt_unavailable_and_keeps_pae():
    result = measure(reading_of(scale="unknown"), interface_residues=[1])
    rows = by_name(project_confidence(result))
    for name in ("binder_plddt", "target_plddt", "binder_interface_plddt"):
        assert rows[name].availability == "unavailable", name
        assert rows[name].reason == "plddt_unknown_scale"
    assert rows["binder_low_confidence_fraction"].reason == "plddt_unknown_scale"
    assert rows["binder_interface_residue_count"].value == 1
    assert rows["ipsae_forward"].availability == "measured"
    assert rows["binder_plddt"].parameters["plddt_scale_declared"] == "unknown"
    assert rows["binder_plddt"].parameters["plddt_scale_reported"] is None


def test_interface_scalars_are_not_applicable_without_a_selection():
    rows = by_name(project_confidence(measure()))
    for name in ("binder_interface_plddt", "binder_interface_residue_count"):
        assert rows[name].availability == "not_applicable", name
        assert rows[name].reason == "no_interface_selection"
    rows = by_name(project_confidence(measure(interface_residues=[])))
    assert rows["binder_interface_plddt"].reason == "empty_interface_selection"
    assert rows["binder_interface_residue_count"].value == 0
    assert rows["binder_interface_residue_count"].availability == "measured"


def test_a_missing_pLDDT_is_unavailable_with_its_own_reason():
    result = measure()
    result["availability"] = {**result["availability"], "plddt": "unavailable"}
    for name in ("binder_plddt", "target_plddt", "binder_interface_plddt"):
        result[name] = None
    result["binder_low_confidence_fraction"] = None
    rows = by_name(project_confidence(result))
    for name in (
        "binder_plddt",
        "target_plddt",
        "binder_interface_plddt",
        "binder_low_confidence_fraction",
    ):
        assert rows[name].availability == "unavailable", name
        assert rows[name].reason == "plddt_unavailable", name


def test_interface_records_name_the_selection_and_the_minimum_names_its_direction():
    rows = by_name(project_confidence(measure(interface_residues=[1, 3])))
    for name in ("binder_interface_plddt", "binder_interface_residue_count"):
        assert rows[name].parameters["interface_residues"] == ["1", "3"], name
    assert rows["binder_plddt"].parameters.get("interface_residues") is None
    assert rows["ipsae_min"].parameters["direction"] == "min"
    assert rows["ipsae_forward"].parameters["direction"] == "forward"


def test_a_missing_frame_mask_under_valid_rows_is_unavailable_not_zero():
    rows = by_name(project_confidence(measure(frame_policy="valid_rows")))
    for name in ("ipsae_forward", "ipsae_reverse", "ipsae_min", "pair_pae_forward_A"):
        assert rows[name].availability == "unavailable", name
        assert rows[name].reason == "frame_mask_unavailable"
    assert rows["binder_plddt"].availability == "measured"
    partial = by_name(
        project_confidence(
            measure(
                reading_of(frames=[False, False, False, True, True, True, True, True]),
                frame_policy="valid_rows",
            )
        )
    )
    assert partial["ipsae_forward"].availability == "unavailable"
    assert partial["ipsae_reverse"].availability == "measured"
    assert partial["ipsae_min"].reason == "one_direction_unavailable"


def test_a_frame_mask_that_selects_no_rows_is_distinct_from_a_producer_without_a_mask():
    pae_kinds = [n for n in SLOTS if n.startswith(("ipsae", "pair_pae"))]
    empty = by_name(
        project_confidence(measure(reading_of(frames=[False] * N), frame_policy="valid_rows"))
    )
    assert {empty[n].reason for n in pae_kinds} == {"no_eligible_frame_rows"}
    for absent in ("unavailable", "absent"):
        reading = reading_of(frame_availability=absent)
        rows = by_name(project_confidence(measure(reading, frame_policy="valid_rows")))
        assert {rows[n].reason for n in pae_kinds} == {"frame_mask_unavailable"}, absent
        assert {rows[n].availability for n in pae_kinds} == {"unavailable"}
        assert len(rows) == len(SLOTS)
    # Without the policy the mask is not needed and the scores are measured.
    ignored = by_name(project_confidence(measure(frame_policy="ignore")))
    assert {ignored[n].availability for n in ("ipsae_forward", "pair_pae_forward_A")} == {
        "measured"
    }
    # The reason belongs to the frame policy: a score that is missing under "ignore" keeps
    # the generic reason, whatever the producer.
    forged = measure(frame_policy="ignore")
    forged["ipsae_forward"] = None
    assert by_name(project_confidence(forged))["ipsae_forward"].reason == "no_eligible_frame_rows"
    # A missing PAE is reported as such, whatever the frame policy.
    no_pae = by_name(project_confidence(measure(reading_of(pae=None), frame_policy="valid_rows")))
    assert {no_pae[n].reason for n in pae_kinds} == {"pae_unavailable"}


def test_a_zero_score_is_a_measured_zero():
    rows = by_name(project_confidence(measure(pae_cutoff=0.0)))
    assert rows["ipsae_forward"].value == 0.0
    assert rows["ipsae_forward"].availability == "measured"
    assert rows["ipsae_n0_forward"].value == 0
    for name in ("ipsae_forward", "ipsae_min", "pair_pae_forward_coverage"):
        assert rows[name].parameters["pae_cutoff_A"] == 0.0, name


def test_every_slot_stays_in_the_denominator_whatever_its_state():
    cases = [
        measure(),
        measure(reading_of(pae=None)),
        measure(reading_of(scale="unknown")),
        measure(frame_policy="valid_rows"),
        measure(interface_residues=[1]),
    ]
    for result in cases:
        assert [row.name for row in project_confidence(result)] == SLOTS


def test_a_projection_leaves_the_result_unchanged():
    result = measure(reading_of(frames=FRAMES), frame_policy="valid_rows", interface_residues=[1])
    before = copy.deepcopy(result)
    project_confidence(result)
    assert result == before
