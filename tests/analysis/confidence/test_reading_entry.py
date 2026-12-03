"""Metrics from a ConfidenceReading: scale flow, equivalence with the array entry, negatives."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics, confidence_metrics_from_reading
from protrelay.analysis.measurement import project_confidence
from protrelay.contracts import Component, Molecule
from protrelay.tools.fold import NativeConfidence, describe_confidence, esmfold2, read_confidence

# Reference outputs of the array entry.
GOLDEN = json.loads((Path(__file__).parent / "golden_array_entry.json").read_text())
ENVELOPE = {
    "evaluator",
    "producer",
    "plddt_definition",
    "parameters",
    "inputs",
    "confidence_source",
}

N = 8
PAE = np.array([[((5 * i + 3 * j) % 23) / 2 for j in range(N)] for i in range(N)])
PLDDT = [0.9, 0.65, 0.4, 0.5, 0.3, 0.8, 0.55, 0.95]
PLDDT100 = [90.0, 65.0, 40.0, 50.0, 30.0, 80.0, 55.0, 95.0]
FRAMES = [True, False, True, True, True, False, True, True]
INSTANCES = {"B": "b", "L": "l", "T": "t"}


def tokens():
    rows = [("B", "b", "protein", i) for i in (1, 2, 3)] + [("L", "l", "ligand", "1")]
    rows += [("T", "t", "protein", i) for i in (1, 2, 3, 4)]
    return [
        {"chain": chain, "role": role, "polymer": polymer, "residue": residue}
        for chain, role, polymer, residue in rows
    ]


def reading_of(
    pae=PAE, plddt=PLDDT, frames=None, *, token_list=None, instances=None, scale="0-1", **change
):
    native = NativeConfidence(
        tokens=token_list or tokens(),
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
        "instances": INSTANCES if instances is None else instances,
        "draw": 0,
        "group_digest": "d" * 64,
        "result_state": "complete",
        **change,
    }
    return replace(base, **fields)


# Each case: the arguments of the array entry and of the reading entry.
CASES = {
    "strict10": dict(cutoff=10.0),
    "inclusive10": dict(cutoff=10.0, comparison="<="),
    "strict0": dict(cutoff=0.0),
    "inclusive0": dict(cutoff=0.0, comparison="<="),
    "strict5": dict(cutoff=5.0),
    "inclusive5": dict(cutoff=5.0, comparison="<="),
    "valid_rows10": dict(cutoff=10.0, frame_policy="valid_rows", frames=FRAMES),
    "valid_rows_inclusive0": dict(
        cutoff=0.0, comparison="<=", frame_policy="valid_rows", frames=FRAMES
    ),
    "valid_rows_binder_none": dict(
        cutoff=10.0,
        frame_policy="valid_rows",
        frames=[False, False, False, True, True, True, True, True],
    ),
    "valid_rows_no_mask": dict(cutoff=10.0, frame_policy="valid_rows"),
    "ignore_with_mask": dict(cutoff=10.0, frames=FRAMES),
    "interface": dict(cutoff=10.0, interface=[1, 3]),
    "low70": dict(cutoff=10.0, threshold=70.0),
    "low50": dict(cutoff=10.0, threshold=50.0),
    "no_pae": dict(cutoff=10.0, pae=False),
    "no_plddt": dict(cutoff=10.0, plddt=False),
    "neither": dict(cutoff=10.0, pae=False, plddt=False),
    "wide_cutoff": dict(cutoff=100.0),
    "large": dict(cutoff=10.0, layout="large", interface=[3, 4, 5]),
    "large_inclusive": dict(cutoff=12.0, comparison="<=", layout="large"),
    "large_valid_rows": dict(
        cutoff=12.0,
        layout="large",
        frame_policy="valid_rows",
        frames=[bool((i * 5) % 3) for i in range(70)],
    ),
    "scale100": dict(cutoff=10.0, scale="0-100", interface=[2]),
}


def large_tokens():
    rows = [("B", "b", i) for i in range(1, 31)] + [("T", "t", i) for i in range(1, 41)]
    return [
        {"chain": chain, "role": role, "polymer": "protein", "residue": i}
        for chain, role, i in rows
    ]


LARGE_PAE = np.array([[((7 * i + 11 * j + i * j) % 41) / 2 for j in range(70)] for i in range(70)])
LARGE_PLDDT = [((13 * i) % 97 + 3) / 100 for i in range(70)]


def layout_of(spec):
    """Tokens, PAE, 0-1 pLDDT and instance map of a case."""
    if spec.get("layout") == "large":
        return large_tokens(), LARGE_PAE, LARGE_PLDDT, {"B": "b", "T": "t"}
    return tokens(), PAE, PLDDT, INSTANCES


def values_of(spec):
    _, pae, plddt, _ = layout_of(spec)
    if spec.get("scale") == "0-100":
        plddt = PLDDT100
    return (pae if spec.get("pae", True) else None), (plddt if spec.get("plddt", True) else None)


def old_entry(spec):
    pae, plddt = values_of(spec)
    return confidence_metrics(
        pae,
        plddt,
        layout_of(spec)[0],
        binder_role="b",
        target_role="t",
        plddt_scale=spec.get("scale", "0-1"),
        pae_cutoff=spec["cutoff"],
        low_confidence_threshold=spec.get("threshold", 70.0),
        interface_residues=spec.get("interface"),
        comparison=spec.get("comparison", "<"),
        frame_policy=spec.get("frame_policy", "ignore"),
        has_frame=spec.get("frames"),
    )


STRICT10 = old_entry(CASES["strict10"])


def new_entry(spec):
    pae, plddt = values_of(spec)
    # A reading always holds a pLDDT vector; a missing one is exercised on the array entry.
    token_list, _, default_plddt, instances = layout_of(spec)
    reading = reading_of(
        pae,
        default_plddt if plddt is None else plddt,
        spec.get("frames"),
        token_list=token_list,
        instances=instances,
        scale=spec.get("scale", "0-1"),
    )
    return confidence_metrics_from_reading(
        reading,
        binder_role="b",
        target_role="t",
        pae_cutoff=spec["cutoff"],
        low_confidence_threshold=spec.get("threshold", 70.0),
        interface_residues=spec.get("interface"),
        comparison=spec.get("comparison", "<"),
        frame_policy=spec.get("frame_policy", "ignore"),
    )


def same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same(left[key], right[key])
    elif isinstance(left, float):
        assert right == pytest.approx(left, rel=1e-12, abs=0)
    else:
        assert left == right and type(left) is type(right)


def test_golden_table_covers_every_case():
    assert GOLDEN.keys() == CASES.keys()


@pytest.mark.parametrize("name", CASES)
def test_array_entry_reproduces_the_golden_values(name):
    same(GOLDEN[name], old_entry(CASES[name]))


@pytest.mark.parametrize("name", [n for n, spec in CASES.items() if spec.get("plddt", True)])
def test_reading_entry_reproduces_the_golden_values(name):
    result = new_entry(CASES[name])
    assert ENVELOPE <= result.keys()
    same(GOLDEN[name], {k: v for k, v in result.items() if k not in ENVELOPE})


def test_reading_entry_equals_the_array_entry_on_a_grid_of_inputs():
    rng = np.random.default_rng(7)
    for _ in range(4):
        pae = rng.uniform(0, 30, (N, N)).round(1)
        pae[rng.integers(0, N, 5), rng.integers(0, N, 5)] = 0.0
        frames = rng.integers(0, 2, N).astype(bool)
        for cutoff in (0.0, 3.5, 10.0, 30.0):
            for comparison in ("<", "<="):
                for policy in ("ignore", "valid_rows"):
                    kwargs = dict(
                        pae_cutoff=cutoff,
                        low_confidence_threshold=60.0,
                        comparison=comparison,
                        frame_policy=policy,
                    )
                    old = confidence_metrics(
                        pae,
                        PLDDT,
                        tokens(),
                        binder_role="b",
                        target_role="t",
                        plddt_scale="0-1",
                        has_frame=frames,
                        **kwargs,
                    )
                    reading = reading_of(pae, PLDDT, frames)
                    new = confidence_metrics_from_reading(
                        reading, binder_role="b", target_role="t", **kwargs
                    )
                    same(old, {k: v for k, v in new.items() if k not in ENVELOPE})


def test_directions_are_not_symmetric_and_swapping_roles_swaps_them():
    forward = new_entry(CASES["strict10"])
    reading = reading_of()
    swapped = confidence_metrics_from_reading(
        reading, binder_role="t", target_role="b", pae_cutoff=10.0, low_confidence_threshold=70.0
    )
    assert forward["ipsae_forward"] != forward["ipsae_reverse"]
    assert swapped["ipsae_forward"] == forward["ipsae_reverse"]
    assert swapped["ipsae_reverse"] == forward["ipsae_forward"]


def test_a_zero_one_plddt_of_point_nine_is_reported_as_ninety():
    # The array entry reads an undeclared vector as 0-100; the reading declares 0-1.
    assert confidence_metrics(
        None, PLDDT, tokens(), binder_role="b", target_role="t", pae_cutoff=10.0
    )["binder_plddt"] == pytest.approx(np.mean(PLDDT[:3]))
    result = new_entry(dict(cutoff=10.0))
    assert result["binder_plddt"] == pytest.approx(100 * np.mean(PLDDT[:3]))
    single = reading_of(plddt=[0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    measured = confidence_metrics_from_reading(
        single, binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=70.0
    )
    assert measured["binder_plddt"] == pytest.approx(90.0)
    assert measured["target_plddt"] == pytest.approx(90.0)
    assert measured["raw_plddt_units"] == "0-1"
    assert measured["plddt_units"] == "0-100"


def test_a_zero_hundred_reading_keeps_its_values():
    reading = reading_of(plddt=PLDDT100, scale="0-100")
    result = confidence_metrics_from_reading(
        reading, binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=70.0
    )
    assert result["binder_plddt"] == pytest.approx(np.mean(PLDDT100[:3]))
    assert result["raw_plddt_units"] == "0-100"
    with pytest.raises(ValueError, match="outside the declared scale"):
        confidence_metrics_from_reading(
            reading_of(plddt=PLDDT100, scale="0-1"),
            binder_role="b",
            target_role="t",
            pae_cutoff=10.0,
            low_confidence_threshold=70.0,
        )


def test_a_reading_without_a_declared_scale_is_refused_even_for_ambiguous_values():
    for scale in (None, "", "percent"):
        with pytest.raises(ValueError, match="invalid pLDDT scale"):
            confidence_metrics_from_reading(
                reading_of(scale=scale),
                binder_role="b",
                target_role="t",
                pae_cutoff=10.0,
                low_confidence_threshold=70.0,
            )


def test_an_unknown_scale_reports_no_plddt_and_keeps_pae():
    result = confidence_metrics_from_reading(
        reading_of(scale="unknown"),
        binder_role="b",
        target_role="t",
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
        interface_residues=[1],
    )
    assert result["raw_plddt_units"] == "unknown"
    assert result["plddt_units"] is None
    assert result["binder_plddt"] is result["target_plddt"] is None
    assert result["binder_interface_plddt"] is None
    assert result["availability"]["plddt"] == "unknown_scale"
    assert result["ipsae_forward"] == STRICT10["ipsae_forward"]
    assert result["confidence_source"]["plddt_scale"] == "unknown"
    with pytest.raises(ValueError, match="scale"):
        confidence_metrics_from_reading(
            reading_of(scale="percent"),
            binder_role="b",
            target_role="t",
            pae_cutoff=10.0,
            low_confidence_threshold=70.0,
        )


def test_definition_producer_and_instances_flow_to_the_output():
    reading = reading_of(model="m1", revision="r1", native_rank=2, draw=3)
    result = confidence_metrics_from_reading(
        reading, binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=70.0
    )
    assert result["producer"] == "boltz"
    assert result["plddt_definition"] == "native_token"
    source = result["confidence_source"]
    assert source["instances"] == INSTANCES
    assert source["addressing"] == "role"
    assert (source["draw"], source["native_rank"], source["model"], source["revision"]) == (
        3,
        2,
        "m1",
        "r1",
    )
    assert source["layout"] == "boltz-native-v1"
    assert source["pae_unit"] == "angstrom"
    assert result["inputs"] == {"confidence_group_digest": "d" * 64}
    assert result["evaluator"] == "protrelay-confidence-metrics-v1"
    assert result["parameters"]["pae_cutoff_A"] == 10.0
    assert result["parameters"]["binder_role"] == "b"
    assert json.loads(json.dumps(result)) == result


def test_missing_pae_is_an_explicit_unavailable_not_zero():
    for availability in ("absent", "unavailable"):
        reading = reading_of(pae=None, pae_availability=availability, pae_unit=None)
        result = confidence_metrics_from_reading(
            reading,
            binder_role="b",
            target_role="t",
            pae_cutoff=10.0,
            low_confidence_threshold=70.0,
        )
        assert result["availability"]["pae"] == "unavailable"
        assert result["availability"]["ipsae"] == "unavailable"
        assert result["confidence_source"]["pae_availability"] == availability
        assert result["ipsae_forward"] is result["ipsae_reverse"] is result["ipsae_min"] is None
        assert result["pair_pae_forward_A"] is None
        assert result["binder_plddt"] == pytest.approx(100 * np.mean(PLDDT[:3]))


def test_missing_frames_follow_the_frame_policy():
    reading = reading_of(frames=None, frame_availability="absent")
    kwargs = dict(binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=70.0)
    ignored = confidence_metrics_from_reading(reading, **kwargs)
    assert ignored["ipsae_forward"] == STRICT10["ipsae_forward"]
    assert ignored["confidence_source"]["frame_availability"] == "absent"
    valid = confidence_metrics_from_reading(reading, frame_policy="valid_rows", **kwargs)
    assert valid["ipsae_forward"] is valid["ipsae_reverse"] is valid["ipsae_min"] is None
    assert valid["ipsae_frame_policy"] == "valid_rows"
    assert valid["availability"]["ipsae"] == "unavailable"


def test_negative_or_missing_observations_are_rejected_as_before():
    bad = np.array(PAE)
    bad[0, 4] = -1.0
    kwargs = dict(binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=70.0)
    with pytest.raises(ValueError, match="nonnegative"):
        confidence_metrics_from_reading(reading_of(bad), **kwargs)
    bad[0, 4] = np.nan
    with pytest.raises(ValueError, match="nonnegative"):
        confidence_metrics_from_reading(reading_of(bad), **kwargs)
    with pytest.raises(ValueError, match="PAE cutoff"):
        confidence_metrics_from_reading(reading_of(), **{**kwargs, "pae_cutoff": -1.0})
    with pytest.raises(ValueError, match="PAE dimensions"):
        confidence_metrics_from_reading(reading_of(PAE[:7, :7]), **kwargs)


KWARGS = dict(binder_role="b", target_role="t", pae_cutoff=10.0, low_confidence_threshold=70.0)


def test_tokens_that_contradict_the_instance_map_cannot_be_scored():
    exchanged = [{**t, "role": {"b": "t", "t": "b"}.get(t["role"], t["role"])} for t in tokens()]
    with pytest.raises(ValueError, match="not mapped to its instance"):
        confidence_metrics_from_reading(reading_of(token_list=exchanged), **KWARGS)
    foreign = [{**t, "chain": "Z"} if t["chain"] == "T" else t for t in tokens()]
    with pytest.raises(ValueError, match="not mapped to its instance"):
        confidence_metrics_from_reading(reading_of(token_list=foreign), **KWARGS)
    unlabeled = [{k: v for k, v in t.items() if k != "role"} for t in tokens()]
    with pytest.raises(ValueError, match="not mapped to its instance"):
        confidence_metrics_from_reading(reading_of(token_list=unlabeled), **KWARGS)


def test_a_reading_without_instance_evidence_is_refused():
    native = reading_of().native
    legacy = describe_confidence(native)
    assert legacy.addressing == "unknown"
    with pytest.raises(ValueError, match="no instance map"):
        confidence_metrics_from_reading(legacy, **KWARGS)
    with pytest.raises(ValueError, match="no instance map"):
        confidence_metrics_from_reading(reading_of(instances={}, addressing="unknown"), **KWARGS)
    with pytest.raises(ValueError, match="addressing contradicts"):
        confidence_metrics_from_reading(
            reading_of(addressing="instance", instances=INSTANCES), **KWARGS
        )
    with pytest.raises(TypeError, match="ConfidenceReading"):
        confidence_metrics_from_reading(native, **KWARGS)


def test_a_legacy_reading_is_measured_only_with_a_trusted_instance_map():
    native = reading_of().native
    legacy = describe_confidence(native, producer="opendde")
    measured = confidence_metrics_from_reading(legacy, instances=INSTANCES, **KWARGS)
    same(
        {k: v for k, v in new_entry(CASES["strict10"]).items() if k not in ENVELOPE},
        {k: v for k, v in measured.items() if k not in ENVELOPE},
    )
    source = measured["confidence_source"]
    assert source["instances"] == INSTANCES
    assert source["addressing"] == "role"
    assert source["content_verification"] == "no content-verification evidence"
    assert source["group_digest"] is None and source["draw"] is None
    assert measured["producer"] == "opendde"
    assert new_entry(CASES["strict10"])["confidence_source"]["content_verification"] == (
        "draw-files-verified"
    )
    # The supplied map is checked against every token and against the reading.
    with pytest.raises(ValueError, match="not mapped to its instance"):
        confidence_metrics_from_reading(legacy, instances={"B": "t", "L": "l", "T": "b"}, **KWARGS)
    with pytest.raises(ValueError, match="differs from the reading"):
        confidence_metrics_from_reading(
            reading_of(), instances={"B": "t", "L": "l", "T": "b"}, **KWARGS
        )
    same_map = confidence_metrics_from_reading(reading_of(), instances=INSTANCES, **KWARGS)
    assert same_map["ipsae_forward"] == measured["ipsae_forward"]


def test_roles_must_name_declared_labels():
    for binder, target in (("b", "x"), ("x", "t"), ("B", "T")):
        with pytest.raises(ValueError, match="Unknown role"):
            confidence_metrics_from_reading(
                reading_of(),
                binder_role=binder,
                target_role=target,
                pae_cutoff=10.0,
                low_confidence_threshold=70.0,
            )
    with pytest.raises(ValueError, match="two distinct"):
        confidence_metrics_from_reading(reading_of(), **{**KWARGS, "target_role": "b"})


def test_readings_inconsistent_with_their_own_availability_are_refused():
    with pytest.raises(ValueError, match="PAE present"):
        confidence_metrics_from_reading(reading_of(pae_unit="nm"), **KWARGS)
    with pytest.raises(ValueError, match="does not declare"):
        confidence_metrics_from_reading(reading_of(pae_availability="absent"), **KWARGS)
    with pytest.raises(ValueError, match="frame"):
        confidence_metrics_from_reading(reading_of(frame_availability="present"), **KWARGS)
    with pytest.raises(ValueError, match="frame"):
        confidence_metrics_from_reading(
            reading_of(frames=FRAMES, frame_availability="absent"), **KWARGS
        )


def repeated_tokens():
    rows = [("A", i) for i in (1, 2)] + [("B", i) for i in (1, 2)] + [("C", 1)]
    return [
        {"chain": chain, "role": chain, "polymer": "protein", "residue": i} for chain, i in rows
    ]


def test_repeated_instances_of_one_role_stay_distinct():
    pae = np.array(
        [
            [0, 1, 2, 9, 3],
            [1, 0, 4, 8, 7],
            [6, 5, 0, 1, 2],
            [2, 9, 1, 0, 6],
            [3, 8, 7, 5, 0],
        ],
        dtype=float,
    )
    instances = {"A": "enzyme", "B": "enzyme", "C": "partner"}
    reading = reading_of(
        pae, [0.9] * 5, token_list=repeated_tokens(), instances=instances, addressing="instance"
    )
    kwargs = dict(pae_cutoff=10.0, low_confidence_threshold=70.0)
    ab = confidence_metrics_from_reading(reading, binder_role="A", target_role="B", **kwargs)
    ac = confidence_metrics_from_reading(reading, binder_role="A", target_role="C", **kwargs)
    ba = confidence_metrics_from_reading(reading, binder_role="B", target_role="A", **kwargs)
    assert ab["binder_token_indices"] == [0, 1] and ab["target_token_indices"] == [2, 3]
    assert ac["target_token_indices"] == [4]
    assert ab["ipsae_forward"] != ac["ipsae_forward"]
    assert (ba["ipsae_forward"], ba["ipsae_reverse"]) == (ab["ipsae_reverse"], ab["ipsae_forward"])
    assert ab["confidence_source"]["addressing"] == "instance"
    assert ab["confidence_source"]["instances"] == instances
    # The role name is ambiguous across instances and is not an address.
    with pytest.raises(ValueError, match="Unknown instance"):
        confidence_metrics_from_reading(reading, binder_role="enzyme", target_role="C", **kwargs)
    # Collapsing both copies onto one role label cannot be scored.
    merged = [{**t, "role": "enzyme"} for t in repeated_tokens()]
    with pytest.raises(ValueError, match="not mapped to its instance"):
        confidence_metrics_from_reading(
            reading_of(
                pae,
                [0.9] * 5,
                token_list=merged,
                instances=instances,
                addressing="instance",
            ),
            binder_role="A",
            target_role="C",
            **kwargs,
        )


def two_proteins(binder="binder", target="target"):
    return Molecule(
        (Component("A", "protein", "A", binder), Component("B", "protein", "A", target))
    )


def write_cif(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("""data_fixture
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 C CA ALA A A 1 1 2 3 90.00
ATOM 2 C CA ALA B B 1 1 3 3 80.00
""")


def sidecar(roles):
    tokens_ = [
        {
            "chain": chain,
            "role": role,
            "polymer": "protein",
            "residue": 1,
            "ccd": "ALA",
            "native_token_index": index,
            "native_asym_id": index,
            "atom_start": index,
            "atom_count": 1,
        }
        for index, (chain, role) in enumerate(zip("AB", roles, strict=True))
    ]
    return {
        "schema_version": 2,
        "token_schema": "esmfold2-native-chaininfo-v1",
        "plddt_scale": "0-1",
        "pae_units": "angstrom",
        "tokens": tokens_,
        "ptm": 0.7,
        "iptm": 0.6,
        "pair_chains_iptm": None,
    }


def collected(tmp_path, molecule, roles):
    inv = esmfold2.prepare({"molecule": molecule.to_dict(), "name": "fold"}, tmp_path)
    write_cif(Path(inv.expected["structure"]))
    Path(inv.expected["confidence"]).write_text(json.dumps(sidecar(roles)))
    np.savez(
        inv.expected["confidence_arrays"],
        plddt=np.array([0.9, 0.8]),
        pae=np.array([[1.0, 5.0], [6.0, 2.0]]),
    )
    return esmfold2.collect(inv, "model")


def test_metrics_of_a_collected_draw_carry_the_reader_definition(tmp_path):
    molecule = two_proteins()
    result = collected(tmp_path, molecule, ("binder", "target"))
    reading = read_confidence(result, 0, instances=molecule, model="esmfold2-model")
    metrics = confidence_metrics_from_reading(
        reading,
        binder_role="binder",
        target_role="target",
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
    )
    assert metrics["producer"] == "esmfold2"
    assert metrics["plddt_definition"] == "native_token"
    assert metrics["binder_plddt"] == pytest.approx(90.0)
    assert metrics["target_plddt"] == pytest.approx(80.0)
    assert metrics["ipsae_forward"] == pytest.approx(1 / (1 + (5.0 / 1.0) ** 2))
    assert metrics["confidence_source"]["group_digest"] == reading.group_digest
    assert metrics["confidence_source"]["model"] == "esmfold2-model"
    assert metrics["confidence_source"]["global_iptm"] == 0.6
    assert metrics["confidence_source"]["instances"] == {"A": "binder", "B": "target"}
    # An exchanged sidecar never reaches the metrics: the reading refuses it.
    swapped = collected(tmp_path / "swap", molecule, ("target", "binder"))
    assert swapped.state == "failed"
    with pytest.raises(ValueError):
        read_confidence(swapped, 0, instances=molecule)


def test_repeated_roles_of_a_collected_draw_are_scored_by_instance(tmp_path):
    molecule = two_proteins("enzyme", "enzyme")
    reading = read_confidence(
        collected(tmp_path, molecule, ("enzyme", "enzyme")), 0, instances=molecule
    )
    metrics = confidence_metrics_from_reading(
        reading,
        binder_role="A",
        target_role="B",
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
    )
    assert metrics["binder_plddt"] == pytest.approx(90.0)
    assert metrics["target_plddt"] == pytest.approx(80.0)
    assert metrics["confidence_source"]["addressing"] == "instance"


@pytest.mark.parametrize("name", [n for n, spec in CASES.items() if spec.get("plddt", True)])
def test_measurements_keep_every_golden_scalar_and_its_type(name):
    """Each scalar of the array entry is one measurement with the same value."""
    rows = {row.name: row for row in project_confidence(new_entry(CASES[name]))}
    scalars = {key: value for key, value in GOLDEN[name].items() if key in rows}
    assert len(rows) == len(scalars) == 18
    for key, value in scalars.items():
        row = rows[key]
        if value is None:
            assert row.value is None and row.availability != "measured", key
        else:
            assert row.availability == "measured", key
            assert row.value == pytest.approx(value, rel=1e-12, abs=0), key
            assert type(row.value) is type(value), key
