import numpy as np
import pytest

from protrelay.analysis.confidence import confidence_metrics, directional_ipsae


def test_boundary_and_row_specific_normalization():
    assert directional_ipsae([[10]], 10) == (0.0, 0)
    assert directional_ipsae([[10]], 10, comparison="<=") == (1 / 101, 1)
    errors = np.full((2, 125), 1.0)
    errors[0, 3:] = 10.0
    score, n0 = directional_ipsae(errors, 10)
    d0 = 1.24 * np.cbrt(125 - 15) - 1.8
    assert score == pytest.approx(1 / (1 + (1 / d0) ** 2))
    assert n0 == 125


def test_zero_cutoff_only_selects_exact_zero_with_inclusive_comparison():
    errors = [[0.0, np.nextafter(0.0, 1.0)]]
    assert directional_ipsae(errors, 0) == (0.0, 0)
    assert directional_ipsae(errors, 0, comparison="<=") == (1.0, 1)
    assert directional_ipsae(
        errors, 0, comparison="<=", frame_policy="valid_rows", has_frame=[False]
    ) == (None, None)


@pytest.mark.parametrize("cutoff", [-1.0, np.inf, -np.inf, np.nan])
def test_invalid_cutoff(cutoff):
    with pytest.raises(ValueError, match="PAE cutoff"):
        directional_ipsae([[0.0]], cutoff)


def _measure(*, frames=None, frame_policy="ignore", plddt=(0.8, 0.4, 0.9), pae=True):
    tokens = [
        {"polymer": "protein", "role": "probe", "chain": "U", "residue": i} for i in (1, 2)
    ] + [{"polymer": "protein", "role": "site", "chain": "V", "residue": 1}]
    # Columns include partners regardless of their own frame validity.
    return confidence_metrics(
        [[0, 0, 1], [0, 0, 2], [10, 4, 0]] if pae else None,
        plddt,
        tokens,
        binder_role="probe",
        target_role="site",
        plddt_scale="0-1",
        has_frame=frames,
        frame_policy=frame_policy,
        interface_residues=[1],
    )


def test_directional_valid_rows_and_physical_units():
    result = _measure(frames=[False, True, True], frame_policy="valid_rows")
    assert result["ipsae_forward"] == pytest.approx(1 / 5)
    assert result["ipsae_reverse"] == pytest.approx(1 / 17)
    assert result["pair_pae_reverse_coverage"] == 0.5
    assert result["ipsae_n0_forward"] == result["ipsae_n0_reverse"] == 1
    assert result["binder_plddt"] == 60
    assert result["binder_interface_plddt"] == 80
    assert result["pae_units"] == "angstrom"
    assert result["ipsae_comparison"] == "<"
    assert result["ipsae_frame_policy"] == "valid_rows"
    assert _measure(frames=[False, True, True])["ipsae_forward"] == 0.5


def test_missing_values_and_invalid_mask():
    assert _measure(frame_policy="valid_rows")["ipsae_min"] is None
    score = _measure(frames=[0, 0, 1], frame_policy="valid_rows")
    assert score["ipsae_min"] is None
    assert score["ipsae_reverse"] == pytest.approx(1 / 17)
    assert score["ipsae_n0_forward"] is None
    assert _measure(plddt=None)["binder_plddt"] is None
    assert _measure(pae=False)["availability"]["ipsae"] == "unavailable"
    assert _measure(pae=False)["binder_plddt"] == 60
    with pytest.raises(ValueError, match="Frame mask"):
        _measure(frames=[2, 0, 1], frame_policy="valid_rows")
    with pytest.raises(ValueError, match="nonnegative"):
        directional_ipsae([[float("nan")]], 10)


def _tokens3():
    return [{"polymer": "protein", "role": "probe", "chain": "U", "residue": i} for i in (1, 2)] + [
        {"polymer": "protein", "role": "site", "chain": "V", "residue": 1}
    ]


def _default_scale_measure(plddt=(90.0, 80.0, 90.0), **kwargs):
    return confidence_metrics(
        None, plddt, _tokens3(), binder_role="probe", target_role="site", **kwargs
    )


def test_default_scale_is_declared_in_the_output_not_inferred():
    # An undeclared vector with a value above 1 is read as 0-100, and the reading is echoed.
    default = _default_scale_measure()
    assert default["raw_plddt_units"] == "0-100"
    assert default["plddt_units"] == "0-100"
    assert default["binder_plddt"] == pytest.approx(85.0)
    assert default["availability"]["plddt"] == "available"
    explicit = _default_scale_measure(plddt_scale="0-100")
    assert explicit == default
    declared = _measure(plddt=(0.9, 0.8, 0.9))
    assert declared["raw_plddt_units"] == "0-1"
    assert declared["binder_plddt"] == pytest.approx(85.0)


@pytest.mark.parametrize(
    "plddt",
    [(0.9, 0.8, 0.9), (0.9, 0.8, 1.0), (0.01, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.5)],
)
def test_an_undeclared_fraction_looking_vector_is_read_as_percent(plddt):
    # The default scale is "0-100" whatever the values are; the entry never infers it.
    for vector in (plddt, np.asarray(plddt)):
        omitted = _default_scale_measure(vector)
        assert omitted["raw_plddt_units"] == "0-100"
        assert omitted["plddt_units"] == "0-100"
        assert omitted["binder_plddt"] == pytest.approx(np.mean(plddt[:2]))
        assert omitted["availability"]["plddt"] == "available"
    assert _default_scale_measure(plddt) == _default_scale_measure(plddt, plddt_scale="0-100")
    # A declared scale is applied to the vector as given, on either scale.
    as_fraction = _default_scale_measure(plddt, plddt_scale="0-1")
    assert as_fraction["raw_plddt_units"] == "0-1"
    assert as_fraction["binder_plddt"] == pytest.approx(100 * np.mean(plddt[:2]))


@pytest.mark.parametrize(
    "plddt",
    [
        (0.9, 0.8, 1.0000000000000002),
        (0.9, 0.8, 1.0 + 1e-9),
        (0.9, 0.8, 1.0 + 1e-6),
        tuple(float(v) for v in np.array([0.9, 0.8, 1.0000001], dtype=np.float32)),
        tuple(np.array([0.9, 0.8, 1.0000001], dtype=np.float32)),
    ],
)
def test_a_vector_within_rounding_noise_of_one_is_read_on_the_declared_scale(plddt):
    omitted = _default_scale_measure(plddt)
    assert omitted["raw_plddt_units"] == "0-100"
    assert omitted["target_plddt"] == pytest.approx(float(plddt[2]))
    assert _default_scale_measure(np.asarray(plddt))["raw_plddt_units"] == "0-100"
    assert _default_scale_measure(plddt, plddt_scale="0-100")["raw_plddt_units"] == "0-100"
    # Declaring fractions rejects a value above 1.
    with pytest.raises(ValueError, match="outside the declared scale"):
        _default_scale_measure(plddt, plddt_scale="0-1")


@pytest.mark.parametrize("plddt", [(0.9, -0.1, 0.9), (-0.5, 0.5, 0.5), (0.9, 0.8, -1e-3)])
def test_an_undeclared_vector_with_a_negative_value_fits_neither_scale(plddt):
    # A negative value is outside both scales, declared or not.
    with pytest.raises(ValueError, match="outside the declared scale"):
        _default_scale_measure(plddt)
    for scale in ("0-1", "0-100"):
        with pytest.raises(ValueError, match="outside the declared scale"):
            _default_scale_measure(plddt, plddt_scale=scale)


@pytest.mark.parametrize("above", [1.0 + 2e-6, 1.001, 1.5, 2.0])
def test_an_undeclared_vector_clearly_above_one_is_read_as_percent(above):
    plddt = (0.5, 0.5, above)
    result = _default_scale_measure(plddt)
    assert result["raw_plddt_units"] == "0-100"
    assert result["binder_plddt"] == pytest.approx(0.5)
    assert result["target_plddt"] == pytest.approx(above)
    assert result["availability"]["plddt"] == "available"


def test_a_fraction_vector_with_one_value_above_one_is_percent_unless_declared():
    # The default is "0-100" for every vector, so a caller who holds fractions declares "0-1".
    plddt = (0.5, 0.5, 1.5)
    assert _default_scale_measure(plddt)["raw_plddt_units"] == "0-100"
    with pytest.raises(ValueError, match="outside the declared scale"):
        _default_scale_measure(plddt, plddt_scale="0-1")


@pytest.mark.parametrize("plddt", [(0.0, 0.0, 0.0), (1.5, 0.2, 0.3), (0.0, 0.0, 30.0)])
def test_an_undeclared_vector_is_measured_as_percent(plddt):
    result = _default_scale_measure(plddt)
    assert result["raw_plddt_units"] == "0-100"
    assert result["binder_plddt"] == pytest.approx(np.mean(plddt[:2]))


def test_the_default_scale_judges_the_protein_tokens_only():
    tokens = _tokens3() + [{"polymer": "ligand", "role": "x", "chain": "W", "residue": 1}]
    result = confidence_metrics(
        None, (90.0, 80.0, 90.0, 5000.0), tokens, binder_role="probe", target_role="site"
    )
    assert result["binder_plddt"] == pytest.approx(85.0)
    # A protein value outside the default scale is refused; a ligand value is not looked at.
    with pytest.raises(ValueError, match="outside the declared scale"):
        confidence_metrics(
            None, (90.0, 80.0, 190.0, 0.5), tokens, binder_role="probe", target_role="site"
        )


def test_the_default_scale_needs_no_vector_and_rejects_an_unknown_name():
    tokens = _tokens3() + [{"polymer": "ligand", "role": "x", "chain": "W", "residue": 1}]
    assert confidence_metrics(
        None, (90.0, 80.0, 90.0, 0.5), tokens, binder_role="probe", target_role="site"
    )["binder_plddt"] == pytest.approx(85.0)
    absent = confidence_metrics(None, None, tokens, binder_role="probe", target_role="site")
    assert absent["raw_plddt_units"] == "0-100"
    assert absent["availability"]["plddt"] == "unavailable"
    with pytest.raises(ValueError, match="scale"):
        _default_scale_measure(plddt_scale="1")
    # unknown is still a declaration and reports no measurement, whatever the values.
    assert _default_scale_measure((0.5, 0.5, 0.5), plddt_scale="unknown")["binder_plddt"] is None


def test_unknown_scale_is_labeled_and_never_guessed():
    tokens = [
        {"polymer": "protein", "role": "probe", "chain": "U", "residue": 1},
        {"polymer": "protein", "role": "site", "chain": "V", "residue": 1},
    ]
    result = confidence_metrics(
        [[0.0, 1.0], [2.0, 0.0]],
        (0.9, 0.5),
        tokens,
        binder_role="probe",
        target_role="site",
        plddt_scale="unknown",
        interface_residues=[1],
    )
    assert result["raw_plddt_units"] == "unknown"
    assert result["plddt_units"] is None
    for key in (
        "binder_plddt",
        "target_plddt",
        "binder_interface_plddt",
        "binder_low_confidence_fraction",
    ):
        assert result[key] is None
    assert result["availability"]["plddt"] == "unknown_scale"
    assert result["availability"]["interface_plddt"] == "unavailable"
    assert result["availability"]["pae"] == "available"
    assert result["ipsae_forward"] is not None
    with pytest.raises(ValueError, match="confidence axes"):
        confidence_metrics(
            None, (0.9,), tokens, binder_role="probe", target_role="site", plddt_scale="unknown"
        )
    with pytest.raises(ValueError, match="scale"):
        confidence_metrics(
            None, (0.9, 0.5), tokens, binder_role="probe", target_role="site", plddt_scale="1"
        )
