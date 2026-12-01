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
        {"polymer": "protein", "role": "probe", "chain": "U", "residue": i}
        for i in (1, 2)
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
