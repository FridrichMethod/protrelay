"""Directional residue-normalized ipSAE and confidence on explicit protein token axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

PLDDT_SCALES = ("0-1", "0-100", "unknown")
# An undeclared vector whose largest protein value does not exceed this fits both scales.
_FRACTION_CEILING = 1.0 + 1e-6


def _selection(cutoff, comparison, frame_policy):
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("PAE cutoff must be finite and nonnegative")
    if comparison not in ("<", "<=") or frame_policy not in ("ignore", "valid_rows"):
        raise ValueError("Unknown PAE comparison or aligned-row frame policy")


def _frames(has_frame, size):
    if has_frame is None:
        return None
    values = np.asarray(has_frame)
    if (
        values.shape != (size,)
        or values.dtype.kind not in "biu"
        or not np.isin(values, (0, 1)).all()
    ):
        raise ValueError("Frame mask must have one boolean or 0/1 integer per token")
    return values.astype(bool)


def _direction(pae, cutoff, comparison):
    selected = pae < cutoff if comparison == "<" else pae <= cutoff
    counts = selected.sum(axis=1)
    d0 = np.maximum(1.0, 1.24 * (np.maximum(26, counts) - 15) ** (1.0 / 3.0) - 1.8)
    kernel = 1.0 / (1.0 + (pae / d0[:, None]) ** 2)
    scores = np.divide(
        (kernel * selected).sum(axis=1),
        counts,
        out=np.zeros(len(pae), dtype=float),
        where=counts > 0,
    )
    best = int(scores.argmax())
    return float(scores[best]), int(counts[best]), float(selected.mean())


def directional_ipsae(
    pae, cutoff, *, comparison="<", frame_policy="ignore", has_frame=None
):
    """Score one rectangular PAE block. Rows supply frames and columns supply partners."""
    _selection(cutoff, comparison, frame_policy)
    if pae is None:
        return None, None
    errors = np.asarray(pae, dtype=float)
    if errors.ndim != 2 or min(errors.shape) == 0:
        raise ValueError("Directional PAE must be nonempty and two-dimensional")
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("Pair PAE must contain finite nonnegative errors")
    if frame_policy == "valid_rows":
        frames = _frames(has_frame, len(errors))
        if frames is None or not frames.any():
            return None, None
        errors = errors[frames]
    score, n0, _ = _direction(errors, cutoff, comparison)
    return score, n0


def _plddt_availability(plddt, plddt_scale):
    if plddt is None:
        return "unavailable"
    return "unknown_scale" if plddt_scale == "unknown" else "available"


def _pair_metrics(pae, direction, rows, columns, cutoff, comparison, frames):
    block = None if pae is None else pae[np.ix_(rows, columns)]
    if block is not None:
        if not np.isfinite(block).all() or np.any(block < 0):
            raise ValueError("Pair PAE must contain finite nonnegative errors")
        block = block[frames[rows]] if frames is not None else block[:0]
    score = n0 = coverage = mean = p50 = p95 = None
    if block is not None and block.size:
        score, n0, coverage = _direction(block, cutoff, comparison)
        mean = float(block.mean())
        p50, p95 = map(float, np.quantile(block, [0.5, 0.95]))
    return {
        f"ipsae_{direction}": score,
        f"ipsae_n0_{direction}": n0,
        f"pair_pae_{direction}_A": mean,
        f"pair_pae_{direction}_p50_A": p50,
        f"pair_pae_{direction}_p95_A": p95,
        f"pair_pae_{direction}_coverage": coverage,
    }


def confidence_metrics(
    pae,
    plddt,
    tokens: Sequence[Mapping],
    *,
    binder_role: str,
    target_role: str,
    plddt_scale: str | None = None,
    pae_cutoff: float = 10.0,
    low_confidence_threshold: float = 70.0,
    interface_residues=None,
    comparison: str = "<",
    frame_policy: str = "ignore",
    has_frame=None,
):
    """Measure two directed protein interfaces on a residue-level native token map.

    The first role supplies the optional interface residue mask. Rows give alignment
    frames. Both directed PAE means, quantiles and coverage use the selected rows.
    pLDDT and PAE can be supplied independently. `plddt_scale` declares the units
    of `plddt`: "0-1", "0-100", or "unknown", which reports no pLDDT measurement.
    Left undeclared, a vector with a protein value above 1 + 1e-6 or with only zeros
    is read as "0-100", and a vector whose largest protein value lies in (0, 1 + 1e-6]
    is refused because it fits both scales; the tolerance keeps fractions whose
    arithmetic overshoots 1 by rounding from being read as percent. The test is on
    the largest value alone, so a caller holding fractions that may exceed the
    tolerance must declare "0-1".
    """
    # A token stream and a residue selection are read once here; the computation and the
    # selection recorded by the callers then see the same values.
    tokens = list(tokens)
    if interface_residues is not None:
        interface_residues = tuple(interface_residues)
    _selection(pae_cutoff, comparison, frame_policy)
    if (
        plddt_scale is not None and plddt_scale not in PLDDT_SCALES
    ) or not 0 <= low_confidence_threshold <= 100:
        raise ValueError("Invalid confidence scale or low-confidence threshold")
    proteins = np.asarray([t.get("polymer") == "protein" for t in tokens], dtype=bool)
    identities = [
        (t.get("chain", t.get("role")), t.get("residue"))
        for t, protein in zip(tokens, proteins, strict=True)
        if protein
    ]
    if any(None in key for key in identities) or len(identities) != len(
        set(identities)
    ):
        raise ValueError("Protein tokens require unique chain and residue identifiers")
    roles = np.asarray([t.get("role") for t in tokens])
    first, second = proteins & (roles == binder_role), proteins & (roles == target_role)
    if binder_role == target_role or not first.any() or not second.any():
        raise ValueError("Expected two distinct nonempty protein roles")
    size = len(tokens)
    interface = np.zeros(size, dtype=bool)
    if interface_residues is not None:
        selected = {str(r) for r in interface_residues}
        # A residue ID selection is always scoped to a single chain instance.
        chains = {
            t.get("chain", binder_role)
            for t, keep in zip(tokens, first, strict=True)
            if keep
        }
        if len(chains) != 1:
            raise ValueError(
                "An interface residue selection requires a single chain instance"
            )
        available = {
            str(t["residue"]) for t, keep in zip(tokens, first, strict=True) if keep
        }
        if selected - available:
            raise ValueError("Interface selection refers to an absent protein residue")
        interface = first & np.asarray(
            [str(t.get("residue")) in selected for t in tokens]
        )
    binder_mean = target_mean = low_fraction = interface_mean = None
    declared = plddt_scale
    plddt_scale = declared or "0-100"
    if plddt is not None:
        values = np.asarray(plddt, dtype=float)
        if values.shape != (size,) or not np.isfinite(values[proteins]).all():
            raise ValueError("Invalid protein confidence or confidence axes")
        protein_values = values[proteins]
        if (
            declared is None
            and protein_values.min() >= 0
            and 0 < protein_values.max() <= _FRACTION_CEILING
        ):
            raise ValueError(
                "Protein confidence lies in (0, 1] and fits both scales; declare "
                "plddt_scale='0-1' (fractions) or plddt_scale='0-100' (percent)"
            )
        # An undeclared vector that passed the check above was read as 0-100: it has a
        # protein value clearly above 1 or holds only zeros. "unknown" reports no pLDDT.
        if plddt_scale != "unknown":
            maximum = 1.0 if plddt_scale == "0-1" else 100.0
            if np.any((values[proteins] < 0) | (values[proteins] > maximum)):
                raise ValueError("Protein confidence outside the declared scale")
            scaled = values * (100.0 / maximum)
            binder_mean, target_mean = (
                float(scaled[first].mean()),
                float(scaled[second].mean()),
            )
            low_fraction = float((scaled[first] < low_confidence_threshold).mean())
            if interface.any():
                interface_mean = float(scaled[interface].mean())
    errors = None if pae is None else np.asarray(pae, dtype=float)
    if errors is not None and errors.shape != (size, size):
        raise ValueError("PAE dimensions do not match the token map")
    frames = (
        np.ones(size, dtype=bool)
        if frame_policy == "ignore"
        else _frames(has_frame, size)
    )
    pair = _pair_metrics(
        errors, "forward", first, second, pae_cutoff, comparison, frames
    )
    pair.update(
        _pair_metrics(errors, "reverse", second, first, pae_cutoff, comparison, frames)
    )
    scores = (pair["ipsae_forward"], pair["ipsae_reverse"])
    return {
        **pair,
        "ipsae_min": min(scores) if None not in scores else None,
        "binder_role": binder_role,
        "target_role": target_role,
        "pair_scope": {"first_role": binder_role, "second_role": target_role},
        "binder_token_indices": np.flatnonzero(first).tolist(),
        "target_token_indices": np.flatnonzero(second).tolist(),
        "binder_plddt": binder_mean,
        "target_plddt": target_mean,
        "binder_interface_plddt": interface_mean,
        "binder_interface_residue_count": int(interface.sum())
        if interface_residues is not None
        else None,
        "binder_low_confidence_fraction": low_fraction,
        "binder_low_confidence_threshold": low_confidence_threshold,
        "raw_plddt_units": plddt_scale,
        "plddt_units": None if plddt_scale == "unknown" else "0-100",
        "pae_units": "angstrom",
        "ipsae_formula": "dunbrack-d0res-min-v1",
        "ipsae_pae_cutoff_A": pae_cutoff,
        "ipsae_comparison": comparison,
        "ipsae_frame_policy": frame_policy,
        "availability": {
            "plddt": _plddt_availability(plddt, plddt_scale),
            "interface_plddt": "available"
            if interface_mean is not None
            else "unavailable",
            "pae": "available" if errors is not None else "unavailable",
            "ipsae": "available" if None not in scores else "unavailable",
        },
    }


EVALUATOR = "protrelay-confidence-metrics-v1"
VERIFIED = "draw-files-verified"
UNVERIFIED = "no content-verification evidence"
_SOURCE_FIELDS = (
    "producer",
    "variant",
    "model",
    "revision",
    "layout",
    "plddt_definition",
    "plddt_scale",
    "pae_unit",
    "pae_availability",
    "pair_iptm_availability",
    "frame_availability",
    "global_iptm",
    "global_iptm_availability",
    "global_ptm",
    "global_ptm_availability",
    "draw",
    "native_rank",
    "result_state",
    "group_digest",
    "addressing",
)


def _reading_instances(reading, supplied):
    """Return the instance map and addressing of a reading, or of a trusted caller map."""
    declared = dict(reading.instances)
    if supplied is not None:
        supplied = dict(supplied)
        if declared and declared != supplied:
            raise ValueError("The supplied instance map differs from the reading")
        declared = supplied
    if not declared:
        raise ValueError(
            "The confidence reading carries no instance map; obtain it from read_confidence "
            "or supply the trusted instance map"
        )
    unique = len(set(declared.values())) == len(declared)
    if reading.addressing in ("role", "instance") and (reading.addressing == "role") != unique:
        raise ValueError("Reading addressing contradicts its instance map")
    return declared, "role" if unique else "instance"


def _reading_labels(tokens, instances, addressing):
    """Return the token labels after checking every token against the instance map."""
    by_role = addressing == "role"
    for token in tokens:
        instance = token.get("chain")
        label = instances.get(instance) if by_role else instance
        if instance not in instances or token.get("role") != label:
            raise ValueError(f"Token on chain {instance!r} is not mapped to its instance")
    return set(instances.values()) if by_role else set(instances)


def _reading_arrays(reading):
    native = reading.native
    if reading.pae_availability == "present":
        if native.pae is None or reading.pae_unit != "angstrom":
            raise ValueError("Reading declares PAE present without PAE in angstrom")
    elif native.pae is not None:
        raise ValueError("Reading holds PAE that its availability does not declare")
    if (native.has_frame is not None) != (reading.frame_availability == "present"):
        raise ValueError("Reading frame mask differs from its declared frame availability")
    return native.pae, native.has_frame


def confidence_metrics_from_reading(
    reading,
    *,
    binder_role: str,
    target_role: str,
    pae_cutoff: float,
    low_confidence_threshold: float,
    interface_residues=None,
    comparison: str = "<",
    frame_policy: str = "ignore",
    instances: Mapping[str, str] | None = None,
):
    """Measure two directed protein interfaces of a `ConfidenceReading`.

    `reading` comes from `protrelay.tools.fold.read_confidence`. The token map, PAE,
    pLDDT, frame mask and pLDDT scale are those of the reading, so a scale is never
    assumed: an unknown scale reports no pLDDT measurement. `binder_role` and
    `target_role` are token labels: roles when `reading.addressing` is "role",
    instance IDs when it is "instance". Every token must map to its declared
    instance, otherwise the reading is refused. A missing PAE gives an unavailable
    ipSAE; a missing frame mask follows `frame_policy`. The thresholds are required
    because the consumer owns them. A reading from `describe_confidence` has no instance
    map; the caller can supply the trusted `{instance_id: role}` map as `instances`,
    which must agree with every token and with the map of a reading that has one. Such
    a reading has no draw or digest evidence, and the result says so. Every key of
    `confidence_metrics` keeps its meaning and value. The envelope adds the evaluator,
    parameters, input digest, producer, pLDDT definition and the full evidence of the
    reading under `confidence_source`.
    """
    missing = [n for n in ("native", "instances", *_SOURCE_FIELDS) if not hasattr(reading, n)]
    if missing:
        raise TypeError(f"Expected a ConfidenceReading; missing {missing}")
    if interface_residues is not None:
        # One pass: the measured selection and the recorded selection are the same tuple.
        interface_residues = tuple(interface_residues)
    tokens = list(reading.native.tokens)
    declared, addressing = _reading_instances(reading, instances)
    labels = _reading_labels(tokens, declared, addressing)
    for role in (binder_role, target_role):
        if role not in labels:
            raise ValueError(
                f"Unknown {addressing} {role!r}; the reading addresses {sorted(labels)}"
            )
    pae, has_frame = _reading_arrays(reading)
    if reading.plddt_scale not in PLDDT_SCALES:
        raise ValueError(f"Reading declares an invalid pLDDT scale {reading.plddt_scale!r}")
    result = confidence_metrics(
        pae,
        reading.native.plddt,
        tokens,
        binder_role=binder_role,
        target_role=target_role,
        plddt_scale=reading.plddt_scale,
        pae_cutoff=pae_cutoff,
        low_confidence_threshold=low_confidence_threshold,
        interface_residues=interface_residues,
        comparison=comparison,
        frame_policy=frame_policy,
        has_frame=has_frame,
    )
    result.update(
        {
            "evaluator": EVALUATOR,
            "producer": reading.producer,
            "plddt_definition": reading.plddt_definition,
            "parameters": {
                "binder_role": binder_role,
                "target_role": target_role,
                "pae_cutoff_A": pae_cutoff,
                "low_confidence_threshold": low_confidence_threshold,
                "comparison": comparison,
                "frame_policy": frame_policy,
                "interface_residues": None
                if interface_residues is None
                else [str(r) for r in interface_residues],
                "ipsae_formula": result["ipsae_formula"],
            },
            "inputs": {"confidence_group_digest": reading.group_digest},
            "confidence_source": {
                **{name: getattr(reading, name) for name in _SOURCE_FIELDS},
                "model_basis": getattr(reading, "model_basis", "unknown"),
                "revision_basis": getattr(reading, "revision_basis", "unknown"),
                "addressing": addressing,
                "instances": declared,
                "content_verification": VERIFIED
                if reading.group_digest is not None
                else UNVERIFIED,
            },
        }
    )
    return result
