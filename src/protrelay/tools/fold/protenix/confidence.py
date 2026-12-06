"""Read Protenix confidence and validate its summary fields."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .._confidence import PairwiseNativeConfidence, _json
from .._protenix_confidence import CHAIN_PAIR_PAE, decode_confidence

# The chain-pair reader checks PAE. Missing global scores are read as unavailable.
_CHECKED_ELSEWHERE = {*CHAIN_PAIR_PAE, "iptm", "ptm"}


def _require_values(value: Any, where: str) -> None:
    if value is None:
        raise ValueError(f"Protenix summary holds no value for {where}")
    if isinstance(value, dict):
        for key, item in value.items():
            _require_values(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_values(item, f"{where}[{index}]")


def read_protenix_confidence(
    structure: Path,
    full_path: Path,
    summary_path: Path,
    roles: Mapping[str, str],
) -> PairwiseNativeConfidence:
    """Read full Protenix atom confidence using its explicit atom/token/asym arrays.

    The original full prediction CIF is required (not *_wounresol.cif). Dense
    summary chain indices follow sorted unique token_asym_id, exactly as upstream.
    The chain-pair PAE of chains without a frame is None. Apart from it and the global
    iptm and ptm, a summary with a missing value is refused.
    """
    reading = decode_confidence(structure, _json(full_path), summary_path, roles)
    for key, value in reading.summary.items():
        if key not in _CHECKED_ELSEWHERE:
            _require_values(value, key)
    return reading
