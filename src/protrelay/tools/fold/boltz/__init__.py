"""Boltz-2 input documents, native rank readback, and per-draw confidence."""

import csv
import json
from pathlib import Path

from protrelay.tools.msa.colabfold import validate_a3m

from protrelay.contracts import ToolResult

from .. import _request
from .._pairing import boltz_msa_file, paired_rows


# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})


def _alignment(source, query):
    path = Path(source).resolve(strict=True)
    if path.suffix.lower() == ".csv":
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if (
            not rows
            or rows[0].get("sequence") != query
            or not all("key" in r for r in rows)
        ):
            raise ValueError(
                "Boltz CSV must start with the exact protein query and contain pair keys"
            )
    else:
        validate_a3m(path.read_text(), query)
    return str(path)


def prepare(spec, workdir):
    mol = _request.system(spec)
    name, _ = _request.name_and_seed(spec)
    settings = _request.options(
        spec,
        {
            "samples_per_seed": 1,
            "dtype": "bf16",
            "use_kernels": False,
            "num_cycles": 3,
            "num_steps": 200,
            "use_potentials": True,
            "max_parallel_samples": None,
        },
    )
    limit = settings["max_parallel_samples"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_parallel_samples must be a positive integer")
    sequences = []
    msa = _request.features(spec, mol, "msa")
    pairs = paired_rows(msa, mol)
    for index, c in enumerate(mol.components):
        if c.kind == "protein":
            sources = msa.get(c.instance_id, {})
            if not sources:
                loc = "empty"
            elif set(sources) == {"native"}:
                loc = _alignment(sources["native"], c.value)
            elif sources.keys() <= {"paired", "unpaired"}:
                loc = boltz_msa_file(
                    Path(workdir) / f"msa-{index}.csv",
                    c.value,
                    sources.get("unpaired"),
                    pairs.get(c.instance_id, []),
                )
            else:
                raise ValueError("Supply a keyed per-chain A3M or one native Boltz CSV")
            sequences.append(
                {"protein": {"id": c.instance_id, "sequence": c.value, "msa": loc}}
            )
        else:
            # Boltz groups ligands by str(value) before checking the encoding.
            # A singleton CCD list keeps mixed-encoding entities distinct.
            value = c.value
            if c.encoding == "ccd" and any(
                other.encoding == "smiles" and other.value == value for other in mol.components
            ):
                value = [value]
            sequences.append({"ligand": {"id": c.instance_id, c.encoding: value}})
    native = {"version": 1, "sequences": sequences}
    if spec.get("boltz_templates"):
        templates = []
        for supplied in spec["boltz_templates"]:
            item = dict(supplied)
            for key in ("cif", "pdb"):
                if key in item:
                    item[key] = str(Path(item[key]).resolve(strict=True))
            templates.append(item)
        native["templates"] = templates
    if spec.get("constraints"):
        native["constraints"] = spec["constraints"]
    if "native" in spec:
        if any(spec["native"].get(k) != v for k, v in native.items()):
            raise ValueError(
                "Boltz native request differs from supplied molecular inputs"
            )
        native = spec["native"]
    count = settings["samples_per_seed"]
    root = (
        Path(workdir).resolve()
        / "native"
        / f"boltz_results_{name}"
        / "predictions"
        / name
    )
    expected = {}
    for i in range(count):
        prefix = "" if count == 1 else f"draw_{i}_"
        base = f"{name}_model_{i}"
        expected[prefix + "structure"] = root / f"{base}.cif"
        for key, ext in (("confidence", "json"), ("plddt", "npz"), ("pae", "npz")):
            expected[prefix + key] = root / f"{key}_{base}.{ext}"
    return _request.build(
        "boltz",
        __file__,
        spec,
        workdir,
        native,
        expected,
        settings,
        suffix="yaml",
        model="boltz2_conf",
    )


def _native_chain_map(components):
    """Boltz assigns asym IDs after grouping copies of each molecular entity."""
    groups = {}
    for c in components:
        key = (c["kind"], c.get("encoding"), c["value"])
        groups.setdefault(key, []).append(c["instance_id"])
    ordered = [chain for copies in groups.values() for chain in copies]
    return {str(i): chain for i, chain in enumerate(ordered)}


# Draw-local artifact roles that read_draw consumes.
CONFIDENCE_ROLES = ("structure", "plddt", "pae", "confidence")


def read_draw(files, roles, components):
    """Read one draw's native files with the chain map derived from the molecule."""
    from .confidence import read_boltz_confidence

    return read_boltz_confidence(
        files["structure"],
        files["plddt"],
        files["pae"],
        files["confidence"],
        roles,
        confidence_chain_map=_native_chain_map(components),
    )


def collect(invocation, member_id):
    settings = invocation.settings
    count = settings["settings"]["samples_per_seed"]
    mapping = Path(invocation.cwd) / "native" / "draw-ranks.json"
    ranks = [0]
    if count > 1 or mapping.exists():
        if not mapping.exists():
            return ToolResult(
                member_id,
                "boltz",
                "missing",
                metadata={"reason": "missing native rank mapping"},
            )
        data = json.loads(mapping.read_text())
        ranks = data["draw_to_rank"]
        if (
            data["record_id"] != settings["name"]
            or data["seed"] != settings["seed"]
            or data["samples_per_seed"] != count
            or any(type(i) is not int for i in ranks)
            or sorted(ranks) != list(range(count))
        ):
            raise ValueError("Native Boltz rank mapping differs from the request")
    return _request.collect_draws(
        invocation,
        member_id,
        lambda p, r: read_draw(p, r, settings["molecule"]["components"]),
        ranks,
    )


def __getattr__(name):
    # The native readers need numpy and gemmi; importing the adapter must not.
    if name == "read_boltz_confidence":
        from .confidence import read_boltz_confidence

        return read_boltz_confidence
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
