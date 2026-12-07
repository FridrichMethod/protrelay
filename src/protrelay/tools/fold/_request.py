"""Prepare one molecular system and publish native draw files."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from protrelay.contracts import Artifact, Molecule, NativeInvocation, ToolResult, file_digest
from protrelay.contracts.roles import Declaration, UNSET
from protrelay.tools._precision import DTYPES

from . import _smiles

_NATIVE_RANK_STEM = re.compile(r"_model_(\d+)$")


def system(spec):
    value = spec["molecule"]
    return value if isinstance(value, Molecule) else Molecule.from_dict(value)


def options(spec, declaration: Declaration, **computed_defaults):
    """Apply the same setting paths and defaults as preflight."""
    declaration.validate_spec(spec)
    defaults = {
        field.name: computed_defaults[field.name] if field.default is UNSET else field.default
        for field in declaration.settings
        if f"settings.{field.name}" in field.spec
    }
    supplied = spec.get("settings", {})
    if not isinstance(supplied, dict):
        raise ValueError("Fold settings must be an object")
    settings = {**defaults, **supplied}
    unknown = settings.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unsupported folding settings: {sorted(unknown)}")
    for key, default in defaults.items():
        value = settings[key]
        if type(default) is int and (type(value) is not int or value <= 0):
            raise ValueError(f"{key} must be a positive integer")
        if type(default) is bool and key != "use_kernels" and type(value) is not bool:
            raise ValueError(f"{key} must be boolean")
    if settings.get("dtype", "bf16") not in DTYPES:
        raise ValueError("dtype must be fp32 or bf16")
    if type(settings["use_kernels"]) is not bool and settings["use_kernels"] != "auto":
        raise ValueError("use_kernels must be boolean or auto")
    return settings


def name_and_seed(spec):
    name, seed = spec.get("name", "input"), spec.get("seed", 0)
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", name
    ):
        raise ValueError(
            "Use a single safe filename component for the fold request name"
        )
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return name, seed


def features(spec, mol, field):
    supplied = spec.get(field, {})
    proteins = {c.instance_id for c in mol.components if c.kind == "protein"}
    if not isinstance(supplied, dict) or not supplied.keys() <= proteins:
        raise ValueError(f"{field} must name supplied protein instances")
    return supplied


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != data:
        raise ValueError(f"Different native input already exists at {path}")
    path.write_text(data)


def build(
    tool,
    module,
    spec,
    workdir,
    native,
    expected,
    settings,
    *,
    suffix="json",
    model=None,
):
    mol = system(spec)
    ligands = _smiles.source_ligands(mol, tool)
    name, seed = name_and_seed(spec)
    workdir = Path(workdir).resolve()
    path = workdir / f"{name}.{suffix}"
    # JSON is also a YAML 1.2 document, including on Boltz's .yaml entry point.
    write_json(path, native)
    req = {
        "input": str(path),
        "out": str(workdir / "native"),
        "seed": seed,
        "backend": tool,
        "model": model if isinstance(model, dict) else {"name": model or tool},
        "settings": settings,
        "use_kernels": settings["use_kernels"],
    }
    if spec.get("runtime"):
        req["runtime"] = dict(spec["runtime"])
    if "guided" in settings:
        req["guided"] = settings["guided"]
    compatible = {
        k: v
        for k, v in settings.items()
        if k not in {"samples_per_seed", "max_parallel_samples"}
    }
    compatibility = {"model": req["model"], "backend": tool, **compatible}
    return NativeInvocation(
        tool,
        (),
        str(workdir),
        {k: str(v) for k, v in expected.items()},
        {
            "name": name,
            "seed": seed,
            "molecule": mol.to_dict(),
            **({"smiles_inputs": ligands, "input_sha256": file_digest(path)} if ligands else {}),
            "settings": settings,
            # Every declared setting as prepare applied it, and the model name and revision.
            "requested": {**settings, "seed": seed},
            "model": {k: v for k, v in req["model"].items() if k in ("name", "source_sha")},
            "resident": {
                "module": str(Path(module).resolve().with_name("resident.py")),
                "engine": "torch",
                "compatibility": compatibility,
                "request": req,
            },
        },
    )


def reader_roles(molecule):
    """Map the keys that readers label tokens with to molecular instance IDs.

    Unique roles address their instance. Repeated roles are ambiguous, so every
    instance is addressed by its own instance ID.
    """
    counts = Counter(c.role for c in molecule.components)
    if max(counts.values()) == 1:
        return {c.role: c.instance_id for c in molecule.components}
    return {c.instance_id: c.instance_id for c in molecule.components}


def validate_instances(tokens, molecule):
    import gemmi

    by_chain = {}
    for token in tokens:
        by_chain.setdefault(token["chain"], []).append(token)
    if set(by_chain) != {c.instance_id for c in molecule.components}:
        raise ValueError("Native and requested chain instances differ")
    key_of = {instance: key for key, instance in reader_roles(molecule).items()}
    for component in molecule.components:
        records = by_chain[component.instance_id]
        accepted = {key_of[component.instance_id], component.role}
        if any("role" in r and r["role"] not in accepted for r in records):
            raise ValueError(
                f"Native role label differs from the requested role on {component.instance_id}"
            )
        names = [r.get("resname", r.get("ccd")) for r in records]
        if component.kind == "protein":
            value = "".join(
                gemmi.find_tabulated_residue(n).one_letter_code for n in names
            )
            if (
                any(r["polymer"] != "protein" for r in records)
                or value != component.value
            ):
                raise ValueError(
                    f"Native protein sequence differs on {component.instance_id}"
                )
        elif (component.encoding == "ccd" and set(names) != {component.value}) or any(
            r["polymer"] == "protein" for r in records
        ):
            raise ValueError(
                f"Native ligand identity differs on {component.instance_id}"
            )


def collect_draws(inv, member_id, reader, ordered=None):
    settings = inv.settings
    requested = settings["requested"]
    count = requested["samples_per_seed"]
    mol = system(settings)
    roles = reader_roles(mol)
    files = []
    draws = []
    for ordinal, rank in enumerate(ordered if ordered is not None else range(count)):
        prefix = "" if count == 1 else f"draw_{rank}_"
        paths = {
            k.removeprefix(prefix): Path(v)
            for k, v in inv.expected.items()
            if k.startswith(prefix)
        }
        present = {k: v for k, v in paths.items() if v.is_file() and v.stat().st_size}
        absent = sorted(paths.keys() - present.keys())
        row = {
            "ordinal": ordinal,
            "state": "missing" if absent else "complete",
            "missing": absent,
        }
        if ordered is not None:
            row["native_rank"] = rank
        if inv.tool.startswith("esmfold2"):
            marker = paths["structure"].with_name("invalid.json")
            if marker.is_file():
                present["native_invalid"] = marker
                raw = marker.with_name("invalid-confidence.npz")
                if raw.is_file():
                    present["native_invalid_confidence"] = raw
                row.update(state="failed", error="Native ESMFold2 invalid confidence")
        if not absent:
            try:
                data = reader(present, roles)
                validate_instances(data.tokens, mol)
                if settings.get("smiles_inputs"):
                    native_input = settings["resident"]["request"]["input"]
                    if file_digest(Path(native_input)) != settings["input_sha256"]:
                        raise ValueError("Prepared native SMILES input changed")
                    row["smiles_atom_maps"] = _smiles.map_tokens(
                        settings["smiles_inputs"], data, inv.tool
                    )
                row["schema"] = data.schema
                row["has_pae"] = data.pae is not None
            except (
                OSError,
                KeyError,
                TypeError,
                IndexError,
                RuntimeError,
                ValueError,
            ) as exc:
                row.update(state="failed", error=str(exc))
        out_prefix = "" if count == 1 else f"draw_{ordinal}_"
        files.extend(Artifact.from_path(out_prefix + k, v) for k, v in present.items())
        draws.append(row)
    state = "complete"
    for other in ("missing", "failed"):
        if any(draw["state"] == other for draw in draws):
            state = other
    return ToolResult(
        member_id,
        inv.tool,
        state,
        tuple(files),
        {
            "molecule": settings["molecule"],
            "seed": requested["seed"],
            "settings": dict(requested),
            "draws": draws,
        },
    )


def draw_group(result, ordinal):
    """Validate one collected draw and return its record and draw-local artifacts.

    Output artifacts are keyed by draw ordinal. Native rank (Boltz) is metadata only; a file
    name that carries a rank (`<name>_model_<rank>`) must agree with it.
    Every file of the draw is re-hashed, so a changed, missing or substituted member
    of the group is an error rather than a partial reading.
    """
    if type(ordinal) is not int:
        raise ValueError("Draw ordinal must be an integer")
    if result.state == "rejected":
        raise ValueError(f"Cannot read confidence from a rejected {result.tool} result")
    draws = result.metadata.get("draws")
    if not isinstance(draws, list) or not draws:
        reason = result.metadata.get("reason", "no draw records")
        raise ValueError(f"{result.tool} result is {result.state}: {reason}")
    if not 0 <= ordinal < len(draws):
        raise ValueError(f"Draw ordinal {ordinal} is outside the {len(draws)} collected draws")
    declared = result.metadata.get("settings", {}).get("samples_per_seed", len(draws))
    if declared != len(draws):
        raise ValueError("Collected draws differ from the declared draw count")
    row = draws[ordinal]
    if row.get("ordinal") != ordinal:
        raise ValueError(f"Draw record {ordinal} carries ordinal {row.get('ordinal')!r}")
    if row.get("state") != "complete":
        detail = row.get("error") or ", ".join(row.get("missing", ())) or "no detail"
        raise ValueError(f"Draw {ordinal} is {row.get('state')}: {detail}")
    ranks = [d.get("native_rank") for d in draws]
    if any(rank is not None for rank in ranks) and (
        any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(range(len(draws)))
    ):
        raise ValueError("Native draw ranks are not a permutation of the draw ordinals")
    prefix = "" if len(draws) == 1 else f"draw_{ordinal}_"
    group, digests = {}, {}
    for artifact in result.artifacts:
        if not artifact.role.startswith(prefix):
            continue
        role = artifact.role.removeprefix(prefix)
        if role in group:
            raise ValueError(f"Draw {ordinal} lists artifact role {role} twice")
        try:
            group[role] = artifact.verify()
        except OSError as exc:
            raise ValueError(f"Draw {ordinal} artifact {role} cannot be read: {exc}") from exc
        digests[role] = artifact.sha256
    rank = row.get("native_rank")
    if rank is not None and result.tool == "boltz":
        if "structure" not in group:
            raise ValueError(f"Draw {ordinal} files do not belong to native rank {rank}")
        # The draw record and the artifact roles identify the draw and its rank. Transport
        # renames files to <sha256><suffix>; a name that still carries a rank must agree.
        for path in group.values():
            carried = _NATIVE_RANK_STEM.search(path.stem)
            if carried is not None and int(carried.group(1)) != rank:
                raise ValueError(f"Draw {ordinal} files do not belong to native rank {rank}")
    return row, group, digests


def prediction_paths(name, seed, count, workdir):
    root = Path(workdir).resolve() / "native" / name / f"seed_{seed}" / "predictions"
    results = {}
    for i in range(count):
        prefix = "" if count == 1 else f"draw_{i}_"
        results.update(
            {
                prefix + "structure": root / f"{name}_sample_{i}.cif",
                prefix + "full_confidence": root / f"{name}_full_data_sample_{i}.json",
                prefix + "confidence": root
                / f"{name}_summary_confidence_sample_{i}.json",
            }
        )
    return results
