"""BioEmu2 native equilibrium and trajectory requests."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from protrelay import revisions
from protrelay.contracts import (
    Artifact,
    Molecule,
    NativeInvocation,
    ToolResult,
    file_digest,
)
from protrelay.tools._precision import TRAINER_PRECISIONS
from protrelay.tools.a3m import validate_a3m

from ._declaration import DECLARATION
from ._bioemu2_driver import ADAPTER_API

# Model identity asset roles whose digests the lock registers, by artifact id.
REGISTERED_WEIGHTS = {"checkpoint": "checkpoint.ckpt", "config": "config.yaml"}


def registered_model(model: dict) -> revisions.Revision:
    """Select the revision a model identity declares and require its registered weights."""
    revision = revisions.lock("bioemu2").select(model.get("source_sha")).require_api(ADAPTER_API)
    if "name" in model and model["name"] not in revision.model_ids:
        raise ValueError(
            f"BioEmu2 model {model['name']!r} is not registered for revision {revision.id}; "
            f"registered models: {list(revision.model_ids)}"
        )
    assets = model.get("assets", {})
    for role, artifact in REGISTERED_WEIGHTS.items():
        expected = revision.artifact(artifact)["sha256"]
        observed = assets.get(role, {}).get("sha256")
        if expected is not None and observed != expected:
            raise ValueError(
                f"BioEmu2 {role} sha256 {observed!r} differs from {artifact} {expected} "
                f"of revision {revision.id}"
            )
    return revision


def native_system(components: list[dict]) -> dict:
    molecule = Molecule.from_dict({"components": components})
    entities = []
    for component in molecule.components:
        if not re.fullmatch(r"[A-Za-z0-9]{1,4}", component.instance_id):
            raise ValueError("BioEmu2 requires explicit alphanumeric chain IDs")
        if component.kind == "protein":
            if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", component.value):
                raise ValueError("Invalid protein sequence")
            entry = {"entity_type": "protein", "sequence": component.value}
        else:
            if component.encoding != "ccd":
                raise ValueError("BioEmu2 requires a CCD ligand")
            if not re.fullmatch(r"[A-Z0-9]+", component.value):
                raise ValueError("Invalid CCD ID")
            entry = {"entity_type": "ligand", "ccd_code": component.value}
        entities.append({**entry, "asym_ids": [component.instance_id]})
    return {"entities": entities}


def validate_profile(profile: dict) -> dict:
    mode = profile["mode"]
    result = {
        "mode": mode,
        "step_scale": 1.0,
        "precision": profile.get("precision", "bf16-mixed"),
    }
    if (
        result["precision"] not in TRAINER_PRECISIONS
        or profile.get("step_scale", 1) != 1
    ):
        raise ValueError("Unsupported precision or step scale")
    if any(key in profile for key in ("contacts", "potentials", "steering")):
        raise ValueError("This route supports unsteered sampling")
    for key in ("batch_size", "num_steps"):
        v = result[key] = profile[key]
        if type(v) is not int or v < 1:
            raise ValueError(f"Expected positive integer {key}")
    seeds = result["seeds"] = profile["seeds"]
    if (
        not seeds
        or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected distinct explicit integer seeds")
    if mode == "equilibrium":
        count = result["samples_per_seed"] = profile["samples_per_seed"]
        if type(count) is not int or count < 1:
            raise ValueError("Expected positive samples_per_seed")
        batches = math.ceil(count / result["batch_size"])
        ordered = sorted(seeds)
        if ordered[-1] + batches > 2**31 or any(
            b - a < batches for a, b in zip(ordered, ordered[1:])
        ):
            raise ValueError("Native batch RNG seeds overlap or exceed seed range")
    elif mode == "propagation":
        lag = result["lag_time_ns"] = profile["lag_time_ns"]
        steps = result["trajectory_steps"] = profile["trajectory_steps"]
        if type(steps) is not int or steps < 1 or not math.isfinite(lag) or lag <= 0:
            raise ValueError("Expected finite positive lag and propagation steps")
    else:
        raise ValueError("Expected equilibrium or propagation")
    return result


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    DECLARATION.validate_spec(spec)
    directory = workdir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    runtime = spec["runtime"]
    system = native_system(spec["components"])
    profile = validate_profile(spec["profile"])
    expected_chains = {
        e["asym_ids"][0]: e["sequence"]
        for e in system["entities"]
        if e["entity_type"] == "protein"
    }
    msa = {k: str(Path(p).resolve(strict=True)) for k, p in spec["msa"].items()}
    if set(expected_chains) != set(msa):
        raise ValueError("Bind one local MSA per protein instance")
    for c, seq in expected_chains.items():
        validate_a3m(Path(msa[c]).read_text(), seq)
    chemistry = Path(spec["chemistry_contract"]).resolve(strict=True)
    closure = json.loads(chemistry.read_text())
    reference = Path(spec["reference_structure"]).resolve(strict=True)
    if not closure.get("atom_order") or closure.get("source_sha256") != file_digest(
        reference
    ):
        raise ValueError("Atom map and reference structure identities do not match")
    model = spec.get("model_identity")
    if model is None:
        model = {
            "source_sha": runtime["source_sha"],
            "name": runtime["model_name"],
            "assets": {
                role: {"sha256": record["sha256"], "size": record["size"]}
                for role, record in runtime["assets"].items()
            },
        }
    registered_model(model)
    request = {
        "system": system,
        "profile": profile,
        "precision": profile["precision"],
        "model_identity": model,
        "chemistry_contract": str(chemistry),
        "reference_structure": str(reference),
        "input_identities": {
            "chemistry": file_digest(chemistry),
            "reference": closure["source_sha256"],
            "msa": {c: file_digest(Path(p)) for c, p in msa.items()},
        },
        "msa": msa,
        **{
            k: str(Path(runtime[k]).resolve())
            for k in ("source_dir", "checkpoint_path", "ccd_cache")
        },
    }
    path = directory / "request.json"
    path.write_text(json.dumps(request, sort_keys=True, allow_nan=False))
    out = directory / "native"
    settings = {
        "request_sha256": file_digest(path),
        "components": spec["components"],
        "request": str(path),
        "requested": {
            "dtype": profile["precision"],
            "seed": profile["seeds"][0],
            **{
                k: profile[k]
                for k in ("seeds", "mode", "num_steps", "batch_size", "samples_per_seed")
                if k in profile
            },
        },
        "model": {k: model[k] for k in ("name", "source_sha") if k in model},
        "resident": {
            "module": str(Path(__file__).with_name("_resident_bioemu2.py")),
            "request": {
                "input": str(path),
                "out": str(out),
                "seed": profile["seeds"][0],
            },
            "engine": "torch",
            "compatibility": {
                "precision": request["precision"],
                "model": model,
                **{
                    k: request[k]
                    for k in ("source_dir", "checkpoint_path", "ccd_cache")
                },
            },
        },
    }
    expected = {"receipt": str(out / "receipt.json")}
    for seed in profile["seeds"]:
        for name in (
            "coordinates.npz",
            "samples.xtc",
            "topology.cif",
            "atoms.json",
            "physicality.json",
        ):
            expected[f"{seed}/{name}"] = str(out / str(seed) / name)
    return NativeInvocation(
        "bioemu2",
        (
            str(Path(__file__).with_name("_bioemu2_driver.py")),
            "--request",
            str(path),
            "--out",
            str(out),
        ),
        str(directory),
        expected,
        settings,
    )


def collect(invocation: NativeInvocation, member_id: str) -> ToolResult:
    settings = invocation.settings
    requested = settings["requested"]
    try:
        receipt = json.loads(Path(invocation.expected["receipt"]).read_text())
        request_path = Path(settings["request"])
        try:
            stored = file_digest(request_path)
        except FileNotFoundError as error:
            raise ValueError(f"Stored BioEmu2 request {request_path} is missing") from error
        if stored != settings["request_sha256"]:
            raise ValueError("Stored BioEmu2 request bytes changed")
        request = json.loads(request_path.read_text())
        # The receipt echoes the resolved profile of the stored request, which also holds
        # the propagation values that are not declared settings.
        profile = request["profile"]
        # Readback follows the revision the stored request declares, never a current one.
        declared = request["model_identity"]["source_sha"]
        if receipt["source_sha"] != declared:
            raise ValueError(
                f"BioEmu2 receipt source_sha {receipt['source_sha']!r} differs from the "
                f"stored request's {declared!r}"
            )
        if (
            receipt["request_sha256"] != settings["request_sha256"]
            or receipt["resolved_profile"] != profile
            or [r["seed"] for r in receipt["runs"]] != requested["seeds"]
        ):
            raise ValueError(
                "BioEmu2 native receipt request, profile or seed differs"
            )
        revisions.lock("bioemu2").select(declared)
        for row in receipt["runs"]:
            seed = row["seed"]
            expected_count = (
                requested["samples_per_seed"]
                if requested["mode"] == "equilibrium"
                else profile["trajectory_steps"] + 1
            )
            atoms_file = Path(invocation.expected[f"{seed}/atoms.json"])
            atom_count = len(json.loads(atoms_file.read_bytes())["atom_order"])
            if row["raw_frames"] != expected_count:
                raise ValueError("BioEmu2 frame denominator differs")
            physicality = json.loads(
                Path(invocation.expected[f"{seed}/physicality.json"]).read_bytes()
            )
            if len(physicality) != expected_count or any(
                r["frame"] != i
                or r["status"] not in {"passed", "rejected", "not_checked"}
                for i, r in enumerate(physicality)
            ):
                raise ValueError("Invalid per-frame physicality labels")
            with np.load(
                invocation.expected[f"{seed}/coordinates.npz"], allow_pickle=False
            ) as arrays:
                xyz = arrays["coordinates_nm"]
                times = arrays["time_ps"]
                reference = arrays["reference_nm"]
                if reference.shape != (atom_count, 3) or not np.isfinite(reference).all():
                    raise ValueError("Invalid BioEmu2 reference coordinates")
                if xyz.shape != (expected_count, atom_count, 3) or not np.isfinite(xyz).all():
                    raise ValueError("Invalid BioEmu2 frame shape or coordinates")
                expected_times = np.arange(expected_count) * (
                    profile.get("lag_time_ns", 0) * 1000
                )
                if times.shape != (expected_count,) or not np.allclose(
                    times, expected_times
                ):
                    raise ValueError("Invalid BioEmu2 native frame times")
        artifacts = tuple(
            Artifact.from_path(k, Path(p)) for k, p in invocation.expected.items()
        )
    except FileNotFoundError as error:
        return ToolResult(
            member_id, invocation.tool, "missing", metadata={"reason": str(error)}
        )
    except (TypeError, KeyError, ValueError) as error:
        return ToolResult(
            member_id, invocation.tool, "failed", metadata={"reason": str(error)}
        )
    return ToolResult(
        member_id,
        invocation.tool,
        "complete",
        artifacts,
        {**receipt, "components": settings["components"]},
    )
