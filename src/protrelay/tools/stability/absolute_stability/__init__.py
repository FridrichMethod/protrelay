"""ESM3dG and SaProtdG ensemble folding stability."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, file_digest

from ._declaration import DECLARATION, MODELS

# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    DECLARATION.validate_spec(spec)
    backend = spec.get("variant")
    if backend not in MODELS:
        raise ValueError(f"Unknown stability variant {backend!r}")
    model = MODELS[backend][0]
    ensemble = spec.get("ensemble", DECLARATION.setting("ensemble").default)
    seed = spec.get("seed", DECLARATION.setting("seed").default)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    runtime = spec.get("runtime", {})
    structure = Path(spec["structure"]).resolve(strict=True)
    if structure.suffix.lower() not in {".pdb", ".cif"}:
        raise ValueError("Supply one PDB or CIF structure")
    weights = str(Path(runtime.get("weights") or spec["weights"]).resolve())
    cache = runtime.get("cache", spec.get("cache"))
    if not cache:
        raise ValueError("Bind an explicit local model cache")
    native_rt = {"weights": weights, "cache": str(Path(cache).resolve())}
    directory = workdir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / "native"
    complex_mode = spec.get("complex_mode", False)
    if type(complex_mode) is not bool:
        raise ValueError("complex_mode must be boolean")
    scoring = dict(
        chain=spec.get("chain"),
        complex_mode=complex_mode,
        binder_chain=spec.get("binder_chain"),
        target_chain=spec.get("target_chain"),
    )
    chain_keys = ["binder_chain", "target_chain"] if complex_mode else ["chain"]
    if any(not isinstance(scoring[k], str) or not scoring[k] for k in chain_keys):
        raise ValueError("Stability scoring requires explicit chain selections")
    if complex_mode and scoring["binder_chain"] == scoring["target_chain"]:
        raise ValueError("Complex scoring requires distinct chains")
    argv = [
        str(Path(__file__).with_name("_stability_driver.py")),
        "--input",
        str(structure),
        "--out",
        str(out),
        "--weights-dir",
        weights,
        "--cache",
        native_rt["cache"],
        "--variant",
        ensemble,
        "--model",
        model,
        "--seed",
        str(seed),
    ]
    argv += (
        [
            "--complex",
            "--binder-chain",
            scoring["binder_chain"],
            "--target-chain",
            scoring["target_chain"],
        ]
        if complex_mode
        else ["--chain", scoring["chain"]]
    )
    if model == "saprot":
        foldseek = str(Path(runtime.get("foldseek") or spec["foldseek"]).resolve())
        native_rt["foldseek"] = foldseek
        argv.extend(["--foldseek", foldseek])
    observed_assets = {}
    if assets := runtime.get("assets"):
        from ._stability_driver import bound_paths

        native_rt["assets"] = assets
        paths = bound_paths(model, ensemble, native_rt)
        inventory = runtime.get("asset_inventory", {})
        for role, path in paths.items():
            if role.startswith("ensemble/") or role in {"foldseek", "base/data/weights/esm3_sm_open_v1.pth"}:
                item = inventory.get(role, assets[role])
                digest = item.get("sha256") if isinstance(item, dict) else None
                observed_assets[role] = digest or file_digest(path)
        encoded = json.dumps(assets, sort_keys=True, indent=2).encode()
        asset_binding = directory / ("asset-binding-" + hashlib.sha256(encoded).hexdigest() + ".json")
        asset_binding.write_bytes(encoded)
        argv.extend(["--asset-binding", str(asset_binding)])
    request = dict(
        runtime=native_rt,
        backend=backend,
        model=model,
        seed=seed,
        input=str(structure),
        out=str(out),
        ensemble=ensemble,
        scoring=scoring,
    )
    settings = dict(
        structure_sha256=file_digest(structure),
        bound_assets=observed_assets,
        model=model,
        ensemble=ensemble,
        scoring=scoring,
        resident={
            "module": str(Path(__file__).with_name("_resident_stability.py")),
            "request": request,
            "engine": "torch",
            "compatibility": {
                "runtime": native_rt,
                "backend": backend,
                "ensemble": ensemble,
            },
        },
    )
    return NativeInvocation(
        backend,
        tuple(argv),
        str(directory),
        {"score": str(out / (structure.stem + "_stability.json"))},
        settings,
    )


def collect(invocation: NativeInvocation, member_id: str) -> ToolResult:
    path = Path(invocation.expected["score"])
    try:
        record = json.loads(path.read_bytes())
        settings = invocation.settings
        if (
            record["model"] != settings["model"]
            or record["variant"] != settings["ensemble"]
            or record["units"] != "kcal/mol"
            or record["n_ensemble"] != 3
            or record["consumed"]["structure"]["sha256"] != settings["structure_sha256"]
        ):
            raise ValueError("Native structure, checkpoint family or ensemble mismatch")
        consumed = record["consumed"]
        for role, expected in settings.get("bound_assets", {}).items():
            if role.startswith("ensemble/"):
                receipts = consumed["checkpoints"]
                if len(receipts) != 3:
                    raise ValueError("Native stability receipt must contain three checkpoints")
                actual = receipts[int(role.removeprefix("ensemble/")) - 1]
            elif role == "foldseek":
                actual = consumed["foldseek"]
            else:
                actual = consumed["base_snapshot"]
            if actual["sha256"] != expected:
                raise ValueError(f"Native stability readback differs from bound asset {role}")
        values = record["checkpoint_predictions"]
        if len(values) != 3:
            raise ValueError("Missing checkpoint prediction")
        if settings["scoring"]["complex_mode"]:
            keys, chains, spread = (
                ("dg_binder", "dg_target", "dg_AB"),
                ("binder_chain", "target_chain"),
                "dg_AB",
            )
        else:
            keys, chains, spread = ("dg",), ("chain",), "dg"
            values = [{"dg": v} for v in values]
        for k in chains:
            if record[k] != settings["scoring"][k]:
                raise ValueError("Wrong chain in native stability readback")
        for k in keys:
            observed = [v[k] for v in values]
            if not all(math.isfinite(v) for v in observed) or not math.isclose(
                statistics.mean(observed), record[k], rel_tol=1e-8, abs_tol=1e-8
            ):
                raise ValueError("Invalid native ensemble mean")
        if not math.isclose(
            statistics.stdev(v[spread] for v in values),
            record[f"{spread}_std"],
            rel_tol=1e-8,
            abs_tol=1e-8,
        ):
            raise ValueError("Invalid native ensemble spread")
    except FileNotFoundError as error:
        return ToolResult(
            member_id, invocation.tool, "missing", metadata={"reason": str(error)}
        )
    except (ValueError, KeyError, TypeError) as error:
        return ToolResult(
            member_id, invocation.tool, "failed", metadata={"reason": str(error)}
        )
    return ToolResult(
        member_id,
        invocation.tool,
        "complete",
        (Artifact.from_path("score", path),),
        record,
    )
