"""Environment-side entry point for the bounded BC2 native protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def verify_assets(path: Path) -> dict:
    """Hash declared bytes before importing any native GPU package."""
    assets = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(assets, dict) or not assets:
        raise ValueError("BC2 requires an explicit asset inventory")
    observed = {}
    for key, item in assets.items():
        source = Path(item["path"])
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if source.stat().st_size != item["size"] or digest != item["sha256"]:
            raise ValueError(f"BC2 consumed asset differs: {key}")
        observed[key] = {"size": item["size"], "sha256": digest}
    return observed


def _key(value: Any) -> list:
    return (
        value.tolist()
        if hasattr(value, "tolist")
        else list(value)
        if value is not None
        else []
    )


def _fixed_positions(mpnn: Any, rotation: dict, binder: str) -> dict:
    if len(rotation) != 1:
        raise ValueError(
            "BC2 bounded project task requires one co-coordinate target state"
        )
    complex_ = next(iter(rotation.values()))
    sequence = mpnn.binder_assembly_sequence(complex_, binder)
    designed = _key(
        mpnn.has_residue_flag(complex_[binder].flags, mpnn.ResidueFlags.DESIGN)
    )
    if len(sequence) != len(designed):
        raise ValueError(
            "BC2 native redesign flags do not identify the exact binder sequence"
        )
    return {
        str(index): amino_acid
        for index, (amino_acid, editable) in enumerate(zip(sequence, designed), 1)
        if not editable
    }


def prepared_input(design: Any, targets: dict) -> dict:
    """Read the exact BC2 tensor consumed by the single-context trajectory."""
    from bindcraft.protein import AMINO_ACIDS, ResidueFlags, has_residue_flag

    if len(targets) != 1:
        raise ValueError("BC2 expected one native protein context")
    (target,) = targets.values()

    def positions(flag):
        return [
            i
            for i, present in enumerate(_key(has_residue_flag(target.flags, flag)), 1)
            if present
        ]

    return {
        "binder_lengths": list(design.binder.lengths),
        "campaign_seed": design.seed,
        "omitted_amino_acids": design.binder.omitted_amino_acids,
        "target_sequence": "".join(
            AMINO_ACIDS[i] for i in _key(target.sequence.argmax(-1))
        ),
        "hotspots": positions(ResidueFlags.HOTSPOT),
        "coldspots": positions(ResidueFlags.COLDSPOT),
    }


def _record_native_event(path: Path, event: dict, mode: str) -> None:
    """Persist observed starts and completed raw batches before native progression."""
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(json.dumps(event, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _generation_redesign(mpnn: Any, receipt: dict) -> Any:
    """Use the pinned native redraw generator up to its distinct-candidate budget."""

    def generate(
        protein_complex,
        _predictor,
        model,
        design_settings,
        _validation_models,
        **context,
    ):
        count = design_settings.settings["sequence_candidates"]
        if type(count) is not int or count < 1 or receipt["generation_redesign"]:
            raise ValueError(
                "Generation requires one trajectory with a positive candidate budget"
            )
        binder = context["binder"]
        redesign = mpnn.prepare_binder_redesign(
            protein_complex,
            design_settings,
            binder,
            context["target"],
            context["prediction_state"],
            context["target_states"],
            context["predicted_states"],
            context["multi_chain_binder"],
            context["binder_alone_complex"],
            context["design_pae"],
            context["trajectory_seed"],
        )
        candidates = mpnn.distinct_sequence_candidates(
            model, redesign, protein_complex, binder, count, context["project_folder"]
        )
        event = {
            "design": context["design"],
            "hash": context["design_hash"],
            "sequences": [],
        }
        receipt["generation_redesign"].append(event)
        for _, _, designed_binder in candidates:
            event["sequences"].append(
                mpnn.binder_assembly_sequence(designed_binder, binder)
            )
        return []

    return generate


def _observe_trajectory(
    native_trajectory: Any,
    settings: dict,
    receipt: dict,
    generation_output: Path | None,
) -> Any:
    def trajectory(*args, **kwargs):
        started = time.monotonic()
        event = {"key": _key(args[2]), "terminated": None}
        receipt["trajectory_calls"].append(event)
        try:
            if (settings.get("aa_bias") or {}).get("C") == 0:
                event["prepared_input"] = prepared_input(args[0], kwargs["targets"])
            if generation_output is not None:
                _record_native_event(
                    generation_output / "native-start.json",
                    {"seed": settings["campaign_seed"], **event},
                    "x",
                )
            result = native_trajectory(*args, **kwargs)
            if generation_output is not None:
                event["prediction_states"] = sorted(result[1])
            event["terminated"] = result[2]
            return result
        finally:
            event["elapsed_seconds"] = time.monotonic() - started

    return trajectory


def instrument(
    campaign: Any,
    mpnn: Any,
    settings: dict,
    receipt: dict,
    *,
    generation_output: Path | None = None,
) -> None:
    """Observe the native path, installing the post-MPNN endpoint when explicitly selected."""
    native_scoring = campaign.scored_trajectory_metrics
    native_decode = mpnn.decode_sequence_candidates
    native_validation = mpnn.predict_validation_ensemble
    native_redesign = campaign.redesign_and_validate_binders
    binder = settings.get("binder_chain", "binder")

    def scoring(*args, **kwargs):
        started = time.monotonic()
        result = native_scoring(*args, **kwargs)
        receipt["scoring_calls"].append(
            {
                "elapsed_seconds": time.monotonic() - started,
                "metric_names": sorted(result),
            }
        )
        return result

    def decode(model, rotation, tied, count):
        started = time.monotonic()
        before = _key(getattr(model, "key", None))
        fixed = _fixed_positions(mpnn, rotation, binder)
        bias = {}
        if (settings.get("aa_bias") or {}).get("C") == 0:
            from bindcraft.protein import AMINO_ACIDS
            from bindcraft.sequence_optimization import OMITTED_AMINO_ACID_LOGIT

            bias["cysteine_excluded"] = math.isclose(
                float(model.redesigned_amino_acid_bias[AMINO_ACIDS.index("C")]),
                OMITTED_AMINO_ACID_LOGIT,
                abs_tol=0,
                rel_tol=0,
            )
        result = native_decode(model, rotation, tied, count)
        receipt["decode_calls"].append(
            {
                "requested": count,
                **bias,
                "fixed_positions": fixed,
                "mpnn_model": getattr(model, "model_name", None),
                "mpnn_variant": getattr(model, "variant", None),
                "mpnn_temperature": getattr(model, "temperature", None),
                "sequences": [
                    mpnn.binder_assembly_sequence(complex_, binder)
                    for _, complex_ in result
                ],
                "key_before": before,
                "key_after": _key(getattr(model, "key", None)),
                "elapsed_seconds": time.monotonic() - started,
            }
        )
        if generation_output is not None:
            _record_native_event(
                generation_output / "native-draws.jsonl",
                receipt["decode_calls"][-1],
                "a",
            )
        return result

    def validation(predictor, states, models, filters=None):
        started = time.monotonic()
        if generation_output is not None:
            receipt["validation_calls"].append({"blocked": True})
            raise RuntimeError("Held-out refolding is outside the generation endpoint")
        before = _key(getattr(predictor, "key", None))
        sequence = mpnn.binder_assembly_sequence(next(iter(states.values())), binder)
        result = native_validation(predictor, states, models, filters)
        receipt["validation_calls"].append(
            {
                "sequence": sequence,
                "state_chains": {
                    state: sorted(complex_) for state, complex_ in states.items()
                },
                "models_requested": list(models),
                "models_observed": list(result.model_predictions),
                "key_before": before,
                "key_after": _key(getattr(predictor, "key", None)),
                "elapsed_seconds": time.monotonic() - started,
            }
        )
        return result

    def redesign(*args, **kwargs):
        result = native_redesign(*args, **kwargs)
        kept = []
        for candidate in result:
            prediction = candidate.predictions[kwargs["prediction_state"]]
            score = float(mpnn.ranking_value(candidate.metrics, mpnn.RANKING_METRIC))
            kept.append(
                {
                    "candidate_number": candidate.candidate_number,
                    "sequence": mpnn.binder_assembly_sequence(
                        prediction.protein_complex, binder
                    ),
                    "ranking_value": score if math.isfinite(score) else None,
                }
            )
        receipt["retention_calls"].append(
            {"ranking_metric": mpnn.RANKING_METRIC, "retained": kept}
        )
        return result

    campaign.run_trajectory = _observe_trajectory(
        campaign.run_trajectory, settings, receipt, generation_output
    )
    campaign.scored_trajectory_metrics = scoring
    mpnn.decode_sequence_candidates = decode
    mpnn.predict_validation_ensemble = validation
    if generation_output is None:
        campaign.redesign_and_validate_binders = redesign
    else:
        receipt["protocol_id"] = "bindcraft2-generation-post-mpnn-v1"
        receipt["generation_redesign"] = []
        campaign.redesign_and_validate_binders = _generation_redesign(mpnn, receipt)
        # Native closing always calls ranking, even for campaigns with no accepted designs.
        campaign.rank_accepted_designs = lambda _project_folder: None


def _source(source: Path, expected: str) -> None:
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    if revision != expected or dirty:
        raise ValueError(
            "BC2 source identity is dirty or differs from its frozen model"
        )


def validate_complex_only(
    settings: dict, filter_registry: dict, loss_registry: dict
) -> None:  # ruff: ignore[complex-structure]
    """Reject resolved native dependencies that would schedule an unbound binder prediction."""
    import inspect

    if settings.get("save_binder_monomers") is not False:
        raise ValueError("BC2 requires save_binder_monomers=false")
    if settings.get("binder_shapes") or settings.get("induced_fit_steps"):
        raise ValueError("BC2 binder_alone shape/induced-fit schedules are unsupported")
    for block, registry in (("filters", filter_registry), ("losses", loss_registry)):
        for name, entry in settings.get(block, {}).items():
            if not isinstance(entry, dict):
                continue
            if block == "filters" and entry.get("threshold") is None:
                continue
            if (
                block == "losses"
                and settings.get("weights_" + name, entry.get("weight", 0)) == 0
            ):
                continue
            if name not in registry:
                raise ValueError(f"BC2 unresolved native {block} dependency: {name}")
            params = entry.get("params", {})
            signature = inspect.signature(registry[name])
            for field in ("prediction_state", "reference_state"):
                parameter = signature.parameters.get(field)
                default = parameter.default if parameter is not None else None
                state = entry.get(field, params.get(field, default))
                if state == "binder_alone":
                    raise ValueError(
                        f"BC2 binder_alone dependency: {block}.{name}.{field}"
                    )
            if name.startswith(("fold_switching", "induced_fit")):
                raise ValueError(f"BC2 binder_alone loss schedule: {name}")


def settings_evidence(value: Any) -> Any:
    """Encode signed unbounded settings for strict JSON, leaving native values untouched."""
    if isinstance(value, dict):
        return {key: settings_evidence(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [settings_evidence(item) for item in value]
    if isinstance(value, float) and math.isinf(value):
        return {"native_float": "+Infinity" if value > 0 else "-Infinity"}
    return value


def _chunked_with_cueq(decision: dict, output: Path) -> dict:
    """Select the measured combination after preserving all isolated probe results."""
    _record_native_event(output / "auto-kernel-selection.json", decision, "x")
    if not {"reference", "cuequivariance"} <= decision["probes"].keys():
        raise RuntimeError("Chunked attention with cuEquivariance requires both probes")
    return {
        **decision,
        "requested_kernel_policy": "chunked-attention-with-cueq",
        "selected_components": {"attention_backend": "chunked", "use_cueq": True},
    }


def _launch(
    source: Path, args: argparse.Namespace, settings: dict, receipt: dict
) -> int:
    import bindcraft

    if not Path(bindcraft.__file__).resolve().is_relative_to(source):
        raise ValueError("BC2 imported source differs from the canonical vendor")

    receipt["import_origin"] = str(Path(bindcraft.__file__).resolve())
    components = {}
    namespace = None
    if compute_driver := getattr(args, "compute_driver", None):
        namespace = runpy.run_path(compute_driver)
        output = Path(args.receipt).parent
        decision = namespace["select_policy"](source)
        if getattr(args, "chunked_attention_with_cueq", False):
            decision = _chunked_with_cueq(decision, output)
        _record_native_event(output / "kernel-selection.json", decision, "x")
        if not decision["reference_smoke_ok"]:
            raise RuntimeError(
                "BC2 reference GPU smoke failed: "
                + decision["probe_errors"]["reference"]
            )
        components = decision["selected_components"]

    # Importing campaign creates a CUDA context. Keep the GPU free for the cold probes.
    from bindcraft import MPNN_stage, campaign, model_weights
    from bindcraft.filters import REGISTERED_FILTER_METRICS
    from bindcraft.loss import REGISTERED_LOSSES

    def refuse_download(*_args, **_kwargs):
        raise RuntimeError("BC2 model downloads are forbidden during qualification")

    model_weights.download_alphafold_parameters = refuse_download
    observer = None
    if namespace is not None:

        def publish(record):
            _write_compute_trace(output / "native-compute.json", record, receipt)

        observer = namespace["install_observer"](campaign.AlphaFoldDesignModel, publish)
    native_read_settings = campaign.read_settings

    def read_complex_settings(*args, **kwargs):
        resolved = native_read_settings(*args, **kwargs)
        validate_complex_only(resolved, REGISTERED_FILTER_METRICS, REGISTERED_LOSSES)
        resolved.update(components)
        receipt["requested_settings"] = settings
        receipt["resolved_settings"] = settings_evidence(resolved)
        receipt["standalone_monomer_prediction"] = False
        return resolved

    campaign.read_settings = read_complex_settings
    instrument(
        campaign,
        MPNN_stage,
        settings,
        receipt,
        generation_output=Path(args.receipt).resolve().parent
        if args.generation_only
        else None,
    )
    try:
        status = campaign.launch_campaign(
            args.settings,
            af2_weights=args.af_params,
            mpnn_weights=str(Path(args.mpnn_checkpoint).parent),
        )
    finally:
        if observer is not None:
            publish(observer.record())
    return int(status or 0)


def _write_compute_trace(path, record, receipt):
    native_stages = {
        key.removesuffix("_calls"): len(value)
        for key, value in receipt.items()
        if key.endswith("_calls")
    }
    partial = path.with_suffix(".partial")
    _record_native_event(partial, {**record, "native_stage_counts": native_stages}, "w")
    os.replace(partial, path)


def _verify_selected_paths(args: argparse.Namespace, settings: dict) -> Path:
    mpnn_checkpoint = Path(args.mpnn_checkpoint).resolve(strict=True)
    if (
        mpnn_checkpoint.name != f"{settings['mpnn_model']}.npz"
        or mpnn_checkpoint.parent.name != "weights_" + settings["mpnn_variant"]
    ):
        raise ValueError("BC2 MPNN selected variant/model differs from consumed asset")
    inventory = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    if Path(inventory["mpnn_checkpoint"]["path"]).resolve() != mpnn_checkpoint:
        raise ValueError("BC2 MPNN checkpoint is not the declared asset")
    for name in settings["design_models"] + settings["validation_models"]:
        expected = (Path(args.af_params) / f"params_{name}.npz").resolve(strict=True)
        if Path(inventory[f"af2/params_{name}.npz"]["path"]).resolve() != expected:
            raise ValueError("BC2 AF2 model is not the declared asset")
    return mpnn_checkpoint


def main(arguments: list[str] | None = None) -> None:
    """Run the full native launcher offline, saving observations even on failure."""
    parser = argparse.ArgumentParser()
    for name in (
        "source",
        "source-sha",
        "settings",
        "assets",
        "af-params",
        "mpnn-checkpoint",
        "receipt",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--compute-driver")
    parser.add_argument("--chunked-attention-with-cueq", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(arguments)
    settings_path = Path(args.settings).resolve(strict=True)
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if settings.get("campaign_seed") != args.seed:
        raise ValueError("BC2 native campaign seed differs from its task")
    source = Path(args.source).resolve(strict=True)
    _source(source, args.source_sha)
    observed = verify_assets(Path(args.assets))
    mpnn_checkpoint = _verify_selected_paths(args, settings)
    output = Path(args.receipt).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_base = Path(os.environ.get("TMPDIR", tempfile.gettempdir())).resolve(
        strict=True
    )
    if temporary_base.is_relative_to(output.parent):
        raise ValueError("BC2 temporary caches must be outside the attempt evidence")
    sys.path.insert(0, str(source))
    receipt = {
        "schema": "protrelay-bindcraft2-native-v1",
        "source_sha": args.source_sha,
        "seed": args.seed,
        "assets": observed,
        "native_exit_code": 1,
        "native_rng_policy": "campaign PRNGKey(seed); native AF2/MPNN model keys retained and observed",
        "trajectory_calls": [],
        "scoring_calls": [],
        "decode_calls": [],
        "validation_calls": [],
        "retention_calls": [],
        "temporary_cache_base": str(temporary_base),
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory(
        prefix="protrelay-bindcraft2-", dir=temporary_base
    ) as cache:
        os.environ.update(
            BINDCRAFT_AF2_PARAMS=str(Path(args.af_params).resolve()),
            BINDCRAFT_MPNN_WEIGHTS=str(mpnn_checkpoint.parent),
            JAX_COMPILATION_CACHE_DIR=str(Path(cache) / "jax"),
            MPLCONFIGDIR=str(Path(cache) / "matplotlib"),
            TRITON_CACHE_DIR=str(Path(cache) / "triton"),
            XDG_CACHE_HOME=cache,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        try:
            receipt["native_exit_code"] = _launch(source, args, settings, receipt)
            if receipt["native_exit_code"]:
                raise RuntimeError(
                    f"BC2 native launcher exited {receipt['native_exit_code']}"
                )
        except BaseException as error:
            receipt["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            receipt["elapsed_seconds"] = time.monotonic() - started
            partial = output.with_suffix(".partial")
            partial.write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            os.replace(partial, output)


if __name__ == "__main__":
    main()
