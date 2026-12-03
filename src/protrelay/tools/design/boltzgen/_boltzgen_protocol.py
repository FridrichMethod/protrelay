"""Standalone guards and observed receipts for BoltzGen design-only sampling."""

from __future__ import annotations

import json
import os
from pathlib import Path

DESIGN_STEPS = ("design",)


def validate_receipt(path: Path, expected_steps, expected_assets) -> dict:
    """Require observed complete execution and the configured local asset closure."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        list(expected_steps) != list(DESIGN_STEPS)
        or record.get("schema_version") != 2
        or record.get("status") != "complete"
        or record.get("protocol") != "boltzgen-design-only-v1"
        or record.get("configured_steps") != list(expected_steps)
        or record.get("completed_steps") != list(expected_steps)
        or record.get("inverse_folding_enabled") is not False
        or record.get("asset_resolution_scope") != "native-configuration"
        or record.get("downloads_allowed") is not False
    ):
        raise ValueError(
            "BoltzGen design-only proof is incomplete or differs from TaskSpec"
        )
    if record.get("design_checkpoint") != str(Path(expected_assets[0]).resolve()):
        raise ValueError(
            "BoltzGen native predictor did not observe the bound design checkpoint"
        )
    resolved = set(record.get("resolved_assets", []))
    if not {str(Path(path).resolve()) for path in expected_assets} <= resolved:
        raise ValueError("Native resolved model assets differ from frozen runtime")
    return record


def install_policy(native, destination: Path) -> None:  # ruff: ignore[complex-structure]
    """Guard native design configuration and observe its actual execution.

    No project imports are needed inside an isolated vendor interpreter. The
    native builder resolves folding assets before filtering to design; those
    are configuration dependencies, not evidence of executed folding stages.
    """
    record = {
        "schema_version": 2,
        "status": "installed",
        "protocol": "boltzgen-design-only-v1",
        "configured_steps": [],
        "completed_steps": [],
        "instantiated_targets": [],
        "resolved_assets": [],
        "asset_resolution_scope": "native-configuration",
        "inverse_folding_enabled": False,
        "downloads_allowed": False,
    }

    def save():
        temporary = destination.with_name(destination.name + ".partial")
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        temporary.replace(destination)

    def policy(args):
        if (
            getattr(args, "skip_inverse_folding", False) is not True
            or getattr(args, "only_inverse_fold", False) is not False
        ):
            raise ValueError("BoltzGen sampling must explicitly skip inverse folding")
        if getattr(args, "steps", None) != list(DESIGN_STEPS):
            raise ValueError(
                "BoltzGen sampling requires the design-only stage selection"
            )

    artifact_path = native.get_artifact_path

    def local_artifact(args, artifact, *positional, **keywords):
        path = Path(artifact).expanduser()
        if getattr(args, "force_download", False) or not path.is_file():
            raise ValueError(
                f"Native artifact must be an existing local file: {artifact}"
            )
        # Native loaders dispatch on filenames; mols.zip may be an HF blob symlink.
        result = artifact_path(args, str(path.absolute()), *positional, **keywords)
        if Path(result).resolve() != path.resolve():
            raise ValueError("Native resolver changed the bound artifact")
        record["resolved_assets"].append(str(path.resolve()))
        save()
        return result

    checkpoint = None
    configure = native.configure_command

    def configure_guard(args):
        nonlocal checkpoint
        policy(args)
        if len(args.design_checkpoints) != 1:
            raise ValueError("Design-only binding requires one checkpoint")
        checkpoint = Path(args.design_checkpoints[0]).resolve(strict=True)
        return configure(args)

    execute = native.execute_command

    def execute_guard(args):
        policy(args)
        with (Path(args.output) / "steps.yaml").open(encoding="utf-8") as stream:
            manifest = native.load_yaml(stream)
        selected = [
            row["name"] for row in manifest["steps"] if row["name"] in args.steps
        ]
        if set(selected) != set(args.steps) or len(selected) != len(args.steps):
            raise ValueError("Configured native stages differ from requested stages")
        record["configured_steps"] = selected
        record["status"] = "running"
        save()
        try:
            result = execute(args)
            if record["completed_steps"] != selected:
                raise ValueError(
                    "Native pipeline did not execute every configured stage"
                )
            record["status"] = "complete"
            return result
        except BaseException:
            record["status"] = "failed"
            raise
        finally:
            save()

    instantiate = native.hydra.utils.instantiate

    def instantiate_guard(config, *args, **kwargs):
        target = str(config.get("_target_", ""))
        if "solublempnn" in target.lower():
            raise ValueError(
                "Sequence design is outside the BoltzGen sampling protocol"
            )
        stage = os.environ.get("BOLTZGEN_PIPELINE_STEP")
        if stage is not None and stage not in DESIGN_STEPS:
            raise ValueError("BoltzGen sampling requires design-only execution")
        instance = instantiate(config, *args, **kwargs)
        if stage in DESIGN_STEPS and hasattr(instance, "run"):
            # The predictor's run() passes this attribute to Boltz.load_from_checkpoint.
            actual = Path(instance.checkpoint).resolve(strict=True)
            if actual != checkpoint:
                raise ValueError(
                    "Instantiated BoltzGen design checkpoint differs from the binding"
                )
            record["design_checkpoint"] = str(actual)
            record["instantiated_targets"].append({"stage": stage, "target": target})
            original_run = instance.run

            def observed_run(*arguments, **keywords):
                # Detach this one-shot observer before entering native code so its local
                # closure never becomes part of the serialized task state.
                del instance.run
                result = original_run(*arguments, **keywords)
                record["completed_steps"].append(stage)
                save()
                return result

            instance.run = observed_run
        return instance

    native.get_artifact_path = local_artifact
    native.configure_command = configure_guard
    native.execute_command = execute_guard
    native.hydra.utils.instantiate = instantiate_guard
    save()
