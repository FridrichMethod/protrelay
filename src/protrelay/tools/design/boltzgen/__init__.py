"""BoltzGen design-only generation with observed native stages."""

from pathlib import Path
import yaml

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, file_digest

from ..._assets import verify_bound_assets
from .._products import (
    chains,
    failure,
    resident,
    seed_for,
    unique_backbone,
    workspace,
    write_json,
)
from ._boltzgen_protocol import validate_receipt
from .backbone import prepare_boltzgen_backbone
from .controls import ADAPTER_API as ADAPTER_API
from .controls import registered_revision, validate_output

HERE = Path(__file__).resolve().parent


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    native = spec["native"]
    if isinstance(native, (str, Path)):
        native = yaml.safe_load(Path(native).read_text())
    if not isinstance(native, dict) or not native.get("entities"):
        raise ValueError("Expected native BoltzGen entities")
    seed, rt = seed_for(spec), spec["runtime"]
    # Every preparation names a registered revision, with or without controls.
    revision = registered_revision(rt.get("source_sha"))
    consumed = {
        role: rt[role] for role in ("checkpoint", "folding_checkpoint", "moldir")
    }
    verify_bound_assets(consumed, rt.get("assets", {}))
    workdir = workspace(workdir)
    native_input = workdir / "input.yaml"
    native_input.write_text(yaml.safe_dump(native, sort_keys=False))
    output = workdir / "native"
    output.mkdir()
    proof = workdir / "protocol.json"
    kernels = spec.get("use_kernels", False)
    args = [
        "--seed",
        str(seed),
        "--protocol-report",
        str(proof),
        "run",
        str(native_input),
        "--output",
        str(output),
        "--protocol",
        spec.get("protocol", "protein-anything"),
        "--num_designs",
        "1",
        "--diffusion_batch_size",
        "1",
        "--devices",
        "1",
        "--steps",
        "design",
        "--skip_inverse_folding",
        "--design_checkpoints",
        rt["checkpoint"],
        "--folding_checkpoint",
        rt["folding_checkpoint"],
        "--moldir",
        rt["moldir"],
        "--cache",
        rt["cache"],
        "--use_kernels",
        "true" if kernels is True else "false",
    ]
    controls = spec.get("controls")
    if controls is not None:
        controls = {
            **controls,
            "schema": "protrelay-boltzgen-controls-v1",
            "vendor_sha256": revision.guarded[1],
            "adapter_sha256": {
                name: file_digest(HERE / name)
                for name in (
                    "_boltzgen_hard.py",
                    "_boltzgen_driver.py",
                    "_boltzgen_protocol.py",
                )
            },
            "batch_size": 1,
            "multiplicity": 1,
        }
        args += [
            "--controls",
            write_json(workdir / "controls.json", controls),
            "--controls-report",
            str(workdir / "controls"),
        ]
    for key in ("step_scale", "noise_scale"):
        if key in spec:
            args.extend(["--" + key, str(spec[key])])
    if "sampling_steps" in spec or "recycling_steps" in spec:
        args.extend(
            [
                "--config",
                "design",
                *[
                    f"{k}={int(spec[k])}"
                    for k in ("sampling_steps", "recycling_steps")
                    if k in spec
                ],
                "data.num_workers=0",
            ]
        )
    request = {
        "backend": "boltzgen",
        "task_id": spec["member_id"],
        "input": str(native_input),
        "out": str(output),
        "runtime": rt,
        "seed": seed,
        "settings": {"dtype": spec.get("dtype", "bf16")},
        "use_kernels": kernels,
        "native_argv": args,
    }
    return NativeInvocation(
        "boltzgen",
        (str(HERE / "_boltzgen_driver.py"), *args),
        str(workdir),
        {"native": str(output), "protocol": str(proof)},
        {
            "member_id": spec["member_id"],
            "seed": seed,
            "assets": list(consumed.values()),
            "controls": bool(controls),
            "binder_length": spec.get("binder_length"),
            "target_sequences": spec.get("target_sequences", {}),
            "motif_mapping": spec.get("motif_mapping", {}),
            "resident": resident(
                HERE,
                "boltzgen",
                request,
                {
                    "model": rt["checkpoint"],
                    "use_kernels": kernels,
                    "dtype": request["settings"]["dtype"],
                },
            ),
        },
    )


def collect(invocation, member_id):
    settings = invocation.settings
    try:
        if member_id != settings["member_id"]:
            raise ValueError("Unowned BoltzGen member")
        proof = Path(invocation.expected["protocol"])
        validate_receipt(proof, ["design"], settings["assets"])
        native = unique_backbone(Path(invocation.expected["native"]))
        files = [
            Artifact.from_path("protocol", proof),
            Artifact.from_path("native_structure", native),
        ]
        prepared = prepare_boltzgen_backbone(
            native,
            Path(invocation.cwd) / "derived",
            binder_length=settings["binder_length"],
            target_sequences=settings["target_sequences"],
            motif_mapping=settings["motif_mapping"],
        )
        if prepared:
            files.extend(
                Artifact.from_path(role, prepared[key])
                for role, key in (
                    ("placeholder", "receipt"),
                    ("native_metadata", "native_metadata"),
                )
            )
        backbone = prepared["structure"] if prepared else native
        chains(backbone)
        files.append(Artifact.from_path("backbone", backbone))
        if settings["controls"]:
            directory = Path(invocation.cwd) / "controls"
            validate_output(native, directory / "features.json")
            files.append(Artifact.from_path("features", directory / "features.json"))
            if (directory / "projection.json").exists():
                files.append(
                    Artifact.from_path("projection", directory / "projection.json")
                )
        return ToolResult(
            member_id,
            "boltzgen",
            "complete",
            tuple(files),
            {"seed": settings["seed"], "sequence_is_placeholder": bool(prepared)},
        )
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return failure("boltzgen", member_id, error)
