"""Run native PXDesign hotspot design and extract an inverse-folding backbone."""

from pathlib import Path

from protrelay.contracts import Artifact, NativeInvocation, ToolResult
from protrelay.tools._precision import DTYPES

from ..._assets import verify_bound_assets
from .._products import (
    document,
    failure,
    resident,
    seed_for,
    unique_backbone,
    workspace,
    write_json,
)
from ._declaration import DECLARATION
from ._paths import native_assets
from .backbone import prepare_px_backbone

# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})

HERE = Path(__file__).resolve().parent


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    DECLARATION.validate_spec(spec)
    native, seed = document(spec["native"]), seed_for(spec)
    if not isinstance(native, (dict, list)) or not native:
        raise ValueError("PXDesign requires a native design specification")
    if spec.get("motif_mapping") or spec.get("motif_atoms"):
        raise ValueError("PXDesign supports hotspot conditioning")
    settings = {
        "dtype": spec.get("dtype", "bf16"),
        "num_steps": spec.get("num_steps", 400),
    }
    if (
        settings["dtype"] not in DTYPES
        or type(settings["num_steps"]) is not int
        or settings["num_steps"] < 1
    ):
        raise ValueError("Invalid PXDesign sampling settings")
    runtime = spec["runtime"]
    verify_bound_assets(
        native_assets(runtime["checkpoints"], runtime["data_dir"]),
        runtime.get("assets", {}),
    )
    workdir = workspace(workdir)
    request = {
        "backend": "pxdesign",
        "task_id": spec["member_id"],
        "input": write_json(workdir / "input.json", native),
        "out": str(workdir / "native"),
        "runtime": runtime,
        "seed": seed,
        "settings": settings,
        "model": {"name": "pxdesign_v0.1.0"},
        "use_kernels": spec.get("use_kernels", "auto"),
    }
    options = {
        "member_id": spec["member_id"],
        "seed": seed,
        "binder_length": spec["binder_length"],
        "resident": resident(
            HERE,
            "pxdesign",
            request,
            {
                "dtype": settings["dtype"],
                "use_kernels": request["use_kernels"],
                "data_dir": runtime["data_dir"],
                "checkpoints": runtime["checkpoints"],
            },
        ),
    }
    return NativeInvocation(
        "pxdesign",
        (str(HERE / "_launch.py"), write_json(workdir / "request.json", request)),
        str(workdir),
        {"native": request["out"]},
        options,
    )


def collect(invocation, member_id):
    try:
        if member_id != invocation.settings["member_id"]:
            raise ValueError("Unowned PXDesign member")
        native = unique_backbone(Path(invocation.expected["native"]))
        prepared = prepare_px_backbone(
            native,
            Path(invocation.cwd) / "derived",
            binder_length=invocation.settings["binder_length"],
        )
        files = tuple(
            Artifact.from_path(role, path)
            for role, path in [
                ("native_structure", native),
                ("backbone", prepared["structure"]),
                ("placeholder", prepared["receipt"]),
            ]
        )
        return ToolResult(
            member_id,
            "pxdesign",
            "complete",
            files,
            {"seed": invocation.settings["seed"], "sequence_is_placeholder": True},
        )
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        return failure("pxdesign", member_id, error)
