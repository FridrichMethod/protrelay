"""Seed native BoltzGen and opt in to repository-owned, source-pinned controls."""

from __future__ import annotations
import argparse
import importlib.util
import json
import runpy
from pathlib import Path
import sys


def _select_kernels(argv, selection, requested_dtype, directory):
    """Resolve the cold request or reuse the resident decision, then set native options."""
    if selection is None and requested_dtype is None:
        return None
    policy = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "runtime/native/_kernel_policy.py")
    )
    if selection is None:
        selection = directory / "kernel-selection.json"
        decision = policy["decision"]("boltzgen", requested_dtype, selection)
    else:
        decision = json.loads(selection.read_text(encoding="utf-8"))
        if decision["requested_dtype"] != requested_dtype:
            raise ValueError("BoltzGen kernel decision differs from the requested dtype")
    policy["verify_device"](decision)
    # Refused before the model is built: the device would otherwise run another precision.
    policy["require_selected_dtype"](decision, requested_dtype)
    fused = decision["selected_kernel_backend"] == "fused"
    argv[argv.index("--use_kernels") + 1] = str(fused).lower()
    if decision["selected_dtype"] == "fp32":
        # The pinned CLI appends overrides from each --config occurrence for a step.
        argv.extend(["--config", "design", "trainer.precision=32-true"])
    return selection, fused


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--controls-report", type=Path)
    parser.add_argument("--protocol-report", type=Path, required=True)
    parser.add_argument("--kernel-selection", type=Path)
    parser.add_argument("--auto-kernel-dtype", choices=("bf16", "fp32"))
    args, remaining = parser.parse_known_args()
    resolved = _select_kernels(
        remaining, args.kernel_selection, args.auto_kernel_dtype, args.protocol_report.parent,
    )

    from pytorch_lightning import seed_everything

    seed_everything(args.seed, workers=True)
    spec = importlib.util.spec_from_file_location(
        "protrelay_boltzgen_hard", Path(__file__).with_name("_boltzgen_hard.py")
    )
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    config = json.loads(args.controls.read_text()) if args.controls else None
    if config is not None and args.controls_report is None:
        parser.error("--controls requires --controls-report")
    hook.install(config, args.controls_report)
    from boltzgen.cli import boltzgen as native

    policy_spec = importlib.util.spec_from_file_location(
        "protrelay_boltzgen_protocol", Path(__file__).with_name("_boltzgen_protocol.py")
    )
    policy = importlib.util.module_from_spec(policy_spec)
    policy_spec.loader.exec_module(policy)
    policy.install_policy(native, args.protocol_report)
    if resolved is None:
        sys.argv = ["boltzgen", *remaining, "--no_subprocess"]
        native.main()
        return
    selection, fused = resolved
    from boltzgen.model.models.boltz import Boltz

    sys.argv = ["boltzgen", *remaining, "--no_subprocess"]
    trace_type = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "runtime/native/_native_compute.py")
    )["NativeCompute"]
    with trace_type(selection.with_name("native-compute.json")) as trace:
        if fused:
            importlib.import_module("cuequivariance_torch.primitives.triangle")
            trace.watch_cueq()
        trace.watch_forward(Boltz, "predict_step")
        native.main()


if __name__ == "__main__":
    main()
