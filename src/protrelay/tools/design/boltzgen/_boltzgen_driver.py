"""Seed native BoltzGen and opt in to repository-owned, source-pinned controls."""

from __future__ import annotations
import argparse
import importlib.util
import json
import runpy
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--controls-report", type=Path)
    parser.add_argument("--protocol-report", type=Path, required=True)
    parser.add_argument("--kernel-selection", type=Path)
    args, remaining = parser.parse_known_args()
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
    if args.kernel_selection is None:
        sys.argv = ["boltzgen", *remaining, "--no_subprocess"]
        native.main()
        return
    selection = json.loads(args.kernel_selection.read_text(encoding="utf-8"))
    fused = selection["selected_kernel_backend"] == "fused"
    remaining[remaining.index("--use_kernels") + 1] = str(fused).lower()
    if selection["selected_dtype"] == "fp32":
        remaining += ["--config", "design", "trainer.precision=32-true"]
    from boltzgen.model.models.boltz import Boltz

    sys.argv = ["boltzgen", *remaining, "--no_subprocess"]
    trace_type = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "runtime/native/_native_compute.py")
    )["NativeCompute"]
    with trace_type(args.kernel_selection.with_name("native-compute.json")) as trace:
        if fused:
            importlib.import_module("cuequivariance_torch.primitives.triangle")
            trace.watch_cueq()
        trace.watch_forward(Boltz, "predict_step")
        native.main()


if __name__ == "__main__":
    main()
