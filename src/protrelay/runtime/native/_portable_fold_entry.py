"""Delegate RFD4 CLI inference with native GPU observations."""

from __future__ import annotations

import json
import runpy
import sys
from importlib import import_module
from pathlib import Path


def main() -> None:
    # Vendor packages can share a basename with an adapter in this directory.
    if Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
        sys.path.pop(0)
    backend, receipt, *args = sys.argv[1:]
    selection = Path(receipt)
    decision = json.loads(selection.read_text(encoding="utf-8"))
    policy = runpy.run_path(str(Path(__file__).with_name("_kernel_policy.py")))
    policy["verify_device"](decision)
    if backend != "rfd4":
        raise ValueError(f"Unsupported portable fold entrypoint {backend}")
    native = import_module("rfproteina.generate")
    if decision["selected_dtype"] == "fp32":
        _rfd4_reference(native, args)
    observe(native.Proteina, "predict_step", selection, args)


def _pxdesign_native(decision):
    binding = decision.get("pxdesign_fast_layernorm")
    extension = None
    if binding is not None and decision["selected_kernel_backend"] == "fused":
        loader = (
            Path(__file__).resolve().parents[2]
            / "tools/design/pxdesign/_pxdesign_layernorm.py"
        )
        extension = runpy.run_path(str(loader))["load"](binding)
    native = import_module("pxdesign.runner.inference")
    if extension is not None:
        layers = import_module("protenix.model.layer_norm.layer_norm")
        if layers.fastfold_layer_norm_cuda is not extension:
            raise ValueError("PXDesign did not import the frozen extension")
    return native, extension


def _record_pxdesign_layernorm(selection, decision, extension):
    if extension is None:
        return
    report = selection.with_name("pxdesign-layernorm-native.json")
    with report.open("x", encoding="utf-8") as handle:
        json.dump(
            {**decision["pxdesign_fast_layernorm"], "origin": extension.__file__},
            handle,
        )
        handle.write("\n")


def observe(owner, method, selection, args):
    trace_type = runpy.run_path(str(Path(__file__).with_name("_native_compute.py")))[
        "NativeCompute"
    ]

    with trace_type(selection.with_name("native-compute.json")) as trace:
        trace.watch_forward(owner, method)
        # The autoencoder creates ./runs before it reads the native output directory.
        sys.argv = ["rfd4-generate", *args, "hydra.job.chdir=true"]
        import_module("script_utils.entrypoints").generate()


def _rfd4_reference(native, args):
    """Keep a GPU math SDPA fallback available after native model construction."""
    args.extend(
        ["precision=32-true", "nn.attention_type=torch", "nn.tri_mult_backend=torch"]
    )
    original = native.load_ckpt_n_configure_inference

    def load(*args, **kwargs):
        model = original(*args, **kwargs)
        import torch

        torch.backends.cuda.enable_math_sdp(True)
        return model

    native.load_ckpt_n_configure_inference = load


if __name__ == "__main__":
    main()
