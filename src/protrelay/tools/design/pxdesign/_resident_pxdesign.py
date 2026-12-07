"""Reuse the pinned PXDesign diffusion runner across single-target requests."""

from __future__ import annotations

import json
import os
import runpy
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from . import _kernel_policy, _pxdesign_layernorm
from ._paths import DATA_FILES, native_assets

RNG_POLICY = "pxdesign-native-inference-seed-after-model-init-v1"


def _decide(request):
    """Place a bound LayerNorm record beside the receipt, then decide the kernel route."""
    record = request["runtime"].get(_pxdesign_layernorm.KEY)
    if record is not None:
        _pxdesign_layernorm.place(record, Path(request["out"]).parent)
    return _kernel_policy.resident_decision(request)


def prepare_kernels(request):
    """Under auto, decide before this process claims the GPU."""
    return _decide(request) if request.get("use_kernels") == "auto" else None


def _pxdesign_native(decision):
    binding = decision.get("pxdesign_fast_layernorm")
    extension = None
    if binding is not None and decision["selected_kernel_backend"] == "fused":
        extension = _pxdesign_layernorm.load(binding)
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


class Adapter:
    """Run the native CLI input preparation, inference loop and writer for every task."""

    def __init__(self, request, *, selection=None):
        runtime = request["runtime"]
        self.data = Path(runtime["data_dir"]).resolve(strict=True)
        self.checkpoints = Path(runtime["checkpoints"]).resolve(strict=True)
        self.assets = runtime.get("assets", {})
        self.verify_assets = runpy.run_path(
            str(Path(__file__).resolve().parents[2] / "_assets.py")
        )["verify_bound_assets"]
        self.model_name = request["model"].get("name", "pxdesign_v0.1.0")
        if self.model_name != "pxdesign_v0.1.0":
            raise ValueError(f"Unsupported PXDesign model: {self.model_name}")
        self.runner = None
        self.loads = 0
        policy = request["use_kernels"]
        self.selection = selection
        if policy == "auto" and selection is None:
            self.selection = _decide(request)
            _kernel_policy.verify_device(self.selection)
        if self.selection:
            _kernel_policy.require_selected_dtype(
                self.selection, request["settings"].get("dtype", "bf16")
            )
        self.fast_ln = (
            self.selection["selected_kernel_backend"] == "fused"
            if self.selection
            else policy in (True, "true")
        )
        self.deepspeed = policy in (True, "true")
        self.dtype = (
            self.selection["selected_dtype"]
            if self.selection
            else request["settings"].get("dtype", "bf16")
        )
        os.environ["PROTENIX_DATA_ROOT_DIR"] = str(self.data)
        os.environ["LAYERNORM_TYPE"] = "fast_layernorm" if self.fast_ln else "torch"
        self.native, self.extension = _pxdesign_native(self.selection or {})
        self.runner_type = self.native.InferenceRunner

    def _runner_for(self, configs):
        if self.runner is None:
            self.runner = self.runner_type(configs)
            self.loads += 1
        else:
            self.runner.configs = configs
            self.runner.model.configs = configs
            self.runner.init_basics()
            self.runner.init_dumper()
            self.runner.init_data()
        return self.runner

    def _verify_cache(self, configs):
        # The vendor CLI can fetch files on a miss. GPU requests consume local assets.
        if configs.model_name != self.model_name:
            raise ValueError("Native PXDesign selected a different model")
        actual = native_assets(configs.load_checkpoint_dir, self.data)
        for key, filename in DATA_FILES.items():
            actual["ccd/" + filename] = Path(configs.data[key])
        self.verify_assets(actual, self.assets)
        for path in actual.values():
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing prepared PXDesign asset: {path}")

    def predict(self, request):
        """Bind fresh data and writer objects before every seeded native prediction."""
        out = Path(request["out"])
        previous = self.loads
        if self.selection is not None:
            _kernel_policy.bind_resident_selection(self.selection, out)
            _record_pxdesign_layernorm(
                out.parent / "kernel-selection.json", self.selection, self.extension
            )
        cli = import_module("pxdesign.runner.cli").cli
        args = [
            "infer",
            "-i",
            request["input"],
            "-o",
            str(out),
            "--model_name",
            self.model_name,
            "--N_sample",
            "1",
            "--N_step",
            str(request["settings"].get("num_steps", 400)),
            "--seeds",
            str(request["seed"]),
            "--dtype",
            self.dtype,
            "--num_workers",
            "0",
            "--use_msa",
            "false",
            "--use_fast_ln",
            str(self.fast_ln).lower(),
            "--use_deepspeed_evo_attention",
            str(self.deepspeed).lower(),
            "--load_checkpoint_dir",
            str(self.checkpoints),
            *[
                value
                for key, filename in DATA_FILES.items()
                for value in ("--data." + key, str(self.data / filename))
            ],
        ]
        with ExitStack() as stack:
            if self.selection is not None:
                from ._native_compute import NativeCompute

                trace = stack.enter_context(
                    NativeCompute(out.parent / "native-compute.json")
                )
                layers = import_module("protenix.openfold_local.model.primitives")
                if hasattr(layers, "FusedLayerNorm"):
                    trace.watch(layers.FusedLayerNorm, "forward", "layer_norm:fused")
                trace.watch_forward(self.runner_type, "predict")
            stack.enter_context(
                patch.object(self.native, "InferenceRunner", self._runner_for)
            )
            stack.enter_context(
                patch.object(
                    self.native, "download_inference_cache", self._verify_cache
                )
            )
            cli.main(args=args, prog_name="pxdesign", standalone_mode=False)
        if self.runner is None:
            raise RuntimeError("PXDesign did not construct its inference runner")
        return {
            "checkpoint_initializations": self.loads - previous,
            "total_checkpoint_initializations": self.loads,
        }
