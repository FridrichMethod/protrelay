"""One-model ESMFold2 adapter, imported only inside its isolated environment.

The server owns task RNG reseeding, timeout/restart, CUDA memory accounting and
acceptance. Native ``fold`` additionally seeds input preparation and the complete
model call independently; its MSA/dropout/diffusion defaults remain unchanged.
"""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

_driver = import_module(
    f"{__package__}._esmfold2_driver" if __package__ else "_esmfold2_driver"
)

_diagnostics = import_module(
    f"{__package__}._resident_diagnostics" if __package__ else "_resident_diagnostics"
)
_Diagnostics = _diagnostics._Diagnostics
_model_state = _diagnostics._model_state


def _compatibility(request: dict[str, Any]) -> str:
    settings = request["settings"]
    return json.dumps(
        {
            "backend": request["backend"],
            "model": request["model"],
            "dtype": settings["dtype"],
            "runtime": request["runtime"],
            "use_kernels": request.get("use_kernels", False),
            "num_loops": settings.get("num_loops", 3),
            "num_sampling_steps": settings.get("num_sampling_steps", 50),
        },
        sort_keys=True,
    )


def _input(request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if request["backend"] not in {"esmfold2-fast", "esmfold2-full"}:
        raise ValueError("ESMFold2 resident adapter received another backend")
    _driver.sample_count(request["settings"].get("samples_per_seed", 1))
    payload = json.loads(Path(request["input"]).read_text(encoding="utf-8"))
    if payload.get("pocket") or payload.get("templates"):
        raise ValueError("Pocket/PDB templates are unsupported by this ESM adapter")
    chains = payload.get("chains", [])
    if not chains or len({chain["id"] for chain in chains}) != len(chains):
        raise ValueError("Missing or duplicate ESMFold2 chain IDs")
    if any(chain.get("type") not in {"protein", "ligand"} for chain in chains):
        raise ValueError("Unsupported chain type")
    for name in ("model_snapshot", "esmc_snapshot"):
        if not Path(request["runtime"][name]).is_dir():
            raise FileNotFoundError(
                f"Pinned snapshot missing: {request['runtime'][name]}"
            )
    config = json.loads(
        (Path(request["runtime"]["model_snapshot"]) / "config.json").read_text()
    )
    if bool(config.get("msa_encoder", {}).get("enabled")) != (
        request["backend"] == "esmfold2-full"
    ):
        raise ValueError(
            "Bound folding checkpoint MSA capability differs from requested variant"
        )
    return payload, _driver.msa_fold_settings(payload, config, request["seed"])


class Adapter:
    """Keep one folding model and ESMC resident; build fresh task-local features."""

    def __init__(self, request: dict[str, Any]) -> None:
        """Validate the first request before importing or loading native models."""
        started = perf_counter()
        _input(request)
        self.compatibility = _compatibility(request)
        requested = request.get("use_kernels")
        self.selection = None
        if requested == "auto":
            policy = import_module(
                f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
            )
            self.selection = policy.resident_decision(request)
            if self.selection["selected_dtype"] != request["settings"]["dtype"]:
                raise ValueError(
                    "Allocated device selected a dtype outside the requested fold protocol"
                )
        fused = (
            self.selection["selected_kernel_backend"] == "fused"
            if self.selection
            else (requested in (True, "true"))
        )
        self.precision = (
            self.selection["selected_dtype"]
            if self.selection
            else request["settings"].get("dtype", "bf16")
        )
        self.initialization_timings = {
            "input_validation_seconds": perf_counter() - started
        }
        started = perf_counter()
        self.torch = import_module("torch")
        self.native = import_module("esm.models.esmfold2")
        self.msa_class = import_module("esm.utils.msa").MSA
        self.initialization_timings["native_import_seconds"] = perf_counter() - started
        if not self.torch.cuda.is_available():
            raise RuntimeError(
                "This profile requires CUDA; CPU fallback is not authorized"
            )
        # Include the first CUDA context creation in model/device initialization.
        started = perf_counter()
        self.model = _driver.load_folding_checkpoint(
            self.native.EsmFold2Model,
            request["runtime"]["model_snapshot"],
            self.torch,
            self.precision,
        )
        self.torch.cuda.synchronize()
        self.initialization_timings["folding_checkpoint_device_seconds"] = (
            perf_counter() - started
        )
        started = perf_counter()
        if self.model.config.esmc_config is None:
            self.model.load_esmc(
                request["runtime"]["esmc_snapshot"], precision=self.precision
            )
        self.model.set_kernel_backend("fused" if fused else None)
        self.torch.cuda.synchronize()
        self.initialization_timings["esmc_checkpoint_kernel_seconds"] = (
            perf_counter() - started
        )
        self.diagnostic_initial_state = (
            _model_state(self.model, self.torch)
            if request["runtime"].get("resident_diagnostics")
            else None
        )

    @contextmanager
    def _timed(self, timings: dict[str, Any], key: str):
        self.torch.cuda.synchronize()
        started = perf_counter()
        try:
            yield
        finally:
            self.torch.cuda.synchronize()
            timings[key] = timings.get(key, 0.0) + perf_counter() - started

    def _hooks(self, module: Any, timings: dict[str, Any], key: str) -> list[Any]:
        starts = []

        def before(_module, _args):
            self.torch.cuda.synchronize()
            starts.append(perf_counter())

        def after(_module, _args, _output):
            self.torch.cuda.synchronize()
            timings[key] = timings.get(key, 0.0) + perf_counter() - starts.pop()

        return [
            module.register_forward_pre_hook(before),
            module.register_forward_hook(after),
        ]

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run native fold once with its seed scopes and complete group of draws.

        Forward includes ESMC and MSA sampling. ESMC forward is a nested substage,
        not additive; LM token preparation/pooling remains inside total forward.
        Timing hooks retain no feature/output tensors and are removed on failure.
        """
        if _compatibility(request) != self.compatibility:
            raise ValueError(
                "Incompatible ESMFold2 resident checkpoint/runtime/settings"
            )
        if self.selection:
            policy = import_module(
                f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
            )
            policy.bind_resident_selection(self.selection, Path(request["out"]))
        timings: dict[str, Any] = {}
        with self._timed(timings, "input_validation_msa_read_seconds"):
            payload, msa_settings = _input(request)
            sequences = _driver.native_inputs(
                payload,
                self.native.ProteinInput,
                self.native.LigandInput,
                self.msa_class,
            )
            model_input = self.native.StructurePredictionInput(
                sequences=sequences,
                **(
                    {
                        "distogram_conditioning": _driver.native_distograms(
                            payload, self.native.DistogramConditioning
                        )
                    }
                    if payload.get("distogram_conditioning")
                    else {}
                ),
            )
        timer = self._timed
        builder_class: Any = self.native.ESMFold2InputBuilder

        class TimedBuilder(builder_class):
            def prepare_input(self, *args, **kwargs):
                with timer(timings, "native_features_seconds"):
                    return super().prepare_input(*args, **kwargs)

            def decode(self, *args, **kwargs):
                with timer(timings, "native_decode_seconds"):
                    return super().decode(*args, **kwargs)

        handles: list[Any] = []
        diagnostic = (
            _Diagnostics(self.model, self.torch, self.diagnostic_initial_state)
            if self.diagnostic_initial_state is not None
            else None
        )
        try:
            if diagnostic is not None:
                diagnostic.observe_model(self.model)
                diagnostic.observe_atom_reductions(
                    self.model.inputs_embedder.atom_attention_encoder
                )
            handles.extend(self._hooks(self.model, timings, "model_forward_seconds"))
            if self.model.esmc is not None:
                handles.extend(
                    self._hooks(self.model.esmc, timings, "esmc_forward_seconds")
                )
            trace = (
                _driver.observe_compute(Path(request["out"]).parent)
                if self.selection
                else nullcontext()
            )
            observed = (
                _diagnostics.diffusion_widths(
                    self.model.structure_head.diffusion_module
                )
                if "samples_per_seed" in request["settings"]
                else nullcontext()
            )
            with (
                observed as widths,
                self._timed(timings, "native_fold_seconds"),
                self.torch.inference_mode(),
                _driver.reference_precision(self.torch, self.precision),
                trace,
            ):
                result, chain_infos = _driver.fold_with_chain_infos(
                    TimedBuilder,
                    self.model,
                    model_input,
                    num_loops=request["settings"].get("num_loops", 3),
                    num_sampling_steps=request["settings"].get(
                        "num_sampling_steps", 50
                    ),
                    num_diffusion_samples=request["settings"].get(
                        "samples_per_seed", 1
                    ),
                    seed=request["seed"],
                    complex_id=payload.get("id", "prediction"),
                    **msa_settings,
                )
            if widths:
                timings["diffusion_forward_width_counts"] = dict(widths)
                timings["peak_diffusion_forward_width"] = max(widths)
            with self._timed(timings, "output_validation_write_seconds"):
                _driver.write_predictions(
                    result,
                    chain_infos,
                    payload,
                    Path(request["out"]),
                    consumed=_driver.consumption_receipt(payload, sequences),
                    samples_per_seed=request["settings"].get("samples_per_seed", 1),
                    seed=request["seed"],
                    num_loops=request["settings"].get("num_loops", 3),
                    num_sampling_steps=request["settings"].get(
                        "num_sampling_steps", 50
                    ),
                )
        finally:
            for handle in handles:
                handle.remove()
            if diagnostic is not None:
                # Keep multi-MB diagnostic records out of the bounded control socket.
                timings["diagnostics"] = diagnostic.finish(
                    self.model, Path(request["out"]) / "resident-diagnostics.json"
                )
        return timings
