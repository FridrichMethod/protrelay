"""Isolated Boltz2 resident inference using the pinned native data/model/writer.

Only the backend interpreter imports vendor modules. The parent owns claims,
acceptance, hashes, deadlines and process restarts; a prediction error is fatal to
this session. No native directory-level skip is treated as accepted evidence.

RNG is reset before each task, *after* model construction. Native CLI constructs
its model after seeding, consuming random numbers; therefore identical numeric
seeds need not reproduce historical CLI coordinates. This adapter and RNG_POLICY
must participate in model/task identity, including fresh-process comparisons.
The native v2 featurizer also deliberately uses its own fixed default_rng(42).
"""

from __future__ import annotations

import importlib
import json
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

RNG_POLICY = "boltz2-task-seed-after-model-init-v1"


def _identity(request: dict) -> str:
    """Bind model state without binding input-specific task lineage or mappings."""
    settings = request["settings"]
    identity = {
        key: request.get(key) for key in ("backend", "runtime", "use_kernels", "model")
    }
    identity["settings"] = {
        "dtype": settings["dtype"],
        "num_cycles": int(settings.get("num_cycles", 3)),
        "num_steps": int(settings.get("num_steps", 200)),
        "use_potentials": settings.get("use_potentials", True),
    }
    return json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    )


def prepare_kernels(request):
    policy = importlib.import_module(
        f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
    )
    return policy.prepare_resident_kernels(request)


class Adapter:
    """Keep one Boltz2 model on GPU; create task-local data and writer objects."""

    def __init__(self, request: dict, *, selection=None) -> None:
        """Load the frozen confidence checkpoint once, with native CLI defaults."""
        started = time.perf_counter()
        self.identity = _identity(request)
        requested = request.get("use_kernels")
        self.selection = None
        if requested == "auto":
            policy = importlib.import_module(
                f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
            )
            self.selection = selection or policy.resident_decision(request)
            policy.require_selected_dtype(self.selection, request["settings"]["dtype"])
        self.dtype = (
            self.selection["selected_dtype"]
            if self.selection
            else request["settings"].get("dtype", "bf16")
        )
        self.use_kernels = (
            self.selection["selected_kernel_backend"] == "fused"
            if self.selection
            else requested in (True, "true")
        )
        self.native = importlib.import_module("boltz.main")
        self.torch = self.native.torch
        imported = time.perf_counter()
        self.torch.set_grad_enabled(False)
        self.torch.set_float32_matmul_precision("highest")
        self.native.Chem.SetDefaultPickleProperties(
            self.native.Chem.PropertyPickleOptions.AllProps
        )
        for key in ("CUEQ_DEFAULT_CONFIG", "CUEQ_DISABLE_AOT_TUNING"):
            os.environ.setdefault(key, "1")
        runtime = request["runtime"]
        self.cache = Path(runtime["cache"]).expanduser().resolve()
        # The existing boltz_body CLI consumes this exact cache filename.
        self.checkpoint = (self.cache / "boltz2_conf.ckpt").resolve()
        declared = runtime.get("checkpoint") or runtime.get("assets", {}).get(
            "checkpoint"
        )
        if declared and Path(declared).expanduser().resolve() != self.checkpoint:
            raise ValueError(
                "Declared Boltz checkpoint differs from native cache checkpoint"
            )
        for asset in (self.checkpoint, self.cache / "mols"):
            if not asset.exists():
                raise FileNotFoundError(f"Precached Boltz asset is missing: {asset}")
        settings = request["settings"]
        diffusion = self.native.Boltz2DiffusionParams()
        diffusion.step_scale = 1.5
        steering = self.native.BoltzSteeringParams()
        steering.fk_steering = settings.get("use_potentials", True)
        steering.physical_guidance_update = settings.get("use_potentials", True)
        self.model = self.native.Boltz2.load_from_checkpoint(
            self.checkpoint,
            strict=True,
            predict_args={
                "recycling_steps": int(settings.get("num_cycles", 3)),
                "sampling_steps": int(settings.get("num_steps", 200)),
                "diffusion_samples": 1,
                "max_parallel_samples": None,
                "write_confidence_summary": True,
                "write_full_pae": True,
                "write_full_pde": False,
            },
            map_location="cpu",
            diffusion_process_args=asdict(diffusion),
            ema=False,
            use_kernels=self.use_kernels,
            pairformer_args=asdict(self.native.PairformerArgsV2()),
            msa_args=asdict(
                self.native.MSAModuleArgs(
                    subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True
                )
            ),
            steering_args=asdict(steering),
        )
        self.model.setup("predict")
        self.model.eval()
        self.device = self.torch.device("cuda:0")
        self.model.to(self.device)
        self.torch.cuda.synchronize()
        self.initialization_timings = {
            "import_s": imported - started,
            "checkpoint_and_device_s": time.perf_counter() - imported,
        }
        self.completed = 0

    def _prepare(self, request: dict) -> tuple[Path, Any, Any]:
        """Use native input parsing and one-record loader without online MSA."""
        source = Path(request["input"]).expanduser().resolve()
        if not source.is_file():
            raise ValueError("Resident Boltz requires exactly one prepared input file")
        output = (
            Path(request["out"]).expanduser().resolve() / f"boltz_results_{source.stem}"
        )
        # A retry gets a fresh worker attempt directory; never let vendor skips
        # authorize stale outputs or stale processed inputs.
        output.mkdir(parents=True, exist_ok=False)
        self.native.process_inputs(
            data=self.native.check_inputs(source),
            out_dir=output,
            ccd_path=self.cache / "ccd.pkl",
            mol_dir=self.cache / "mols",
            use_msa_server=False,
            msa_server_url="https://api.colabfold.com",
            msa_pairing_strategy="greedy",
            msa_server_username=None,
            msa_server_password=None,
            api_key_header=None,
            api_key_value=None,
            boltz2=True,
            preprocessing_threads=1,
            max_msa_seqs=8192,
        )
        processed = output / "processed"
        manifest = self.native.Manifest.load(processed / "manifest.json")
        if len(manifest.records) != 1 or any(r.affinity for r in manifest.records):
            raise ValueError("Resident Boltz requires one structure-only complex")
        optional = {
            key: processed / directory if (processed / directory).exists() else None
            for key, directory in (
                ("constraints_dir", "constraints"),
                ("template_dir", "templates"),
                ("extra_mols_dir", "mols"),
            )
        }
        data = self.native.Boltz2InferenceDataModule(
            manifest=manifest,
            target_dir=processed / "structures",
            msa_dir=processed / "msa",
            mol_dir=self.cache / "mols",
            num_workers=2,
            override_method=None,
            **optional,
        )
        writer = self.native.BoltzWriter(
            data_dir=processed / "structures",
            output_dir=output / "predictions",
            output_format="mmcif",
            boltz2=True,
            write_embeddings=False,
        )
        return output, data, writer

    def predict(self, request: dict) -> dict:
        """Predict one complex and report synchronized phase boundaries.

        Native Trainer uses inference_mode=True and bf16-mixed. Calling its
        standalone predict_step with matching contexts avoids Trainer teardown,
        which would otherwise move the resident model back to CPU each task.
        Native datamodule transfer and writer retain chain/residue mappings.
        """
        if _identity(request) != self.identity:
            raise ValueError("Incompatible request cannot reuse resident Boltz model")
        if self.selection:
            policy = importlib.import_module(
                f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
            )
            policy.bind_resident_selection(self.selection, Path(request["out"]))
        samples = request["settings"].get("samples_per_seed", 1)
        limit = request["settings"].get("max_parallel_samples")
        if type(samples) is not int or samples < 1:
            raise ValueError("samples_per_seed must be a positive integer")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_parallel_samples must be a positive integer")
        self.model.predict_args.update(
            diffusion_samples=samples, max_parallel_samples=limit
        )
        started = time.perf_counter()
        self.native.seed_everything(int(request["seed"]))
        output, data, writer = self._prepare(request)
        loader = data.predict_dataloader()
        iterator = iter(loader)
        try:
            batch = next(iterator)
        except StopIteration as exc:
            raise RuntimeError("Native Boltz produced no input batch") from exc
        batch = data.transfer_batch_to_device(batch, self.device, 0)
        self.torch.cuda.synchronize()
        prepared = time.perf_counter()
        compute = (
            importlib.import_module(
                f"{__package__}._native_compute" if __package__ else "_native_compute"
            )
            if self.selection
            else None
        )
        scope = (
            compute.NativeCompute(Path(request["out"]).parent / "native-compute.json")
            if compute
            else nullcontext()
        )
        cast = (
            self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16)
            if self.dtype == "bf16"
            else nullcontext()
        )
        observed = nullcontext()
        if "samples_per_seed" in request["settings"]:
            draws = importlib.import_module(
                f"{__package__}._boltz_draws" if __package__ else "_boltz_draws"
            )
            observed = draws.observe_draws(
                self.native, Path(request["out"]), samples, int(request["seed"])
            )
        with observed:
            with self.torch.inference_mode(), cast, scope as trace:
                if trace is not None and self.use_kernels:
                    importlib.import_module("cuequivariance_torch.primitives.triangle")
                    trace.watch_cueq()
                with trace.forward() if trace is not None else nullcontext():
                    prediction = self.model.predict_step(batch, batch_idx=0)
                    if prediction.get("exception"):
                        raise RuntimeError(
                            "Boltz native predict_step failed (including CUDA out of memory)"
                        )
            self.torch.cuda.synchronize()
            forwarded = time.perf_counter()
            writer.write_on_batch_end(None, self.model, prediction, [0], batch, 0, 0)
        if writer.failed:
            raise RuntimeError("Boltz native writer reported a failed prediction")
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            raise RuntimeError("Native Boltz yielded more than one complex")
        self.torch.cuda.synchronize()
        finished = time.perf_counter()
        # No batches, writers, loaders or prediction tensors are kept on self.
        self.completed += 1
        return {
            "rng_policy": RNG_POLICY,
            "output": str(output),
            "seed": int(request["seed"]),
            "diffusion_samples": samples,
            "session_task_index": self.completed,
            "warmup": self.completed == 1,
            "timings": {
                "preprocessing_features_and_transfer_s": prepared - started,
                "model_predict_step_s": forwarded - prepared,
                "output_s": finished - forwarded,
                "task_s": finished - started,
            },
        }
