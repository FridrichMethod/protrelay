"""Keep one pinned OpenDDE inference runner across offline, B=1 requests.

Every request runs the native ``run_jobs`` over the one job of its input JSON. The
``use_kernels`` policy selects one route for the allocated device: OpenDDE-Kernel,
cuEquivariance or the PyTorch reference. On the OpenDDE-Kernel route the resident
enters the native ``opendde_kernel_inference_context`` before it constructs the
runner and holds it for the life of the process, as the native ``main`` holds it for
its jobs.

An installation prebuilt with ``prebuild.sh`` holds OpenDDE-Kernel's CUDA core and
``sm80`` member, so a run compiles no CUDA code. The resident turns off the kernel's own
core build before the isolated smoke and the model load, unless the caller set
``OPENDDE_KERNEL_AUTO_BUILD``. On the OpenDDE-Kernel route it refuses, before it builds a
model, any core that was not built for this PyTorch (``_native_core``).
"""

from __future__ import annotations

import importlib
import os
import shlex
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

from . import _kernel_policy, _native_core, _opendde_driver

RNG_POLICY = "opendde-native-per-job-seed-v1"


def _forbid_core_compilation():
    """Make OpenDDE-Kernel load a prebuilt core or fail, in this process and its children."""
    os.environ.setdefault("OPENDDE_KERNEL_AUTO_BUILD", "0")


def prepare_kernels(request):
    """Select the kernel route before this process claims a CUDA context."""
    _forbid_core_compilation()
    return _kernel_policy.prepare_resident_kernels(request)


class Adapter:
    """Retain verified weights and rebind the input pipeline for every complex."""

    def __init__(self, request, *, selection=None):
        self.binding = _opendde_driver.asset_binding(request["runtime"])
        model_name = request["model"]["name"]
        source = _opendde_driver.verify_binding(self.binding, model_name=model_name)
        self.model = {
            "name": model_name,
            "source_sha": self.binding["source_sha"],
            "checkpoint_sha256": self.binding["assets"]["checkpoint"]["sha256"],
        }
        for field, value in request["model"].items():
            if self.model.get(field) != value:
                raise ValueError(f"OpenDDE prepared model {field} conflicts with verified binding")
        # OpenDDE reads LAYERNORM_TYPE when it imports its model. Its fast LayerNorm
        # compiles into the source tree on first use, so the resident keeps the
        # PyTorch LayerNorm.
        os.environ["LAYERNORM_TYPE"] = "torch"
        _forbid_core_compilation()
        self.native = _opendde_driver.offline_runner(source)
        self.native.init_logging()
        self.selection = None
        policy = _kernel_policy.normalize_policy(request["use_kernels"])
        if policy == "auto":
            self.selection = selection or _kernel_policy.resident_decision(request)
            _kernel_policy.require_selected_dtype(self.selection, request["settings"]["dtype"])
            self.route = self.selection["selected_route"]
        elif policy == "true":
            self.route = _kernel_policy.forced_route(request)
        else:
            self.route = "reference"
        native_kernel = self.route == "opendde_kernel"
        os.environ["OPENDDE_KERNEL"] = "1" if native_kernel else "0"
        if native_kernel:
            import torch

            cc = tuple(torch.cuda.get_device_capability(0))
            _native_core.require_packaged_objects(cc)
            os.environ["LIFERNEL_FLASHPAIRFORMER_MEMBER"] = (
                _kernel_policy.OPENDDE_KERNEL_MEMBERS[cc]
            )
        args = _opendde_driver.native_arguments(
            request["input"],
            request["out"],
            self.binding,
            request["seed"],
            model_name=model_name,
            samples=request["settings"]["samples_per_seed"],
            guided=request["guided"],
            kernel="torch" if self.route == "reference" else "cuequivariance",
            settings=request["settings"],
        )
        configs = self.native.build_inference_config(
            arg_str=shlex.join(args[1:]), fill_required_with_null=True
        )
        if (
            configs.model_name != model_name
            or Path(configs.load_checkpoint_path) != Path(self.binding["assets"]["checkpoint"]["path"])
        ):
            raise ValueError("OpenDDE native config selects another model or checkpoint")
        # Held for the life of the process: leaving it restores the environment and the
        # runner hooks that the constructed runner depends on.
        self.native_context = ExitStack()
        if native_kernel:
            self.native_context.enter_context(
                self.native.opendde_kernel_inference_context(configs)
            )
        runner_type = self.native.InferenceRunner
        original_load = runner_type.load_checkpoint
        with patch.object(
            runner_type, "load_checkpoint", autospec=True, side_effect=original_load
        ) as load:
            self.runner = runner_type(configs)
        if self.runner.configs.dtype != request["settings"]["dtype"]:
            raise ValueError(
                "Effective OpenDDE dtype differs from requested fold protocol"
            )
        if load.call_count != 1:
            raise RuntimeError(
                f"OpenDDE initialized its checkpoint {load.call_count} times"
            )
        if self.runner.device.type != "cuda":
            raise RuntimeError("Resident OpenDDE requires a single CUDA device")
        if self.runner.model.configs is not self.runner.configs:
            raise RuntimeError("OpenDDE model and runner no longer share one config object")
        self.initialization_timings = {
            "runner_class": type(self.runner).__name__,
            "checkpoint_loads": load.call_count,
            "kernel_route": self.route,
        }

    def _bind_request(self, request):
        """Point the retained runner at one request and return the configs it runs with."""
        # The model and featurizer share the runner's config object, so the request fields are
        # written into it. Every request rewrites each of them, and the native predict sets the
        # length-based skip_amp fields on every call.
        configs = self.runner.configs
        configs.input_json_path = request["input"]
        configs.dump_dir = request["out"]
        configs.seeds = [request["seed"]]
        configs.sample_diffusion.N_sample = request["settings"]["samples_per_seed"]
        configs.sample_diffusion.guidance["enable"] = request["guided"]
        self.runner.dumper.base_dir = request["out"]
        self.runner.error_dir = str(Path(request["out"]) / "ERR")
        return configs

    def _jobs(self, request):
        """Return the one native job of a request."""
        jobs = self.native.load_inference_jobs(request["input"])
        if len(jobs) != 1:
            raise RuntimeError(f"OpenDDE expected one job in the input, found {len(jobs)}")
        return jobs

    def predict(self, request):
        """Run the native feature, seed, diffusion and output lifecycle for one owner."""
        if self.binding != _opendde_driver.asset_binding(request["runtime"]):
            raise ValueError(
                "OpenDDE source or asset binding changed in a resident session"
            )
        if any(self.model.get(key) != value for key, value in request["model"].items()):
            raise ValueError("OpenDDE model changed in a resident session")
        configs = self._bind_request(request)
        trace = nullcontext(None)
        if self.selection is not None:
            _kernel_policy.bind_resident_selection(self.selection, Path(request["out"]))
            from ._native_compute import NativeCompute

            trace = NativeCompute(Path(request["out"]).parent / "native-compute.json")
        with trace as active:
            calls_before = self._flashpairformer_calls()
            if active:
                if self.route != "reference":
                    importlib.import_module("cuequivariance_torch.primitives.triangle")
                    active.watch_cueq()
                active.watch_forward(type(self.runner), "predict")
            native_forward = self.runner.predict
            features = []
            jobs = self._jobs(request)

            def observed(data):
                dimensions = {
                    key: int(data[key])
                    for key in ("N_asym", "N_token", "N_atom", "N_msa")
                }
                # Features carry no sample name; the one job names the sample.
                features.append({"sample_name": str(jobs[0]["name"]), **dimensions})
                return native_forward(data)

            with patch.object(self.runner, "predict", new=observed):
                self.runner.run_jobs(jobs)
            if len(features) != 1:
                raise RuntimeError(
                    f"OpenDDE expected one complex forward, saw {len(features)}"
                )
            if active and self.route == "opendde_kernel":
                observation, dispatched = self._kernel_report(calls_before)
                active.report("opendde_kernel", observation, fused=dispatched)
        return {
            "input_json": configs.input_json_path,
            "native_features": features[0],
            "dump_dir": configs.dump_dir,
            "dtype": configs.dtype,
            "complex_batch_size": 1,
            "samples_per_seed": configs.sample_diffusion.N_sample,
            "seeds": configs.seeds,
            "sorted_by_ranking_score": configs.sorted_by_ranking_score,
            "guidance": configs.sample_diffusion.guidance["enable"],
            "rigid_contact": configs.sample_diffusion.guidance["rigid"]["contact"],
            "resolved_model": dict(self.model),
            "num_cycles": configs.model.N_cycle,
            "num_steps": configs.sample_diffusion.N_step,
            "native_draw_chunk_size": configs.infer_setting.sample_diffusion_chunk_size,
            "kernel_route": self.route,
        }

    def _flashpairformer_calls(self):
        if self.route != "opendde_kernel":
            return {}
        from opendde_kernel.ops.flashpairformer_attention import (
            flashpairformer_attention_calls,
        )

        return flashpairformer_attention_calls()

    def _kernel_report(self, before):
        """Report the members OpenDDE-Kernel resolved and the calls this request made."""
        from opendde_kernel import arch

        after = self._flashpairformer_calls()
        calls = {key: after[key] - before.get(key, 0) for key in after}
        report = arch.report(0)
        observation = {
            "families": {
                name: {key: family.get(key) for key in ("member", "reason", "rejected")}
                for name, family in report["families"].items()
            },
            "import_errors": report["import_errors"],
            "flashpairformer_calls": calls,
        }
        member = report["families"].get("flashpairformer", {}).get("member")
        return observation, bool(member and calls.get(member, 0) > 0)
