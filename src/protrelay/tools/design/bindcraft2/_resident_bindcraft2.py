"""Run the pinned BC2 launcher with resident AF2 and MPNN model instances."""

from __future__ import annotations

import importlib
import json
import os
import runpy
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import _bindcraft2_driver as driver

RNG_POLICY = "bindcraft2-native-campaign-and-initial-model-keys-v1"


class _Models:
    """Cache exact native constructor calls and restore their initial campaign state."""

    def __init__(self):
        self.entries = {}
        self.loads = {}
        self.used = set()
        self.role_loads = {}

    def constructor(self, cls, *, mpnn=False):
        def construct(**kwargs):
            # The pinned campaign passes an explicit model subset to the design
            # AF2 constructor. The validation constructor takes its full presets.
            role = "mpnn" if mpnn else "design" if "models" in kwargs else "validation"
            key = (cls, role, json.dumps(kwargs, sort_keys=True, allow_nan=False))
            if key not in self.entries:
                model = cls(**kwargs)
                # Reset the campaign controls and route observations before the
                # first native preflight for the next target. Keep model parameters,
                # runners and compiled callables resident.
                state = {
                    name: getattr(model, name)
                    for name in (
                        "key",
                        "dropout",
                        "last_attention_backend",
                        "shape_attention_backend",
                        "shape_subbatch_size",
                        "compiled_shapes",
                        "executed_lengths",
                        "models",
                        "num_recycle",
                        "target_flexibility",
                        "large_complex_initialization",
                        "temperature",
                    )
                    if hasattr(model, name)
                }
                self.entries[key] = model, state
                self.role_loads[role] = self.role_loads.get(role, 0) + 1
                self.loads[cls.__name__] = self.loads.get(cls.__name__, 0) + 1
            model, state = self.entries[key]
            for name, value in state.items():
                setattr(
                    model,
                    name,
                    value.copy() if isinstance(value, (dict, set)) else value,
                )
            self.used.add(key)
            return model

        return construct

    def finish(self):
        self.entries = {k: v for k, v in self.entries.items() if k in self.used}
        used_by_role = dict(Counter(role for _, role, _ in self.used))
        self.used.clear()
        return used_by_role


def _apply_vendor_environment(source):
    """Apply the XLA settings that BindCraft2 sets on import, before JAX initializes here.

    ``bindcraft/__init__.py`` turns XLA preallocation off, extends XLA_FLAGS and imports no
    JAX. The probe processes and the cold driver import the package before their backend
    exists, while the resident initializes JAX before the driver imports it. A source
    without the package is left to the driver, which refuses it.
    """
    source = Path(source).resolve()
    if not (source / "bindcraft/__init__.py").is_file():
        return
    cache = "JAX_COMPILATION_CACHE_DIR"
    configured = cache in os.environ
    with patch.object(sys, "path", [str(source), *sys.path]):
        importlib.import_module("bindcraft")
    # The package also defaults a persistent compile cache, which JAX would read at import.
    # The resident keeps only a cache that its job configured.
    if not configured:
        os.environ.pop(cache, None)


def prepare_kernels(request):
    """Select the kernels, then leave this process ready to initialize JAX."""
    argv = request["native_argv"]
    source = request.get("runtime", {}).get("source_dir")
    selection = None
    if "--compute-driver" in argv:
        path = Path(argv[argv.index("--compute-driver") + 1])
        compute = runpy.run_path(str(path))
        selection = compute["select_policy"](Path(source))
    # After the probes: they inherit the job's environment and apply the settings themselves.
    if source is not None:
        _apply_vendor_environment(source)
    return selection


class Adapter:
    """Delegate task preparation and observed native execution to the frozen driver."""

    def __init__(self, request, *, selection=None):
        self.models = _Models()
        self.compute = None
        self.compute_path = None
        argv = request["native_argv"]
        if "--compute-driver" in argv:
            self.compute_path = argv[argv.index("--compute-driver") + 1]
            self.compute = runpy.run_path(str(Path(self.compute_path)))
            decision = selection or prepare_kernels(request)

            def checked_selection(source):
                if decision["device"] != self.compute["allocated_device"]():
                    raise RuntimeError("BC2 CUDA device differs from its kernel selection")
                return decision

            checked_selection(Path(request["runtime"]["source_dir"]))
            self.compute["select_policy"] = checked_selection

    def _launch(self, cold_launch, source, args, settings, receipt):
        from bindcraft import MPNN_stage, campaign, model_weights

        launch = campaign.launch_campaign

        def launch_with_models(*args, **kwargs):
            # The cold driver has installed the task-local JAX observer on the
            # real model type by the time this native function is called.
            with ExitStack() as constructors:
                for name in ("AlphaFoldDesignModel", "ProteinMPNNSequenceModel"):
                    cls = getattr(campaign, name)
                    constructors.enter_context(
                        patch.object(
                            campaign,
                            name,
                            self.models.constructor(
                                cls, mpnn=name == "ProteinMPNNSequenceModel"
                            ),
                        )
                    )
                return launch(*args, **kwargs)

        # Restore all listener bindings even if input preparation or inference
        # fails. Closures must never retain a previous task's output directory.
        hooks = [
            (model_weights, "download_alphafold_parameters"),
            (campaign, "read_settings"),
            (campaign, "run_trajectory"),
            (campaign, "scored_trajectory_metrics"),
            (campaign, "redesign_and_validate_binders"),
            (campaign, "rank_accepted_designs"),
            (MPNN_stage, "decode_sequence_candidates"),
            (MPNN_stage, "predict_validation_ensemble"),
            (campaign.AlphaFoldDesignModel, "_compiled_complex_prediction"),
            (campaign.AlphaFoldDesignModel, "_compiled_sequence_gradients"),
        ]
        with ExitStack() as stack:
            for owner, key in hooks:
                stack.enter_context(patch.object(owner, key, getattr(owner, key)))
            stack.enter_context(
                patch.object(campaign, "launch_campaign", launch_with_models)
            )
            return cold_launch(source, args, settings, receipt)

    def predict(self, request):
        previous = dict(self.models.loads)
        previous_roles = dict(self.models.role_loads)
        cold_launch = driver._launch

        def launch(source, args, settings, receipt):
            return self._launch(cold_launch, source, args, settings, receipt)

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(sys, "path", sys.path.copy()))
            stack.enter_context(patch.object(driver, "_launch", launch))
            if self.compute is not None:
                # The driver loads its own shared modules through the same name.
                stack.enter_context(
                    patch.object(
                        driver,
                        "runpy",
                        SimpleNamespace(
                            run_path=lambda path: (
                                self.compute if path == self.compute_path else runpy.run_path(path)
                            )
                        ),
                    )
                )
            driver.main(request["native_argv"])
        used = self.models.finish()
        return {
            "checkpoint_initializations_by_role": {
                name: count - previous_roles.get(name, 0)
                for name, count in self.models.role_loads.items()
            },
            "total_checkpoint_initializations_by_role": dict(self.models.role_loads),
            "used_model_instances_by_role": used,
            "checkpoint_initializations": {
                name: count - previous.get(name, 0)
                for name, count in self.models.loads.items()
            },
            "total_checkpoint_initializations": dict(self.models.loads),
        }
