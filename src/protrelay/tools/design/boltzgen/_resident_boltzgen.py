"""Keep the BoltzGen design checkpoint resident across native one-design runs."""

from __future__ import annotations

import sys
import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from . import _boltzgen_driver, _kernel_policy

RNG_POLICY = "boltzgen-task-seed-after-checkpoint-v1"


prepare_kernels = _kernel_policy.prepare_resident_kernels


class Adapter:
    """Reuse only weights; each native CLI run builds its own data, trainer, hooks and writer."""

    def __init__(self, request, *, selection=None):
        from boltzgen.cli import boltzgen
        from boltzgen.data.feature.featurizer import Featurizer
        from boltzgen.model.models.boltz import Boltz
        from boltzgen.model.modules.diffusion import AtomDiffusion
        from boltzgen.model.modules.masker import BoltzMasker
        from pytorch_lightning.strategies import SingleDeviceStrategy

        self.selection = (
            (selection or _kernel_policy.resident_decision(request))
            if request["use_kernels"] == "auto"
            else None
        )
        if self.selection is not None:
            _kernel_policy.require_selected_dtype(self.selection, request["settings"]["dtype"])
        self.checkpoint = Path(request["runtime"]["checkpoint"]).resolve(strict=True)
        self.model_class = Boltz
        self.load_checkpoint = Boltz.load_from_checkpoint
        self.strategy = SingleDeviceStrategy
        self.teardown = SingleDeviceStrategy.teardown
        self.model = None
        self.load_args = None
        self.loads = 0
        self.uses = 0
        # The standalone driver installs closures that capture an individual task's
        # projection masks, output directory, protocol receipt and native functions.
        self.hooks = (
            (Featurizer, "process"),
            (AtomDiffusion, "sample"),
            (BoltzMasker, "forward"),
            (boltzgen, "get_artifact_path"),
            (boltzgen, "configure_command"),
            (boltzgen, "execute_command"),
            (boltzgen.hydra.utils, "instantiate"),
        )

    def _model_for(self, path, *, seed, **kwargs):
        from pytorch_lightning import seed_everything

        if Path(path).resolve(strict=True) != self.checkpoint:
            raise ValueError("Native BoltzGen selected a different design checkpoint")
        if self.model is None:
            self.model = self.load_checkpoint(path, **kwargs)
            self.load_args = deepcopy(kwargs)
            self.loads += 1
        elif kwargs != self.load_args:
            raise ValueError(
                "BoltzGen checkpoint configuration changed inside a resident group"
            )
        if self.model.checkpoints:
            raise ValueError(
                "Resident design requires one selected BoltzGen checkpoint"
            )
        self.uses += 1
        self.model.inference_counter = 0
        seed_everything(seed, workers=True)
        return self.model

    def _teardown_on_device(self, strategy):
        # Keep all the native trainer teardown hooks except the host transfer of
        # these specific weights. A fresh native trainer owns each input and writer.
        if self.model is None or strategy.lightning_module is not self.model:
            raise RuntimeError("Unexpected model in single-device BoltzGen teardown")
        with patch.object(self.model, "cpu", lambda: self.model):
            return self.teardown(strategy)

    def predict(self, request):
        output = Path(request["out"])
        argv = list(request["native_argv"])
        if (
            argv[argv.index("run") + 1] != request["input"]
            or Path(argv[argv.index("--output") + 1]) != output
            or int(argv[argv.index("--seed") + 1]) != request["seed"]
        ):
            raise ValueError(
                "BoltzGen native argv differs from the task input, output or seed"
            )
        if not output.is_dir() or any(output.iterdir()):
            raise ValueError(
                "BoltzGen requires an empty task-owned native output directory"
            )
        if self.selection is not None:
            _kernel_policy.bind_resident_selection(self.selection, output)
            argv[:0] = [
                "--kernel-selection",
                str(output.parent / "kernel-selection.json"),
            ]
        loads_before = self.loads
        uses_before = self.uses
        started = time.monotonic()
        with ExitStack() as scope:
            for owner, name in self.hooks:
                scope.callback(setattr, owner, name, getattr(owner, name))
            scope.enter_context(patch.object(sys, "argv", ["boltzgen-driver", *argv]))
            scope.enter_context(
                patch.object(
                    self.model_class,
                    "load_from_checkpoint",
                    staticmethod(
                        lambda path, **kw: self._model_for(
                            path, seed=request["seed"], **kw
                        )
                    ),
                )
            )
            scope.enter_context(
                patch.object(
                    self.strategy,
                    "teardown",
                    lambda strategy: self._teardown_on_device(strategy),
                )
            )
            try:
                _boltzgen_driver.main()
            finally:
                if self.model is not None:
                    self.model.trainer = None
        if (
            self.uses != uses_before + 1
            or self.model is None
            or self.model.inference_counter != 1
        ):
            raise RuntimeError(
                "Native BoltzGen did not complete exactly one design prediction"
            )
        if self.model.device.type != "cuda":
            raise RuntimeError("BoltzGen checkpoint left its resident CUDA device")
        return {
            "task_id": request["task_id"],
            "input": request["input"],
            "output": str(output),
            "seed": request["seed"],
            "rng_policy": RNG_POLICY,
            "checkpoint_loads": self.loads - loads_before,
            "session_checkpoint_loads": self.loads,
            "native_design_seconds": time.monotonic() - started,
        }
