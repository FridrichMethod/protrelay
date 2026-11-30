"""Task-local scoring requests on one loaded ESM3dG or SaProtdG ensemble."""

from __future__ import annotations

import json
import os
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from ._stability_driver import Ensemble


class Adapter:
    def __init__(self, request):
        runtime = request["runtime"]
        cache = Path(runtime["cache"]).resolve()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HOME"] = str(cache)
        for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            os.environ[key] = str(cache / "hub")
        model = {"esm3dg": "esm3", "saprotdg": "saprot"}[request["backend"]]
        self.ensemble = Ensemble(model, request["ensemble"], runtime["weights"])
        self.initialization_timings = {
            "ensemble_checkpoints": self.ensemble.checkpoint_receipts,
            "torch_loads": self.ensemble.initial_loads,
        }

    def predict(self, request):
        structure = Path(request["input"]).resolve(strict=True)
        directory = Path(request["out"]).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        if self.ensemble.model == "saprot":
            # The single-threaded native tokenizer writes PID-named files in cwd
            # and interpolates both executable and input into a shell command.
            executable = Path(request["runtime"]["foldseek"]).resolve(strict=True)
            if structure.suffix.lower() not in {".pdb", ".cif"}:
                raise ValueError("SaProt requires a PDB or CIF scoring structure")
            with TemporaryDirectory(dir=directory) as scratch, chdir(scratch):
                local = Path("input" + structure.suffix.lower())
                local.symlink_to(structure)
                Path("foldseek").symlink_to(executable)
                record = self.ensemble.score(
                    local, **request["scoring"], foldseek="./foldseek"
                )
        else:
            record = self.ensemble.score(structure, **request["scoring"], foldseek=None)
        path = directory / f"{structure.stem}_stability.json"
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
        return {
            "structure_sha256": record["consumed"]["structure"]["sha256"],
            "ensemble_predictions": len(record["checkpoint_predictions"]),
            "torch_loads": record["consumed"]["torch_loads"],
        }
