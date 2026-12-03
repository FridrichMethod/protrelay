"""Task-local scoring requests on one loaded ESM3dG or SaProtdG ensemble."""

from __future__ import annotations

import json
from pathlib import Path

from ._stability_driver import Ensemble, bind_cache, bound_paths, score_structure


class Adapter:
    def __init__(self, request):
        runtime = request["runtime"]
        bind_cache(runtime["cache"])
        bound_paths(request["model"], request["ensemble"], runtime)
        self.ensemble = Ensemble(request["model"], request["ensemble"], runtime["weights"])
        self.initialization_timings = {
            "ensemble_checkpoints": self.ensemble.checkpoint_receipts,
            "torch_loads": self.ensemble.initial_loads,
        }

    def predict(self, request):
        structure = Path(request["input"]).resolve(strict=True)
        directory = Path(request["out"]).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        record = score_structure(
            self.ensemble, structure, directory, foldseek=request["runtime"].get("foldseek"),
            **request["scoring"],
        )
        path = directory / f"{structure.stem}_stability.json"
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
        return {
            "structure_sha256": record["consumed"]["structure"]["sha256"],
            "ensemble_predictions": len(record["checkpoint_predictions"]),
            "torch_loads": record["consumed"]["torch_loads"],
        }
