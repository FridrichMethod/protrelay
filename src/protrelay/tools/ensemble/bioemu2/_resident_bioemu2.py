"""Resident BioEmu2 inference with per-system MSA and embedding rebuilds."""

import json
from pathlib import Path

from ._bioemu2_driver import Runtime, run


class Adapter:
    def __init__(self, request):
        spec = json.loads(Path(request["input"]).read_text())
        self.runtime = Runtime(spec)
        self.initialization_timings = {
            "checkpoint": spec["model_identity"]["assets"]["checkpoint"]
        }

    def predict(self, request):
        output = Path(request["out"])
        run(Path(request["input"]), output, self.runtime)
        receipt = json.loads((output / "receipt.json").read_text())
        return {"request_sha256": receipt["request_sha256"], "runs": receipt["runs"]}
