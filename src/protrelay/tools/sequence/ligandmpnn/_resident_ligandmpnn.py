"""Resident LigandMPNN inference in the isolated vendor interpreter."""

from __future__ import annotations

import hashlib
import importlib
import json
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

RNG_POLICY = "ligandmpnn-native-draw-seed-after-model-init-v1"
# This module runs inside the vendor process and cannot import protrelay, so it reads the
# schema 2 lock.json beside it with the standard library instead of protrelay.revisions.
ADAPTER_API = frozenset({1})
SCHEMA_VERSION = 2


def _registered_drivers(lock_path: Path) -> list[tuple[str, object, str]]:
    """Return (id, adapter_api, sha256 of upstream run.py) for each registered revision."""
    try:
        document = json.loads(lock_path.read_text(encoding="utf-8"))
        if document["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
        drivers = []
        for revision in document["revisions"]:
            guarded = revision.get("guarded_files")
            if (
                guarded is not None
                and guarded["root"] == "."
                and "run.py" in guarded["files"]
            ):
                drivers.append(
                    (
                        revision["id"],
                        revision["adapter_api"],
                        guarded["files"]["run.py"],
                    )
                )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(
            f"Cannot use the LigandMPNN revision lock {lock_path}: {error}"
        ) from error
    return drivers


def _require_registered(digest: str, lock_path: Path) -> None:
    """Refuse a run.py whose digest no supported registered revision declares."""
    drivers = _registered_drivers(lock_path)
    matching = [(name, api) for name, api, known in drivers if known == digest]
    if not matching:
        registered = ", ".join(f"{name}={known}" for name, _, known in drivers)
        raise ValueError(
            "Unsupported LigandMPNN run.py for resident execution: "
            f"sha256 {digest} is not registered; registered: {registered}"
        )
    if not any(type(api) is int and api in ADAPTER_API for _, api in matching):
        name, api = matching[0]
        raise ValueError(
            f"LigandMPNN revision {name} needs adapter_api {api!r}; "
            f"this adapter supports {sorted(ADAPTER_API)}"
        )


def _load_driver(source: Path, lock_path: Path | None = None) -> dict:
    """Expose the registered CLI's argument parser, model loader and inference loop."""
    driver = source / "run.py"
    original = driver.read_bytes()
    _require_registered(
        hashlib.sha256(original).hexdigest(),
        lock_path or Path(__file__).with_name("lock.json"),
    )
    patch = Path(__file__).with_name("_ligandmpnn_resident.patch").resolve()
    with tempfile.TemporaryDirectory(prefix="protrelay-ligandmpnn-") as directory:
        path = Path(directory) / "run.py"
        path.write_bytes(original)
        subprocess.run(
            ["git", "apply", "--no-index", str(patch)],
            cwd=directory,
            check=True,
            timeout=30,
        )
        sys.path.insert(0, str(source))
        try:
            return runpy.run_path(str(path))
        finally:
            sys.path.pop(0)


class Adapter:
    """Keep the checkpoint loaded while the native runner handles each backbone."""

    def __init__(self, request: dict) -> None:
        import torch

        rt = request["runtime"]
        self.driver = _load_driver(Path(rt["source_dir"]).resolve(strict=True))
        self.parser = self.driver["argument_parser"]()
        self.checkpoint = str(Path(rt["assets"]["checkpoint"]).resolve(strict=True))
        self.policy = importlib.import_module(f"{__package__}._kernel_policy")
        self.model_type = request["model_type"]
        self.use_side_chain_context = request["use_side_chain_context"]
        self.selection = None
        if request["use_kernels"] == "auto":
            selection_path = Path(request["out"]).parent / "kernel-selection.json"
            self.selection = self.policy.decision("ligandmpnn", "fp32", selection_path)
        started = time.monotonic()
        with patch.object(torch, "load", wraps=torch.load) as loads:
            self.loaded = self.driver["load_models"](
                self._arguments(), torch.device("cuda")
            )
        consumed = [str(Path(call.args[0]).resolve()) for call in loads.call_args_list]
        if consumed != [self.checkpoint]:
            raise ValueError(f"Unexpected LigandMPNN checkpoint load(s): {consumed}")
        torch.cuda.synchronize()
        self.initialization_timings = {
            "checkpoint": self.checkpoint,
            "model_loads": len(consumed),
            "model_load_seconds": time.monotonic() - started,
        }

    def _arguments(self):
        return self.parser.parse_args(
            [
                "--model_type",
                self.model_type,
                f"--checkpoint_{self.model_type}",
                self.checkpoint,
                "--ligand_mpnn_use_side_chain_context",
                str(int(self.use_side_chain_context)),
            ]
        )

    def predict(self, request: dict) -> dict:
        """Run the entire declared temperature/seed schedule in task-owned paths."""
        input_path = str(Path(request["input"]).resolve(strict=True))
        out = Path(request["out"])
        if self.selection is not None:
            self.policy.bind_resident_selection(self.selection, out)
        rows = []
        for index, group in enumerate(request["draw_plan"]):
            args = self._arguments()
            args.pdb_path = input_path
            args.chains_to_design = request["chains_to_design"]
            args.redesigned_residues = request["redesigned_residues"]
            args.omit_AA = request["omit_AA"]
            args.ligand_mpnn_use_side_chain_context = int(
                request["use_side_chain_context"]
            )
            args.fixed_residues = request["fixed_residues"]
            args.out_folder = (
                str(out)
                if len(request["draw_plan"]) == 1
                else str(out / f"draw-{index}")
            )
            args.seed = request["seed"] + group["seed_offset"]
            args.batch_size = group["count"]
            args.temperature = group["temperature"]
            args.number_of_batches = group["batches"]
            if not 0 < args.seed < 2**31:
                raise ValueError("LigandMPNN draw seed outside native integer range")
            root = Path(args.out_folder)
            root.mkdir(parents=True, exist_ok=False)
            started = time.monotonic()
            if self.selection is None:
                self.driver["predict"](args, self.loaded)
            else:
                observation = importlib.import_module(f"{__package__}._native_compute")
                with observation.NativeCompute(root / "native-compute.json") as trace:
                    trace.watch_forward(type(self.loaded[0]), "sample")
                    self.driver["predict"](args, self.loaded)
            rows.append(
                {
                    "draw_group": index,
                    "seed": args.seed,
                    "temperature": args.temperature,
                    "count": args.batch_size,
                    "out_folder": args.out_folder,
                    "seconds": time.monotonic() - started,
                }
            )
        return {"input": input_path, "groups": rows}
