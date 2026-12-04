"""Resident LigandMPNN inference in the isolated vendor interpreter."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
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
_SHA = re.compile(r"[0-9a-f]{40}")


def _strict_pairs(items):
    """Refuse a JSON object that repeats a key, as protrelay.revisions does."""
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strict_constant(name):
    raise ValueError(f"Non-finite JSON constant {name}")


def _strict_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number {text}")
    return value


def read_lock_revisions(path):
    """Return the revisions of a schema 2 lock after checking the fields native code reads.

    Native drivers cannot import protrelay, so each carries this reader verbatim; the test
    suite requires the copies to stay identical and to refuse what protrelay.revisions refuses
    in those fields.
    """
    try:
        document = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_strict_pairs,
            parse_constant=_strict_constant,
            parse_float=_strict_float,
        )
        version = document["schema_version"]
        if type(version) is not int or version != 2:
            raise ValueError("schema_version must be the integer 2")
        entries = document["revisions"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("revisions must be a non-empty list")
        ids, shas = set(), set()
        for entry in entries:
            identifier, api, sha = entry["id"], entry["adapter_api"], entry["source"]["sha"]
            if not isinstance(identifier, str) or not identifier or identifier in ids:
                raise ValueError(f"revision id {identifier!r} is missing or repeated")
            if type(api) is not int or api < 1:
                raise ValueError(f"revision {identifier} adapter_api must be an integer >= 1")
            if not isinstance(sha, str) or _SHA.fullmatch(sha) is None or sha in shas:
                raise ValueError(f"revision {identifier} source.sha {sha!r} is invalid or repeated")
            for key in ("models", "artifacts"):
                items = entry.get(key, [])
                if not isinstance(items, list) or not all(
                    isinstance(item, dict) and isinstance(item.get("id"), str) for item in items
                ):
                    raise ValueError(f"revision {identifier} {key} must be a list of ids")
            ids.add(identifier)
            shas.add(sha)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise ValueError(f"Invalid revision lock {path}: {error}") from error
    return entries


def _registered_drivers(lock_path: Path) -> list[tuple[str, str, int, dict[str, str]]]:
    """Return (id, source sha, adapter_api, guarded files) of every registered revision.

    Every revision must guard ``run.py`` under the checkout root ``.``; the resident refuses a
    lock whose guard it cannot verify instead of skipping that revision.
    """
    drivers = []
    for revision in read_lock_revisions(lock_path):
        guarded = revision.get("guarded_files")
        files = guarded.get("files") if isinstance(guarded, dict) else None
        if (
            not isinstance(files, dict)
            or guarded.get("root") != "."
            or not isinstance(files.get("run.py"), str)
            or any(
                not isinstance(name, str) or name.startswith("/") or ".." in name.split("/")
                for name in files
            )
        ):
            raise ValueError(
                f"LigandMPNN revision {revision['id']} must guard run.py and other files "
                "relative to the checkout root '.'"
            )
        drivers.append(
            (revision["id"], revision["source"]["sha"], revision["adapter_api"], dict(files))
        )
    return drivers


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _require_registered(source: Path, digest: str, lock_path: Path) -> tuple[str, str]:
    """Return (id, sha) of the registered revision whose guarded files the checkout reproduces."""
    drivers = _registered_drivers(lock_path)
    listing = ", ".join(f"{name}={sha} (run.py {files['run.py']})" for name, sha, _, files in drivers)
    matching = [driver for driver in drivers if driver[3]["run.py"] == digest]
    if not matching:
        raise ValueError(
            "Unsupported LigandMPNN run.py for resident execution: "
            f"sha256 {digest} is not registered; registered: {listing}"
        )
    verified = [
        (name, sha, api)
        for name, sha, api, files in matching
        if all(
            _sha256(source / relative) == expected
            for relative, expected in files.items()
            if relative != "run.py"
        )
    ]
    if not verified:
        raise ValueError(
            f"LigandMPNN checkout {source} matches run.py of {[m[0] for m in matching]} but "
            f"not their other guarded files; registered: {listing}"
        )
    unserved = [(name, api) for name, _, api in verified if api not in ADAPTER_API]
    if unserved:
        raise ValueError(
            f"LigandMPNN revisions {unserved} match the checkout but this adapter supports "
            f"adapter_api {sorted(ADAPTER_API)}; registered: {listing}"
        )
    name, sha, _ = verified[0]
    return name, sha


def _load_driver(source: Path, lock_path: Path | None = None) -> dict:
    """Expose the registered CLI's argument parser, model loader and inference loop."""
    driver = source / "run.py"
    original = driver.read_bytes()
    _require_registered(
        source,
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


def prepare_kernels(request):
    if request["use_kernels"] == "auto":
        policy = importlib.import_module(f"{__package__}._kernel_policy")
        receipt = Path(request["out"]).parent / "kernel-selection.json"
        return policy.decision("ligandmpnn", "fp32", receipt)
    return None


class Adapter:
    """Keep the checkpoint loaded while the native runner handles each backbone."""

    def __init__(self, request: dict, *, selection=None) -> None:
        self.selection = selection or prepare_kernels(request)
        import torch

        rt = request["runtime"]
        self.driver = _load_driver(Path(rt["source_dir"]).resolve(strict=True))
        self.parser = self.driver["argument_parser"]()
        self.checkpoint = str(Path(rt["assets"]["checkpoint"]).resolve(strict=True))
        self.policy = importlib.import_module(f"{__package__}._kernel_policy")
        self.model_type = request["model_type"]
        self.use_side_chain_context = request["use_side_chain_context"]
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
