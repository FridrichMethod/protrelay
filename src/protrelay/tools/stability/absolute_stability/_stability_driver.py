"""Standalone ESM3dG / SaProtdG scoring driver for the ``absolute-stability`` conda
env. Vendor modules and NumPy are imported only during native scoring.

Loads a 3-checkpoint ensemble of the fine-tuned stability model and, per input
structure, writes a ``*_stability.json`` sidecar with the ensemble-mean folding free energy:

- monomer mode: ``{"dg": <kcal/mol>, "chain": ...}`` reports binder foldability.
- complex mode: ``dg_binder``, ``dg_target``, ``dg_AB`` (also recorded as
  ``complex_folding_stability``), per-checkpoint predictions and ``dg_AB_std``.
  These estimate folding stability; no binding free-energy difference is emitted.

Both modes retain the three checkpoint paths and predictions. SaProt additionally
uses the explicit absolute Foldseek executable supplied by the command wrapper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from contextlib import chdir, contextmanager
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory


STRUCTURE_GLOBS = ("*.pdb", "*.cif")
VARIANT_CKPTS = {
    "esm3": {
        "augmented": [
            f"esm3dg_weights/ESM3dG_weights_augmented_{i}_lora.ckpt" for i in (1, 2, 3)
        ],
        "plain": [f"esm3dg_weights/ESM3dG_weights_{i}_lora.ckpt" for i in (1, 2, 3)],
    },
    "saprot": {
        "augmented": [
            f"saprotdg_weights/SaProtdG_weights_augmented_{i}_lora.ckpt"
            for i in (1, 2, 3)
        ],
        "plain": [
            f"saprotdg_weights/SaProtdG_weights_{i}_lora.ckpt" for i in (1, 2, 3)
        ],
    },
}


def bound_paths(model, variant, runtime):
    """Check that the cache, ensemble and executable consumed at run time match the binding."""
    assets = runtime.get("assets", {})
    if not assets:
        return {}
    shared = run_path(str(Path(__file__).resolve().parents[2] / "_assets.py"))
    paths = {
        f"ensemble/{index}": Path(runtime["weights"]) / name
        for index, name in enumerate(VARIANT_CKPTS[model][variant], 1)
    }
    bound_members = {role for role in assets if role.startswith("ensemble/")}
    if bound_members and bound_members != paths.keys():
        raise ValueError("A registered stability ensemble must name exactly ensemble/1 through ensemble/3")
    if "foldseek" in assets:
        if model != "saprot":
            raise ValueError("ESM3dG does not consume a Foldseek executable")
        paths["foldseek"] = runtime["foldseek"]
    if "base_revision" in assets or any(role.startswith("base/") for role in assets):
        repo = "biohub--esm3-sm-open-v1" if model == "esm3" else "westlake-repl--SaProt_650M_AF2"
        hub = Path(runtime["cache"]) / "hub" / ("models--" + repo)
        ref = hub / "refs/main"
        revision = ref.read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Invalid offline stability base snapshot revision")
        paths["base_revision"] = ref
        paths.update(shared["snapshot_files"](assets, "base", hub / "snapshots" / revision))
    shared["verify_bound_assets"](paths, assets)
    return {role: Path(paths[role]) for role in paths.keys() & assets.keys()}


def _scalar(x: object) -> float:
    import numpy as np

    values = np.asarray(x, dtype=float)
    if values.size != 1 or not np.isfinite(values).all():
        raise ValueError("Expected one finite stability value per structure and checkpoint")
    return float(values.item())


def file_record(path):
    """Standalone content receipt, independent of the controller environment."""
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "size": path.stat().st_size,
        "media_type": "application/octet-stream"
        if path.suffix != ".cif"
        else "chemical/x-cif",
    }


@contextmanager
def _checkpoint_watch(member, receipts, events):
    """Record each successful torch load for one ensemble member, including repeat paths."""
    from unittest.mock import patch

    import torch

    original = torch.load

    def load(source, *args, **kwargs):
        result = original(source, *args, **kwargs)
        path = (
            source if isinstance(source, (str, Path)) else getattr(source, "name", None)
        )
        event = {"member": member, "requested_path": None, "artifact": None}
        if isinstance(path, (str, Path)):
            path = Path(path).absolute()
            resolved = str(path.resolve(strict=True))
            if resolved not in receipts:
                receipts[resolved] = file_record(path)
            event.update(requested_path=str(path), artifact=receipts[resolved])
        events.append(event)
        return result

    with patch.object(torch, "load", load):
        yield


def observed_foldseek(original, observations):
    """Retain executable/input identities from actual completed native tokenization."""

    def tokenize(executable, structure, chains, *args, **kwargs):
        binary, source = file_record(executable), file_record(structure)
        result = original(executable, structure, chains, *args, **kwargs)
        if not result or file_record(executable) != binary:
            raise ValueError(
                "Foldseek returned no native tokenization or its executable changed"
            )
        observations.append(
            {
                "executable": binary,
                "structure": source,
                "chains": list(chains),
                "returned_chains": sorted(result),
            }
        )
        return result

    return tokenize


class Ensemble:
    """Keep the native three-member model ensemble loaded for multiple structures."""

    def __init__(self, model, variant, weights_dir):
        import importlib

        module = "ESM3dG" if model == "esm3" else "SaProtdG"
        self.module = importlib.import_module(module)
        self.predict_monomer = getattr(self.module, module + "_predict")
        self.predict_complex = getattr(self.module, module + "_predict_complex")
        self.model = model
        self.variant = variant
        root = Path(weights_dir).resolve()
        self.checkpoints = [str(root / c) for c in VARIANT_CKPTS[model][variant]]
        self.artifacts = {}
        self.initial_loads = []
        self.models = []
        for member, checkpoint in enumerate(self.checkpoints, 1):
            with _checkpoint_watch(member, self.artifacts, self.initial_loads):
                self.models.append(getattr(self.module, module)(checkpoint))
        self.checkpoint_receipts = [
            self.artifacts[str(Path(c).resolve())] for c in self.checkpoints
        ]
        self.base = None
        if model == "esm3":
            bases = {
                e["artifact"]["path"]
                for e in self.initial_loads
                if e["requested_path"]
                and Path(e["requested_path"]).name == "esm3_sm_open_v1.pth"
            }
            if len(bases) != 1:
                raise ValueError(
                    "Native ESM3 loader did not expose its actual base checkpoint"
                )
            self.base = self.artifacts[bases.pop()]

    def score(
        self, structure, *, chain, complex_mode, binder_chain, target_chain, foldseek
    ):
        from contextlib import nullcontext
        from unittest.mock import patch

        import numpy as np

        calls = []
        observer = nullcontext()
        kwargs = {}
        if self.model == "saprot":
            observer = patch.object(
                self.module,
                "get_struc_seq",
                observed_foldseek(self.module.get_struc_seq, calls),
            )
            kwargs["foldseek_path"] = foldseek
        consumed = {
            "prediction_returned": True,
            "structure": file_record(structure),
            "checkpoints": self.checkpoint_receipts,
        }
        events = []
        with observer:
            predict = self.predict_complex if complex_mode else self.predict_monomer
            chains = (binder_chain, target_chain) if complex_mode else (chain,)
            returned = []
            for member, native_model in enumerate(self.models, 1):
                with _checkpoint_watch(member, self.artifacts, events):
                    returned.append(
                        predict(native_model, str(structure), *chains, **kwargs)
                    )
        consumed["torch_loads"] = events
        if complex_mode:
            predictions = [
                dict(zip(("dg_binder", "dg_target", "dg_AB"), map(_scalar, row), strict=True))
                for row in returned
            ]
            means = {
                key: float(np.mean([row[key] for row in predictions]))
                for key in predictions[0]
            }
            result = {
                **means,
                "complex_folding_stability": means["dg_AB"],
                "checkpoint_predictions": predictions,
                "dg_AB_std": float(
                    np.std([row["dg_AB"] for row in predictions], ddof=1)
                ),
                "binder_chain": binder_chain,
                "target_chain": target_chain,
                "interpretation": "folding stability; not binding free energy",
            }
        else:
            dgs = [_scalar(row[1]) for row in returned]
            result = {
                "chain": chain,
                "dg": float(np.mean(dgs)),
                "dg_std": float(np.std(dgs, ddof=1)),
                "checkpoint_predictions": dgs,
            }
        if self.model == "saprot":
            if not calls:
                raise ValueError("Native SaProt prediction did not execute Foldseek")
            consumed.update(foldseek=calls[0]["executable"], foldseek_calls=calls)
        else:
            consumed["base_snapshot"] = self.base
        return dict(
            result,
            structure=str(Path(structure).resolve()),
            model=self.model,
            variant=self.variant,
            checkpoint_files=self.checkpoints,
            units="kcal/mol",
            higher_is_more_stable=True,
            n_ensemble=len(self.models),
            consumed=consumed,
        )


def bind_cache(cache):
    """Configure the selected offline snapshot cache before importing vendor modules."""
    cache = Path(cache).resolve(strict=True)
    if not cache.is_dir():
        raise ValueError(f"Stability cache must be a directory: {cache}")
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        os.environ[key] = str(cache / "hub")


def score_structure(ensemble, structure, directory, *, foldseek, **scoring):
    """Pass stable local basenames to the native SaProt tokenizer."""
    structure = Path(structure).resolve(strict=True)
    if ensemble.model != "saprot":
        return ensemble.score(structure, **scoring, foldseek=None)
    if not foldseek:
        raise ValueError("SaProt requires a bound Foldseek executable")
    executable = Path(foldseek).resolve(strict=True)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"Invalid Foldseek executable: {executable}")
    if structure.suffix.lower() not in {".pdb", ".cif"}:
        raise ValueError("SaProt requires a PDB or CIF scoring structure")
    with TemporaryDirectory(dir=directory) as scratch, chdir(scratch):
        local = Path("input" + structure.suffix.lower())
        local.symlink_to(structure)
        Path("foldseek").symlink_to(executable)
        return ensemble.score(local, **scoring, foldseek="./foldseek")


def seed_prediction(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="structure file or directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--asset-binding", type=Path)
    ap.add_argument("--model", choices=("esm3", "saprot"), default="esm3")
    ap.add_argument("--variant", choices=("augmented", "plain"), default="augmented")
    ap.add_argument("--chain", default="A", help="monomer chain id")
    ap.add_argument(
        "--complex", action="store_true", help="score binder+target complex"
    )
    ap.add_argument("--binder-chain", default="A")
    ap.add_argument("--target-chain", default="B")
    ap.add_argument(
        "--foldseek", help="foldseek binary (SaProt only)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="cap number of structures")
    args = ap.parse_args()

    if args.seed < 0:
        ap.error("seed must be a nonnegative integer")
    bind_cache(args.cache)
    if args.asset_binding:
        bound_paths(args.model, args.variant, {
            "cache": args.cache, "weights": args.weights_dir, "foldseek": args.foldseek,
            "assets": json.loads(args.asset_binding.read_text()),
        })
    seed_prediction(args.seed)
    ensemble = Ensemble(args.model, args.variant, args.weights_dir)
    inp = Path(args.input)
    if inp.is_dir():
        structures = sorted({p for g in STRUCTURE_GLOBS for p in inp.rglob(g)})
    else:
        structures = [inp]
    if not structures:
        raise FileNotFoundError(
            f"no {' / '.join(STRUCTURE_GLOBS)} structures under {inp}"
        )
    if args.limit:
        structures = structures[: args.limit]

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    for struct in structures:
        # Unique sidecar name: flatten the path relative to the scanned root so
        # same-stem designs in different subdirs don't clobber each other.
        stem = (
            "__".join(struct.relative_to(inp).with_suffix("").parts)
            if inp.is_dir()
            else struct.stem
        )
        seed_prediction(args.seed)
        record = score_structure(
            ensemble,
            struct,
            out,
            chain=None if args.complex else args.chain,
            complex_mode=args.complex,
            binder_chain=args.binder_chain if args.complex else None,
            target_chain=args.target_chain if args.complex else None,
            foldseek=args.foldseek,
        )
        dest = out / f"{stem}_stability.json"
        dest.write_text(json.dumps(record, indent=2, allow_nan=False))
        print(f"[stability] {struct.name} -> {dest.name}: {record}")


if __name__ == "__main__":
    main()
