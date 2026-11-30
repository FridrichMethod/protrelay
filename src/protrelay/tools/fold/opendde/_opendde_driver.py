"""Standard-library launcher for pinned OpenDDE direct offline GPU inference."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from pathlib import Path

SOURCE_SHA = "9d0d9c975178074c1ce722d2d6eefac8b7057062"
CHECKPOINT_SHA = "7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc"


def verify_binding(binding):
    """Check the exact source and all asset bytes before importing the vendor."""
    source = Path(binding["source_dir"]).resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_SHA or binding["source_sha"] != SOURCE_SHA:
        raise ValueError("OpenDDE source is not the pinned revision")
    if subprocess.run(
        ["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=False
    ).returncode:
        raise ValueError("OpenDDE source has unbound modifications")
    assets = binding["assets"]
    if (
        set(assets)
        != {"checkpoint", "ccd_components_file", "ccd_components_rdkit_mol_file"}
        or assets["checkpoint"]["sha256"] != CHECKPOINT_SHA
    ):
        raise ValueError("OpenDDE checkpoint/common assets must be explicitly bound")
    for item in assets.values():
        with Path(item["path"]).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if (
            digest != item["sha256"]
            or Path(item["path"]).stat().st_size != item["size"]
        ):
            raise ValueError("OpenDDE asset digest mismatch")
    return source


def native_arguments(
    inputs, out, binding, seed, *, samples=5, guided=True, kernel="torch", settings=None
):
    """Pass the declared samples per seed to native diffusion with ranking disabled."""
    if type(samples) is not int or samples < 1:
        raise ValueError("Unsupported OpenDDE samples per seed")
    if type(guided) is not bool:
        raise ValueError("OpenDDE guidance must be boolean")
    settings = settings or {}
    assets = binding["assets"]
    return [
        "runner.inference",
        "--input_json_path",
        str(inputs),
        "--dump_dir",
        str(out),
        "--model_name",
        "opendde_v1",
        "--load_checkpoint_path",
        assets["checkpoint"]["path"],
        "--data.ccd_components_file",
        assets["ccd_components_file"]["path"],
        "--data.ccd_components_rdkit_mol_file",
        assets["ccd_components_rdkit_mol_file"]["path"],
        "--model.N_cycle",
        str(settings.get("num_cycles", 10)),
        "--sample_diffusion.N_step",
        str(settings.get("num_steps", 200)),
        "--sample_diffusion.N_sample",
        str(samples),
        "--seeds",
        str(seed),
        "--use_msa",
        str(settings.get("use_msa", False)).lower(),
        "--use_template",
        "false",
        "--use_rna_msa",
        "false",
        "--sample_diffusion.guidance.enable",
        str(guided).lower(),
        "--dtype",
        settings.get("dtype", "bf16"),
        "--device",
        "cuda",
        "--enable_tf32",
        "false",
        "--need_atom_confidence",
        "true",
        "--sorted_by_ranking_score",
        "false",
        "--num_workers",
        "0",
        "--triangle_attention",
        kernel,
        "--triangle_multiplicative",
        kernel,
    ]


def offline_runner(source):
    """Import only the bound vendor code and disable its URL downloader."""
    downloads = importlib.import_module("opendde.utils.download")

    def forbidden(*_args, **_kwargs):
        raise RuntimeError(
            "OpenDDE downloads are disabled; bind all runtime assets first"
        )

    if not Path(downloads.__file__).resolve().is_relative_to(source):
        raise ValueError("OpenDDE package import escaped the pinned source")
    downloads.download_from_url = forbidden
    native = importlib.import_module("runner.inference")
    if not Path(native.__file__).resolve().is_relative_to(source):
        raise ValueError("OpenDDE import escaped the pinned source")
    return native


def asset_binding(runtime):
    """Resolve the registered source and checkpoint/CCD identities on this host."""
    assets = runtime["assets"]
    if all(isinstance(value, dict) for value in assets.values()):
        return {
            "source_dir": runtime["source_dir"],
            "source_sha": runtime["source_sha"],
            "assets": assets,
        }
    receipt = json.loads(Path(runtime["asset_identity"]).read_text())
    return {
        "source_dir": runtime["source_dir"],
        "source_sha": runtime["source_sha"],
        "assets": {
            key: {
                "path": path,
                "sha256": receipt.get("identity", receipt)["assets"][key]["sha256"],
                "size": receipt.get("identity", receipt)["assets"][key]["size"],
            }
            for key, path in assets.items()
        },
    }
