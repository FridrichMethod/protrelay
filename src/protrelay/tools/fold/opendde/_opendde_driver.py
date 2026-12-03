"""Standard-library launcher for registered OpenDDE direct offline GPU inference.

The vendor process loads this module as ``_protrelay_native._opendde_driver`` and cannot import
``protrelay``, so the registered revisions are read from the sibling ``lock.json`` here.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import subprocess
from pathlib import Path

ADAPTER_API = frozenset({2})
CHECKPOINT_ARTIFACT = "opendde.pt"
ASSET_ROLES = frozenset({"checkpoint", "ccd_components_file", "ccd_components_rdkit_mol_file"})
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


def _revisions(lock_path=None):
    """Read the registered revisions of the sibling lock with the standard library."""
    path = Path(lock_path) if lock_path is not None else Path(__file__).with_name("lock.json")
    return read_lock_revisions(path)


def _listing(revisions):
    return ", ".join(f"{entry['id']}={entry['source']['sha']}" for entry in revisions)


def _select(revisions, source_sha):
    for entry in revisions:
        if isinstance(source_sha, str) and entry["source"]["sha"] == source_sha:
            return entry
    raise ValueError(
        f"OpenDDE source revision {source_sha!r} is not registered; "
        f"registered: {_listing(revisions)}"
    )


def registered_revision(source_sha, lock_path=None):
    """Return the lock entry whose source.sha is exactly this 40-hex string."""
    return _select(_revisions(lock_path), source_sha)


def checkpoint_sha256(entry):
    """Return the registered sha256 of the revision's checkpoint artifact."""
    for artifact in entry.get("artifacts", []):
        if artifact["id"] == CHECKPOINT_ARTIFACT:
            digest = artifact.get("sha256")
            if isinstance(digest, str):
                return digest
            break
    raise ValueError(f"OpenDDE revision {entry['id']} registers no {CHECKPOINT_ARTIFACT} digest")


def checkpoint_digests(entry, model_name):
    """Return {artifact id: sha256} of the checkpoints a revision registers for the model.

    An artifact names the model it serves with a ``model`` key. An artifact without one counts
    only when it is ``opendde.pt``, the layout of a revision with one weight set, and then serves
    every model the revision registers.
    """
    found, wanted = {}, []
    for artifact in entry.get("artifacts", []):
        serves = artifact.get("model")
        if serves not in (None, model_name) or (
            serves is None and artifact["id"] != CHECKPOINT_ARTIFACT
        ):
            continue
        wanted.append(artifact["id"])
        if isinstance(artifact.get("sha256"), str):
            found[artifact["id"]] = artifact["sha256"]
    if not found:
        raise ValueError(
            f"OpenDDE revision {entry['id']} registers no "
            f"{', '.join(wanted) or CHECKPOINT_ARTIFACT} digest"
        )
    return found


def default_model(entry):
    """Return the model a request without model_name runs: the first one the revision registers."""
    models = [model["id"] for model in entry.get("models", [])]
    if not models:
        raise ValueError(f"OpenDDE revision {entry['id']} registers no model")
    return models[0]


def __getattr__(name):
    """Expose SOURCE_SHA and CHECKPOINT_SHA of the only registered revision."""
    if name not in {"SOURCE_SHA", "CHECKPOINT_SHA"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    revisions = _revisions()
    if len(revisions) != 1:
        raise AttributeError(
            f"{name} is ambiguous with {len(revisions)} registered OpenDDE revisions; "
            f"select one with registered_revision(source_sha); registered: {_listing(revisions)}"
        )
    entry = revisions[0]
    return entry["source"]["sha"] if name == "SOURCE_SHA" else checkpoint_sha256(entry)


def verify_binding(binding, *, model_name=None, lock_path=None):
    """Check the registered source, model and all asset bytes before importing the vendor."""
    source = Path(binding["source_dir"]).resolve(strict=True)
    revisions = _revisions(lock_path)
    declared = binding["source_sha"]
    entry = _select(revisions, declared)
    if entry["adapter_api"] not in ADAPTER_API:
        raise ValueError(
            f"OpenDDE revision {entry['id']} needs adapter_api {entry['adapter_api']}; "
            f"this adapter supports {sorted(ADAPTER_API)}"
        )
    if model_name is None:
        model_name = default_model(entry)
    models = [model["id"] for model in entry.get("models", [])]
    if model_name not in models:
        raise ValueError(
            f"OpenDDE model {model_name!r} is not registered for revision {entry['id']}; "
            f"registered models: {models}"
        )
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != declared:
        raise ValueError(
            f"OpenDDE checkout {source} is at {revision}, not the declared source_sha "
            f"{declared}; registered: {_listing(revisions)}"
        )
    if subprocess.run(
        ["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=False
    ).returncode:
        raise ValueError(f"OpenDDE checkout {source} has unbound modifications")
    assets = binding["assets"]
    if set(assets) != ASSET_ROLES:
        raise ValueError(
            f"OpenDDE binds asset roles {sorted(assets)}; expected {sorted(ASSET_ROLES)}"
        )
    expected = checkpoint_digests(entry, model_name)
    if assets["checkpoint"]["sha256"] not in expected.values():
        listing = ", ".join(f"{name} {digest}" for name, digest in expected.items())
        raise ValueError(
            f"OpenDDE checkpoint sha256 {assets['checkpoint']['sha256']} differs from "
            f"{listing} of revision {entry['id']}"
        )
    for role, item in assets.items():
        with Path(item["path"]).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        size = Path(item["path"]).stat().st_size
        if digest != item["sha256"] or size != item["size"]:
            raise ValueError(
                f"OpenDDE {role} {item['path']} has sha256 {digest} and size {size}; "
                f"bound {item['sha256']} and {item['size']}"
            )
    return source


def native_arguments(
    inputs,
    out,
    binding,
    seed,
    *,
    model_name=None,
    samples=5,
    guided=True,
    kernel="torch",
    settings=None,
):
    """Pass the declared samples per seed to native diffusion with ranking disabled.

    Guidance options other than ``guidance.enable`` keep the native defaults of the selected
    revision, including ``sample_diffusion.guidance.rigid.contact`` (auto).
    """
    if type(samples) is not int or samples < 1:
        raise ValueError("Unsupported OpenDDE samples per seed")
    if type(guided) is not bool:
        raise ValueError("OpenDDE guidance must be boolean")
    if model_name is None:
        model_name = default_model(registered_revision(binding["source_sha"]))
    settings = settings or {}
    assets = binding["assets"]
    return [
        "runner.inference",
        "--input_json_path",
        str(inputs),
        "--dump_dir",
        str(out),
        "--model_name",
        model_name,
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
