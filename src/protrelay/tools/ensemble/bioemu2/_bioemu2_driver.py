"""Standalone adapter for the registered BioEmu2 native API, executed in its own env.

This file runs both as a script path and as a module of the synthetic package the resident
process builds, and it cannot import protrelay. It therefore uses the standard library only and
reads the registered revisions from the sibling lock.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

# adapter_api values of lock.json revisions that this driver and its resident can serve.
ADAPTER_API = frozenset({1})
_LOCK = Path(__file__).absolute().with_name("lock.json")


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


def registered_revisions(lock_file=None):
    """Return (id, source sha, adapter_api) of every revision in the sibling lock.json."""
    entries = read_lock_revisions(_LOCK if lock_file is None else lock_file)
    return [(entry["id"], entry["source"]["sha"], entry["adapter_api"]) for entry in entries]


def select_revision(sha, lock_file=None):
    """Return the id of the revision whose source sha is exactly this one, else refuse."""
    rows = registered_revisions(lock_file)
    for identifier, registered, api in rows:
        if registered == sha:
            if api not in ADAPTER_API:
                raise ValueError(
                    f"BioEmu2 revision {identifier} declares adapter_api {api!r}; "
                    f"this driver supports {sorted(ADAPTER_API)}"
                )
            return identifier
    listing = ", ".join(f"{identifier}={registered}" for identifier, registered, _ in rows)
    raise ValueError(
        f"BioEmu2 source revision differs from audited request: {sha!r} is not registered; "
        f"registered: {listing}"
    )


def __getattr__(name):
    """SOURCE_SHA is the only registered source sha, read lazily from lock.json."""
    if name != "SOURCE_SHA":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rows = registered_revisions()
    if len(rows) != 1:
        raise AttributeError(
            f"SOURCE_SHA is ambiguous with {len(rows)} registered BioEmu2 revisions; "
            "select a revision by its source sha with protrelay.revisions.lock('bioemu2')"
        )
    return rows[0][1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def atom_order(topology):
    return [
        [
            atom.residue.chain.chain_id,
            atom.residue.resSeq,
            atom.residue.name,
            atom.name,
            atom.element.symbol,
        ]
        for atom in topology.atoms
    ]


def verify_assets(request, assets):
    for name, path in assets.items():
        captured = request["model_identity"]["assets"].get(name, {})
        if (
            not path.is_file()
            or path.stat().st_size != captured.get("size")
            or digest(path) != captured.get("sha256")
        ):
            raise ValueError("BioEmu2 runtime asset mismatch: " + name)


def runtime_key(request):
    """Only input-independent settings that determine the native model."""
    return tuple(
        request[name]
        for name in ("source_dir", "checkpoint_path", "ccd_cache", "precision")
    )


class Runtime:
    """A loaded checkpoint and samplers, independent of system-specific conditioning."""

    def __init__(self, request):
        source = Path(request["source_dir"]).resolve(strict=True)
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        declared = request["model_identity"].get("source_sha")
        if declared != revision:
            raise ValueError(
                f"BioEmu2 checkout {source} is at {revision}, not the requested source_sha "
                f"{declared!r}"
            )
        select_revision(revision)
        if subprocess.run(
            ["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=False
        ).returncode:
            raise ValueError("BioEmu2 native source has uncommitted changes")
        checkpoint = Path(request["checkpoint_path"]).resolve(strict=True)
        ccd = Path(request["ccd_cache"]).resolve(strict=True)
        assets = {
            "checkpoint": checkpoint,
            "config": checkpoint.with_name("config.yaml"),
            "polymer_templates": source / "src/bioemu2/assets/polymer_templates.pt",
        }
        verify_assets(request, assets)
        os.environ["BIOEMU2_CCD_CACHE"] = str(ccd)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import bioemu2

        if not Path(bioemu2.__file__).resolve().is_relative_to(source):
            raise ValueError("Imported BioEmu2 does not match the bound source")
        self.key = runtime_key(request)
        self.revision = revision
        self.model = bioemu2.load_model(
            checkpoint_path=checkpoint,
            device="cuda",
            precision=request["precision"],
            compile_denoiser=False,
        )
        self.samplers = {}

    def sampler(self, steps):
        from bioemu2 import EDMSampler

        if steps not in self.samplers:
            self.samplers[steps] = EDMSampler(step_scale=1.0, num_steps=steps)
        return self.samplers[steps]


def run(request_path, output, runtime=None):
    request = json.loads(request_path.read_text())
    identities = request["input_identities"]
    if (
        digest(Path(request["reference_structure"])) != identities["reference"]
        or digest(Path(request["chemistry_contract"])) != identities["chemistry"]
        or {c: digest(Path(p)) for c, p in request["msa"].items()} != identities["msa"]
    ):
        raise ValueError("Conditioning inputs changed after preparation")
    runtime = runtime if runtime is not None else Runtime(request)
    if runtime_key(request) != runtime.key:
        raise ValueError("BioEmu2 request does not match the loaded native runtime")
    ccd = Path(request["ccd_cache"]).resolve(strict=True)
    verify_assets(
        request,
        {
            "ccd/" + entity["ccd_code"]: ccd / (entity["ccd_code"] + ".cif")
            for entity in request["system"]["entities"]
            if entity["entity_type"] == "ligand"
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    os.environ["BIOEMU2_TEMPLATE_CACHE"] = str(output / "templates")
    import numpy as np
    from bioemu2 import (
        System,
        check_physicality,
        get_msa,
        map_cif_atom_order,
        sample_with_embeddings,
        save_frames,
        simulate_trajectory_with_embeddings,
    )

    system_file = output / "system.json"
    write_json(system_file, request["system"])
    system = System.from_yaml(system_file)
    # from_yaml receives generated entities only, never contact/restraint keys.
    initial = map_cif_atom_order(system, Path(request["reference_structure"]))
    atoms = atom_order(initial.topology)
    chemical = json.loads(
        Path(request["chemistry_contract"]).read_text(encoding="utf-8")
    )
    if atoms != chemical["atom_order"]:
        raise ValueError(
            "BioEmu2 exact atom order differs from frozen chemical closure"
        )
    msa = get_msa(
        system, source={chain: Path(path) for chain, path in request["msa"].items()}
    )
    embeddings = runtime.model.embed(system, msa=msa, mode="equilibrium", contacts=None)
    profile = request["profile"]
    sampler = runtime.sampler(profile["num_steps"])
    rows = []
    for seed in profile["seeds"]:
        if profile["mode"] == "equilibrium":
            frames = sample_with_embeddings(
                system,
                embeddings,
                model=runtime.model,
                num_samples=profile["samples_per_seed"],
                batch_size=profile["batch_size"],
                sampler=sampler,
                seed=seed,
                progress=False,
            )
            frames.time = np.zeros(frames.n_frames)
        else:
            trajectories = simulate_trajectory_with_embeddings(
                system,
                embeddings,
                x0=initial,
                model=runtime.model,
                lag_time_ns=profile["lag_time_ns"],
                num_trajectory_steps=profile["trajectory_steps"],
                batch_size=profile["batch_size"],
                sampler=sampler,
                seed=seed,
                display_propagation_progress=False,
            )
            if len(trajectories) != 1:
                raise ValueError(
                    "One system task requires one explicit starting frame per seed"
                )
            frames = trajectories[0]
        if atom_order(frames.topology) != atoms:
            raise ValueError("Native BioEmu2 changed atom order during sampling")
        directory = output / str(seed)
        physicality = check_physicality(frames, mode="high_quality", system=system)
        save_frames(frames, directory, physicality=physicality)
        np.savez_compressed(
            directory / "coordinates.npz",
            coordinates_nm=frames.xyz,
            time_ps=frames.time,
            reference_nm=initial.xyz[0],
        )
        write_json(directory / "atoms.json", {"atom_order": atoms})
        rows.append(
            {"seed": seed, "raw_frames": frames.n_frames, "directory": str(seed)}
        )
    write_json(
        output / "receipt.json",
        {
            "schema": "bioemu2-offline-ensemble-v1",
            "request_sha256": hashlib.sha256(request_path.read_bytes()).hexdigest(),
            "source_sha": runtime.revision,
            "resolved_profile": profile,
            "runs": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.request, args.out)


if __name__ == "__main__":
    main()
