"""One bounded protein-context BindCraft2 trajectory and its native sequences."""

from pathlib import Path
import csv
import re

import gemmi

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, identity
from ._declaration import DECLARATION, overrides
from .._products import (
    chains,
    document,
    failure,
    path_value,
    resident,
    seed_for,
    workspace,
    write_json,
)

# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})

HERE = Path(__file__).resolve().parent


def _inventory(rt):
    if "asset_inventory" in rt:
        return document(rt["asset_inventory"])
    identities = document(rt["asset_identity"])["assets"]
    return {
        name: {**item, "path": rt["assets"][name]} for name, item in identities.items()
    }


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    DECLARATION.validate_spec(spec)
    source = spec["native"]
    source_dir = Path(source).absolute().parent if isinstance(source, (str, Path)) else Path.cwd()
    settings = dict(document(source))
    DECLARATION.slot("native").validate_document(settings)
    if (
        spec.get("required_ccds")
        or spec.get("motif_atoms")
        or spec.get("atom_constraints")
    ):
        raise ValueError("BC2 supports protein constraints and residue templates")
    if settings.get("max_trajectories") != 1:
        raise ValueError("Each member must have exactly one bounded native trajectory")
    for field in DECLARATION.inputs:
        if not field.nullable:
            continue
        def scaffold_path(location, value):
            if not isinstance(value, (str, Path)):
                raise ValueError(f"{field.field} must name a scaffold file")
            base = source_dir if field.field == "native.binder_scaffold" else Path.cwd()
            return str(base / value)
        settings = field.within("native").rewrite(settings, scaffold_path)
    targets = []
    for target in settings["targets"]:
        path = target["target_path"]
        if isinstance(path, (str, Path)):
            path = source_dir / path
        path = path_value(path)
        structure = gemmi.read_structure(path)
        if len(structure) != 1 or any(
            not gemmi.find_tabulated_residue(r.name).is_amino_acid()
            for c in structure[0]
            for r in c
        ):
            raise ValueError("BC2 requires a protein-only target derivative")
        targets.append({**target, "target_path": path})
    if not targets:
        raise ValueError("Expected an explicit native target")
    seed = seed_for(spec)
    rt = spec["runtime"]
    workdir = workspace(workdir)
    native, receipt = workdir / "native", workdir / "receipt.json"
    settings.update(overrides(seed, str(native)), targets=targets)
    args = [
        "--source",
        rt["source_dir"],
        "--source-sha",
        rt["source_sha"],
        "--settings",
        write_json(workdir / "settings.json", settings),
        "--assets",
        write_json(workdir / "assets.json", _inventory(rt)),
        "--af-params",
        rt["af_params_dir"],
        "--mpnn-checkpoint",
        rt["mpnn_checkpoint"],
        "--seed",
        str(seed),
        "--receipt",
        str(receipt),
    ]
    endpoint = spec.get("endpoint", "generation")
    if endpoint not in ("generation", "ranked"):
        raise ValueError("Unsupported BC2 endpoint")
    if endpoint == "generation":
        args.append("--generation-only")
    if spec.get("use_kernels") == "auto":
        args.extend(["--compute-driver", str(HERE / "_bindcraft2_compute.py")])
    request = {
        "backend": "bindcraft2",
        "task_id": spec["member_id"],
        "seed": seed,
        "out": str(native),
        "runtime": rt,
        "native_argv": args,
        "settings": settings,
    }
    group = {
        k: settings.get(k)
        for k in ("mpnn_model", "mpnn_variant", "validation_models", "design_models")
    }
    group.update(
        endpoint=endpoint,
        source_sha=rt["source_sha"],
        asset_identity=identity(_inventory(rt)),
        use_kernels=spec.get("use_kernels"),
    )
    return NativeInvocation(
        "bindcraft2",
        (str(HERE / "_bindcraft2_driver.py"), *args),
        str(workdir),
        {"native": str(native), "receipt": str(receipt)},
        {
            "member_id": spec["member_id"],
            "seed": seed,
            "source_sha": rt["source_sha"],
            "endpoint": endpoint,
            "resident": resident(HERE, "bindcraft2", request, group, "jax"),
        },
    )


def _rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def collect(invocation, member_id):
    settings = invocation.settings
    try:
        if member_id != settings["member_id"]:
            raise ValueError("Unowned BC2 member")
        native, receipt = (
            Path(invocation.expected["native"]),
            Path(invocation.expected["receipt"]),
        )
        observed = document(receipt)
        if observed["native_exit_code"] != 0 or observed.get("error"):
            return ToolResult(
                member_id,
                "bindcraft2",
                "failed",
                (Artifact.from_path("receipt", receipt),),
                {
                    "error": observed.get("error"),
                    "exit_code": observed["native_exit_code"],
                },
            )
        if (
            observed["seed"] != settings["seed"]
            or observed["source_sha"] != settings["source_sha"]
        ):
            raise ValueError("BC2 receipt differs from the requested source or seed")
        state_path, metadata_path = (
            native / ".campaign_state.json",
            native / "campaign_metadata.json",
        )
        state = document(state_path)
        if (
            state["trajectories"] != 1
            or document(metadata_path)["revision"] != settings["source_sha"]
        ):
            raise ValueError("Invalid native BC2 campaign state")
        table = native / "1_Trajectories/!_Trajectories.csv"
        (trajectory,) = _rows(table)
        if (
            not re.fullmatch(r"[A-Za-z0-9][\w.-]*", trajectory["design"])
            or not trajectory["hash"]
        ):
            raise ValueError("Invalid native BC2 design identity")
        name = trajectory["design"]
        (event,) = observed["trajectory_calls"]
        if (event["terminated"] or "") != trajectory["terminated"]:
            raise ValueError("BC2 trajectory and native call disagree about rejection")
        files = [
            Artifact.from_path(role, path)
            for role, path in (
                ("receipt", receipt),
                ("trajectories", table),
                ("state", state_path),
                ("campaign_metadata", metadata_path),
            )
        ]
        geometry = table.parent / name / (name + "_trajectory.cif")
        if geometry.is_file():
            files.append(Artifact.from_path("backbone", geometry))
        info = {
            "seed": settings["seed"],
            "design": name,
            "native_hash": trajectory["hash"],
            "termination": trajectory["terminated"],
            "endpoint": settings["endpoint"],
        }
        if trajectory["terminated"]:
            return ToolResult(member_id, "bindcraft2", "rejected", tuple(files), info)
        chain_sequences = chains(geometry)
        block = gemmi.cif.read(str(geometry)).sole_block()
        chain = gemmi.cif.as_string(block.find_value("_bindcraft.binder_chains") or "")
        info.update(binder_chain=chain, trajectory_sequence=chain_sequences[chain])
        if settings["endpoint"] == "generation":
            if (
                observed["validation_calls"]
                or observed["retention_calls"]
                or state["accepted"]
            ):
                raise ValueError("Unexpected downstream stage at generation endpoint")
            (event,) = observed["generation_redesign"]
            if event["design"] != name or event["hash"] != trajectory["hash"]:
                raise ValueError("BC2 decoded sequences belong to a different design")
            info["sequences"] = event["sequences"]
        else:
            ranked = native / "3_Ranked/!_Ranked.csv"
            rows = _rows(ranked) if ranked.is_file() else []
            if len(rows) != state["accepted"] or any(
                r["hash"] != trajectory["hash"] for r in rows
            ):
                raise ValueError("BC2 ranks disagree with native state or trajectory")
            if ranked.is_file():
                files.append(Artifact.from_path("ranking", ranked))
            info["sequences"] = [r["Binder_Sequence"] for r in rows]
            for pos, row in enumerate(rows):
                expected_name = f"{name}_seq{pos}"
                if row["design"] != expected_name:
                    raise ValueError(
                        "Ranked design differs from the expected native candidate"
                    )
                path = ranked.parent / (expected_name + ".cif")
                if not path.is_file():
                    raise FileNotFoundError(f"Missing ranked native structure: {path}")
                block = gemmi.cif.read(str(path)).sole_block()
                binder = gemmi.cif.as_string(
                    block.find_value("_bindcraft.binder_chains") or ""
                )
                product = gemmi.cif.as_string(
                    block.find_value("_bindcraft.design") or ""
                )
                if (
                    product != expected_name
                    or chains(path).get(binder) != row["Binder_Sequence"]
                ):
                    raise ValueError(
                        "Ranked structure sequence or native identity changed"
                    )
                files.append(Artifact.from_path(f"ranked_structure_{pos}", path))
        decoded = {
            seq for call in observed["decode_calls"] for seq in call["sequences"]
        }
        if any(seq not in decoded for seq in info["sequences"]):
            raise ValueError("Output sequence absent from observed native MPNN draws")
        disposition = "complete" if info["sequences"] else "rejected"
        return ToolResult(member_id, "bindcraft2", disposition, tuple(files), info)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        return failure("bindcraft2", member_id, error)
