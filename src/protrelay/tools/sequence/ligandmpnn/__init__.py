"""LigandMPNN preparation and native sequence readback."""

from __future__ import annotations

import math
import re
from pathlib import Path

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, file_digest

from ._handoff import HandoffRecord as HandoffRecord
from ._handoff import check_suffix, prepare_backbone, read_conversion, recorded_artifact

__all__ = ["ADAPTER_API", "HandoffRecord", "collect", "prepare", "read_conversion"]


def __getattr__(name: str):
    """`ADAPTER_API` is read from the vendor-side resident module on first use.

    That module runs inside the vendor process and imports `unittest.mock`, which an import
    of this package must not load.
    """
    if name == "ADAPTER_API":
        from ._resident_ligandmpnn import ADAPTER_API

        return ADAPTER_API
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """The module's names, including the lazily read `ADAPTER_API`."""
    return sorted({*globals(), *__all__})


def _check_pdb_names(chains, fixed, designed):
    if any(not isinstance(c, str) or not re.fullmatch(r"[A-Za-z0-9]", c) for c in chains):
        raise ValueError("Supply explicit PDB chain identifiers")
    if any(
        not isinstance(r, str) or not re.fullmatch(r"[A-Za-z0-9]-?[0-9]+[A-Za-z]?", r)
        for r in (*fixed, *designed)
    ):
        raise ValueError(
            "Residue selectors require PDB chain, author number and optional insertion code"
        )


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    directory = workdir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    backbone = Path(spec["backbone"]).resolve(strict=True)
    check_suffix(backbone)
    runtime = spec.get("runtime", {})
    source = Path(runtime.get("source_dir") or spec["source_dir"]).resolve()
    checkpoint = Path(
        runtime.get("assets", {}).get("checkpoint") or spec["checkpoint"]
    ).resolve()
    model = spec.get("model_type", "ligand_mpnn")
    if model not in {"ligand_mpnn", "protein_mpnn", "soluble_mpnn"}:
        raise ValueError("Unsupported LigandMPNN checkpoint family")
    seed = spec["seed"]
    if type(seed) is not int or not 0 < seed < 2**31:
        raise ValueError("LigandMPNN requires an explicit positive 31-bit seed")
    fixed = spec.get("fixed_residues", [])
    designed = spec.get("redesigned_residues", [])
    if fixed and designed:
        raise ValueError(
            "Native fixed and redesigned residue selectors are mutually exclusive"
        )
    chains = spec["chains_to_design"]
    if not isinstance(chains, list) or not chains:
        raise ValueError("Supply explicit PDB chain identifiers")
    converting = backbone.suffix.lower() != ".pdb"
    if not converting:
        _check_pdb_names(chains, fixed, designed)
    omit = spec.get("omit_AA", "")
    if set(omit) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Invalid omitted amino acids")
    context = spec.get("use_side_chain_context", True)
    if type(context) is not bool:
        raise ValueError("Expected boolean use_side_chain_context")
    groups = spec.get(
        "draw_plan",
        [
            dict(
                count=spec.get("batch_size", 1),
                temperature=spec.get("temperature", 0.1),
                seed_offset=0,
                batches=spec.get("number_of_batches", 1),
            )
        ],
    )
    groups = [dict(batches=1) | group for group in groups]
    if not groups or any(
        type(g["count"]) is not int
        or g["count"] < 1
        or type(g["batches"]) is not int
        or g["batches"] < 1
        or type(g["seed_offset"]) is not int
        or not 0 < seed + g["seed_offset"] < 2**31
        or not math.isfinite(g["temperature"])
        or g["temperature"] <= 0
        for g in groups
    ):
        raise ValueError("Invalid LigandMPNN native draw schedule")
    handoff = prepare_backbone(spec, backbone, directory, chains, fixed, designed)
    backbone, chains, fixed, designed = (
        handoff.path,
        handoff.chains,
        handoff.fixed,
        handoff.redesigned,
    )
    output = directory / "native"
    request = {
        "input": str(backbone),
        "out": str(output),
        "runtime": {
            "source_dir": str(source),
            "assets": runtime.get("assets", {}) | {"checkpoint": str(checkpoint)},
        },
        "seed": seed,
        "draw_plan": groups,
        "model_type": model,
        "chains_to_design": ",".join(chains),
        "fixed_residues": " ".join(fixed),
        "redesigned_residues": " ".join(designed),
        "omit_AA": omit,
        "use_side_chain_context": context,
        "use_kernels": spec.get("use_kernels", "auto"),
    }
    g = groups[0]
    argv = [
        str(source / "run.py"),
        "--pdb_path",
        str(backbone),
        "--model_type",
        model,
        f"--checkpoint_{model}",
        str(checkpoint),
        "--seed",
        str(seed + g["seed_offset"]),
        "--batch_size",
        str(g["count"]),
        "--number_of_batches",
        str(g["batches"]),
        "--temperature",
        str(g["temperature"]),
        "--chains_to_design",
        ",".join(chains),
        "--omit_AA",
        omit,
        "--ligand_mpnn_use_side_chain_context",
        str(int(context)),
        "--fixed_residues",
        request["fixed_residues"],
        "--redesigned_residues",
        request["redesigned_residues"],
        "--out_folder",
        str(output),
    ]
    expected = {
        ("sequences" if len(groups) == 1 else f"sequences_{index}"): str(
            (output if len(groups) == 1 else output / f"draw-{index}")
            / "seqs"
            / (backbone.stem + ".fa")
        )
        for index in range(len(groups))
    }
    settings = {
        "backbone_sha256": file_digest(backbone),
        "groups": groups,
        "seed": seed,
        "resident": {
            "module": str(Path(__file__).with_name("_resident_ligandmpnn.py")),
            "compatibility": {
                "model": model,
                "side_chain_context": context,
                "checkpoint": str(checkpoint),
                "source": str(source),
                "use_kernels": request["use_kernels"],
            },
            "request": request,
            "engine": "torch",
        },
        **handoff.settings,
    }
    return NativeInvocation(
        "ligandmpnn", tuple(argv), str(directory), expected, settings
    )


def collect(invocation: NativeInvocation, member_id: str) -> ToolResult:
    artifacts = []
    draws = []
    recorded = read = None
    try:
        for (role, name), group in zip(
            invocation.expected.items(), invocation.settings["groups"], strict=True
        ):
            path = Path(name)
            lines = path.read_text().splitlines()
            if len(lines) != 2 * (1 + group["count"] * group["batches"]):
                raise ValueError("Incomplete number of native FASTA records")
            ids = set()
            for i in range(0, len(lines), 2):
                header, sequence = lines[i : i + 2]
                if not header.startswith(">") or not re.fullmatch(
                    r"[A-Z]+(:[A-Z]+)*", sequence
                ):
                    raise ValueError("Invalid native FASTA")
                if i:
                    identifier = re.search(r", id=(\d+)(?:,|$)", header)
                    observed_seed = re.search(r", seed=(\d+)(?:,|$)", header)
                    if (
                        not identifier
                        or identifier[1] in ids
                        or not observed_seed
                        or int(observed_seed[1])
                        != invocation.settings["seed"] + group["seed_offset"]
                    ):
                        raise ValueError("Duplicate draw or native seed mismatch")
                    ids.add(identifier[1])
                    draws.append(sequence)
            artifacts.append(Artifact.from_path(role, path))
        recorded = recorded_artifact(invocation)
        if recorded is not None:
            artifacts.append(recorded)
            read = read_conversion(recorded)
    except FileNotFoundError as error:
        return ToolResult(
            member_id, invocation.tool, "missing", metadata={"reason": str(error)}
        )
    except ValueError as error:
        return ToolResult(
            member_id, invocation.tool, "failed", metadata={"reason": str(error)}
        )
    metadata = {
        "draws": draws,
        "groups": invocation.settings["groups"],
        "backbone_sha256": invocation.settings["backbone_sha256"],
    }
    if recorded is not None:
        metadata["structure_conversion"] = read.summary()
    return ToolResult(member_id, invocation.tool, "complete", tuple(artifacts), metadata)
