"""LigandMPNN preparation and native sequence readback."""

from __future__ import annotations

import re
from pathlib import Path

from protrelay.contracts import Artifact, NativeInvocation, ToolResult, file_digest

from ._declaration import DECLARATION
from ._fasta import native_seed, plan_entry, sequence_roles
from ._handoff import HandoffRecord as HandoffRecord
from ._handoff import check_suffix, prepare_backbone, read_conversion, recorded_artifact
from ._positions import mask_from_metadata, mask_from_record
from ._view import designed_sequences

__all__ = [
    "ADAPTER_API",
    "HandoffRecord",
    "collect",
    "designed_sequences",
    "prepare",
    "read_conversion",
]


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
    DECLARATION.validate_spec(spec)
    directory = workdir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    backbone = Path(spec["backbone"]).resolve(strict=True)
    check_suffix(backbone)
    runtime = spec.get("runtime", {})
    source = Path(runtime.get("source_dir") or spec["source_dir"]).resolve()
    bound = runtime.get("assets", {}).get("checkpoint")
    checkpoint = Path(bound["path"] if bound else spec["checkpoint"]).resolve()
    model = spec.get("model_type", "ligand_mpnn")
    if model not in {"ligand_mpnn", "protein_mpnn", "soluble_mpnn"}:
        raise ValueError("Unsupported LigandMPNN checkpoint family")
    seed = spec["seed"]
    if type(seed) is not int or not 0 < seed < 2**31:
        raise ValueError("LigandMPNN requires an explicit positive 31-bit seed")
    fixed = spec.get("fixed_residues", [])
    designed = spec.get("redesigned_residues", [])
    if fixed and designed:
        raise ValueError("Native fixed and redesigned residue selectors are mutually exclusive")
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
            {
                "count": spec.get("batch_size", 1),
                "temperature": spec.get("temperature", 0.1),
                "seed_offset": 0,
                "batches": spec.get("number_of_batches", 1),
            }
        ],
    )
    if not isinstance(groups, (tuple, list)) or not groups:
        raise ValueError("Invalid LigandMPNN native draw schedule")
    try:
        groups = [plan_entry(group) for group in groups]
        for group in groups:
            native_seed(seed, group["seed_offset"])
    except ValueError as error:
        raise ValueError(f"Invalid LigandMPNN native draw schedule: {error}") from None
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
            "checkpoint": str(checkpoint),
            **({"assets": runtime["assets"]} if "assets" in runtime else {}),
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
        role: str(
            (output if len(groups) == 1 else output / f"draw-{index}")
            / "seqs"
            / (backbone.stem + ".fa")
        )
        for index, role in enumerate(sequence_roles(groups))
    }
    settings = {
        "groups": groups,
        "requested": {
            "seed": seed,
            "use_kernels": request["use_kernels"],
            "use_side_chain_context": context,
            "omit_AA": omit,
        },
        "model": {"name": model},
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
    return NativeInvocation("ligandmpnn", tuple(argv), str(directory), expected, settings)


def collect(invocation: NativeInvocation, member_id: str) -> ToolResult:
    settings = invocation.settings
    try:
        groups = settings["groups"]
        roles = sequence_roles(groups)
        if set(invocation.expected) != set(roles):
            raise ValueError(f"Expected FASTA roles {roles} for this draw plan")
        paths = [Path(invocation.expected[role]) for role in roles]
        backbone = Path(settings["resident"]["request"]["input"])
        if backbone.exists() and file_digest(backbone) != settings["backbone_sha256"]:
            raise ValueError("The input structure changed after preparation")
        metadata = {
            "groups": groups,
            "seed": settings["requested"]["seed"],
            "backbone_sha256": settings["backbone_sha256"],
        }
        recorded = recorded_artifact(invocation)
        if recorded is None:
            metadata.update(
                {
                    k: settings[k]
                    for k in ("native_chain_sha256", "designed_chains", "fixed_positions")
                }
            )
            mask = mask_from_metadata(metadata)
        else:
            record = read_conversion(recorded)
            if record.output["sha256"] != metadata["backbone_sha256"]:
                raise ValueError("The conversion record describes another native backbone")
            metadata["structure_conversion"] = record.summary()
            mask = mask_from_record(record)
        parsed = mask.read(paths, groups, metadata["seed"])
        artifacts = [
            Artifact(role, group.path, group.sha256)
            for role, group in zip(roles, parsed, strict=True)
        ]
        if recorded is not None:
            artifacts.append(recorded)
    except FileNotFoundError as error:
        return ToolResult(member_id, invocation.tool, "missing", metadata={"reason": str(error)})
    except ValueError as error:
        return ToolResult(member_id, invocation.tool, "failed", metadata={"reason": str(error)})
    return ToolResult(member_id, invocation.tool, "complete", tuple(artifacts), metadata)
