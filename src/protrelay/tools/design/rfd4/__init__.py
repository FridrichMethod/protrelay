"""Prepare, replay and read an ordered native RFD4-Proteina generation unit."""

import json
import math
import re
import shutil
from pathlib import Path

import gemmi
import yaml

from protrelay.contracts import (
    Artifact,
    NativeInvocation,
    ToolResult,
    file_digest,
    identity,
)
from ..._assets import verify_bound_assets
from .._products import (
    chains,
    document,
    failure,
    path_value,
    seed_for,
    workspace,
    write_json,
)
from . import _rfd4_driver
from ._declaration import DECLARATION
from .chemistry import verify_target_chemistry
from .inventory import cif_block, source_inventory

# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})

HERE = Path(__file__).resolve().parent
CHARGE_POLICY = "locked-CCD-canonical-protomer/raw-unknown-only-v1"


def verify_source_projection(path: Path) -> None:
    """Verify that RFD4's in-memory label projection preserves authored CIF chemistry."""
    inventory = source_inventory(path)
    block = cif_block(path)
    categories = {
        name.strip("_."): block.get_mmcif_category(name, raw=True)
        for name in block.get_mmcif_category_names()
    }
    projected = _rfd4_driver.project_categories(categories, inventory)
    _rfd4_driver.verify_projection_literals(categories, projected, inventory)


def _protocol_value(value):
    """Exclude content-bound artifact locators when an object moves between sites."""
    if isinstance(value, dict):
        return {
            key: _protocol_value(child)
            for key, child in value.items()
            if key != "path" or not value.get("sha256")
        }
    if isinstance(value, list):
        return [_protocol_value(child) for child in value]
    return value


def _member(row, index, workdir):
    name = f"member{index:08d}"
    result = {
        "member_id": row["member_id"],
        "example": name,
        "binder_chain": row.get("binder_chain"),
        "requested_seed": row.get("requested_seed"),
    }
    if ("source_spec" in row) == ("annotated_cif" in row):
        raise ValueError("Choose one annotated CIF or native source specification")
    if "annotated_cif" in row:
        path = path_value(row["annotated_cif"])
        result.update(annotated_cif=path, input_digest=file_digest(Path(path)))
        return result
    spec = document(row["source_spec"])
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError("Expected one native RFD4 condition example")
    example_id, example = next(iter(spec.items()))
    if (
        not example.get("input_as_annotated_cif")
        or not example.get("contig")
        or not example.get("conditions")
    ):
        raise ValueError(
            "Native condition needs input_as_annotated_cif, contig and conditions"
        )
    source = Path(path_value(example["input"]))
    if "contract" in row:
        contract = document(row["contract"])
        DECLARATION.slot("contract").validate_document(contract)
    else:
        contract = {
            "source_inventory": source_inventory(source),
            "params": {"required_ccds": []},
            "raw_unknown_charge_policy": CHARGE_POLICY,
        }
    digest = file_digest(source)
    if contract["source_inventory"]["source"]["sha256"] != digest:
        raise ValueError("Source differs from the native condition contract")
    staging = workdir / name
    staging.mkdir()
    result.update(
        spec=write_json(
            staging / "spec.json", {example_id: {**example, "input": str(source)}}
        ),
        contract=write_json(staging / "contract.json", contract),
        input_digest=identity(
            [
                digest,
                {**example, "input": digest},
                _protocol_value(contract["params"]),
                contract.get("raw_unknown_charge_policy"),
            ]
        ),
    )
    return result


def prepare(spec: dict, workdir: Path) -> NativeInvocation:
    DECLARATION.validate_spec(spec)
    seed = seed_for(spec)
    width = spec.get("batch_size", 1)
    rows = spec.get("members", [spec])
    ids = [row["member_id"] for row in rows]
    if (
        not ids
        or any(not isinstance(i, str) or not i for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("RFD4 requires distinct ordered member IDs")
    if (
        type(width) is not int
        or width < 1
        or rows[0].get("requested_seed", seed) != seed
    ):
        raise ValueError("Invalid native width or first ordered seed")
    runtime = spec.get("runtime", {})
    snapshot = path_value(
        spec["model_snapshot"] if "model_snapshot" in spec else runtime["bundle_dir"]
    )
    if "bundle_dir" in runtime and Path(snapshot).resolve() != Path(runtime["bundle_dir"]).resolve():
        raise ValueError("RFD4 model_snapshot differs from runtime.bundle_dir")
    verify_bound_assets(
        {"checkpoint": Path(snapshot) / "model.safetensors", "config": Path(snapshot) / "config.json"},
        runtime.get("assets", {}),
    )
    if (
        "model_identity" in spec and "model_name" in runtime
        and spec["model_identity"] != runtime["model_name"]
    ):
        raise ValueError("RFD4 model_identity differs from runtime.model_name")
    preset = spec.get("recycle_strategy", "medium/front_loaded")
    if not re.fullmatch(r"[\w-]+/[\w-]+", preset):
        raise ValueError("Invalid native recycle preset")
    dtype, kernels = spec.get("dtype", "bf16"), spec.get("use_kernels", "auto")
    workdir = workspace(workdir)
    members = [_member(row, i, workdir) for i, row in enumerate(rows)]
    unit = {
        "seed": seed,
        "requested_dtype": dtype,
        "use_kernels": kernels,
        "model": spec.get("model_identity", runtime.get("model_name")),
        "source_revision": runtime.get("source_sha"),
        "batch_size": width,
        "recycle_strategy": preset,
        "ordered_members": [
            {k: m[k] for k in ("member_id", "requested_seed", "input_digest")}
            for m in members
        ],
    }
    selection = None
    if "kernel_selection" in spec:
        # The native trace is written beside the selection. Keep both in this attempt.
        selection = workdir / "kernel-selection.json"
        shutil.copyfile(path_value(spec["kernel_selection"]), selection)
        declared = document(selection)
        if (
            not isinstance(declared, dict)
            or declared.get("requested_dtype") != unit["requested_dtype"]
            or declared.get("selected_dtype") not in {"bf16", "fp32"}
            or declared.get("selected_kernel_backend") != "reference"
            or declared.get("reference_smoke_ok") is not True
            or not isinstance(declared.get("device"), dict)
        ):
            raise ValueError(
                "kernel_selection must be a successful RFD4 reference decision for the requested dtype"
            )
        unit["kernel_selection_sha256"] = file_digest(selection)
    input_list = [
        str(workdir / "inputs" / (member["example"] + ".cif")) for member in members
    ]
    argv = [
        f"inputs={json.dumps(input_list)}",
        f"out_dir={json.dumps(str(workdir / 'native'))}",
        f"hf_ckpt_path={json.dumps(snapshot)}",
        "ckpt_path=null",
        "autoencoder_ckpt_path=null",
        f"seed={seed}",
        "num_replicates=1",
        f"batch_size={width}",
        "num_workers=0",
        "inference_backend=native",
        f"recycle_strategy={preset}",
        "compile_lengths=null",
        "prevalidate_inputs=true",
        "skip_existing=false",
        "delete_failing_pre_oracle=false",
        "compress_outputs=false",
        "gen_njobs=1",
        "job_id=0",
        "run_name_=protrelay",
        f"hydra.run.dir={json.dumps(str(workdir / 'hydra'))}",
        "~metrics",
    ]
    schedule = None
    if runtime.get("source_dir"):
        preset_file = (
            Path(runtime["source_dir"])
            / "configs/recycle_strategy"
            / (preset + ".yaml")
        )
        schedule = yaml.safe_load(preset_file.read_text())
    config = {
        "directory": str(workdir),
        "model_snapshot": snapshot,
        "members": members,
        "native_argv": argv,
        "ccd_mirror": runtime.get("ccd_mirror") or runtime.get("ccd_mirror_path"),
        "kernel_selection": str(selection) if selection else None,
        "use_kernels": kernels,
        "dtype": dtype,
    }
    request = write_json(workdir / "generate.json", config)
    return NativeInvocation(
        "rfd4",
        (str(HERE / "_generate.py"), request),
        str(workdir),
        {"batch_observation": str(workdir / "batches.json")},
        {
            "members": members,
            "schedule": schedule,
            "replay": unit,
            "replay_id": identity(unit),
            "requested": {
                "dtype": dtype,
                "seed": seed,
                "batch_size": width,
                "recycle_strategy": preset,
                "use_kernels": kernels,
            },
            "model": {"name": unit["model"], "source_sha": unit["source_revision"]},
        },
    )


def _position(observed, examples, width, example):
    if observed["checkpoint_loads"] != 1:
        raise ValueError("Unexpected native model load count")
    seen = []
    position = None
    for idx, batch in enumerate(observed["native_batches"]):
        names = batch["example_ids"]
        if batch["batch_index"] != idx or not 0 < len(names) <= width:
            raise ValueError("Invalid native batch or width")
        for local, (name, tokens) in enumerate(
            zip(names, batch["tokens_per_member"], strict=True)
        ):
            if not 0 < tokens <= batch["padded_tokens"]:
                raise ValueError("Invalid native token count")
            seen.append(name)
            if name == example:
                position = {
                    "batch_index": idx,
                    "position": local,
                    "tokens": tokens,
                    "precision": batch["precision"],
                }
    if seen != examples[: len(seen)]:
        raise ValueError("Observed native order differs from registered RNG unit")
    if any(e["example_id"] not in seen for e in observed["events"]):
        raise ValueError("Unowned native insertion event")
    if position is None:
        raise FileNotFoundError(f"No native batch recorded for {example}")
    return position


def collect(invocation: NativeInvocation, member_id: str) -> ToolResult:
    workdir = Path(invocation.cwd)
    try:
        members = invocation.settings["members"]
        row = next((m for m in members if m["member_id"] == member_id), None)
        if row is None:
            raise ValueError("Member is outside registered RFD4 unit")
        requested = invocation.settings["requested"]
        observed = document(invocation.expected["batch_observation"])
        position = _position(
            observed,
            [m["example"] for m in members],
            requested["batch_size"],
            row["example"],
        )
        stem = row["example"] + "_job0"
        matches = list((workdir / "native").rglob(stem + "_generated.cif"))
        if not matches:
            raise FileNotFoundError(f"No generated structure for {stem}")
        if (
            len(matches) != 1
            or matches[0].parent.name != stem
            or matches[0].is_symlink()
        ):
            raise ValueError("Ambiguous native structure ownership")
        path = matches[0]
        if observed.get("schema_version") == 2:
            expected = observed["completed"].get(row["example"])
            if expected is None:
                raise FileNotFoundError("No completed native writer receipt for member")
            if file_digest(path) != expected:
                raise ValueError(
                    "Generated structure changed since its native writer completed"
                )
        conf = workdir / "hydra/.hydra/config.yaml"
        native_config = yaml.safe_load(conf.read_text())
        if (
            native_config["seed"] != requested["seed"]
            or native_config["batch_size"] != requested["batch_size"]
        ):
            raise ValueError("Resolved native seed or width differs from the requested settings")
        if schedule := invocation.settings["schedule"]:
            generated = native_config["generation"]
            if (
                generated["n_recycle_schedule"] != schedule["n_recycle_schedule"]
                or generated["args"]["nsteps"] != schedule["args"]["nsteps"]
            ):
                raise ValueError(
                    "Native inference schedule differs from the requested preset"
                )
        sequences = chains(path)
        block = gemmi.cif.read(str(path)).sole_block()
        atoms = block.get_mmcif_category("_atom_site.")
        for field in ("occupancy", "B_iso_or_equiv"):
            for value in block.find_values("_atom_site." + field):
                if gemmi.cif.is_null(value) or (
                    field == "B_iso_or_equiv" and value.lower() == "nan"
                ):
                    continue
                if not math.isfinite(gemmi.cif.as_number(value)):
                    raise ValueError(f"Nonfinite native RFD4 {field}")
        sources = atoms["annotation_src-component_1_atom"]
        chain = row["binder_chain"]
        if chain is None:
            native_chains = {
                c
                for c, s in zip(atoms["auth_asym_id"], sources, strict=True)
                if (s in (None, False) or re.fullmatch(r"\d+-\d+", str(s)))
                and c in sequences
            }
            if len(native_chains) != 1:
                raise ValueError(
                    "Declare binder_chain to resolve ambiguous generated chains"
                )
            (chain,) = native_chains
        files = [
            Artifact.from_path("backbone", path),
            Artifact.from_path("native_config", conf),
            Artifact.from_path(
                "batch_observation", Path(invocation.expected["batch_observation"])
            ),
        ]
        audit = {}
        if "contract" in row:
            directory = Path(row["contract"]).parent
            for role, name in (
                ("materialization", "materialization.json"),
                ("chemistry", "chemistry.json"),
            ):
                files.append(Artifact.from_path(role, directory / name))
            chemistry = document(directory / "chemistry.json")
            materialized = document(directory / "materialization.json")
            if materialized["roundtrip_verified"] is not True or chemistry[
                "input_receipt_sha256"
            ] != file_digest(directory / "materialization.json"):
                raise ValueError("Incomplete native RFD4 materialization evidence")
            targets = materialized["params"].get("target_sequences", {})
            if targets:
                audit = verify_target_chemistry(
                    materialized["loaded_source"], chemistry["snapshot"], targets
                )
            if chemistry["native_sha256"] != files[0].sha256:
                raise ValueError(
                    "Chemistry receipt belongs to another native structure"
                )
        metadata = {
            "sequence": sequences[chain],
            "binder_chain": chain,
            "chain_sequences": sequences,
            "replay_id": invocation.settings["replay_id"],
            "seed": requested["seed"],
            "requested_seed": row["requested_seed"],
            **audit,
            **position,
        }
        return ToolResult(member_id, "rfd4", "complete", tuple(files), metadata)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        return failure("rfd4", member_id, error)
