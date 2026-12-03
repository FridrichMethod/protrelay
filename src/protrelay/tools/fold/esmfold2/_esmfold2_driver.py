"""Run a single pinned ESMFold2 Fast/Full prediction in its isolated environment."""

from __future__ import annotations

import json
from contextlib import contextmanager
from importlib import import_module
from os import PathLike
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

validate_input = import_module(
    f"{__package__}._esmfold2_msa" if __package__ else "_esmfold2_msa"
).validate_input


def native_inputs(payload, protein_class, ligand_class, msa_class):
    """Load already validated A3Ms into the pinned native MSA object."""
    sequences = []
    seen = set()
    for chain in payload["chains"]:
        if chain["id"] in seen:
            raise ValueError("Duplicate chain ID")
        seen.add(chain["id"])
        if chain["type"] == "protein":
            kwargs = {}
            if "msa" in chain:
                kwargs["msa"] = msa_class.from_a3m(
                    chain["msa"], remove_insertions=False
                )
            sequences.append(
                protein_class(id=chain["id"], sequence=chain["sequence"], **kwargs)
            )
        elif chain["type"] == "ligand":
            if ("smiles" in chain) == ("ccd" in chain):
                raise ValueError("Supply exactly one native ligand encoding")
            ligand = {"smiles": chain["smiles"]} if "smiles" in chain else {"ccd": [chain["ccd"]]}
            sequences.append(ligand_class(id=chain["id"], **ligand))
        else:
            raise ValueError("Unsupported chain type")
    return sequences


def native_distograms(payload, conditioning_class):
    """Bind target-only intrachain distance arrays to the exact native chain IDs."""
    if payload.get("distogram_conditioning"):
        raise ValueError(
            "Released ESMFold2 checkpoints have no distogram projection weights"
        )
    return None


def _snapshot_directory(runtime, key):
    value = runtime.get(key)
    if not isinstance(value, (str, PathLike)) or not str(value).strip():
        raise ValueError(f"ESMFold2 requires runtime.{key} to name a snapshot directory")
    directory = Path(value)
    if not directory.is_dir():
        raise FileNotFoundError(f"Pinned snapshot missing: runtime.{key}={directory}")
    return directory


def snapshot_config(runtime, variant, *, required=True):
    """Check selected snapshot paths; a portable host request may leave these unbound."""
    if not isinstance(runtime, dict):
        raise ValueError("ESMFold2 runtime must be a mapping")
    assets = runtime.get("assets", {})
    if not isinstance(assets, dict) or not all(isinstance(role, str) for role in assets):
        raise ValueError("ESMFold2 runtime.assets must map role names to registered files")
    has_snapshots = "model_snapshot" in runtime or "esmc_snapshot" in runtime
    if not required and not has_snapshots and not any(
        role.startswith(("fast/", "full/", "esmc/")) for role in assets
    ):
        return None
    model = _snapshot_directory(runtime, "model_snapshot")
    config = json.loads((model / "config.json").read_text())
    if any(role.startswith(("fast/", "full/")) for role in assets) and not any(
        role.startswith(variant + "/") for role in assets
    ):
        raise ValueError(f"No registered folding snapshot for {variant}")
    # The vendor environment imports driver resources by file and does not install ProtRelay.
    shared = run_path(str(Path(__file__).resolve().parents[2] / "_assets.py"))
    paths = shared["snapshot_files"](assets, variant, model)
    if config.get("esmc_config") is None:
        esmc = _snapshot_directory(runtime, "esmc_snapshot")
        paths.update(shared["snapshot_files"](assets, "esmc", esmc))
    elif any(role.startswith("esmc/") for role in assets):
        raise ValueError("Bundled ESMC weights cannot consume a separate registered ESMC snapshot")
    shared["verify_bound_assets"](paths, assets)
    if bool(config.get("msa_encoder", {}).get("enabled")) != (variant == "full"):
        raise ValueError("Bound folding checkpoint MSA capability differs from requested variant")
    return config


def msa_fold_settings(payload, model_config, seed):
    """Validate Full capability before loading weights; preserve old no-MSA kwargs."""
    contract = validate_input(payload)
    if contract is None:
        return {}
    if not model_config.get("msa_encoder", {}).get("enabled", False):
        raise ValueError("ESMFold2 Fast checkpoint does not support MSA")
    if contract["selection_seed"] != seed:
        raise ValueError("MSA selection seed differs from the actual inference seed")
    return {
        "msa_max_depth": contract["policy"]["max_depth"],
        "msa_column_mask_rate": contract["policy"]["column_mask_rate"],
    }


def fold_with_chain_infos(builder_class, model, model_input, **kwargs):
    """Retain metadata from the same native preparation used for this prediction.

    Delegating to upstream fold keeps its RNG/dropout contexts and all sampling
    defaults. Intercepting decode avoids a second conformer/input preparation.
    """

    class MetadataBuilder(builder_class):
        def decode(self, output, features, chain_infos, **decode_kwargs):
            self.native_chain_infos = chain_infos
            return super().decode(output, features, chain_infos, **decode_kwargs)

    builder = MetadataBuilder()
    result = builder.fold(model, model_input, **kwargs)
    if not hasattr(builder, "native_chain_infos"):
        raise RuntimeError(
            "ESMFold2 fold did not expose native token metadata through decode"
        )
    return result, builder.native_chain_infos


def native_token_metadata(chain_infos, input_chains):
    """Build dense PAE token masks from native indices, retaining atomized ligands.

    MolecularComplex.chain_id describes exported residues and collapses ligands;
    it must never be used to index native PAE or pLDDT. Canonical proteins use one
    residue token; each ligand atom keeps its own native token identity.
    """
    inputs = {chain["id"]: chain for chain in input_chains}
    if len(inputs) != len(input_chains):
        raise ValueError("Duplicate input chain ID")
    indexed = {}
    seen_chains = set()
    for chain in chain_infos:
        ident = chain.chain_id
        if ident not in inputs or ident in seen_chains:
            raise ValueError("Unknown or duplicate native ESM chain ID")
        seen_chains.add(ident)
        source = inputs[ident]
        protein = source["type"] == "protein"
        if chain.mol_type != (0 if protein else 3):
            raise ValueError("Native molecular type differs from the prepared chain")
        residues = set()
        for token in chain.tokens:
            index = int(token.token_index)
            residue = int(token.residue_index) + 1
            if index < 0 or index in indexed:
                raise ValueError("Duplicate or invalid native token index")
            if protein and residue in residues:
                raise ValueError(
                    "Canonical protein residue was unexpectedly atom-tokenized"
                )
            residues.add(residue)
            kind = (
                "protein"
                if protein
                else "ion"
                if source.get("ccd") == "MG"
                else "ligand"
            )
            indexed[index] = {
                "chain": ident,
                "role": source["role"],
                "polymer": kind,
                "residue": residue,
                "ccd": token.residue_name,
                "native_token_index": index,
                "native_asym_id": int(chain.asym_id),
                "atom_start": int(token.atom_start),
                "atom_count": int(token.atom_count),
            }
        if protein and residues != set(range(1, len(source["sequence"]) + 1)):
            raise ValueError(
                "Native protein tokens do not cover the exact input construct"
            )
    if seen_chains != set(inputs) or set(indexed) != set(range(len(indexed))):
        raise ValueError("Native token/chain metadata is incomplete")
    return [indexed[index] for index in range(len(indexed))]


def validate_confidence(plddt, pae, tokens):
    """Fail before publishing confidence when native arrays and masks disagree."""
    import numpy as np

    confidence, errors = np.asarray(plddt), np.asarray(pae)
    size = len(tokens)
    if confidence.shape != (size,) or errors.shape != (size, size):
        raise ValueError("Native ESM PAE/pLDDT dimensions do not match native tokens")
    if not np.isfinite(confidence).all() or not np.isfinite(errors).all():
        raise ValueError("Nonfinite ESM confidence")
    if ((confidence < 0) | (confidence > 1)).any() or (errors < 0).any():
        raise ValueError(
            "ESM confidence is outside declared pLDDT 0-1 / PAE Angstrom units"
        )


def consumption_receipt(payload, sequences):
    """Observe the native objects passed to fold, including parsed MSA contents."""
    chains = []
    for requested, actual in zip(payload["chains"], sequences, strict=True):
        if actual.id != requested["id"]:
            raise ValueError("Native consumed chain identity changed")
        row = {"id": actual.id, "type": requested["type"], "role": requested["role"]}
        if requested["type"] == "protein":
            if actual.sequence != requested["sequence"]:
                raise ValueError("Native consumed sequence changed")
            row.update(sequence=actual.sequence, msa=requested.get("msa"))
            if actual.msa is None:
                if requested.get("msa"):
                    raise ValueError("Requested MSA was not constructed")
            else:
                # from_a3m(remove_insertions=False) retains complete sequence lines.
                raw = Path(requested["msa"]).read_text().splitlines()
                expected = []
                for line in raw:
                    if line.startswith(">"):
                        expected.append("")
                    elif line.strip():
                        expected[-1] += line.strip()
                if actual.msa.sequences != expected:
                    raise ValueError("Native parsed MSA differs from frozen A3M")
                row["msa_sequences"] = list(actual.msa.sequences)
        elif "smiles" in requested:
            if actual.smiles != requested["smiles"] or actual.ccd is not None:
                raise ValueError("Native consumed SMILES changed")
            row["smiles"] = actual.smiles
        else:
            if actual.ccd != [requested["ccd"]]:
                raise ValueError("Native consumed CCD changed")
            row["ccd"] = actual.ccd[0]
        chains.append(row)
    return {"chains": chains, "fold_returned": True}


def sample_count(value):
    if type(value) is not int or value < 1:
        raise ValueError("samples_per_seed must be a positive integer")
    return value


def as_array(value):
    import numpy as np

    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.is_floating_point():
            value = value.float()
        return value.numpy()
    return np.asarray(value)


def write_predictions(
    result, chain_infos, payload, out, *, samples_per_seed, **settings
):
    """Keep each native draw and its confidence together, preserving partial returns."""
    import numpy as np

    samples = sample_count(samples_per_seed)
    draws = result if isinstance(result, list) else [result]
    out.mkdir(parents=True, exist_ok=True)
    # Native decode shares these conditioning arrays across every draw of this seed.
    shared = {}
    if draws:
        for key in (
            "distogram",
            "residue_index",
            "entity_id",
            "output_embedding_sequence",
            "output_embedding_pair_pooled",
        ):
            value = as_array(getattr(draws[0], key, None))
            if value is not None:
                shared[key] = value
    if shared:
        np.savez_compressed(out / "conditioning.npz", **shared)
    errors = []
    for ordinal, draw in enumerate(draws):
        destination = (
            out if samples == 1 and len(draws) == 1 else out / f"draw_{ordinal}"
        )
        conditioning = (
            "conditioning.npz" if destination == out else "../conditioning.npz"
        )
        try:
            write_prediction(
                draw,
                chain_infos,
                payload,
                destination,
                draw_ordinal=ordinal,
                samples_per_seed=samples,
                conditioning=conditioning if shared else None,
                **settings,
            )
        except ValueError as exc:
            errors.append(f"draw {ordinal}: {exc}")
    if len(draws) != samples:
        errors.append(f"expected {samples} ESMFold2 draws, received {len(draws)}")
    if errors:
        raise ValueError(", ".join(errors))


def write_prediction(
    result,
    chain_infos,
    payload,
    out,
    *,
    seed,
    num_loops,
    num_sampling_steps,
    consumed=None,
    draw_ordinal=0,
    samples_per_seed=1,
    conditioning=None,
):
    """Serialize the identical native confidence/chain contract for both execution modes."""
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    complex_result = getattr(result, "complex", None)
    cif = complex_result.to_mmcif() if complex_result is not None else None
    if not isinstance(cif, str) or not cif.strip():
        raise ValueError("Missing ESMFold2 coordinates")
    (out / "prediction.cif").write_text(cif, encoding="utf-8")
    try:
        _write_confidence(
            result,
            chain_infos,
            payload,
            out,
            seed,
            num_loops,
            num_sampling_steps,
            consumed,
            draw_ordinal,
            samples_per_seed,
            conditioning,
        )
    except ValueError as error:
        # Retain native values (including NaN) separately from accepted confidence arrays.
        raw = {}
        for key in (
            "plddt",
            "pae",
            "pde",
            "ptm",
            "iptm",
            "pair_chains_iptm",
            "sae_features",
        ):
            value = as_array(getattr(result, key, None))
            if value is not None and value.dtype.kind in "buif":
                raw[key] = value
        raw_name = "invalid-confidence.npz" if raw else None
        if raw:
            np.savez_compressed(out / raw_name, **raw)
        marker = {
            "status": "invalid_confidence",
            "seed": seed,
            "draw_ordinal": draw_ordinal,
            "samples_per_seed": samples_per_seed,
            "error": str(error),
            "raw_confidence": raw_name,
        }
        (out / "invalid.json").write_text(
            json.dumps(marker, allow_nan=False) + "\n", encoding="utf-8"
        )
        if samples_per_seed == 1:
            raise


def _write_confidence(
    result,
    chain_infos,
    payload,
    out,
    seed,
    num_loops,
    num_sampling_steps,
    consumed,
    draw_ordinal,
    samples_per_seed,
    conditioning,
):
    import numpy as np
    import torch

    plddt, pae = as_array(result.plddt), as_array(result.pae)
    if (
        plddt is None
        or pae is None
        or not np.isfinite(plddt).all()
        or not np.isfinite(pae).all()
    ):
        raise ValueError("Missing or nonfinite confidence output")
    tokens = native_token_metadata(chain_infos, payload["chains"])
    validate_confidence(plddt, pae, tokens)
    arrays = {"plddt": plddt, "pae": pae}
    for key in ("pde", "pair_chains_iptm", "sae_features"):
        value = as_array(getattr(result, key, None))
        if value is not None:
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite ESMFold2 {key} output")
            arrays[key] = value
    record = {
        "schema_version": 2,
        "token_schema": "esmfold2-native-chaininfo-v1",
        "plddt_scale": "0-1",
        "pae_units": "angstrom",
        "tokens": tokens,
        "ptm": result.ptm,
        "iptm": result.iptm,
        "pair_chains_iptm": arrays["pair_chains_iptm"].tolist()
        if result.pair_chains_iptm is not None
        else None,
        "seed": seed,
        "num_loops": num_loops,
        "num_sampling_steps": num_sampling_steps,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    record.update(draw_ordinal=draw_ordinal, samples_per_seed=samples_per_seed)
    if conditioning:
        record["conditioning_arrays"] = conditioning
    if payload.get("msa") is not None:
        record["msa"] = payload["msa"]
    if payload.get("distogram_conditioning"):
        record["distogram_conditioning"] = payload["distogram_conditioning"]
    if consumed is not None:
        record["consumed"] = consumed
    summary = json.dumps(record, indent=2, allow_nan=False)
    np.savez_compressed(out / "confidence.npz", **arrays)
    (out / "confidence.json").write_text(summary + "\n", encoding="utf-8")


def load_folding_checkpoint(model_class, path, torch, precision):
    """Request FP32 through the pinned loader when selected by device policy."""
    options = (
        {"dtype": torch.float32, "esmc_precision": "fp32"}
        if precision == "fp32"
        else {}
    )
    return model_class.from_pretrained(
        path, load_esmc=False, device="cuda", **options
    ).eval()


class _ReferenceAutocast:
    """Delegate a native Torch namespace with BF16 CUDA autocast disabled."""

    def __init__(self, namespace, bfloat16):
        self._namespace = namespace
        self._bfloat16 = bfloat16

    def __getattr__(self, name):
        return getattr(self._namespace, name)

    def autocast(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if device_type == "cuda" and dtype is self._bfloat16:
            enabled = False
        return self._namespace.autocast(device_type, dtype, enabled, cache_enabled)


@contextmanager
def reference_precision(torch, precision):
    """Scope the pinned model's explicit autocast override to this fold.

    The checkpoint exposes a loader dtype but hard-codes CUDA BF16 autocast in
    the release-model trunk, ESMC call, confidence and diffusion conditioning.
    Leave native explicit tensor casts, including atom attention, observable.
    """
    if precision != "fp32":
        yield
        return
    native_model = import_module("esm.models.esmfold2.model")
    native_layers = import_module("esm.models.esmfold2.layers")
    reference_torch = _ReferenceAutocast(torch, torch.bfloat16)
    reference_torch.amp = _ReferenceAutocast(torch.amp, torch.bfloat16)
    with (
        patch.object(native_model, "torch", reference_torch),
        patch.object(native_layers, "torch", reference_torch),
    ):
        yield


@contextmanager
def observe_compute(out):
    trace_type = import_module(
        f"{__package__}._native_compute" if __package__ else "_native_compute"
    ).NativeCompute
    layers = import_module("esm.models.esmfold2.layers")
    model = import_module("esm.models.esmfold2.model")
    with trace_type(out / "native-compute.json") as trace:
        trace.watch(
            layers, "_fused_trimul_with_residual", "triangle_multiplication:fused"
        )
        trace.watch(layers, "_fused_pair_bias", "pair_bias:fused")
        trace.watch(model, "compute_lm_hidden_states", "esmc_hidden_states")
        trace.watch(layers.SWA3DRoPEAttention, "forward", "atom_attention_output")
        with trace.forward():
            yield
