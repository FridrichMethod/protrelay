"""Isolated Protenix resident adapter, preserving the native per-seed sampling loop.

Only the backend subprocess imports vendor code. The parent owns acceptance,
hashes, claims, timeouts and accounting. Native ``infer_predict`` suppresses
failures, so this adapter calls its component operations and propagates errors.
"""

from __future__ import annotations

import copy
import errno
import importlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path

_diagnostics = importlib.import_module(
    f"{__package__}._resident_diagnostics" if __package__ else "_resident_diagnostics"
)


def mark_undefined_chain_pair_pae(prediction: dict) -> None:
    """Replace the chain-pair PAE that Protenix leaves undefined with None (JSON null).

    Protenix averages token PAE over the token pairs of two chains that both have a frame and
    writes NaN for an empty set, as for a single-atom ion chain. The pairs come from the frame
    mask that the computation used. Any other value that is not a finite non-negative number,
    and a number for an empty set, is an error.
    """
    summaries = prediction.get("summary_confidence", [])
    for summary, full in zip(summaries, prediction.get("full_data", []), strict=True):
        keys = [k for k in ("chain_pair_pae_mean", "chain_pair_pae_min") if k in summary]
        if not keys:
            continue
        asym = full["token_asym_id"].tolist()
        frames = full["token_has_frame"].tolist()
        framed = {chain for chain, frame in zip(asym, frames, strict=True) if frame}
        chains = sorted(set(asym))
        size = len(chains)
        for key in keys:
            rows = summary[key].tolist()
            if len(rows) != size or any(len(row) != size for row in rows):
                raise RuntimeError(f"Protenix {key} is not {size} by {size}")
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    defined = chains[i] in framed and chains[j] in framed
                    if defined and math.isfinite(value) and value >= 0:
                        continue
                    if not defined and math.isnan(value):
                        row[j] = None
                        continue
                    kind = "framed" if defined else "frameless"
                    raise RuntimeError(f"Protenix {key}[{i}][{j}] is {value} for {kind} chains")
            summary[key] = rows


def _signature(request: dict) -> str:
    """Separate model settings from per-task MSA hashes, selection seeds and maps."""
    identity = {
        key: request.get(key) for key in ("backend", "model", "runtime", "use_kernels")
    }
    defaults = {
        "num_cycles": 10,
        "num_steps": 200,
        "dtype": "bf16",
        "use_msa": True,
        "use_template": False,
    }
    identity["settings"] = {
        key: request["settings"].get(key, value) for key, value in defaults.items()
    }
    return json.dumps(identity, sort_keys=True)


def _merge(destination: dict, source: Mapping) -> None:
    """Apply the same recursive model-specific defaults as native ``run``."""
    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(destination.get(key), dict):
            _merge(destination[key], value)
        else:
            destination[key] = copy.deepcopy(value)


def _arguments(request: dict, selection: dict | None = None) -> str:
    """Match the existing protenix_body CLI flags without its shell wrapper."""
    settings = request["settings"]
    model_name = request.get("model", {}).get("name", "protenix-v2")
    if model_name not in {
        "protenix-v2",
        "protenix_base_20250630_v1.0.0",
        "protenix_base_default_v1.0.0",
    }:
        raise ValueError("Unsupported Protenix checkpoint")
    for key, default in (("num_cycles", 10), ("num_steps", 200)):
        if (
            type(settings.get(key, default)) is not int
            or settings.get(key, default) < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    if type(request["seed"]) is not int or request["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if settings.get("dtype", "bf16") not in {"bf16", "fp32"}:
        raise ValueError("Protenix dtype must be bf16 or fp32")
    samples = settings.get("samples_per_seed", 1)
    if type(samples) is not int or samples < 1:
        raise ValueError("samples_per_seed must be a positive integer")
    if settings.get("num_samples", samples) != samples:
        raise ValueError("num_samples conflicts with samples_per_seed")
    policy = request.get("use_kernels")
    fused = (
        selection["selected_kernel_backend"] == "fused"
        if selection
        else (policy in (True, "true"))
    )
    kernel = "cuequivariance" if fused else "torch"
    arguments = {
        "input_json_path": str(Path(request["input"]).resolve()),
        "dump_dir": str(Path(request["out"]).resolve()),
        "load_checkpoint_dir": str(
            Path(request["runtime"]["runtime_root"]).resolve() / "checkpoint"
        ),
        "model_name": model_name,
        "seeds": request["seed"],
        "use_seeds_in_json": False,
        "sample_diffusion.N_sample": samples,
        "sample_diffusion.N_step": settings.get("num_steps", 200),
        "model.N_cycle": settings.get("num_cycles", 10),
        "dtype": selection["selected_dtype"]
        if selection
        else settings.get("dtype", "bf16"),
        "num_workers": 0,
        "use_msa": settings.get("use_msa", True),
        "use_template": settings.get("use_template", False),
        "use_rna_msa": False,
        "need_atom_confidence": True,
        "sorted_by_ranking_score": False,
        "triangle_attention": kernel,
        "triangle_multiplicative": kernel,
    }
    # The pinned parser uses str.split(), including when invoked programmatically.
    if any(any(char.isspace() for char in str(value)) for value in arguments.values()):
        raise ValueError(
            "Protenix's argument parser does not support whitespace in paths"
        )
    return " ".join(
        f"--{key} {str(value).lower() if isinstance(value, bool) else value}"
        for key, value in arguments.items()
    )


@contextmanager
def _template_library(configs, job: dict):
    """Let templated features be built when the runtime root cannot be written.

    The native dataset calls makedirs on its mmCIF library, <runtime_root>/mmcif, for
    every templated request. Where the library neither exists nor can be created, as in a
    read-only asset mount, embedded mmCIF JSON templates (which never read or write it) get
    an empty temporary directory while the features are built. Search alignments read their
    structures from it, and with an empty one the native featurizer would drop the hits it
    cannot fetch or align, so they are refused.
    """
    template = configs.data.template
    library = template.prot_template_mmcif_dir
    try:
        os.makedirs(library, exist_ok=True)
    except OSError as error:
        if error.errno not in {errno.EACCES, errno.EPERM, errno.EROFS}:
            raise
        paths = (
            chain.get("templatesPath", "")
            for entity in job["sequences"]
            for chain in entity.values()
        )
        if any(path and not path.endswith(".json") for path in paths):
            raise RuntimeError(
                f"Protenix search-alignment templates need an mmCIF library at {library}, "
                "which does not exist and cannot be created; supply embedded mmCIF JSON "
                "templates or a runtime root that holds the library"
            ) from error
    else:
        yield
        return
    with tempfile.TemporaryDirectory(prefix="protenix-mmcif-") as empty:
        template.prot_template_mmcif_dir = empty
        try:
            yield
        finally:
            template.prot_template_mmcif_dir = library


def _require_template_geometry(features: Mapping, job: dict) -> None:
    """Refuse features in which a templated chain got no template geometry.

    The native featurizer omits a template it cannot parse, align or admit by date, maps
    indices past the template chain to nothing, and predicts as if none had been supplied.
    Every protein chain with templates must therefore have a template backbone frame among
    its own tokens. Upstream templates only protein chains longer than four residues.
    """
    asym = features["asym_id"]
    frames = features["template_backbone_frame_mask"]  # (templates, tokens, tokens)
    # The native asym_id numbers the chain copies from zero in entity order.
    copies = (
        (name, chain)
        for entity in job["sequences"]
        for chain in entity.values()
        for name in chain["id"]
    )
    missing = []
    for index, (name, chain) in enumerate(copies):
        if chain.get("templatesPath") and len(chain["sequence"]) > 4:
            own = asym == index
            if not frames[:, own][:, :, own].any():
                missing.append(name)
    if missing:
        raise RuntimeError(
            "Protenix built no template backbone geometry for chain(s) "
            f"{', '.join(missing)}: it drops templates it cannot use and would predict "
            "without them; check their structures, alignment indices and release dates"
        )


def prepare_kernels(request):
    policy = importlib.import_module(
        f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
    )
    return policy.prepare_resident_kernels(request)


class Adapter:
    """Load a single model and run independent one-complex, one-seed tasks."""

    def __init__(self, request: dict, *, selection=None):
        """Initialize vendor modules and model once inside the backend environment."""
        started = time.perf_counter()
        _arguments(request)
        self.signature = _signature(request)
        self.selection = None
        if request.get("use_kernels") == "auto":
            policy_module = importlib.import_module(
                f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
            )
            self.selection = selection or policy_module.resident_decision(request)
            policy_module.require_selected_dtype(self.selection, request["settings"]["dtype"])
        root = Path(request["runtime"]["runtime_root"]).resolve()
        source = Path(request["runtime"]["source_dir"]).resolve()
        os.environ["PROTENIX_ROOT_DIR"] = str(root)
        os.environ["LAYERNORM_TYPE"] = (
            "fast_layernorm"
            if request.get("use_kernels") in (True, "true")
            else "torch"
        )
        os.environ["TORCH_EXTENSIONS_DIR"] = str(root / ".cache" / "torch_extensions")
        sys.path.insert(0, str(source))
        self.model_name = request.get("model", {}).get("name", "protenix-v2")
        self._check_assets(
            root, self.model_name, request["settings"].get("use_template", False)
        )
        self.native = importlib.import_module("runner.inference")
        self.torch = importlib.import_module("torch")
        if not self.torch.cuda.is_available() or self.torch.cuda.device_count() != 1:
            raise RuntimeError(
                "resident Protenix requires exactly one visible CUDA GPU"
            )
        if self.native.DIST_WRAPPER.world_size != 1:
            raise RuntimeError(
                "resident Protenix does not support distributed inference"
            )
        imported = time.perf_counter()
        self.configs = self._configs(request)
        if self.configs.dtype != request["settings"]["dtype"]:
            raise ValueError(
                "Effective Protenix dtype differs from requested fold protocol"
            )
        self.runner = self.native.InferenceRunner(copy.deepcopy(self.configs))
        self.torch.cuda.synchronize()
        self.diagnostic_initial_state = (
            _diagnostics._model_state(self.runner.model, self.torch)
            if request["runtime"].get("resident_diagnostics")
            else None
        )
        self.initialization_timings = {
            "import_seconds": imported - started,
            "model_initialization_seconds": time.perf_counter() - imported,
        }

    @staticmethod
    def _check_assets(root: Path, model_name: str, use_template: bool) -> None:
        """Fail offline before vendor import; never invoke its download helper."""
        names = [
            f"checkpoint/{model_name}.pt",
            "common/components.cif",
            "common/components.cif.rdkit_mol.pkl",
            "common/clusters-by-entity-40.txt",
            "common/obsolete_release_date.csv",
        ]
        if use_template:
            names += [
                "common/obsolete_to_successor.json",
                "common/release_date_cache.json",
            ]
        for name in names:
            path = root / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"missing local Protenix asset: {path}")

    def _configs(self, request: dict):
        """Parse native defaults and overrides without mutating imported globals."""
        native = self.native
        defaults = copy.deepcopy(
            {
                **native.configs_base,
                "data": native.data_configs,
                **native.inference_configs,
            }
        )
        _merge(defaults, native.model_configs[self.model_name])
        configs = native.parse_configs(
            configs=defaults,
            arg_str=_arguments(request, self.selection),
            fill_required_with_null=True,
        )
        return native.update_gpu_compatible_configs(configs)

    def predict(self, request: dict) -> dict:
        """Predict one complex, reset RNG at the native boundary, and dump promptly."""
        if _signature(request) != self.signature:
            raise ValueError(
                "incompatible Protenix resident session settings/runtime/model"
            )
        if self.selection:
            policy = importlib.import_module(
                f"{__package__}._kernel_policy" if __package__ else "_kernel_policy"
            )
            policy.bind_resident_selection(self.selection, Path(request["out"]))
        _arguments(request)
        started = time.perf_counter()
        inputs = json.loads(Path(request["input"]).read_text(encoding="utf-8"))
        if not isinstance(inputs, list) or len(inputs) != 1:
            raise ValueError("resident Protenix requires exactly one complex per task")
        # The old adapter always disables use_seeds_in_json, even if modelSeeds exists.
        configs = copy.deepcopy(self.configs)
        configs.input_json_path = str(Path(request["input"]).resolve())
        configs.dump_dir = str(Path(request["out"]).resolve())
        configs.seeds = [request["seed"]]
        configs.sample_diffusion.N_sample = request["settings"].get(
            "samples_per_seed", 1
        )
        self.runner.configs = configs
        self.runner.init_basics()
        self.runner.init_dumper(
            need_atom_confidence=True, sorted_by_ranking_score=False
        )
        templated = request["settings"].get("use_template", False)
        # The dataset keeps the library path until its one item has been read.
        with _template_library(configs, inputs[0]) if templated else nullcontext():
            loader = self.native.get_inference_dataloader(configs=configs)
            if len(loader.dataset) != 1:
                raise ValueError("native Protenix dataset must contain exactly one complex")
            # Match native infer_predict: reset after constructing loader, before iterating.
            # This seeds featurization, MSA sampling, DataLoader iterator and diffusion.
            self.native.seed_everything(
                seed=request["seed"], deterministic=configs.deterministic
            )
            seeded_rng = (
                _diagnostics._rng_fingerprint(self.torch)
                if self.diagnostic_initial_state is not None
                else None
            )
            iterator = iter(loader)
            batch = next(iterator)
        if len(batch) != 1:
            raise ValueError("native Protenix batch must contain exactly one complex")
        data, atom_array, error = batch[0]
        if error:
            raise RuntimeError(f"Protenix feature generation failed: {error}")
        if templated:
            _require_template_geometry(data["input_feature_dict"], inputs[0])
        configs = self.native.update_inference_configs(configs, data["N_token"].item())
        self.runner.configs = configs
        self.runner.update_model_configs(configs)
        self.torch.cuda.synchronize()
        features_done = time.perf_counter()
        diagnostic = None
        diagnostic_receipt = None
        try:
            if self.diagnostic_initial_state is not None:
                diagnostic = _diagnostics._Diagnostics(
                    self.runner.model,
                    self.torch,
                    self.diagnostic_initial_state,
                    protocol="protenix-native-stage-fingerprints-v1",
                )
                diagnostic.record["rng_after_native_seed"] = seeded_rng
                diagnostic.record["features_before_predict"] = (
                    _diagnostics._fingerprint(data["input_feature_dict"], self.torch)
                )
                diagnostic.record["rng_before_predict"] = _diagnostics._rng_fingerprint(
                    self.torch
                )
                diagnostic.record["runner_config"] = configs.to_dict()
                diagnostic.observe_model(
                    self.runner.model,
                    names=(
                        "model",
                        "input_embedder",
                        "input_embedder.atom_attention_encoder",
                        "input_embedder.atom_attention_encoder.linear_no_bias_q",
                        "input_embedder.atom_attention_encoder.atom_transformer",
                        "relative_position_encoding",
                        "msa_module",
                        "pairformer_stack",
                        "diffusion_module",
                        "confidence_head",
                    ),
                )
                diagnostic.observe_atom_reductions(
                    self.runner.model.input_embedder.atom_attention_encoder
                )
            if self.selection:
                compute = importlib.import_module(
                    f"{__package__}._native_compute"
                    if __package__
                    else "_native_compute"
                )
                scope = compute.NativeCompute(
                    Path(request["out"]).parent / "native-compute.json"
                )
            else:
                scope = nullcontext()
            observed = (
                _diagnostics.diffusion_widths(self.runner.model.diffusion_module)
                if "samples_per_seed" in request["settings"]
                else nullcontext()
            )
            with scope as trace, observed as widths:
                if trace is None:
                    prediction = self.runner.predict(data)
                else:
                    assert self.selection is not None
                    if self.selection["selected_kernel_backend"] == "fused":
                        importlib.import_module(
                            "cuequivariance_torch.primitives.triangle"
                        )
                        trace.watch_cueq()
                    with trace.forward():
                        prediction = self.runner.predict(data)
            self.torch.cuda.synchronize()
            forward_done = time.perf_counter()
        finally:
            if diagnostic is not None:
                diagnostic_receipt = diagnostic.finish(
                    self.runner.model,
                    Path(request["out"]) / "resident-diagnostics.json",
                )
        prediction["coordinate"] = self.native.fix_cterminal_carboxyl_oxygens(
            prediction["coordinate"], atom_array
        )
        mark_undefined_chain_pair_pae(prediction)
        self.runner.dumper.dump(
            dataset_name="",
            pdb_id=data["sample_name"],
            seed=request["seed"],
            pred_dict=prediction,
            atom_array=atom_array,
            entity_poly_type={
                key: value
                for key, value in data["entity_poly_type"].items()
                if value != "non-polymer"
            },
        )
        self.torch.cuda.synchronize()
        finished = time.perf_counter()
        # All feature/coordinate tensors are local; server GC/cache handling follows.
        return {
            "timings": {
                "features_seconds": features_done - started,
                "forward_seconds": forward_done - features_done,
                "output_seconds": finished - forward_done,
                "prediction_seconds": finished - started,
            },
            **({"diagnostics": diagnostic_receipt} if diagnostic_receipt else {}),
            "effective_dtype": configs.dtype,
            "seed": request["seed"],
            "num_samples": configs.sample_diffusion.N_sample,
            **(
                {
                    "diffusion_forward_width_counts": dict(widths),
                    "peak_diffusion_forward_width": max(widths),
                }
                if widths
                else {}
            ),
            "rng_policy": "native-seed-before-loader-iteration-v1",
        }
