"""ESMFold2 Fast and Full with native per-instance chain metadata."""

from pathlib import Path

from .. import _lazy, _request
from . import _esmfold2_msa as msa_codec

# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})


def prepare(spec, workdir):
    mol = _request.system(spec)
    name, seed = _request.name_and_seed(spec)
    root = Path(workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    variant = spec.get("variant", "full").removeprefix("esmfold2-")
    if variant not in {"fast", "full"}:
        raise ValueError("Unknown ESMFold2 variant")
    if (
        spec.get("templates")
        or spec.get("distogram_conditioning")
        or spec.get("pocket")
    ):
        raise ValueError(
            "Released ESMFold2 checkpoints do not support structural templates"
        )
    settings = _request.options(
        spec,
        {
            "samples_per_seed": 1,
            "dtype": "bf16",
            "num_loops": 3,
            "num_sampling_steps": 50,
            "use_kernels": False,
        },
    )
    msa = _request.features(spec, mol, "msa")
    if msa and variant != "full":
        raise ValueError("MSAs require ESMFold2 Full")
    paired = {k: Path(v["paired"]) for k, v in msa.items() if "paired" in v}
    if paired:
        msa_codec.validate_paired_alignments(
            paired,
            {c.instance_id: c.value for c in mol.components if c.instance_id in paired},
        )
    policy = msa_codec.normalize_policy(spec.get("msa_policy"), paired=bool(paired))
    targets = {}
    chains = []
    for i, c in enumerate(mol.components):
        chain = {"id": c.instance_id, "role": c.role, "type": c.kind}
        chain["sequence" if c.kind == "protein" else c.encoding] = c.value
        if c.instance_id in msa:
            features = msa[c.instance_id]
            if not features or features.keys() - {"paired", "unpaired"}:
                raise ValueError("ESMFold2 MSA expects paired or unpaired local A3Ms")
            source = features.get("unpaired")
            if not source:
                # Keep the query when only paired homologs were supplied.
                source = root / f"query-{i}.a3m"
                source.write_text(f">query\n{c.value}\n")
            dest = root / f"alignment-{i}.a3m"
            targets[c.instance_id] = msa_codec.prepare_alignment(
                Path(source), dest, c.value, c.instance_id, seed, policy, paired
            )
            chain["msa"] = str(dest)
        chains.append(chain)
    native = {"id": name, "chains": chains}
    if msa:
        native["msa"] = {
            "protocol": msa_codec.PROTOCOL,
            "policy": policy,
            "selection_seed": seed,
            "targets": targets,
        }
    msa_codec.validate_input(native, backend="esmfold2-" + variant)
    if "native" in spec and native != spec["native"]:
        raise ValueError("ESMFold2 native request differs from declared inputs")
    expected = {}
    count = settings["samples_per_seed"]
    for i in range(count):
        dst = root / "native"
        prefix = ""
        if count > 1:
            dst /= f"draw_{i}"
            prefix = f"draw_{i}_"
        for role, filename in (
            ("structure", "prediction.cif"),
            ("confidence", "confidence.json"),
            ("confidence_arrays", "confidence.npz"),
        ):
            expected[prefix + role] = dst / filename
    return _request.build(
        "esmfold2-" + variant,
        __file__,
        spec,
        workdir,
        native,
        expected,
        settings,
        model="esmfold2-" + variant,
    )


# Draw-local artifact roles that read_draw consumes.
CONFIDENCE_ROLES = ("structure", "confidence", "confidence_arrays")


def read_draw(files, roles, components):
    """Read one draw's native files."""
    from .confidence import read_esmfold2_confidence

    return read_esmfold2_confidence(
        files["structure"],
        files["confidence_arrays"],
        files["confidence"],
        roles,
        instance_roles=None if components is None else _instance_roles(components),
    )


def _instance_roles(components):
    """Map instance IDs to the biological roles of the request, the namespace of the labels."""
    return {c["instance_id"]: c["role"] for c in components}


def collect(invocation, member_id):
    components = invocation.settings["molecule"]["components"]
    return _request.collect_draws(invocation, member_id, lambda p, r: read_draw(p, r, components))


# The native readers need numpy and gemmi; importing the adapter must not.
_lazy.attach(__name__, {"read_esmfold2_confidence": "confidence"}, ("confidence",))
