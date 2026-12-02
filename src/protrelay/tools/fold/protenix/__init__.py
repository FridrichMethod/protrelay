"""Protenix offline prediction on local MSAs and native template features."""

from .. import _request
from .input import native_job

# adapter_api levels of the lock.json revisions that this adapter serves.
ADAPTER_API = frozenset({1})


def prepare(spec, workdir):
    name, seed = _request.name_and_seed(spec)
    settings = _request.options(
        spec,
        {
            "dtype": "bf16",
            "num_cycles": 10,
            "num_steps": 200,
            "samples_per_seed": 1,
            "use_template": bool(spec.get("templates")),
            "use_msa": bool(spec.get("msa")),
            "use_kernels": False,
        },
    )
    model = spec.get("model", "protenix-v2")
    if model not in {
        "protenix-v2",
        "protenix_base_20250630_v1.0.0",
        "protenix_base_default_v1.0.0",
    }:
        raise ValueError("Unknown Protenix checkpoint")
    paths = _request.prediction_paths(name, seed, settings["samples_per_seed"], workdir)
    return _request.build(
        "protenix",
        __file__,
        spec,
        workdir,
        native_job(spec, settings, workdir),
        paths,
        settings,
        model=model,
    )


# Draw-local artifact roles that read_draw consumes.
CONFIDENCE_ROLES = ("structure", "full_confidence", "confidence")


def read_draw(files, roles, components):
    """Read one draw's native files."""
    from .confidence import read_protenix_confidence

    return read_protenix_confidence(
        files["structure"], files["full_confidence"], files["confidence"], roles
    )


def collect(invocation, member_id):
    return _request.collect_draws(invocation, member_id, lambda p, r: read_draw(p, r, None))


def __getattr__(name):
    # The native readers need numpy and gemmi; importing the adapter must not.
    if name == "read_protenix_confidence":
        from .confidence import read_protenix_confidence

        return read_protenix_confidence
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
