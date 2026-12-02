"""OpenDDE offline diffusion with explicit native constraints and draw ordinals."""

from protrelay import revisions

from .. import _request
from ..protenix.input import native_job
from ._opendde_driver import ADAPTER_API


def _model_name(spec):
    """Name a model of the selected revision: the runtime's declaration, else its only model."""
    runtime = spec.get("runtime") or {}
    revision = revisions.lock("opendde").resolve(runtime.get("source_sha"))
    revision.require_api(ADAPTER_API)
    models = list(revision.model_ids)
    if (name := runtime.get("model_name")) is not None:
        if not isinstance(name, str) or name not in models:
            raise ValueError(
                f"opendde model {name!r} is not registered for revision {revision.id} "
                f"({revision.sha}); registered models: {models}"
            )
        return name
    if len(models) != 1:
        raise ValueError(
            f"opendde revision {revision.id} registers models {models}; "
            "declare runtime.model_name"
        )
    return models[0]


def prepare(spec, workdir):
    name, seed = _request.name_and_seed(spec)
    model = _model_name(spec)
    settings = _request.options(
        spec,
        {
            "dtype": "bf16",
            "num_cycles": 10,
            "num_steps": 200,
            "samples_per_seed": 1,
            "guided": bool(spec.get("constraint")),
            "use_msa": bool(spec.get("msa")),
            "use_kernels": False,
        },
    )
    if spec.get("templates"):
        raise ValueError("This OpenDDE adapter accepts native constraints for guidance")
    native = native_job(spec, settings, workdir)
    if bool(native[0].get("constraint")) != settings["guided"]:
        raise ValueError("OpenDDE guidance setting differs from supplied constraints")
    paths = _request.prediction_paths(name, seed, settings["samples_per_seed"], workdir)
    return _request.build("opendde", __file__, spec, workdir, native, paths, settings, model=model)


# Draw-local artifact roles that read_draw consumes.
CONFIDENCE_ROLES = ("structure", "full_confidence", "confidence")


def read_draw(files, roles, components):
    """Read one draw's native files by the layout its full data carries."""
    from .confidence import read_opendde_native_confidence

    return read_opendde_native_confidence(
        files["structure"], files["full_confidence"], files["confidence"], roles
    )


def collect(invocation, member_id):
    return _request.collect_draws(invocation, member_id, lambda p, r: read_draw(p, r, None))


def __getattr__(name):
    # The native readers need numpy and gemmi; importing the adapter must not.
    if name == "read_opendde_native_confidence":
        from .confidence import read_opendde_native_confidence

        return read_opendde_native_confidence
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
