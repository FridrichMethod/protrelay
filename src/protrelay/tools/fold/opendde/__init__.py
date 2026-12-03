"""OpenDDE offline diffusion with explicit native constraints and draw ordinals."""

from protrelay import revisions

from .. import _lazy, _request
from ..protenix.input import native_job
from ._opendde_driver import ADAPTER_API


def _revision(spec):
    """Return the registered revision the request's runtime selects, if this adapter serves it."""
    runtime = spec.get("runtime") or {}
    revision = revisions.lock("opendde").resolve(runtime.get("source_sha"))
    revision.require_api(ADAPTER_API)
    return revision


def _reject_masked_positions(job):
    """Refuse X in a protein sequence, which OpenDDE reads as a masked design position."""
    for entity in job["sequences"]:
        if "X" in str(entity.get("proteinChain", {}).get("sequence", "")).upper():
            raise ValueError(
                "OpenDDE reads X in a protein sequence as a masked backbone "
                "design position; supply defined residues"
            )


def _reject_reserved_name(name):
    """Refuse the job name OpenDDE reserves for its error directory (ERR, any case)."""
    if name.casefold() == "err":
        raise ValueError(
            "OpenDDE reserves the job name ERR for error reports; rename the request"
        )


def _model_name(spec):
    """Name a model of the selected revision: the runtime's declaration, else its first model."""
    revision = _revision(spec)
    runtime = spec.get("runtime") or {}
    models = list(revision.model_ids)
    if (name := runtime.get("model_name")) is not None:
        if not isinstance(name, str) or name not in models:
            raise ValueError(
                f"opendde model {name!r} is not registered for revision {revision.id} "
                f"({revision.sha}); registered models: {models}"
            )
        return name
    if not models:
        raise ValueError(f"opendde revision {revision.id} registers no model")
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
    _reject_reserved_name(name)
    _reject_masked_positions(native[0])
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


# The native readers need numpy and gemmi; importing the adapter must not.
_lazy.attach(__name__, {"read_opendde_native_confidence": "confidence"}, ("confidence",))
