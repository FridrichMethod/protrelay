"""OpenDDE offline diffusion with explicit native constraints and draw ordinals."""

from protrelay import revisions

from .. import _request
from ..protenix.input import native_job
from .confidence import read_opendde_native_confidence


def _model_name(spec):
    """Name the native model: the bound runtime's declaration, else the registered revision's."""
    runtime = spec.get("runtime") or {}
    if name := runtime.get("model_name"):
        if not isinstance(name, str):
            raise ValueError("runtime.model_name must be a string")
        return name
    revision = revisions.lock("opendde").resolve(runtime.get("source_sha"))
    if len(revision.model_ids) != 1:
        raise ValueError(
            f"opendde revision {revision.id} registers models {list(revision.model_ids)}; "
            "declare runtime.model_name"
        )
    return revision.model_ids[0]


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


def collect(invocation, member_id):
    return _request.collect_draws(
        invocation,
        member_id,
        lambda p, r: read_opendde_native_confidence(
            p["structure"], p["full_confidence"], p["confidence"], r
        ),
    )
