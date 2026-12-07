"""OpenDDE offline diffusion with explicit native constraints and draw ordinals."""

from dataclasses import replace

from protrelay import revisions

from .. import _request
from .._protenix_input import native_job
from . import _opendde_driver as driver
from ._declaration import DECLARATION
from ._opendde_driver import ADAPTER_API


def resolve_model(runtime, *, with_assets=False):
    """Resolve a model and its source; include the bound checkpoint when preparing a run."""
    if not isinstance(runtime, dict):
        raise TypeError("OpenDDE runtime must be a mapping")
    revision = revisions.lock("opendde").resolve(runtime.get("source_sha"))
    revision.require_api(ADAPTER_API)
    name = driver.selected_model(revision.raw, runtime.get("model_name"))
    model = {"name": name, "source_sha": revision.sha}
    if with_assets and "assets" in runtime:
        if set(runtime["assets"]) != driver.ASSET_ROLES:
            raise ValueError(f"OpenDDE runtime.assets requires roles {sorted(driver.ASSET_ROLES)}")
        digest = runtime["assets"]["checkpoint"]["sha256"]
        driver.check_checkpoint(revision.raw, name, digest)
        model["checkpoint_sha256"] = digest
    return model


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


def feature_defaults(spec):
    """Resolve the request-dependent settings used by preparation and preflight."""
    return {"guided": bool(spec.get("constraint")), "use_msa": bool(spec.get("msa"))}


def prepare(spec, workdir):
    name, seed = _request.name_and_seed(spec)
    if seed >= 2**32:
        raise ValueError("OpenDDE seed must fit an unsigned 32-bit integer")
    model = resolve_model(spec.get("runtime") or {}, with_assets=True)
    settings = _request.options(spec, DECLARATION, **feature_defaults(spec))
    if spec.get("templates"):
        raise ValueError("This OpenDDE adapter accepts native constraints for guidance")
    native = native_job(spec, settings, workdir)
    _reject_reserved_name(name)
    _reject_masked_positions(native[0])
    if bool(native[0].get("constraint")) != settings["guided"]:
        raise ValueError("OpenDDE guidance setting differs from supplied constraints")
    paths = _request.prediction_paths(name, seed, settings["samples_per_seed"], workdir)
    inv = _request.build(
        "opendde", __file__, spec, workdir, native, paths, settings, model=model
    )
    resident = inv.settings["resident"]
    resident["request"]["rigid_contact"] = "native_default"
    # The retained runner rebinds guidance.enable for each job.
    del resident["compatibility"]["guided"]
    return inv


# Draw-local artifact roles that read_draw consumes.
CONFIDENCE_ROLES = ("structure", "full_confidence", "confidence")


def read_draw(files, roles, components):
    """Read one draw's native files by the layout its full data carries."""
    from .confidence import read_opendde_native_confidence

    return read_opendde_native_confidence(
        files["structure"], files["full_confidence"], files["confidence"], roles
    )


def collect(invocation, member_id):
    result = _request.collect_draws(invocation, member_id, lambda p, r: read_draw(p, r, None))
    model = invocation.settings["resident"]["request"]["model"]
    return replace(result, metadata={**result.metadata, "resolved_model": dict(model)})
