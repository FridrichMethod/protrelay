"""Calls and stand-in native FASTA files for the selection tests.

`prepare` runs the real `ligandmpnn.prepare`; `write_fasta` leaves the file(s) a native run
would leave at the paths that call expects, so the real `collect` reads them. No model runs:
fixture evidence for the connections between stages only.
"""

import dataclasses
from pathlib import Path

from protrelay.contracts import Artifact
from protrelay.tools.sequence import ligandmpnn

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
OMIT = object()


def prepare(tmp_path, backbone, *, seed=111, chains=("A",), plan=None, **extra):
    """The invocation of `ligandmpnn.prepare` for a fixture backbone and its selectors."""
    spec = {
        "backbone": str(FIXTURES / backbone),
        "seed": seed,
        "chains_to_design": list(chains),
        "runtime": {"source_dir": str(tmp_path / "source"), "assets": {"checkpoint": "w"}},
        **extra,
    }
    if plan is not None:
        spec["draw_plan"] = plan
    return ligandmpnn.prepare(spec, tmp_path / "lm")


def fasta_text(native, draws, *, temperature, seed, stem="design"):
    """One native FASTA file: the native record then `id=1..N`; `temperature` may be OMIT."""
    temp = [] if temperature is OMIT else [f"T={temperature}"]
    lines = [">" + ", ".join([stem, *temp, f"seed={seed}", "num_res=3"]), native]
    for number, text in enumerate(draws, 1):
        lines += [">" + ", ".join([stem, f"id={number}", *temp, f"seed={seed}", "x=1"]), text]
    return "\n".join(lines) + "\n"


def write_fasta(invocation, native, groups, *, temperature=None, seeds=None):
    """Write the FASTA file of every group of the call.

    `native` is the native record (chains joined by `:`), `groups` the draws of each group.
    The header temperature is the declared one unless `temperature` gives a value, a mapping
    from group to value or OMIT; the header seed is the declared native seed unless `seeds`
    maps a group to another one.
    """
    plan = invocation.settings["groups"]
    for index, (path, entry, draws) in enumerate(
        zip(invocation.expected.values(), plan, groups, strict=True)
    ):
        value = temperature.get(index) if isinstance(temperature, dict) else temperature
        if value is None:
            value = entry["temperature"]
        seed = (seeds or {}).get(index, invocation.settings["seed"] + entry["seed_offset"])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(fasta_text(native, draws, temperature=value, seed=seed))


def collect(invocation, native, groups, **kwargs):
    """The real `ligandmpnn.collect` of a call whose native FASTA files are written."""
    write_fasta(invocation, native, groups, **kwargs)
    return ligandmpnn.collect(invocation, "m")


def reregister(result, tmp_path, texts):
    """The result with FASTA files replaced by other text and re-hashed (`{role: text}`).

    The metadata stays as collect wrote it: these results model files that changed after
    collection and were registered again, or results assembled by an older collector.
    """
    artifacts = []
    for artifact in result.artifacts:
        if artifact.role in texts:
            path = tmp_path / "reregistered" / f"{artifact.role}.fa"
            path.parent.mkdir(exist_ok=True)
            path.write_text(texts[artifact.role])
            artifact = Artifact.from_path(artifact.role, path)
        artifacts.append(artifact)
    return dataclasses.replace(result, artifacts=tuple(artifacts))
