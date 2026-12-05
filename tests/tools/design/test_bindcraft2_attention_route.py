"""Which attention backend and triangle kernels reach BindCraft2's settings.

``install.md`` names one way to run chunked attention with cuEquivariance triangle updates on a
device where the native gradient fails on cuDNN attention: turn ``use_kernels`` off and state
both components in the native document. Fixture evidence: a stand-in BindCraft2 returns the
document that preparation wrote as its settings; no JAX or GPU is used.
"""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from protrelay.tools.design import bindcraft2
from protrelay.tools.design.bindcraft2 import _bindcraft2_driver as driver

CHUNKED = {"attention_backend": "chunked", "use_cueq": True}
SELECTED = {"attention_backend": "cudnn", "use_cueq": True}

# The names that the driver patches or reads; ``launch_campaign`` reads the settings document
# through the module, as the pinned campaign does.
VENDOR = {
    "__init__.py": "",
    "campaign.py": """\
import json
from pathlib import Path


class AlphaFoldDesignModel:
    pass


def read_settings(path):
    return json.loads(Path(path).read_text())


def run_trajectory():
    pass


def scored_trajectory_metrics():
    pass


def redesign_and_validate_binders():
    pass


def launch_campaign(settings, af2_weights, mpnn_weights):
    read_settings(settings)
""",
    "MPNN_stage.py": """\
def decode_sequence_candidates():
    pass


def predict_validation_ensemble():
    pass
""",
    "model_weights.py": "",
    "filters.py": "REGISTERED_FILTER_METRICS = {}\n",
    "loss.py": "REGISTERED_LOSSES = {}\n",
}

COMPUTE = f"""\
class Observer:
    def record(self):
        return {{}}


def select_policy(source):
    return {{"reference_smoke_ok": True, "selected_components": {SELECTED!r}}}


def install_observer(model, publish):
    return Observer()
"""


def launch(tmp_path, monkeypatch, **spec):
    """Prepare one member and run the driver's launch step on what preparation wrote."""
    target = tmp_path / "target.pdb"
    target.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )
    native = {
        "max_trajectories": 1,
        "save_binder_monomers": False,
        "targets": [{"target_path": str(target)}],
        **CHUNKED,
    }
    runtime = {
        "source_dir": "/src",
        "source_sha": "revision",
        "af_params_dir": "/af",
        "mpnn_checkpoint": "/weights/mpnn.npz",
        "asset_inventory": {"af": {"path": "/af/example.npz", "sha256": "a" * 64, "size": 5}},
    }
    invocation = bindcraft2.prepare(
        {"seed": 3, "member_id": "m", "native": native, "runtime": runtime, **spec},
        tmp_path / "attempt",
    )
    argv = list(invocation.argv[1:])

    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None

    compute = None
    if value("--compute-driver"):
        compute = tmp_path / "compute.py"
        compute.write_text(COMPUTE)
    args = argparse.Namespace(
        settings=value("--settings"),
        receipt=value("--receipt"),
        af_params=value("--af-params"),
        mpnn_checkpoint=value("--mpnn-checkpoint"),
        generation_only="--generation-only" in argv,
        compute_driver=str(compute) if compute else None,
    )
    source = tmp_path / "source"
    (source / "bindcraft").mkdir(parents=True)
    for name, text in VENDOR.items():
        (source / "bindcraft" / name).write_text(text)
    monkeypatch.syspath_prepend(str(source))
    receipt = {}
    with patch.dict(sys.modules):
        for name in [name for name in sys.modules if name.split(".")[0] == "bindcraft"]:
            del sys.modules[name]
        assert driver._launch(source.resolve(), args, native, receipt) == 0
    return receipt["resolved_settings"], Path(args.receipt).parent


@pytest.mark.parametrize("use_kernels", [False, None])
def test_with_kernels_off_the_documents_attention_route_reaches_the_vendor(
    tmp_path, monkeypatch, use_kernels
):
    resolved, output = launch(tmp_path, monkeypatch, use_kernels=use_kernels)
    assert {name: resolved[name] for name in CHUNKED} == CHUNKED
    # No smoke runs, so no kernel record is written.
    assert not (output / "kernel-selection.json").exists()
    assert not (output / "native-compute.json").exists()


def test_under_auto_the_selection_replaces_the_documents_attention_route(tmp_path, monkeypatch):
    resolved, output = launch(tmp_path, monkeypatch)
    assert {name: resolved[name] for name in SELECTED} == SELECTED
    assert (output / "kernel-selection.json").is_file()
    assert (output / "native-compute.json").is_file()
