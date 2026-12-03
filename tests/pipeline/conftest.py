"""Design results of the four producers, built from the handoff fixtures on CPU.

BoltzGen and PXDesign run their real `prepare` and `collect` against a synthetic native
output directory, so their roles, placeholder files, receipts and result metadata are what the
adapters emit. RFD4 and BindCraft2 results carry the declared raw native role of the fixture
file. No native tool ran: this is fixture evidence for the connections, not model output.
"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from protrelay.contracts import Artifact, ToolResult
from protrelay.tools.design import boltzgen, pxdesign

PRODUCERS = Path(__file__).resolve().parents[1] / "fixtures" / "handoff" / "producers"
PROTOCOL = {
    "schema_version": 2,
    "status": "complete",
    "protocol": "boltzgen-design-only-v1",
    "configured_steps": ["design"],
    "completed_steps": ["design"],
    "inverse_folding_enabled": False,
    "asset_resolution_scope": "native-configuration",
    "downloads_allowed": False,
}


class Producers:
    def __init__(self, root: Path):
        self.root = root

    def _copy(self, name: str, target: str) -> Path:
        path = self.root / target
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PRODUCERS / name, path)
        return path

    def rfd4(self) -> ToolResult:
        path = self._copy("rfd4_backbone.cif", "rfd4/backbone.cif")
        return ToolResult("rfd4-1", "rfd4", "complete", (Artifact.from_path("backbone", path),))

    def bindcraft2(self) -> ToolResult:
        path = self._copy("bindcraft2_ranked_structure_1.cif", "bc2/ranked_1.cif")
        artifact = Artifact.from_path("ranked_structure_1", path)
        return ToolResult("bc2-1", "bindcraft2", "complete", (artifact,))

    def boltzgen(self, *, replaced: bool) -> ToolResult:
        """`replaced=False`: no UNK residue, `backbone` and `native_structure` are one file."""
        runtime = {
            key: str(self.root / key)
            for key in ("checkpoint", "folding_checkpoint", "moldir", "cache")
        }
        name = "boltzgen_native_unk.cif" if replaced else "boltzgen_native_resolved.cif"
        work = self.root / f"boltzgen-{'placeholder' if replaced else 'native'}"
        invocation = boltzgen.prepare(
            {
                "seed": 7,
                "member_id": "m",
                "runtime": runtime,
                "native": {"entities": [{"protein": {"id": "A", "sequence": "3"}}]},
                "binder_length": 3,
                "target_sequences": {"target": "KD"},
            },
            work,
        )
        native = Path(invocation.expected["native"]) / "intermediate_designs" / "m.cif"
        native.parent.mkdir(parents=True)
        shutil.copyfile(PRODUCERS / name, native)
        # Token order of the native writer: binder, target, then the atomized magnesium.
        mask = np.array([1, 1, 1, 0, 0, 0] if replaced else [0, 0, 0, 0, 0, 0])
        kinds = np.array([0, 0, 0, 0, 0, 3])
        np.savez(native.with_suffix(".npz"), design_mask=mask, mol_type=kinds)
        Path(invocation.expected["protocol"]).write_text(
            json.dumps(
                PROTOCOL
                | {
                    "design_checkpoint": runtime["checkpoint"],
                    "resolved_assets": [
                        runtime[k] for k in ("checkpoint", "folding_checkpoint", "moldir")
                    ],
                }
            )
        )
        result = boltzgen.collect(invocation, "m")
        assert result.state == "complete", result.metadata
        return result

    def pxdesign(self) -> ToolResult:
        invocation = pxdesign.prepare(
            {
                "seed": 21,
                "member_id": "p",
                "binder_length": 3,
                "native": [{"name": "test", "sequences": []}],
                "runtime": {"data_dir": "/data", "checkpoints": "/weights"},
            },
            self.root / "pxdesign",
        )
        native = Path(invocation.expected["native"]) / "sample.cif"
        native.parent.mkdir(parents=True)
        shutil.copyfile(PRODUCERS / "pxdesign_native_xpb.cif", native)
        result = pxdesign.collect(invocation, "p")
        assert result.state == "complete", result.metadata
        return result


@pytest.fixture
def producers(tmp_path):
    return Producers(tmp_path)


def _load(name):
    qualified = f"protrelay_pipeline_{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    spec = importlib.util.spec_from_file_location(qualified, Path(__file__).parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def support():
    """Stand-in native outputs for the handoff chain (`handoff_support.py`)."""
    return _load("handoff_support")


@pytest.fixture(scope="session")
def selection():
    """LigandMPNN calls and stand-in native FASTA files for the selection tests."""
    return _load("selection_support")


@pytest.fixture(scope="module")
def opendde_binding(opendde_fixture_bindings):
    with opendde_fixture_bindings() as sites:
        yield sites["opendde_v2.pt"]
