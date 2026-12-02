"""Run the adapter scenarios of the compatibility probes once and record what they prepare.

The suite is table-driven from the declarations in ``protrelay.tools`` and
``protrelay.runtime.native.contract``. It runs against the installed distribution
(``make check`` installs the wheel and runs ``python -I -m pytest tests``). Everything is CPU
and fixture evidence: no native or GPU execution happens here.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import gemmi
import numpy as np
import pytest

COMPAT = Path(__file__).resolve().parents[1] / "compat"


def _load(name):
    qualified = f"protrelay_conformance_{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    spec = importlib.util.spec_from_file_location(qualified, COMPAT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


class Recording:
    """An adapter module that keeps every invocation it prepared and every result it read."""

    def __init__(self, label, module, log):
        self._label, self._module, self._log = label, module, log

    def prepare(self, spec, workdir):
        invocation = self._module.prepare(spec, workdir)
        self._log.setdefault(self._label, {"prepared": [], "collected": []})["prepared"].append(
            invocation
        )
        return invocation

    def collect(self, invocation, member_id):
        result = self._module.collect(invocation, member_id)
        self._log.setdefault(self._label, {"prepared": [], "collected": []})["collected"].append(
            (invocation, result)
        )
        return result

    def __getattr__(self, key):
        return getattr(self._module, key)


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _design_cif(path, *, annotations=False, binder=None):
    """One chain "X" with a single ALA residue; optionally the native annotations."""
    residue = gemmi.Residue()
    residue.name = "ALA"
    residue.seqid = gemmi.SeqId(1, " ")
    for i, label in enumerate(("N", "CA", "C", "O")):
        atom = gemmi.Atom()
        atom.name = label
        atom.element = gemmi.Element(label[0])
        atom.pos = gemmi.Position(i, i * 0.5, 0)
        residue.add_atom(atom)
    chain = gemmi.Chain("X")
    chain.add_residue(residue)
    model = gemmi.Model(1)
    model.add_chain(chain)
    structure = gemmi.Structure()
    structure.name = "synthetic"
    structure.add_model(model)
    document = structure.make_mmcif_document()
    block = document.sole_block()
    if annotations:
        category = block.get_mmcif_category("_atom_site.")
        category["annotation_src-component_1_atom"] = [False] * len(category["id"])
        block.set_mmcif_category("_atom_site.", category)
    if binder:
        block.set_pair("_bindcraft.binder_chains", binder)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    document.write_file(str(path))
    return Path(path)


def _complete_rfd4(root, adapter):
    template = _design_cif(root / "rfd4-template.cif")
    spec = {
        "seed": 34,
        "model_snapshot": str(root),
        "batch_size": 2,
        "members": [
            {"member_id": "second", "requested_seed": 34, "annotated_cif": str(template)},
            {"member_id": "first", "requested_seed": 97, "annotated_cif": str(template)},
        ],
    }
    invocation = adapter.prepare(spec, root / "rfd4-complete")
    work = Path(invocation.cwd)
    names = [m["example"] for m in invocation.settings["members"]]
    _json(work / "hydra/.hydra/config.yaml", {"seed": 34, "batch_size": 2})
    batch = {
        "example_ids": names,
        "batch_index": 0,
        "tokens_per_member": [12, 9],
        "padded_tokens": 12,
        "precision": "bf16",
    }
    _json(work / "batches.json", {"checkpoint_loads": 1, "events": [], "native_batches": [batch]})
    for name in names:
        stem = name + "_job0"
        _design_cif(work / "native" / stem / (stem + "_generated.cif"), annotations=True)
    return [adapter.collect(invocation, member) for member in ("first", "second")]


def _complete_bindcraft2(root, adapter):
    target = _design_cif(root / "bindcraft2-context.cif")
    spec = {
        "seed": 13,
        "member_id": "m",
        "native": {"max_trajectories": 1, "targets": [{"target_path": str(target)}]},
        "runtime": {
            "source_dir": "/src",
            "source_sha": "revision",
            "af_params_dir": "/af",
            "mpnn_checkpoint": "/weights/mpnn.npz",
            "asset_inventory": {"af": {"path": "/af/example.npz", "sha256": "a" * 64, "size": 5}},
        },
    }
    invocation = adapter.prepare(spec, root / "bindcraft2-complete")
    native = Path(invocation.expected["native"])
    table = native / "1_Trajectories/!_Trajectories.csv"
    table.parent.mkdir(parents=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["design", "hash", "terminated"])
        writer.writeheader()
        writer.writerow({"design": "try1", "hash": "abc", "terminated": ""})
    _json(native / ".campaign_state.json", {"trajectories": 1, "accepted": 0})
    _json(native / "campaign_metadata.json", {"revision": "revision"})
    _design_cif(table.parent / "try1" / "try1_trajectory.cif", binder="X")
    _json(
        invocation.expected["receipt"],
        {
            "native_exit_code": 0,
            "seed": 13,
            "source_sha": "revision",
            "trajectory_calls": [{"terminated": ""}],
            "validation_calls": [],
            "retention_calls": [],
            "generation_redesign": [{"design": "try1", "hash": "abc", "sequences": ["A"]}],
            "decode_calls": [{"sequences": ["A"]}],
        },
    )
    return [adapter.collect(invocation, "m")]


def _complete_esmfold2(root, adapter, label):
    molecule = {
        "components": [
            {"instance_id": "A", "kind": "protein", "value": "A", "role": "binder"},
            {"instance_id": "B", "kind": "protein", "value": "A", "role": "target"},
        ]
    }
    invocation = adapter.prepare({"molecule": molecule, "seed": 2}, root / f"{label}-complete")
    structure = Path(invocation.expected["structure"])
    structure.parent.mkdir(parents=True, exist_ok=True)
    structure.write_text(
        "data_fixture\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n"
        "ATOM 1 C CA ALA A A 1 1 2 3 80.00\nATOM 2 C CA ALA B B 1 1 3 3 80.00\n",
        encoding="utf-8",
    )
    tokens = [
        {
            "chain": chain,
            "role": role,
            "polymer": "protein",
            "residue": 1,
            "ccd": "ALA",
            "native_token_index": index,
            "native_asym_id": index,
            "atom_start": index,
            "atom_count": 1,
        }
        for index, (chain, role) in enumerate((("A", "binder"), ("B", "target")))
    ]
    _json(
        invocation.expected["confidence"],
        {
            "schema_version": 2,
            "token_schema": "esmfold2-native-chaininfo-v1",
            "plddt_scale": "0-1",
            "pae_units": "angstrom",
            "tokens": tokens,
            "ptm": 0.7,
            "iptm": 0.6,
            "pair_chains_iptm": None,
        },
    )
    np.savez(
        invocation.expected["confidence_arrays"],
        plddt=np.full(2, 0.8),
        pae=np.array([[1.0, 5.0], [6.0, 2.0]]),
    )
    return [adapter.collect(invocation, "m")]


def completing_scenarios(root, tools):
    """Collects that complete for the labels the probe fixtures only reach as ``missing``.

    Each runs through ``tools.adapter`` so the recording wrapper keeps the results.
    """
    _complete_rfd4(root, tools.adapter("rfd4"))
    _complete_bindcraft2(root, tools.adapter("bindcraft2"))
    for label in ("esmfold2-fast", "esmfold2-full"):
        _complete_esmfold2(root, tools.adapter(label), label)


@pytest.fixture(scope="session")
def probes():
    return _load("probes")


@pytest.fixture(scope="session")
def recorded(probes, tmp_path_factory):
    """``{label: {"prepared": [...], "collected": [(invocation, result), ...]}}``."""
    from protrelay import tools

    log = {}
    original = tools.adapter
    root = tmp_path_factory.mktemp("conformance")
    tools.adapter = lambda label: Recording(label, original(label), log)
    try:
        probes.stage_inputs(root)
        logical = probes.Logical(root)
        for scenario in probes.SCENARIOS:
            scenario(root, logical)
        completing_scenarios(root, tools)
    finally:
        tools.adapter = original
    return log
