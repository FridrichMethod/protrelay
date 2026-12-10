import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from protrelay.tools.fold.opendde.confidence import read_opendde_native_confidence
from protrelay import tools
from protrelay.contracts import Component, Molecule, file_digest
from protrelay.tools.fold import boltz, esmfold2, opendde, protenix


def molecule():
    return Molecule(
        (
            Component("A", "protein", "A", "enzyme"),
            Component("B", "protein", "A", "enzyme"),
            Component("C", "ligand", "ATP", "substrate"),
            Component("D", "ligand", "ATP", "substrate"),
        )
    ).to_dict()


def write_cif(path):
    path.write_text("""data_fixture
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 C CA ALA A A 1 1 2 3 80
ATOM 2 C CA ALA B B 1 1 3 3 80
HETATM 3 P P ATP C C 1 2 2 3 80
HETATM 4 P P ATP D D 1 2 3 3 80
""")


def protenix_sidecars(expected):
    coords, full, summary = (
        Path(expected[k]) for k in ("structure", "full_confidence", "confidence")
    )
    coords.parent.mkdir(parents=True, exist_ok=True)
    write_cif(coords)
    full.write_text(
        json.dumps(
            {
                "atom_to_token_idx": [0, 1, 2, 3],
                "token_asym_id": [3, 1, 5, 4],
                "atom_plddt": [0.8] * 4,
                "token_pair_pae": [[10] * 4] * 4,
                "token_has_frame": [True, True, True, False],
            }
        )
    )
    summary.write_text(json.dumps({"chain_pair_iptm": np.eye(4).tolist()}))


@pytest.mark.parametrize("adapter", [opendde, protenix, boltz, esmfold2])
def test_single_owner_and_packaged_driver(adapter, tmp_path):
    spec = {
        "molecule": molecule(),
        "seed": 23,
        "settings": {"samples_per_seed": 3, "dtype": "fp32"},
    }
    inv = adapter.prepare(spec, tmp_path)
    resident = inv.settings["resident"]
    assert resident["request"]["seed"] == 23
    assert resident["compatibility"]["dtype"] == "fp32"
    assert Path(resident["module"]).is_file()
    assert files(adapter).joinpath("lock.json").is_file()
    assert len(inv.expected) == (12 if adapter is boltz else 9)
    assert adapter.collect(inv, "m1").state == "missing"


# Every setting the declaration names, as prepare applied it to the spec of the test below.
REQUESTED = {
    boltz: {
        "samples_per_seed": 3,
        "dtype": "fp32",
        "use_kernels": "auto",
        "num_cycles": 3,
        "num_steps": 200,
        "use_potentials": True,
        "max_parallel_samples": None,
        "seed": 23,
    },
    esmfold2: {
        "samples_per_seed": 3,
        "dtype": "fp32",
        "num_cycles": 3,
        "num_steps": 50,
        "use_kernels": "auto",
        "seed": 23,
    },
    protenix: {
        "dtype": "fp32",
        "num_cycles": 10,
        "num_steps": 200,
        "samples_per_seed": 3,
        "use_template": False,
        "use_msa": False,
        "use_kernels": "auto",
        "seed": 23,
    },
    opendde: {
        "dtype": "fp32",
        "num_cycles": 10,
        "num_steps": 200,
        "samples_per_seed": 3,
        "guided": False,
        "use_msa": False,
        "use_kernels": "auto",
        "seed": 23,
    },
}


@pytest.mark.parametrize("adapter", [boltz, esmfold2, protenix, opendde])
def test_prepare_writes_the_requested_settings_and_the_model(adapter, tmp_path):
    spec = {
        "molecule": molecule(),
        "seed": 23,
        "settings": {"samples_per_seed": 3, "dtype": "fp32"},
    }
    inv = adapter.prepare(spec, tmp_path)
    requested = inv.settings["requested"]
    assert requested == REQUESTED[adapter]
    assert requested.keys() == {s.name for s in tools.declaration(inv.tool).settings}
    request = inv.settings["resident"]["request"]
    assert requested == {**request["settings"], "seed": request["seed"]}
    model = {
        boltz: {"name": "boltz2_conf"},
        esmfold2: {"name": "esmfold2-full"},
        protenix: {"name": "protenix-v2"},
        opendde: opendde.resolve_model({}),
    }[adapter]
    assert inv.settings["model"] == model == request["model"]


# The resident function that keys a loaded model, and the load-time settings it reads.
RESIDENT_KEYS = {
    boltz: ("_identity", ("dtype", "num_cycles", "num_steps", "use_potentials")),
    esmfold2: ("_compatibility", ("dtype", "num_cycles", "num_steps")),
    protenix: ("_signature", ("dtype", "num_cycles", "num_steps", "use_msa", "use_template")),
}


@pytest.mark.parametrize("adapter", [boltz, esmfold2, protenix])
def test_a_resident_keys_its_model_on_the_prepared_settings_alone(adapter, tmp_path):
    from importlib import import_module

    name, keyed = RESIDENT_KEYS[adapter]
    key = getattr(import_module(f"{adapter.__name__}.resident"), name)
    inv = adapter.prepare({"molecule": molecule()}, tmp_path)
    request = {"runtime": {}, **inv.settings["resident"]["request"]}
    for setting in keyed:
        value = request["settings"][setting]
        other = (
            not value
            if type(value) is bool
            else value + 1
            if type(value) is int
            else {"bf16": "fp32", "fp32": "bf16"}[value]
        )
        assert key({**request, "settings": {**request["settings"], setting: other}}) != key(request)
        # The declaration holds the default; the resident supplies none of its own.
        absent = {k: v for k, v in request["settings"].items() if k != setting}
        with pytest.raises(KeyError, match=setting):
            key({**request, "settings": absent})


@pytest.mark.parametrize("adapter", [opendde, protenix])
def test_duplicate_instances_survive_readback(adapter, tmp_path):
    spec = {"molecule": molecule(), "seed": 1}
    inv = adapter.prepare(spec, tmp_path)
    native = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert [next(iter(entity.values()))["id"] for entity in native[0]["sequences"]] == [
        ["A"],
        ["B"],
        ["C"],
        ["D"],
    ]
    protenix_sidecars(inv.expected)
    result = adapter.collect(inv, "sample1")
    assert result.state == "complete"
    assert result.metadata["molecule"] == molecule()
    assert result.metadata["seed"] == 1
    assert result.metadata["settings"] == inv.settings["requested"]
    assert [a.role for a in result.artifacts] == [
        "structure",
        "full_confidence",
        "confidence",
    ]
    for a in result.artifacts:
        a.verify()


def test_native_confidence_frames_axis_order_and_missing_pae(tmp_path):
    inv = opendde.prepare({"molecule": molecule()}, tmp_path)
    protenix_sidecars(inv.expected)
    args = [
        Path(inv.expected[k]) for k in ("structure", "full_confidence", "confidence")
    ]
    roles = {c["instance_id"]: c["instance_id"] for c in molecule()["components"]}
    data = read_opendde_native_confidence(*args, roles)
    assert [t["native_asym_id"] for t in data.tokens] == [3, 1, 5, 4]
    assert data.has_frame.tolist() == [True, True, True, False]
    assert data.pae[0, 1] == 10
    full = json.loads(args[1].read_text())
    full["token_pair_pde"] = full.pop("token_pair_pae")
    args[1].write_text(json.dumps(full))
    assert read_opendde_native_confidence(*args, roles).pae is None
    full["atom_plddt"][1] = 0.3
    args[1].write_text(json.dumps(full))
    assert opendde.collect(inv, "sample").state == "failed"


def test_declarative_input_modes_and_local_features(tmp_path):
    components = molecule()["components"]
    a3m = tmp_path / "a.a3m"
    a3m.write_text(">query\nA\n>homolog\nG\n")
    spec = {
        "molecule": {"components": components[:1]},
        "msa": {"A": {"unpaired": str(a3m)}},
    }
    for adapter in [opendde, boltz, protenix, esmfold2]:
        inv = adapter.prepare(spec, tmp_path / adapter.__name__.rsplit(".", 1)[1])
        assert Path(inv.settings["resident"]["request"]["input"]).is_file()
    with pytest.raises(ValueError, match="Full"):
        esmfold2.prepare({**spec, "variant": "fast"}, tmp_path / "fast")
    template = tmp_path / "template.json"
    template.write_text(
        json.dumps(
            [{"mmcif": "data_structure", "queryIndices": [0], "templateIndices": [10]}]
        )
    )
    inv = protenix.prepare(
        {**spec, "templates": {"A": str(template)}}, tmp_path / "templated"
    )
    assert inv.settings["requested"]["use_template"]
    with pytest.raises(ValueError, match="structural templates"):
        esmfold2.prepare(
            {**spec, "templates": {"A": str(template)}}, tmp_path / "esmtemplate"
        )


def test_esm_full_paired_input_for_arbitrary_instances(tmp_path):
    features = {}
    for name in ("A", "B"):
        p = tmp_path / (name + ".a3m")
        p.write_text(">query\nA\n>homolog key=3\nG\n")
        features[name] = {"paired": str(p)}
    inv = esmfold2.prepare({"molecule": molecule(), "msa": features}, tmp_path / "full")
    native = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert set(native["msa"]["targets"]) == {"A", "B"}
    assert native["msa"]["targets"]["B"]["paired_rows"] == 1
    assert native["chains"][0]["role"] == native["chains"][1]["role"]


def test_esmfold2_checks_paired_alignments_during_preparation(tmp_path):
    features = {}
    for name, key in (("A", 3), ("B", 4)):
        path = tmp_path / f"{name}.a3m"
        path.write_text(f">query\nA\n>homolog key={key}\nG\n")
        features[name] = {"paired": str(path)}
    with pytest.raises(ValueError, match="keys and row order must agree"):
        esmfold2.prepare({"molecule": molecule(), "msa": features}, tmp_path / "full")


def test_the_esmfold2_driver_validates_alignments_without_the_root_package(tmp_path):
    import subprocess
    import sys

    features = {}
    for name in ("A", "B"):
        paired, unpaired = tmp_path / f"{name}.paired.a3m", tmp_path / f"{name}.a3m"
        paired.write_text(">query\nA\n>homolog key=3\nG\n")
        unpaired.write_text("#1\n>query\nA\n>hit\nG\n")
        features[name] = {"paired": str(paired), "unpaired": str(unpaired)}
    inv = esmfold2.prepare({"molecule": molecule(), "msa": features}, tmp_path / "full")
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import _esmfold2_msa\n"
        "payload = json.loads(Path(sys.argv[2]).read_text())\n"
        "contract = _esmfold2_msa.validate_input(payload)\n"
        "assert contract['targets']['B']['paired_rows'] == 1\n"
        "assert contract['targets']['B']['prepared_depth'] == 3\n"
        "assert not any(name.split('.')[0] == 'protrelay' for name in sys.modules)\n"
    )
    package = str(files("protrelay").joinpath("tools", "fold", "esmfold2"))
    native = inv.settings["resident"]["request"]["input"]
    subprocess.run([sys.executable, "-I", "-c", code, package, native], check=True)


def test_the_esmfold2_receipt_records_a_consumed_alignment_by_row_count_and_digest(tmp_path):
    import hashlib
    from types import SimpleNamespace

    from protrelay.tools.fold.esmfold2._esmfold2_driver import consumption_receipt, native_inputs

    a3m = tmp_path / "alignment.a3m"
    a3m.write_text(">A_0 key=-1\nAG\n>A_1 key=-1\nA-\n")
    chain = {"id": "A", "type": "protein", "role": "enzyme", "sequence": "AG", "msa": str(a3m)}
    payload = {"chains": [chain]}

    class Alignment:
        @staticmethod
        def from_a3m(path, remove_insertions):
            return SimpleNamespace(sequences=["AG", "A-"])

    sequences = native_inputs(payload, lambda **kwargs: SimpleNamespace(**kwargs), None, Alignment)
    (row,) = consumption_receipt(payload, sequences)["chains"]
    assert row == {
        **chain,
        "msa_rows": 2,
        "msa_rows_sha256": hashlib.sha256(b"AG\nA-").hexdigest(),
    }
    sequences[0].msa.sequences[1] = "AA"
    with pytest.raises(ValueError, match="differs from frozen A3M"):
        consumption_receipt(payload, sequences)


def test_esmfold2_refuses_a_hash_line_after_the_first_alignment_record(tmp_path):
    a3m = tmp_path / "a.a3m"
    a3m.write_text("#1\n>query\nA\n#note\n>homolog\nG\n")
    spec = {
        "molecule": {"components": molecule()["components"][:1]},
        "msa": {"A": {"unpaired": str(a3m)}},
    }
    with pytest.raises(ValueError, match="# line after the first record"):
        esmfold2.prepare(spec, tmp_path / "refused")
    a3m.write_text("#1\n>query\nA\n>homolog\nG\n")
    inv = esmfold2.prepare(spec, tmp_path / "accepted")
    native = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    assert native["msa"]["targets"]["A"]["prepared_depth"] == 2


def test_boltz_rank_is_mapped_to_diffusion_ordinal(tmp_path):
    inv = boltz.prepare(
        {
            "molecule": molecule(),
            "name": "ensemble",
            "seed": 7,
            "settings": {"samples_per_seed": 2},
        },
        tmp_path,
    )
    summary = {
        "pair_chains_iptm": {str(i): {str(j): 0.2 for j in range(4)} for i in range(4)}
    }
    for i in range(2):
        prefix = f"draw_{i}_"
        coords = Path(inv.expected[prefix + "structure"])
        coords.parent.mkdir(parents=True, exist_ok=True)
        write_cif(coords)
        Path(inv.expected[prefix + "confidence"]).write_text(json.dumps(summary))
        np.savez(inv.expected[prefix + "plddt"], plddt=np.full(4, 0.8))
        np.savez(inv.expected[prefix + "pae"], pae=np.full((4, 4), 2.5))
    assert boltz.collect(inv, "member").state == "missing"
    (tmp_path / "native/draw-ranks.json").write_text(
        json.dumps(
            {
                "record_id": "ensemble",
                "seed": 7,
                "samples_per_seed": 2,
                "draw_to_rank": [1, 0],
            }
        )
    )
    result = boltz.collect(inv, "member")
    assert result.state == "complete"
    assert [r["native_rank"] for r in result.metadata["draws"]] == [1, 0]
    assert {a.role: Path(a.path).name for a in result.artifacts}[
        "draw_0_structure"
    ] == "ensemble_model_1.cif"


def test_boltz_writes_its_rank_receipt_only_after_a_diffusion_forward(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    from protrelay.tools.fold.boltz._boltz_draws import observe_draws

    def argsort(values, descending):
        order = sorted(range(len(values)), key=values.__getitem__, reverse=descending)
        return SimpleNamespace(tolist=lambda: order)

    writer_module = ModuleType("boltz_writer_fixture")
    writer_module.torch = SimpleNamespace(argsort=argsort)

    class Writer:
        def write_on_batch_end(self, trainer, model, prediction, indices, batch, index, loader):
            writer_module.torch.argsort(prediction["confidence_score"], descending=True)

    class Diffusion:
        def preconditioned_network_forward(self, noised_atom_coords):
            return noised_atom_coords

    Writer.__module__ = writer_module.__name__
    monkeypatch.setitem(sys.modules, writer_module.__name__, writer_module)
    monkeypatch.setitem(
        sys.modules,
        "boltz.model.modules.diffusionv2",
        SimpleNamespace(AtomDiffusion=Diffusion),
    )
    native = SimpleNamespace(BoltzWriter=Writer)
    prediction = {
        "exception": False,
        "coords": SimpleNamespace(shape=(3,)),
        "confidence_score": [0.5, 0.1, 0.9],
    }
    batch = {"record": [SimpleNamespace(id="ensemble")]}

    with observe_draws(native, tmp_path, 3, 7):
        with pytest.raises(ValueError, match="No native Boltz diffusion forward was observed"):
            Writer().write_on_batch_end(None, None, prediction, [0], batch, 0, 0)
        assert list(tmp_path.iterdir()) == []
        Diffusion().preconditioned_network_forward(None)
        Writer().write_on_batch_end(None, None, prediction, [0], batch, 0, 0)
    assert json.loads((tmp_path / "draw-ranks.json").read_text()) == {
        "record_id": "ensemble",
        "seed": 7,
        "samples_per_seed": 3,
        "draw_to_rank": [1, 2, 0],
    }


@pytest.mark.parametrize("adapter", [protenix, opendde, boltz])
def test_pair_keys_survive_native_input_codec(adapter, tmp_path):
    a3m = tmp_path / "pair.a3m"
    a3m.write_text(">query\nA\n>row key=12\nG\n")
    msa = {i: {"paired": str(a3m), "unpaired": str(a3m)} for i in ("A", "B")}
    inv = adapter.prepare({"molecule": molecule(), "msa": msa}, tmp_path / "fold")
    payload = json.loads(Path(inv.settings["resident"]["request"]["input"]).read_text())
    if adapter is boltz:
        for row in payload["sequences"][:2]:
            text = Path(row["protein"]["msa"]).read_text()
            assert text.splitlines()[2:] == ["12,G", "-1,G"]
    else:
        for row in payload[0]["sequences"][:2]:
            text = Path(row["proteinChain"]["pairedMsaPath"]).read_text()
            assert "UniRef100_PROTRELAY_PAIR000000012/" in text


def test_prediction_identity_is_verified_on_native_return(tmp_path):
    inv = opendde.prepare({"molecule": molecule()}, tmp_path)
    protenix_sidecars(inv.expected)
    coords = Path(inv.expected["structure"])
    coords.write_text(coords.read_text().replace("ALA B B", "GLY B B"))
    assert opendde.collect(inv, "m").state == "failed"


def test_native_invalid_marker_keeps_failed_draw_evidence(tmp_path):
    inv = esmfold2.prepare({"molecule": molecule()}, tmp_path)
    marker = Path(inv.expected["structure"]).with_name("invalid.json")
    marker.parent.mkdir(parents=True)
    marker.write_text('{"status": "invalid_confidence"}')
    result = esmfold2.collect(inv, "m")
    assert result.state == "failed"
    assert {a.role for a in result.artifacts} == {"native_invalid"}


@pytest.mark.parametrize("variant,msa_enabled", [("fast", False), ("full", True)])
def test_esmfold2_requires_the_two_snapshots_and_matching_msa_capability(tmp_path, variant, msa_enabled):
    from protrelay.runtime.native._loader import load

    model = tmp_path / "fold"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"msa_encoder": {"enabled": msa_enabled}}))
    esmc = tmp_path / "esmc"
    esmc.mkdir()
    spec = {"variant": variant, "molecule": molecule(),
            "runtime": {"model_snapshot": str(model), "esmc_snapshot": str(esmc)}}
    invocation = esmfold2.prepare(spec, tmp_path / "request")
    resident = invocation.settings["resident"]
    module = load(resident["module"], name="_protrelay_esmfold2_test")
    request = resident["request"]
    payload, kwargs = module._input(request)
    assert [chain["id"] for chain in payload["chains"]] == list("ABCD")
    assert kwargs == {}
    assert module._compatibility(request) != module._compatibility({
        **request, "settings": {**request["settings"], "dtype": "fp32"}
    })
    (model / "config.json").write_text(json.dumps({"msa_encoder": {"enabled": not msa_enabled}}))
    with pytest.raises(ValueError, match="MSA capability"):
        module._input(request)
    with pytest.raises(FileNotFoundError, match="Pinned snapshot missing"):
        module._input({**request, "runtime": {**spec["runtime"], "esmc_snapshot": str(tmp_path / "absent")}})


def test_esmfold2_kernel_probe_requires_successful_pinned_swiglu_dispatch(monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from protrelay.runtime.native import _kernel_policy as policy

    calls = []
    class Layer:
        def __init__(self, *args, **kwargs):
            self.pair_transition = self

        def to(self, **kwargs):
            return self

        def cuda(self):
            return self

        def eval(self):
            return self

        def set_kernel_backend(self, value):
            assert value == "fused"

        def _fused_pre_w3(self, tensor):
            calls.append("swiglu")
            return tensor

        def __call__(self, tensor, *args, **kwargs):
            if "attention_mask" in kwargs:
                return layers._fused_pair_bias(tensor)
            return self.pair_transition._fused_pre_w3(layers._fused_trimul_with_residual(tensor))

    def tensor(shape, **kwargs):
        return SimpleNamespace(shape=shape)

    layers = SimpleNamespace(PairUpdateBlock=Layer, AttentionPairBias=Layer,
                             _fused_trimul_with_residual=lambda x: x, _fused_pair_bias=lambda x: x)
    monkeypatch.setitem(sys.modules, "esm.models.esmfold2", SimpleNamespace(layers=layers))
    torch = SimpleNamespace(randn=tensor, ones=tensor, bool=bool, float32=float,
                            autocast=lambda *a, **kw: nullcontext())
    monkeypatch.setattr(policy, "_validate", lambda torch, value, shape: None)
    policy._esm(torch, float)
    assert calls == ["swiglu"]


@pytest.mark.parametrize("variant", ["fast", "full"])
@pytest.mark.parametrize("role", ["fold", "esmc"])
def test_esmfold2_checks_selected_snapshot_bytes_at_prepare_and_native_load(tmp_path, variant, role):
    from protrelay.runtime.native._loader import load

    fold, esmc = tmp_path / "fold", tmp_path / "esmc"
    fold.mkdir()
    esmc.mkdir()
    (fold / "config.json").write_text(json.dumps({"msa_encoder": {"enabled": variant == "full"}}))
    fold_weights, esmc_weights = fold / "model.safetensors", esmc / "shard.safetensors"
    fold_weights.write_bytes(b"fold")
    esmc_weights.write_bytes(b"esmc")
    registered = tmp_path / "registered"
    selected = fold_weights if role == "fold" else esmc_weights
    registered.write_bytes(selected.read_bytes())
    label = variant + "/model.safetensors" if role == "fold" else "esmc/shard.safetensors"
    record = {"path": str(registered), "sha256": file_digest(registered), "size": 4}
    runtime = {"model_snapshot": str(fold), "esmc_snapshot": str(esmc), "assets": {label: record}}
    spec = {"variant": variant, "molecule": molecule(), "runtime": runtime}
    invocation = esmfold2.prepare(spec, tmp_path / "request")
    resident = invocation.settings["resident"]
    module = load(resident["module"], name="_protrelay_esmfold2_test")
    module._input(resident["request"])
    registered.write_bytes(b"fake")
    with pytest.raises(ValueError, match="differs from the bound asset"):
        esmfold2.prepare(spec, tmp_path / "mismatch")
    with pytest.raises(ValueError, match="differs from the bound asset"):
        module._input(resident["request"])


def test_esmfold2_combined_checkpoint_uses_only_its_embedded_esmc(tmp_path):
    from protrelay.tools.fold.esmfold2._esmfold2_driver import snapshot_config

    (tmp_path / "config.json").write_text(json.dumps({"esmc_config": {}, "msa_encoder": {"enabled": True}}))
    runtime = {"model_snapshot": str(tmp_path)}
    assert snapshot_config(runtime, "full")["esmc_config"] == {}
    runtime["assets"] = {"esmc/config.json": {"path": str(tmp_path / "config.json")}}
    with pytest.raises(ValueError, match="Bundled ESMC"):
        snapshot_config(runtime, "full")


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_esmfold2_loads_a_bundled_esmc_in_the_requested_dtype_not_fp8(precision):
    """The pinned loader casts a bundled ESMC to its own default, fp8, unless told."""
    from protrelay.tools.fold.esmfold2._esmfold2_driver import load_folding_checkpoint

    class Torch:
        float32 = "float32"

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            cls.call = (path, kwargs)
            return cls()

        def eval(self):
            return self

    load_folding_checkpoint(Model, "/snapshot", Torch, precision)
    path, kwargs = Model.call
    assert path == "/snapshot"
    assert kwargs.pop("esmc_precision") == precision
    expected = {"load_esmc": False, "device": "cuda"}
    assert kwargs == (expected | {"dtype": "float32"} if precision == "fp32" else expected)


def test_esmfold2_portable_prepare_ignores_other_tools_assets_but_load_requires_a_snapshot(tmp_path):
    from protrelay.runtime.native._loader import load

    spec = {"molecule": molecule(), "runtime": {"assets": {"checkpoint": {"path": "/other/tool"}}}}
    invocation = esmfold2.prepare(spec, tmp_path / "prepare")
    resident = invocation.settings["resident"]
    native = load(resident["module"], name="_protrelay_esmfold2_test")
    assert Path(resident["request"]["input"]).is_file()
    with pytest.raises(ValueError, match=r"runtime\.model_snapshot"):
        native._input(resident["request"])


@pytest.mark.parametrize("role", ["fast/model.safetensors", "full/config.json", "esmc/shard.bin"])
def test_claimed_esmfold2_snapshot_requires_an_explicit_valid_directory(tmp_path, role):
    for value in ({}, {"model_snapshot": None}, {"model_snapshot": 17}, {"model_snapshot": ""}):
        runtime = {"assets": {role: {"path": "/registered"}}, **value}
        with pytest.raises(ValueError, match=r"runtime\.model_snapshot"):
            esmfold2.prepare({"molecule": molecule(), "runtime": runtime}, tmp_path / "prepare")


def test_esmfold2_checks_explicit_snapshot_paths_even_without_registered_roles(tmp_path):
    from protrelay.tools.fold.esmfold2._esmfold2_driver import snapshot_config

    model = tmp_path / "fold"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"msa_encoder": {"enabled": True}}))
    for value in ({}, {"esmc_snapshot": 17}, {"esmc_snapshot": ""}):
        runtime = {"model_snapshot": str(model), **value}
        with pytest.raises(ValueError, match=r"runtime\.esmc_snapshot"):
            esmfold2.prepare({"molecule": molecule(), "runtime": runtime}, tmp_path / "prepare")
        with pytest.raises(ValueError, match=r"runtime\.esmc_snapshot"):
            snapshot_config(runtime, "full")
    with pytest.raises(FileNotFoundError, match=r"runtime\.model_snapshot"):
        esmfold2.prepare({"molecule": molecule(), "runtime": {"model_snapshot": "/missing/model"}},
                         tmp_path / "prepare")
