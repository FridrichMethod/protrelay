import json
from pathlib import Path

import pytest

from protrelay.contracts import file_digest
from protrelay.tools.stability import absolute_stability as stability


def asset_record(path):
    return {"path": str(path), "sha256": file_digest(path), "size": path.stat().st_size}


@pytest.mark.parametrize("backend,model", [("esm3dg", "esm3"), ("saprotdg", "saprot")])
def test_score_output(tmp_path, backend, model):
    structure = tmp_path / "protein.pdb"
    structure.write_text("END\n")
    inv = stability.prepare(
        dict(
            structure=str(structure),
            variant=backend,
            weights=str(tmp_path),
            cache=str(tmp_path),
            chain="C",
            foldseek="/bin/true",
        ),
        tmp_path / "w",
    )
    # The envelope states the defaults prepare applied and the model of the variant.
    assert inv.settings["requested"] == {"seed": 0, "ensemble": "augmented"}
    assert inv.settings["model"] == {"name": model}
    score = Path(inv.expected["score"])
    assert stability.collect(inv, "s").state == "missing"
    score.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        model=model,
        variant="augmented",
        chain="C",
        dg=2,
        dg_std=1,
        units="kcal/mol",
        n_ensemble=3,
        checkpoint_predictions=[1, 2, 3],
        consumed={"structure": {"sha256": file_digest(structure)}},
    )
    score.write_text(json.dumps(record))
    result = stability.collect(inv, "s")
    assert result.state == "complete"
    assert result.metadata["dg"] == 2
    for changed in ({"variant": "plain"}, {"model": "esm3" if model == "saprot" else "saprot"}):
        score.write_text(json.dumps({**record, **changed}))
        assert stability.collect(inv, "s").state == "failed"
    for predictions in ([1, 2], [1, 2, float("nan")]):
        score.write_text(json.dumps({**record, "checkpoint_predictions": predictions}))
        assert stability.collect(inv, "s").state == "failed"
    record["consumed"]["structure"]["sha256"] = "0" * 64
    score.write_text(json.dumps(record))
    assert stability.collect(inv, "s").state == "failed"


@pytest.mark.parametrize(("backend", "model"), [("esm3dg", "esm3"), ("saprotdg", "saprot")])
def test_cold_and_resident_use_same_bound_cache_structure_and_complex_selection(
    tmp_path, monkeypatch, backend, model
):
    import os
    import sys

    from protrelay.tools.stability.absolute_stability import _resident_stability, _stability_driver

    structure = tmp_path / "test structure.pdb"
    structure.write_text("END\n")
    cache = tmp_path / "model cache"
    cache.mkdir()
    for key in ("HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_CACHE",
                "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        monkeypatch.delenv(key, raising=False)
    spec = dict(variant=backend, structure=str(structure), weights=str(tmp_path), cache=str(cache),
                complex_mode=True, binder_chain="C", target_chain="T", seed=37, ensemble="plain",
                foldseek="/bin/true")
    loads, predictions = [], []
    class Ensemble:
        def __init__(self, name, variant, weights):
            self.model = name
            loads.append((name, variant, weights, os.environ["HF_HOME"], os.environ["HF_HUB_OFFLINE"],
                          os.environ["TRANSFORMERS_OFFLINE"], os.environ["HF_HUB_CACHE"]))

        def score(self, path, *, chain, complex_mode, binder_chain, target_chain, foldseek):
            assert Path(path).resolve() == structure
            if model == "saprot":
                assert str(path) == "input.pdb"
                assert foldseek == "./foldseek"
                assert Path(foldseek).resolve() == Path("/bin/true").resolve()
            else:
                assert foldseek is None
            predictions.append((chain, complex_mode, binder_chain, target_chain))
            return dict(model=model, variant="plain", units="kcal/mol", n_ensemble=3,
                        checkpoint_predictions=[dict(dg_AB=i, dg_binder=i+1, dg_target=i+2) for i in (1,2,3)],
                        dg_AB=2, dg_binder=3, dg_target=4, dg_AB_std=1,
                        binder_chain=binder_chain, target_chain=target_chain,
                        consumed={"structure": {"sha256": file_digest(path)}, "torch_loads": []})

    monkeypatch.setattr(_stability_driver, "Ensemble", Ensemble)
    monkeypatch.setattr(_resident_stability, "Ensemble", Ensemble)
    seeds = []
    monkeypatch.setattr(_stability_driver, "seed_prediction", seeds.append)
    cold = stability.prepare(spec, tmp_path / "cold")
    monkeypatch.setattr(sys, "argv", list(cold.argv))
    _stability_driver.main()
    assert seeds == [37, 37]
    resident = stability.prepare(spec, tmp_path / "resident")
    assert resident.settings["requested"] == {"seed": 37, "ensemble": "plain"}
    request = resident.settings["resident"]["request"]
    assert request["seed"] == 37
    adapter = _resident_stability.Adapter(request)
    adapter.predict(request)
    assert loads == [(model, "plain", str(tmp_path), str(cache), "1", "1", str(cache / "hub"))] * 2
    assert predictions == [(None, True, "C", "T")] * 2
    for inv in (cold, resident):
        result = stability.collect(inv, "m")
        assert result.state == "complete" and result.metadata["dg_AB"] == 2
        assert result.metadata["consumed"]["structure"]["sha256"] == file_digest(structure)


@pytest.mark.parametrize(("label", "model"), [("esm3dg", "esm3"), ("saprotdg", "saprot")])
def test_registered_ensemble_must_match_preparation_native_loader_and_readback(tmp_path, label, model):
    from protrelay.tools.stability.absolute_stability._stability_driver import VARIANT_CKPTS, bound_paths

    assets, receipts = {}, []
    for variant in ("augmented", "plain"):
        for i, filename in enumerate(VARIANT_CKPTS[model][variant], 1):
            path = tmp_path / filename
            path.parent.mkdir(exist_ok=True)
            path.write_text(f"{model}-{variant}-{i}")
            if variant == "augmented":
                assets[f"ensemble/{i}"] = asset_record(path)
                receipts.append({"sha256": file_digest(path)})
    structure = tmp_path / "input.pdb"
    structure.write_text("END\n")
    runtime = {"cache": str(tmp_path), "weights": str(tmp_path), "assets": assets}
    spec = {"structure": str(structure), "variant": label, "runtime": runtime, "chain": "C"}
    if model == "saprot":
        binary = tmp_path / "foldseek"
        binary.write_bytes(b"foldseek")
        binary.chmod(0o755)
        runtime["foldseek"] = str(binary)
        assets["foldseek"] = asset_record(binary)
    with pytest.raises(ValueError, match="differs from the bound asset"):
        stability.prepare({**spec, "ensemble": "plain"}, tmp_path / "mismatch")
    with pytest.raises(ValueError, match="differs from the bound asset"):
        bound_paths(model, "plain", runtime)
    inv = stability.prepare(spec, tmp_path / "ok")
    assert json.loads(Path(inv.argv[inv.argv.index("--asset-binding") + 1]).read_text()) == assets
    score = Path(inv.expected["score"])
    score.parent.mkdir()
    consumed = {"checkpoints": receipts, "structure": {"sha256": file_digest(structure)}}
    if model == "saprot":
        consumed["foldseek"] = {"sha256": file_digest(binary)}
    record = {"model": model, "variant": "augmented", "chain": "C", "dg": 2, "dg_std": 1,
              "units": "kcal/mol", "n_ensemble": 3, "checkpoint_predictions": [1, 2, 3],
              "consumed": consumed}
    score.write_text(json.dumps(record))
    assert stability.collect(inv, "s").state == "complete"
    consumed["checkpoints"] = list(reversed(receipts))
    score.write_text(json.dumps(record))
    assert stability.collect(inv, "s").state == "failed"


@pytest.mark.parametrize(("model", "repo"), [
    ("esm3", "biohub--esm3-sm-open-v1"), ("saprot", "westlake-repl--SaProt_650M_AF2"),
])
def test_stability_registered_base_uses_the_selected_offline_cache(tmp_path, model, repo):
    from protrelay.tools.stability.absolute_stability._stability_driver import bound_paths

    hub = tmp_path / "hub" / ("models--" + repo)
    ref = hub / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("a" * 40)
    native = hub / "snapshots" / ("a" * 40) / "config.json"
    native.parent.mkdir(parents=True)
    native.write_text("correct")
    copy = tmp_path / "registered-config"
    copy.write_bytes(native.read_bytes())
    assets = {"base_revision": asset_record(ref), "base/config.json": asset_record(copy)}
    runtime = {"weights": str(tmp_path), "cache": str(tmp_path), "assets": assets}
    assert bound_paths(model, "plain", runtime)["base/config.json"] == native
    copy.write_text("changed")
    with pytest.raises(ValueError, match="base/config.json"):
        bound_paths(model, "plain", runtime)
