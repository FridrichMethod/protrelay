"""The model and revision of a confidence reading come from the worker's record, not a guess.

The model name is the binding's declaration, copied into the record (basis "binding"); the revision
is the checkout HEAD the worker observed (basis "observed"). A caller's value is "declared".

Fixture evidence: the shard worker runs with a CPU stand-in for the native launch, which writes
the native files of an ESMFold2 draw and returns the provenance a launch records. No model ran.
"""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from protrelay import runtime
from protrelay.analysis.confidence import confidence_metrics_from_reading
from protrelay.analysis.measurement import project_confidence
from protrelay.contracts import Component, Molecule
from protrelay.execution import run_worker
from protrelay.execution.worker import write_json
from protrelay.pipeline import read_worker_results
from protrelay.runtime import Run
from protrelay.tools.fold import describe_confidence, read_confidence

SHA = "9d0d9c975178074c1ce722d2d6eefac8b7057062"
MODEL = "biohub/ESMFold2.1-Fast"
CIF = """data_fixture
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
ATOM 1 C CA ALA A A 1 1 2 3 80.00
ATOM 2 C CA ALA B B 1 1 3 3 80.00
"""
MOLECULE = Molecule(
    (Component("A", "protein", "A", "binder"), Component("B", "protein", "A", "target"))
)
SIDECAR = {
    "schema_version": 2,
    "token_schema": "esmfold2-native-chaininfo-v1",
    "plddt_scale": "0-1",
    "pae_units": "angstrom",
    "tokens": [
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
    ],
    "ptm": 0.7,
    "iptm": 0.6,
    "pair_chains_iptm": None,
}


def native_files(invocation):
    expected = {role: Path(path) for role, path in invocation.expected.items()}
    expected["structure"].parent.mkdir(parents=True, exist_ok=True)
    expected["structure"].write_text(CIF)
    expected["confidence"].write_text(json.dumps(SIDECAR))
    np.savez(
        expected["confidence_arrays"],
        plddt=np.full(2, 0.8),
        pae=np.array([[1.0, 5.0], [6.0, 2.0]]),
    )


def worker_result(tmp_path, monkeypatch, provenance, tool="esmfold2-fast"):
    """Run the shard worker with a stand-in launch that returns `provenance` and read the result."""

    def launch(binding, invocations, **kwargs):
        for invocation in invocations:
            native_files(invocation)
        return [Run(0, "", "", dict(provenance)) for _ in invocations]

    monkeypatch.setattr(runtime, "run_resident", launch)
    shard = {
        "schema_version": 2,
        "kind": "shard",
        "shard_id": "fold",
        "attempt": "fold",
        "tool": tool,
        "protocol": {"dtype": "fp32"},
        "binding": {"native": {}},
        "members": [
            {
                "member_id": "m",
                "spec": {
                    "molecule": MOLECULE.to_dict(),
                    "name": "fold",
                    "seed": 0,
                    "settings": {"dtype": "fp32"},
                },
            }
        ],
        "requirements": {"size": 1, "stageable_sites": ["local"]},
        "output_dir": str(tmp_path / "out"),
        "timeout": 20,
    }
    manifest = tmp_path / "shard.json"
    write_json(manifest, shard)
    run_worker(manifest)
    _, (result,) = read_worker_results(tmp_path / "out" / "fold" / "results.json")
    assert result.state == "complete", result.metadata
    return result


def recorded(model=MODEL, revision=SHA):
    """What a launch records of the bound source: its declaration and the observed checkout."""
    provenance = {"source": {}}
    if model is not None:
        provenance["source"]["model_name"] = model
    if revision is not None:
        provenance["source"]["revision"] = revision
        provenance["source_revision"] = revision
    return provenance


def test_the_model_and_revision_recorded_by_the_worker_are_read_by_default(tmp_path, monkeypatch):
    result = worker_result(tmp_path, monkeypatch, recorded())
    assert result.metadata["execution"]["source"]["model_name"] == MODEL
    assert result.metadata["execution"]["source_revision"] == SHA
    reading = read_confidence(result, 0, instances=MOLECULE)
    assert (reading.model, reading.revision) == (MODEL, SHA)
    assert (reading.model_basis, reading.revision_basis) == ("binding", "observed")


def test_a_reading_without_a_record_keeps_what_the_caller_declared(tmp_path, monkeypatch):
    result = worker_result(tmp_path, monkeypatch, {})
    unknown = read_confidence(result, 0, instances=MOLECULE)
    assert (unknown.model, unknown.revision) == (None, None)
    assert (unknown.model_basis, unknown.revision_basis) == ("unknown", "unknown")
    declared = read_confidence(result, 0, instances=MOLECULE, model="m-x", revision=SHA)
    assert (declared.model, declared.revision) == ("m-x", SHA)
    assert (declared.model_basis, declared.revision_basis) == ("declared", "declared")
    partial = worker_result(tmp_path / "p", monkeypatch, recorded(model=None))
    mixed = read_confidence(partial, 0, instances=MOLECULE, model="m-x")
    assert (mixed.model, mixed.model_basis) == ("m-x", "declared")
    assert (mixed.revision, mixed.revision_basis) == (SHA, "observed")


def test_a_declaration_that_agrees_with_the_record_keeps_the_basis_of_the_record(
    tmp_path, monkeypatch
):
    result = worker_result(tmp_path, monkeypatch, recorded())
    same = read_confidence(result, 0, instances=MOLECULE, model=MODEL, revision=SHA)
    assert (same.model, same.revision) == (MODEL, SHA)
    assert (same.model_basis, same.revision_basis) == ("binding", "observed")
    # The adapter label and the registry name spell one model; a short revision names the
    # same checkout.
    label = read_confidence(result, 0, instances=MOLECULE, model="esmfold2-fast", revision=SHA[:12])
    assert (label.model, label.revision) == (MODEL, SHA)
    assert (label.model_basis, label.revision_basis) == ("binding", "observed")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"model": "esmfold2-full"}, "model 'esmfold2-full' contradicts"),
        ({"model": "biohub/ESMFold2.1"}, "model 'biohub/ESMFold2.1' contradicts"),
        ({"revision": "0" * 40}, "revision .* contradicts"),
        ({"revision": SHA[:-1] + "0"}, "revision .* contradicts"),
        ({"revision": "main"}, "revision 'main' contradicts"),
        # Only the declared value may be the abbreviation: a longer value is another revision.
        ({"revision": SHA + "-dirty"}, "revision .* contradicts"),
        ({"revision": SHA + "zzzz"}, "revision .* contradicts"),
        ({"revision": SHA + "0"}, "revision .* contradicts"),
        ({"revision": SHA + "bbbb"}, "revision .* contradicts"),
        ({"revision": SHA.upper() + "BBBB"}, "revision .* contradicts"),
    ],
)
def test_a_declaration_that_contradicts_the_record_is_refused(tmp_path, monkeypatch, change, match):
    result = worker_result(tmp_path, monkeypatch, recorded())
    with pytest.raises(ValueError, match=match):
        read_confidence(result, 0, instances=MOLECULE, **change)


def test_a_record_that_names_no_usable_value_does_not_decide(tmp_path, monkeypatch):
    for source, revision in (({"model_name": ""}, ""), ({"model_name": 3}, 7), ({}, None)):
        provenance = {"source": source}
        if revision is not None:
            provenance["source_revision"] = revision
        result = worker_result(tmp_path / str(source) / str(revision), monkeypatch, provenance)
        reading = read_confidence(result, 0, instances=MOLECULE, model="m-x", revision="r-1")
        assert (reading.model, reading.revision) == ("m-x", "r-1")
        assert (reading.model_basis, reading.revision_basis) == ("declared", "declared")


def test_the_basis_reaches_the_metrics_and_the_measurement_records(tmp_path, monkeypatch):
    result = worker_result(tmp_path, monkeypatch, recorded())
    recorded_reading = read_confidence(result, 0, instances=MOLECULE)
    declared = replace(
        recorded_reading,
        model_basis="declared",
        revision_basis="declared",
        model="m-x",
        revision="r-1",
    )
    for reading, model, model_basis, revision_basis in (
        (recorded_reading, MODEL, "binding", "observed"),
        (declared, "m-x", "declared", "declared"),
    ):
        metrics = confidence_metrics_from_reading(
            reading,
            binder_role="binder",
            target_role="target",
            pae_cutoff=10.0,
            low_confidence_threshold=70.0,
        )
        source = metrics["confidence_source"]
        assert (source["model"], source["model_basis"], source["revision_basis"]) == (
            model,
            model_basis,
            revision_basis,
        )
        for row in project_confidence(metrics):
            assert row.parameters["model"] == model
            assert row.parameters["model_basis"] == model_basis
            assert row.parameters["revision_basis"] == revision_basis


def test_describing_a_native_object_names_a_supplied_model_as_declared(tmp_path, monkeypatch):
    result = worker_result(tmp_path, monkeypatch, recorded())
    native = read_confidence(result, 0, instances=MOLECULE).native
    bare = describe_confidence(native)
    assert (bare.model_basis, bare.revision_basis) == ("unknown", "unknown")
    named = describe_confidence(native, model="m-x", revision="r-1")
    assert (named.model_basis, named.revision_basis) == ("declared", "declared")
    assert asdict(named)["model"] == "m-x"


@pytest.mark.parametrize(
    ("tool", "accepted", "refused"),
    [
        (
            "esmfold2-fast",
            ["esmfold2-fast", "biohub/ESMFold2.1-Fast"],
            ["biohub/ESMFold2.1", "esmfold2-full", "boltz2_conf", "opendde_v1", "other"],
        ),
        (
            "esmfold2-full",
            ["esmfold2-full", "biohub/ESMFold2.1"],
            ["biohub/ESMFold2.1-Fast", "esmfold2-fast", "boltz2_conf", "protenix-v2"],
        ),
    ],
)
def test_a_recorded_model_must_be_a_model_of_the_tool_of_the_result(
    tmp_path, monkeypatch, tool, accepted, refused
):
    for index, model in enumerate(accepted):
        result = worker_result(tmp_path / f"ok{index}", monkeypatch, recorded(model), tool=tool)
        reading = read_confidence(result, 0, instances=MOLECULE)
        # The recorded spelling is kept; the binding may name the label or the registry name.
        assert (reading.variant, reading.model, reading.model_basis) == (tool, model, "binding")
    for index, model in enumerate(refused):
        result = worker_result(tmp_path / f"no{index}", monkeypatch, recorded(model), tool=tool)
        assert result.state == "complete"
        with pytest.raises(ValueError, match=rf"model {model!r}.*not a model of {tool}"):
            read_confidence(result, 0, instances=MOLECULE)
        # Neither a matching declaration nor the typed entry reads around the contradiction.
        with pytest.raises(ValueError, match="not a model of"):
            read_confidence(result, 0, instances=MOLECULE, model=model)
        with pytest.raises(ValueError, match="not a model of"):
            read_confidence(result, 0, instances=MOLECULE, variant=tool)


def test_a_record_without_a_model_is_not_refused_by_the_tool_declaration(tmp_path, monkeypatch):
    result = worker_result(tmp_path, monkeypatch, recorded(model=None), tool="esmfold2-full")
    reading = read_confidence(result, 0, instances=MOLECULE)
    assert (reading.model, reading.model_basis) == (None, "unknown")
    assert (reading.revision, reading.revision_basis) == (SHA, "observed")


BAD_DECLARATIONS = [
    *(123, 1.5, True, b"aaaaaaa", ["a"], ("a",), {"a": 1}, "", object()),
    *(" ", "\n", "\t \n", "\u00a0"),
]


@pytest.mark.parametrize("kind", ["model", "revision"])
@pytest.mark.parametrize("with_record", [True, False], ids=["record", "no record"])
def test_a_declaration_that_is_not_a_nonempty_string_is_a_value_error(
    tmp_path, monkeypatch, kind, with_record
):
    result = worker_result(tmp_path, monkeypatch, recorded() if with_record else {})
    for bad in BAD_DECLARATIONS:
        with pytest.raises(ValueError, match=rf"declared {kind} must be a nonempty string"):
            read_confidence(result, 0, instances=MOLECULE, **{kind: bad})
    # Nothing declared is not a declaration, and the record or the absence reads as before.
    reading = read_confidence(result, 0, instances=MOLECULE, **{kind: None})
    recorded_basis = {"model": "binding", "revision": "observed"}[kind]
    assert getattr(reading, f"{kind}_basis") == (recorded_basis if with_record else "unknown")


def test_a_revision_name_that_cannot_be_compared_with_the_recorded_hash_is_refused(
    tmp_path, monkeypatch
):
    # A tag or a branch may resolve to the recorded hash, but the reading cannot show it. It is
    # refused while a record exists; without a record it is a declaration like any other.
    result = worker_result(tmp_path, monkeypatch, recorded())
    for name in ("main", "v1.0", "HEAD", SHA[:6], "g" * 40):
        with pytest.raises(ValueError, match=f"revision {name!r} contradicts"):
            read_confidence(result, 0, instances=MOLECULE, revision=name)
    for same in (SHA, SHA.upper(), SHA[:7], SHA[:12]):
        reading = read_confidence(result, 0, instances=MOLECULE, revision=same)
        assert (reading.revision, reading.revision_basis) == (SHA, "observed")
    bare = worker_result(tmp_path / "bare", monkeypatch, {})
    for name in ("main", "v1.0"):
        reading = read_confidence(bare, 0, instances=MOLECULE, revision=name)
        assert (reading.revision, reading.revision_basis) == (name, "declared")


@pytest.mark.parametrize("length", [40, 64], ids=["sha1", "sha256"])
def test_a_declared_abbreviation_of_the_recorded_hash_is_the_same_revision(
    tmp_path, monkeypatch, length
):
    observed = (SHA * 2)[:length]
    result = worker_result(tmp_path, monkeypatch, recorded(revision=observed))
    for same in (observed, observed.upper(), observed[:7], observed[:12], observed[:-1]):
        reading = read_confidence(result, 0, instances=MOLECULE, revision=same)
        assert (reading.revision, reading.revision_basis) == (observed, "observed")
    for other in (observed[:6], observed + "0", observed + "-dirty", observed[:-1] + "x"):
        with pytest.raises(ValueError, match="revision .* contradicts"):
            read_confidence(result, 0, instances=MOLECULE, revision=other)


def test_a_recorded_value_that_is_not_a_full_hash_is_matched_only_by_equality(
    tmp_path, monkeypatch
):
    result = worker_result(tmp_path, monkeypatch, recorded(revision=SHA[:12]))
    assert read_confidence(result, 0, instances=MOLECULE, revision=SHA[:12]).revision == SHA[:12]
    for other in (SHA[:7], SHA, SHA[:10]):
        with pytest.raises(ValueError, match="revision .* contradicts"):
            read_confidence(result, 0, instances=MOLECULE, revision=other)
