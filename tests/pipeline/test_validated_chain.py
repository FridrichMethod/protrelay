"""The complete CPU tool chain under `execution_mode` `validated`.

RFD4 designs a binder against an annotated target, LigandMPNN designs its sequence, one of four
fold backends predicts the designed complex and both absolute-stability variants score the
folded structure. Every shard of the chain is validated: each file input is bound to a role and
a digest, `$artifact` references carry the files, and one file serves two input roles. The chain
runs three ways and the traces are compared stage by stage: validated adapter calls with bound
inputs, the validated worker (register, preflight, `run_worker`) and the validated worker with a
return checkpoint that is moved and read back through the verified views.

The adapters, the shard documents, the task identity, the worker and the readers are the real
code. Only the native tools are replaced by `validated_chain_support`, which writes the files each
tool would leave behind from the bytes it was given. This is fixture evidence on CPU for the
connections between stages and for the validated execution record: no model ran, and nothing
here qualifies a native installation.
"""

import copy
import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from protrelay.analysis.measurement import confidence_measurements, measurement_document
from protrelay.contracts.roles import role_matches
from protrelay.execution import preflight, run_worker, task_identity
from protrelay.execution.protocol import NO_EVIDENCE, VERIFIED
from protrelay.execution.worker import write_json
from protrelay.pipeline import ResultStore, prediction_id, select_artifact
from protrelay.pipeline.handoff import backbone_input, structure_lineage
from protrelay.pipeline.sequences import apply_draw, sequence_view
from protrelay.tools.fold import read_confidence
from protrelay.tools.sequence import ligandmpnn

SUPPORT = Path(__file__).resolve().parent / "validated_chain_support.py"
FOLDS = ("boltz", "opendde", "protenix", "esmfold2-full")
MODES = ("direct", "worker", "checkpoint")
INSTANCES = {"A": "A", "B": "B"}
STAGES = ("design", "sequence", "fold", "esm3dg", "saprotdg")

# What the validated records say about each tool, written from the declarations: the setting
# `dtype` is applied (a carrier of the prepared request holds it), observed (the producer
# reports it) or neither. `imports` and `assets` are `declared` when the tool itself guards them
# and `unverifiable` when only the binding's word backs them.
CANNOT = "producer_cannot_observe"
UNSUPPORTED = "unsupported_setting"
DTYPE = {
    "rfd4": ("applied", "consistent", None),
    "ligandmpnn": ("unsupported", "unavailable", UNSUPPORTED),
    "boltz": ("applied", "unavailable", CANNOT),
    "opendde": ("applied", "consistent", None),
    "protenix": ("applied", "consistent", None),
    "esmfold2-full": ("applied", "unavailable", CANNOT),
    "esm3dg": ("unsupported", "unavailable", UNSUPPORTED),
    "saprotdg": ("unsupported", "unavailable", UNSUPPORTED),
}
GUARDED = {"opendde"}

# The task identities of the legacy (unmarked) shards of the chain. They do not depend on where
# the files live. Distributions that predate execution modes compute the same digests for these
# shard documents, so the numbers are frozen here and must never change.
LEGACY_IDS = {
    "design": "267878865e55e1c660405eb9d7bea947109e585ce022cec77270efb756df83bc",
    "sequence": "be65a5b62322c5cb46dd0d76fcabd8bdd50fe0b349d18ba64c73028cf1136a76",
    "esm3dg": "251ccd5cd2581f998090242d45805d20de3b2ed2cd81a0efe364ad6754dd9d0f",
    "saprotdg": "2e796db69b863ee310f5c8971507e67f19fd57ff986aa7fb103605b147390e21",
}
LEGACY_FOLD_IDS = {
    "boltz": "c804485de433490ad21ba6ae204222d71ca658d4040b0c5e538b1657e37cd8ec",
    "opendde": "ee332b974ef832c617ca4b93f7f58d745784068482b16dd8ce57d2199be2db7f",
    "protenix": "8612f191ecaefc26af4f9ddbcef164d820e28ea673ff84a5279e3b43c743b68f",
    "esmfold2-full": "469602ee0b1e763e3b6985dd1bdfe59d7b9e3ea730ff56b2d2d31fba31cf2604",
}


@pytest.fixture(scope="module")
def vc():
    """The chain runners (`validated_chain_support.py`); the test directories are not packages."""
    name = "protrelay_pipeline_validated_chain_support"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SUPPORT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_chain(chain, vc, support, fold, target):
    """Run every stage of the chain and return what must be identical in every mode."""
    store = ResultStore(chain.results)
    ids = {}

    def keep(stage, parents=(), **identity):
        ids[stage.label] = store.ingest(
            stage.result,
            protocol=stage.shard["protocol"],
            parent_ids=parents,
            attempt_id=stage.name,
            **identity,
        )
        return [ids[stage.label]]

    design = chain.design(target)
    selected = select_artifact(design.result, kind="structure", mode="raw_native")
    assert design.result.metadata["chain_sequences"] == {"A": "GGGG", "B": "SLVT"}
    parents = keep(design)

    sequence = chain.sequence(
        selected, backbone_input(selected, tool="rfd4", modes=["raw_native"]), support.PLAN
    )
    record = ligandmpnn.read_conversion(sequence.result)
    assert record.source["sha256"] == selected.artifact.sha256
    lineage = structure_lineage(design.result, record)
    assert lineage.raw_native_sha256 == selected.artifact.sha256
    assert lineage.pdb_sha256 == record.output["sha256"]
    parents = keep(sequence, parents)

    view = sequence_view(sequence.result)
    assert view.chain_order == ("A", "B") and view.designed_chains == ("A",)
    assert [len(g.draws) for g in view.groups] == [2, 1]
    draw = view.draw(1, 1)
    shift = vc.design_shift(selected.artifact.sha256)
    designed = support.designed_sequence(1, 1, shift, 4)
    assert draw.sequences == {"A": designed, "B": "SLVT"}
    molecule = apply_draw(support.binder_target(), draw, INSTANCES)
    assert [c.value for c in molecule.components] == [designed, "SLVT", "MG"]

    folded = chain.fold(fold, molecule)
    assert folded.result.metadata["molecule"] == molecule.to_dict()
    structure = select_artifact(folded.result, kind="structure")
    prediction = prediction_id(molecule, folded.shard["protocol"])
    fold_parents = keep(folded, parents, prediction_id=prediction)
    reading = read_confidence(folded.result, 0, instances=molecule)
    measurements = confidence_measurements(
        reading,
        binder_role="binder",
        target_role="target",
        pae_cutoff=10.0,
        low_confidence_threshold=70.0,
    )

    scores = {}
    for label in support.STABILITY:
        score = chain.stability(label, structure)
        consumed = score.result.metadata["consumed"]["structure"]["sha256"]
        assert consumed == structure.artifact.sha256
        keep(score, fold_parents)
        scores[label] = score
    stages = {"design": design, "sequence": sequence, "fold": folded, **scores}
    return {
        "stages": {label: stage_trace(stage) for label, stage in stages.items()},
        "design": selected.artifact.sha256,
        "pdb": record.output["sha256"],
        "sequences": sequences_of(view),
        "designed": designed,
        "molecule": molecule.to_dict(),
        "structure": structure.artifact.sha256,
        "prediction_id": prediction,
        "measurements": measurement_document(measurements),
        "result_ids": ids,
        "task_ids": {label: stage.task_id for label, stage in stages.items()},
        "stage_objects": stages,
    }


# The FASTA headers and the conversion record of LigandMPNN name the file it was given. A
# checkpoint view names the design by its digest, so the digests of these artifacts follow the
# file name. The sequences, the converted PDB and everything after them do not.
NAMED_BY_INPUT = ("sequences", "sequences_{group}", "structure_conversion")


def sequences_of(view):
    """The designed sequences of a view without the digests that follow the input file name."""
    groups = [
        (g.group, g.role, g.expected_draws, g.seed, g.temperature, g.native)
        + tuple((d.draw_id, d.index, d.seed, d.temperature, d.chains) for d in g.draws)
        for g in view.groups
    ]
    return {
        "chains": (view.chain_order, view.designed_chains, view.fixed_chains, view.source_chains),
        "seed": view.seed,
        "backbone_sha256": view.backbone_sha256,
        "groups": groups,
    }


def stage_trace(stage):
    """What a stage must show in every mode: identity, kept files, science and settings."""
    report = stage.report()
    kept = [
        (a.role, None if any(role_matches(n, a.role) for n in NAMED_BY_INPUT) else a.sha256)
        for a in stage.result.artifacts
        if any(role_matches(entry, a.role) for entry in stage.roles)
    ]
    private = {"execution", "returncode", "native_files", "structure_conversion"}
    return {
        "task_id": stage.task_id,
        "artifacts": sorted(kept),
        "science": {k: v for k, v in stage.result.metadata.items() if k not in private},
        "settings": report["settings"],
        "model": report.get("model"),
    }


@pytest.fixture(scope="module", params=FOLDS)
def runs(request, vc, support, tmp_path_factory):
    """The validated chain in each mode and the legacy chain, for one fold backend."""
    fold = request.param
    base = tmp_path_factory.mktemp(fold.replace("-", "_"))
    checkout = vc.make_checkout(base / "vendor")
    chains, traces = {}, {}
    for mode in MODES:
        chains[mode] = chain = vc.Chain(base / mode, support, checkout, mode=mode)
        target = vc.write_target(chain.root / "inputs" / "target.cif")
        traces[mode] = run_chain(chain, vc, support, fold, target)
    legacy = vc.Chain(base / "legacy", support, checkout, mode="worker", validated=False)
    target = vc.write_target(legacy.root / "inputs" / "target.cif")
    return SimpleNamespace(
        fold=fold,
        chains=chains,
        traces=traces,
        legacy=run_chain(legacy, vc, support, fold, target),
    )


def test_the_chain_agrees_in_direct_worker_and_checkpoint_modes(runs):
    direct = runs.traces["direct"]
    assert list(direct["stages"]) == list(STAGES)
    for mode in ("worker", "checkpoint"):
        trace = runs.traces[mode]
        for key in direct:
            if key != "stage_objects":
                assert trace[key] == direct[key], (mode, key)


def bound(stage, field, role):
    """The one evidence row the stage must report for a bound structure slot."""
    digest = next(i["sha256"] for i in stage.shard["inputs"] if i["role"] == role)
    return {
        "scope": "members[0]",
        "field": field,
        "kind": "structure",
        "state": "bound",
        "role": role,
        "sha256": digest,
    }


SLOTS = {
    "design": ("annotated_cif", "target"),
    "sequence": ("backbone", "backbone"),
    "fold": None,
    "esm3dg": ("structure", "structure"),
    "saprotdg": ("structure", "structure"),
}


def policy_of(tool):
    state = "declared" if tool in GUARDED else "unverifiable"
    return {
        "clean": "verified",
        "imports": state,
        "assets": state,
        "offline": "not declared",
        "network": "not declared",
    }


@pytest.mark.parametrize("mode", MODES)
def test_every_validated_stage_states_its_bound_slots_policy_and_settings(runs, mode):
    for label, stage in runs.traces[mode]["stage_objects"].items():
        evidence = stage.evidence()
        assert evidence["mode"] == "validated"
        assert evidence["content_verification"] == VERIFIED
        expected = SLOTS[label]
        rows = [] if expected is None else [bound(stage, *expected)]
        assert evidence["slots"] == rows, label
        assert evidence["paths_named_inside_bound_documents_not_covered"] == []
        policy = policy_of(stage.tool)
        assert stage.policy() == policy
        if mode == "direct":
            assert evidence["policy"] == {"state": "unavailable", "reason": "not_recorded"}
        else:
            # The worker recorded the source policy it applied beside the native provenance.
            assert stage.result.metadata["execution"]["policy"] == policy
            assert evidence["policy"] == {"state": "recorded", "report": policy}
        applied, observed, reason = DTYPE[stage.tool]
        row = stage.report()["settings"]["dtype"]
        assert row["requested"] == "fp32" and row["requested_by"] == "protocol"
        assert (row["applied"]["state"], row["observed"]["state"]) == (applied, observed), label
        assert row["observed"].get("reason") == reason, label
        if observed == "consistent":
            assert row["observed"]["value"] == "fp32"
        if applied == "applied":
            assert row["applied"]["value"] == "fp32"


def test_the_coordinator_froze_the_identity_that_each_worker_stage_ran_under(runs):
    for mode in ("worker", "checkpoint"):
        chain = runs.chains[mode]
        for label, stage in runs.traces[mode]["stage_objects"].items():
            assert chain.registered(label) == stage.task_id == stage.envelope["task_id"]
            assert stage.shard["execution_mode"] == "validated"
            # The identity names tool, protocol, specification, input digests and the mode:
            # it is the one `task_identity` computes for the shard document alone.
            assert task_identity(stage.shard) == stage.task_id


def worker_chain(tmp_path, vc, support, **options):
    checkout = vc.make_checkout(tmp_path / "vendor")
    chain = vc.Chain(tmp_path / "chain", support, checkout, mode="worker", **options)
    return chain, vc.write_target(chain.root / "inputs" / "target.cif")


def test_changed_bytes_at_one_path_change_the_stage_and_every_stage_after_it(tmp_path, vc, support):
    chain, target = worker_chain(tmp_path, vc, support)
    base = run_chain(chain, vc, support, "boltz", target)
    vc.write_target(target, extra="# edited\n")
    edited = vc.Chain(chain.root, support, chain.checkout, mode="worker", prefix="edited-")
    changed = run_chain(edited, vc, support, "boltz", target)
    for label in STAGES:
        assert changed["task_ids"][label] != base["task_ids"][label], label
    # The new bytes reach the files each stage derives from them.
    assert changed["design"] != base["design"]
    assert changed["designed"] != base["designed"]
    assert changed["structure"] != base["structure"]
    assert changed["molecule"] != base["molecule"]
    # Restoring the bytes at that path restores every identity.
    vc.write_target(target)
    restored = vc.Chain(chain.root, support, chain.checkout, mode="worker", prefix="restored-")
    again = run_chain(restored, vc, support, "boltz", target)
    assert again["task_ids"] == base["task_ids"]
    assert again["result_ids"] == base["result_ids"]


def test_the_same_bytes_at_another_path_keep_every_task_id(tmp_path, vc, support):
    chain, target = worker_chain(tmp_path, vc, support)
    base = run_chain(chain, vc, support, "boltz", target)
    moved = vc.write_target(chain.root / "elsewhere" / "deeper" / "renamed.cif")
    assert moved.read_bytes() == target.read_bytes()
    relocated = vc.Chain(chain.root, support, chain.checkout, mode="worker", prefix="moved-")
    assert run_chain(relocated, vc, support, "boltz", moved)["task_ids"] == base["task_ids"]
    # The design target is the only file that moved. The files of later stages keep their
    # paths, so the check also holds when the shard documents differ only in a locator.
    first, second = (c.stages["design"].shard for c in (chain, relocated))
    assert first["inputs"][0]["path"] != second["inputs"][0]["path"]
    assert first["inputs"][0]["sha256"] == second["inputs"][0]["sha256"]


def test_an_input_that_changes_after_registration_is_refused_before_any_launch(
    tmp_path, vc, support
):
    chain, target = worker_chain(tmp_path, vc, support)
    spec, inputs, roles = chain.design_parts(target)
    shard = chain.document("design", "rfd4", spec, inputs, roles)
    chain.campaign.register({k: v for k, v in shard.items() if k not in {"attempt", "binding"}})
    vc.write_target(target, extra="# edited after registration\n")
    # The bytes at the declared path are not the declared digest. Preflight opens no file, so
    # it says what it did not check; the worker verifies the digest before it prepares anything.
    diagnostics = preflight(shard, shard["binding"])
    assert [d.code for d in diagnostics if d.severity == "error"] == []
    assert any(d.code == "not_checked" and d.subject == "input_files" for d in diagnostics)
    manifest = chain.root / "design.json"
    write_json(manifest, shard)
    with pytest.raises(ValueError, match="Content changed for target"):
        run_worker(manifest)
    assert not (chain.root / "out" / "design" / "results.json").exists()
    assert not (chain.root / "out" / "design" / "prepared").exists()


def test_a_mis_bound_file_is_refused_at_preflight_with_its_location(tmp_path, vc, support):
    chain, target = worker_chain(tmp_path, vc, support)
    folded = run_chain(chain, vc, support, "boltz", target)
    sequence = folded["stage_objects"]["sequence"]
    document = sequence.shard
    assert [d for d in preflight(document, document["binding"]) if d.severity == "error"] == []
    shared = document["inputs"][0]["path"]
    assert {i["path"] for i in document["inputs"]} == {shared}
    # The same bytes under a path that no input declares.
    stray = tmp_path / "stray" / "design.cif"
    stray.parent.mkdir()
    stray.write_bytes(Path(shared).read_bytes())

    def spec_of(change):
        shard = copy.deepcopy(document)
        change(shard["members"][0]["spec"])
        return shard

    cases = {
        "undeclared path": (
            lambda s: s.__setitem__("backbone", str(stray)),
            ["members[0] backbone", "not a declared input locator", str(stray)],
        ),
        "bare name": (
            lambda s: s.__setitem__("backbone", "design.cif"),
            ["members[0] backbone", "'design.cif'", "not a declared input locator"],
        ),
        "one file under two roles": (
            lambda s: s.__setitem__("backbone", shared),
            ["members[0] backbone", "ambiguous across roles", "'backbone', 'design'"],
        ),
        "undeclared role": (
            lambda s: s.__setitem__("backbone", {"$artifact": "no_such_role"}),
            ["members[0] backbone", "Undeclared artifact role 'no_such_role'", "declared roles: ["],
        ),
        "absent slot": (
            lambda s: s.pop("backbone"),
            ["Missing declared file input backbone of members[0]"],
        ),
        "inline document": (
            lambda s: s.__setitem__("backbone", {"role": "backbone", "path": shared}),
            ["members[0] backbone", "must be an $artifact reference"],
        ),
    }
    for name, (change, fragments) in cases.items():
        shard = spec_of(change)
        errors = [d for d in preflight(shard, shard["binding"]) if d.severity == "error"]
        assert [d.code for d in errors] == ["file_slot"], name
        for fragment in fragments:
            assert fragment in errors[0].message, (name, fragment, errors[0].message)
        # The identity, the registration and the worker refuse the same file with the same text.
        message = re.escape(errors[0].message)
        with pytest.raises(ValueError, match=f"^{message}$"):
            task_identity(shard)
        registration = {k: v for k, v in shard.items() if k not in {"attempt", "binding"}}
        with pytest.raises(ValueError, match=f"^{message}$"):
            chain.campaign.register(registration)
        shard["attempt"] = "refused-" + name.replace(" ", "-")
        manifest = tmp_path / f"{shard['attempt']}.json"
        write_json(manifest, shard)
        with pytest.raises(ValueError, match=f"^{message}$"):
            run_worker(manifest)
        assert not (chain.root / "out" / shard["attempt"]).exists()
    # No refused registration changed what the ledger froze for the stage.
    assert chain.registered("sequence") == sequence.task_id


def test_legacy_shards_of_the_chain_keep_the_frozen_task_ids_and_carry_no_evidence(runs):
    legacy = runs.legacy
    assert legacy["task_ids"] == {**LEGACY_IDS, "fold": LEGACY_FOLD_IDS[runs.fold]}
    for label, stage in legacy["stage_objects"].items():
        evidence = stage.evidence()
        assert "execution_mode" not in stage.shard
        assert evidence["mode"] == "legacy"
        assert evidence["content_verification"] == NO_EVIDENCE
        # The worker records no source policy for a legacy shard.
        assert evidence["policy"] == {"state": "unavailable", "reason": "not_recorded"}
        assert "policy" not in stage.result.metadata.get("execution", {})
        # A validated registration of the same stage never takes the legacy identity.
        assert runs.traces["worker"]["task_ids"][label] != legacy["task_ids"][label]


def test_a_legacy_run_and_a_validated_run_reach_the_same_science(runs):
    legacy, validated = runs.legacy, runs.traces["worker"]
    for key in (
        "design",
        "pdb",
        "sequences",
        "designed",
        "molecule",
        "structure",
        "prediction_id",
        "measurements",
    ):
        assert legacy[key] == validated[key], key
    # The result identity does not name the task: the two modes store one result per stage,
    # and the validated worker adds the policy report under metadata["execution"], which no
    # content digest covers.
    assert legacy["result_ids"] == validated["result_ids"]
    for label, stage in validated["stage_objects"].items():
        old = legacy["stage_objects"][label]
        assert [(a.role, a.sha256) for a in old.result.artifacts] == [
            (a.role, a.sha256) for a in stage.result.artifacts
        ]


def test_legacy_and_validated_results_ingest_into_one_store(runs):
    """The second ingest of a stage finds the first result: same identity, same content."""
    stored = runs.traces["worker"]["result_ids"]
    store = ResultStore(runs.chains["worker"].results)
    for label, stage in runs.legacy["stage_objects"].items():
        again = store.ingest(
            stage.result,
            protocol=stage.shard["protocol"],
            parent_ids=[],
            attempt_id="legacy-" + label,
            **({"prediction_id": runs.legacy["prediction_id"]} if label == "fold" else {}),
        )
        assert again == stored[label]


@pytest.mark.parametrize("fold", FOLDS)
@pytest.mark.parametrize("mode", MODES)
def test_a_producer_that_reports_another_dtype_fails_the_validated_fold(
    tmp_path, vc, support, fold, mode
):
    """Where the producer reports its dtype, a value that contradicts the protocol is refused."""
    checkout = vc.make_checkout(tmp_path / "vendor")
    chain = vc.Chain(tmp_path / "chain", support, checkout, mode=mode)
    chain.reported = "bf16"
    molecule = support.binder_target()
    if DTYPE[fold][1] != "consistent":
        # A producer that cannot report its dtype leaves nothing to contradict.
        stage = chain.fold(fold, molecule)
        assert stage.report()["settings"]["dtype"]["observed"]["reason"] == CANNOT
        return
    message = (
        r"Observed dtype 'bf16' at resident:metrics\.(effective_)?dtype "
        r"differs from protocol 'fp32'"
    )
    if mode == "direct":
        with pytest.raises(ValueError, match=message):
            chain.fold(fold, molecule)
        return
    stage = chain.fold(fold, molecule, state="failed")
    assert re.search(message, str(stage.result.metadata["error"]))
    assert chain.registered("fold") == stage.task_id
