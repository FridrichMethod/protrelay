"""Compare a member's verified content across native and checkpoint locators."""

from dataclasses import asdict, replace

import pytest

from protrelay.contracts import Artifact, ToolResult, identity, wire
from protrelay.execution import Coordinator, Resource
from protrelay.execution.checkpoints import checkpoint_return
from protrelay.pipeline import ResultStore, read_checkpoint


@pytest.fixture
def returns(tmp_path):
    protocol = {"dtype": "bf16"}
    shard = wire.tag(
        {
            "shard_id": "shard",
            "tool": "boltz",
            "members": [{"member_id": "member", "spec": {}}],
            "protocol": protocol,
            "requirements": {"stageable_sites": ["local"], "size": 1},
        },
        "shard",
    )
    coordinator = Coordinator(tmp_path / "owner.db")
    coordinator.register(shard)
    resource = Resource("local", {"boltz": {}}, frozenset({identity(protocol)}), 1, 1)
    (assignment,) = coordinator.reserve([resource])
    coordinates = tmp_path / "native.cif"
    coordinates.write_text("data_example\n")
    structure = Artifact.from_path("structure", coordinates)
    direct = ToolResult("member", "boltz", "complete", (structure,), {"seed": 1})
    envelope = wire.tag(
        {
            "shard_id": "shard",
            "protocol_id": identity(protocol),
            "task_id": assignment.task_id,
            "attempt": assignment.token,
            "results": [asdict(direct)],
        },
        "worker_result",
    )
    bundle = tmp_path / "return"
    checkpoint_return(envelope, {"directory": str(bundle), "roles": ["structure"]})
    _, (returned,) = read_checkpoint(bundle, views=tmp_path / "views")
    assert returned.artifacts[0].sha256 == structure.sha256
    assert returned.artifacts[0].path != structure.path
    return direct, returned, coordinator, envelope, protocol


@pytest.mark.parametrize("first", ["direct", "checkpoint"])
@pytest.mark.parametrize("ledger", ["coordinator", "result_store"])
def test_full_checkpoint_replay_keeps_verified_content(returns, tmp_path, first, ledger):
    direct, checkpoint, coordinator, envelope, protocol = returns
    store = ResultStore(tmp_path / "outcomes.db")

    def ingest(result):
        if ledger == "coordinator":
            coordinator.accept_return(envelope["attempt"], envelope | {"results": [asdict(result)]})
        else:
            store.ingest(result, protocol=protocol, attempt_id=envelope["attempt"])

    pair = [direct, checkpoint] if first == "direct" else [checkpoint, direct]
    for result in pair:
        ingest(result)

    [native] = checkpoint.metadata["native_files"]
    relocated = checkpoint.metadata | {"native_files": [native | {"path": "/other/site.cif"}]}
    ingest(replace(checkpoint, metadata=relocated))

    changed = tmp_path / "changed.cif"
    changed.write_text("data_different\n")
    different = Artifact.from_path("structure", changed)
    claimed = checkpoint.metadata["native_files"]
    for conflicting in (
        replace(checkpoint, artifacts=(different,)),
        replace(checkpoint, artifacts=()),
        replace(checkpoint, artifacts=checkpoint.artifacts * 2),
        replace(checkpoint, artifacts=(replace(checkpoint.artifacts[0], role="other"),)),
        replace(checkpoint, state="missing"),
        replace(checkpoint, metadata={**checkpoint.metadata, "seed": 2}),
        replace(checkpoint, metadata={**checkpoint.metadata, "execution": {"seed": 2}}),
        replace(checkpoint, metadata={**checkpoint.metadata, "native_files": [asdict(different)]}),
        replace(checkpoint, metadata={**checkpoint.metadata, "native_files": claimed * 2}),
    ):
        with pytest.raises(ValueError, match="Conflicting|Contradictory"):
            ingest(conflicting)


def test_execution_diagnostics_are_attempt_specific(returns, tmp_path):
    direct, _, _, _, protocol = returns
    store = ResultStore(tmp_path / "outcomes.db")
    first = replace(direct, metadata={"seed": 1, "execution": {"host": "first"}})
    second = replace(direct, metadata={"seed": 1, "execution": {"host": "second"}})
    key = store.ingest(first, protocol=protocol, attempt_id="one")
    assert store.ingest(second, protocol=protocol, attempt_id="two") == key
    with pytest.raises(ValueError, match="Conflicting evidence"):
        store.ingest(second, protocol=protocol, attempt_id="one")
