import json
from pathlib import Path

import pytest

from protrelay.contracts import file_digest
from protrelay.tools.stability import absolute_stability as stability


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
    record["consumed"]["structure"]["sha256"] = "0" * 64
    score.write_text(json.dumps(record))
    assert stability.collect(inv, "s").state == "failed"
