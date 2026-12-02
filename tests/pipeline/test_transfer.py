import io
import json
from pathlib import Path

import pytest

from protrelay.pipeline import ParentOutcome, read_scores, write_scores


def outcome(parent="p1"):
    return ParentOutcome(
        parent,
        "fold-1",
        "pass",
        {"rmsd": 1.5, "missing": None},
        "evaluator-v1",
        {"cutoff": 3.0},
        {"prediction": "a" * 64},
    )


def count_opens(monkeypatch, path):
    """Record every open of ``path`` made through the io module that pathlib uses."""
    opened = []
    original = io.open

    def counting(file, *args, **kwargs):
        if str(file) == str(path):
            opened.append(file)
        return original(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", counting)
    return opened


def test_a_score_receipt_is_parsed_from_the_bytes_that_were_verified(tmp_path, monkeypatch):
    artifact = write_scores([outcome()], tmp_path / "scores.json")
    opened = count_opens(monkeypatch, artifact.path)
    assert read_scores(artifact) == [outcome()]
    assert len(opened) == 1
    # A receipt that changed since it was verified is refused, and a bare path is not verified.
    Path(artifact.path).write_text(json.dumps({"schema_version": 1, "outcomes": []}) + "\n")
    with pytest.raises(ValueError, match="Content changed for scores"):
        read_scores(artifact)
    assert read_scores(Path(artifact.path)) == []
