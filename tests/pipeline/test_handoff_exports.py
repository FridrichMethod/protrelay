"""The handoff surface is exported from `protrelay.pipeline` and the docs list the same names."""

import importlib
import re
from pathlib import Path

from protrelay import pipeline

DOCS = Path(__file__).resolve().parents[2] / "docs"
MODULES = ("protrelay.pipeline.handoff", "protrelay.pipeline.sequences")
EXPECTED = {
    "backbone_input",
    "origin_of",
    "require_modes",
    "read_placeholder_receipt",
    "structure_lineage",
    "PlaceholderTrace",
    "StructureLineage",
    "LineageStep",
    "sequence_view",
    "apply_draw",
    "SequenceView",
    "GroupView",
    "DrawView",
}


def exported_from_handoff_modules():
    return {
        name
        for name in pipeline.__all__
        if getattr(getattr(pipeline, name), "__module__", None) in MODULES
    }


def section(path, heading):
    text = (DOCS / path).read_text(encoding="ascii")
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_the_handoff_surface_is_exported_and_the_modules_stay_importable():
    assert exported_from_handoff_modules() == EXPECTED
    for module in MODULES:
        loaded = importlib.import_module(module)
        for name in EXPECTED:
            if hasattr(loaded, name):
                assert getattr(pipeline, name) is getattr(loaded, name)


def test_the_pipeline_guide_lists_exactly_the_exported_handoff_names():
    text = section("pipeline.md", "Structure and sequence handoff")
    marker = "are exported from `protrelay.pipeline`:"
    paragraph = next(p for p in text.split("\n\n") if marker in p)
    listed = set(re.findall(r"`(\w+)`", paragraph))
    assert listed == exported_from_handoff_modules()
    for name in EXPECTED:
        assert name in text


def test_the_interface_guide_names_the_sequence_view_objects():
    text = section("interfaces.md", "Sequence view and instance replacement")
    assert "`protrelay.pipeline` exports `sequence_view` and `apply_draw`" in text
    sequences = importlib.import_module("protrelay.pipeline.sequences")
    for name in ("sequence_view", "apply_draw", "SequenceView", "GroupView", "DrawView"):
        assert name in text
        assert getattr(pipeline, name) is getattr(sequences, name)
