"""The handoff surface is exported from `protrelay.pipeline` and the docs list the same names."""

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from protrelay import pipeline

DOCS = Path(__file__).resolve().parents[2] / "docs"
RECORDS = "protrelay.contracts.sequences"
MODULES = ("protrelay.pipeline.handoff", "protrelay.pipeline.sequences", RECORDS)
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
    assert sequences.__all__ == ["apply_draw", "sequence_view"]
    defined = {
        sequences: ("sequence_view", "apply_draw"),
        importlib.import_module(RECORDS): ("SequenceView", "GroupView", "DrawView"),
    }
    for module, names in defined.items():
        assert f"`{module.__name__}`" in text
        for name in names:
            assert name in text
            assert getattr(pipeline, name) is getattr(module, name)


ADAPTER = "protrelay.tools.sequence.ligandmpnn"
PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import {module}
print(json.dumps(sorted(sys.modules)))
"""


def loaded_by(module):
    root = str(Path(pipeline.__file__).resolve().parents[2])
    done = subprocess.run(
        [sys.executable, "-I", "-c", PROBE.format(module=module), root],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(json.loads(done.stdout))


def test_importing_the_pipeline_loads_neither_the_adapter_nor_gemmi():
    loaded = loaded_by("protrelay.pipeline")
    assert {"gemmi", "unittest.mock"} & loaded == set()
    assert {name for name in loaded if name.startswith(ADAPTER)} == set()
    # the names are still served, and serving them loads the readers on first use
    from protrelay.pipeline import sequence_view

    assert callable(sequence_view)


def test_importing_the_ligandmpnn_package_loads_neither_the_vendor_side_module_nor_the_pipeline():
    loaded = loaded_by(ADAPTER)
    assert f"{ADAPTER}._resident_ligandmpnn" not in loaded
    assert "unittest.mock" not in loaded
    assert {name for name in loaded if name.startswith("protrelay.pipeline")} == set()
    from protrelay.tools.sequence import ligandmpnn

    assert ligandmpnn.ADAPTER_API == frozenset({1})
    assert ligandmpnn.ADAPTER_API is ligandmpnn.ADAPTER_API
    with pytest.raises(AttributeError):
        ligandmpnn.NOT_THERE  # noqa: B018
