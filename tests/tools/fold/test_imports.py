"""Declarations and adapters of the fold tools import without the confidence readers' libraries."""

import subprocess
import sys

import pytest

FOLD_TOOLS = ["boltz", "protenix", "opendde", "esmfold2-fast", "esmfold2-full"]
HEAVY = ("numpy", "gemmi", "rdkit")

PROBE = """
import json, sys
from protrelay import tools
getattr(tools, sys.argv[1])(sys.argv[2])
print(json.dumps(sorted(name for name in HEAVY if name in sys.modules)))
""".replace("HEAVY", repr(HEAVY))


def loaded(call, tool):
    done = subprocess.run(
        [sys.executable, "-I", "-c", PROBE, call, tool],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.mark.parametrize("call", ["declaration", "adapter"])
@pytest.mark.parametrize("tool", FOLD_TOOLS)
def test_a_fold_declaration_or_adapter_imports_no_numeric_library(call, tool):
    assert loaded(call, tool) == "[]"


def test_the_confidence_readers_load_their_libraries_on_use():
    code = (
        "import sys\n"
        "from protrelay.tools import fold\n"
        "from protrelay.tools.fold import boltz, esmfold2, opendde, protenix\n"
        "assert 'numpy' not in sys.modules\n"
        "names = [fold.describe_confidence, boltz.read_boltz_confidence,\n"
        "         esmfold2.read_esmfold2_confidence, opendde.read_opendde_native_confidence,\n"
        "         protenix.read_protenix_confidence, fold.NativeConfidence, fold.ConfidenceReading]\n"
        "assert all(names) and 'numpy' in sys.modules and 'gemmi' in sys.modules\n"
        "try:\n"
        "    fold.absent\n"
        "except AttributeError:\n"
        "    print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "ok"
