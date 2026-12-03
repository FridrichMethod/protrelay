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


@pytest.mark.parametrize(("package", "reader"), [
    ("boltz", "read_boltz_confidence"),
    ("esmfold2", "read_esmfold2_confidence"),
    ("opendde", "read_opendde_native_confidence"),
    ("protenix", "read_protenix_confidence"),
])
def test_the_raw_reader_is_loaded_from_its_confidence_module(package, reader):
    code = (
        "import importlib, sys\n"
        f"adapter = importlib.import_module('protrelay.tools.fold.{package}')\n"
        f"assert not hasattr(adapter, '{reader}') and 'numpy' not in sys.modules\n"
        f"native = importlib.import_module('protrelay.tools.fold.{package}.confidence')\n"
        f"assert callable(getattr(native, '{reader}')) and 'numpy' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_the_fold_package_lists_its_lazy_confidence_names_in_dir():
    code = (
        "import sys\n"
        "from protrelay.tools import fold\n"
        "names = dir(fold)\n"
        "assert {'ConfidenceReading', 'NativeConfidence', 'describe_confidence',"
        " 'read_confidence'} <= set(names)\n"
        "assert 'numpy' not in sys.modules\n"
        "print('ok')\n"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
