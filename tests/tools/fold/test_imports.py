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


READERS = {
    "boltz": "read_boltz_confidence",
    "esmfold2": "read_esmfold2_confidence",
    "opendde": "read_opendde_native_confidence",
    "protenix": "read_protenix_confidence",
}


def run(code):
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.mark.parametrize("package", READERS)
def test_dir_lists_the_lazy_reader_and_submodule_without_loading_the_libraries(package):
    code = (
        "import sys, importlib\n"
        f"pkg = importlib.import_module('protrelay.tools.fold.{package}')\n"
        "names = dir(pkg)\n"
        f"assert {READERS[package]!r} in names and 'confidence' in names and 'prepare' in names\n"
        "assert names == sorted(names) and len(names) == len(set(names))\n"
        "assert 'numpy' not in sys.modules and 'gemmi' not in sys.modules\n"
        "assert 'protrelay.tools.fold." + package + ".confidence' not in sys.modules\n"
        "print('ok')\n"
    )
    assert run(code) == "ok"


@pytest.mark.parametrize("package", READERS)
def test_the_confidence_submodule_resolves_on_attribute_access(package):
    code = (
        "import sys, importlib\n"
        f"pkg = importlib.import_module('protrelay.tools.fold.{package}')\n"
        "assert 'numpy' not in sys.modules\n"
        "assert hasattr(pkg, 'confidence')\n"
        f"assert pkg.confidence is sys.modules['protrelay.tools.fold.{package}.confidence']\n"
        f"assert pkg.confidence.{READERS[package]} is pkg.{READERS[package]}\n"
        "assert not hasattr(pkg, 'absent')\n"
        "print('ok')\n"
    )
    assert run(code) == "ok"


@pytest.mark.parametrize("package", READERS)
def test_a_star_import_delivers_the_readers_the_submodule_and_the_adapter_functions(package):
    code = (
        "ns = {}\n"
        f"exec('from protrelay.tools.fold.{package} import *', ns)\n"
        f"assert all(name in ns for name in ('prepare', 'collect', 'ADAPTER_API', 'confidence', {READERS[package]!r}))\n"
        "assert not any(name.startswith('_') for name in ns if name != '__builtins__')\n"
        "print('ok')\n"
    )
    assert run(code) == "ok"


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
    assert run(code) == "ok"
