"""Enter the PXDesign model interpreter with the same implementation as residency."""

import importlib.util
import json
import sys
import types
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    package = types.ModuleType("_protrelay_px")
    package.__path__ = [str(here), str(here.parents[2] / "runtime/native")]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        package.__name__ + ".adapter", here / "_resident_pxdesign.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = json.loads(Path(sys.argv[1]).read_text())
    module.Adapter(request).predict(request)


if __name__ == "__main__":
    main()
