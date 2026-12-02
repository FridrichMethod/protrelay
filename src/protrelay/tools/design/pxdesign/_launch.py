"""Enter the PXDesign model interpreter with the same implementation as residency."""

import importlib.util
import json
import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    # The shared loader is loaded by path so that no helper name enters the vendor namespace.
    spec = importlib.util.spec_from_file_location(
        "_protrelay_loader", here.parents[2] / "runtime/native/_loader.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    module = loader.load(here / "_resident_pxdesign.py")
    request = json.loads(Path(sys.argv[1]).read_text())
    module.Adapter(request).predict(request)


if __name__ == "__main__":
    main()
