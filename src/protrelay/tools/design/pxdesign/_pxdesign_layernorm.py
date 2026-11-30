"""Load one pinned PXDesign extension without adding a Python search path."""

from __future__ import annotations

import hashlib
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

MODULE = "fastfold_layer_norm_cuda"
FIELD = "pxdesign_fast_layernorm"
BINDING = "pxdesign-layernorm-binding.json"


def validate(binding: dict) -> Path:
    """Resolve exactly the recorded extension and verify it before import."""
    path = Path(binding["path"])
    if (
        not path.is_absolute()
        or path.name != MODULE + ".so"
        or path.resolve(strict=True) != path
        or not path.is_file()
        or path.stat().st_size != binding["size"]
    ):
        raise ValueError(
            "PXDesign extension path or size differs from its frozen binding"
        )
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != binding["sha256"]:
            raise ValueError(
                "PXDesign extension digest differs from its frozen binding"
            )
    return path


def load(binding: dict) -> ModuleType:
    """Install the exact module in this interpreter before the fork imports it."""
    path = validate(binding)
    import_module("torch")  # Load its native libraries before linking the extension.

    if MODULE in sys.modules:
        raise ValueError("PXDesign extension was imported before its frozen binding")
    spec = spec_from_file_location(MODULE, path)
    if spec is None or spec.loader is None:
        raise ValueError("PXDesign extension has no native Python loader")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[MODULE] = module
    return module
