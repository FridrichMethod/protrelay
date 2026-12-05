"""Load one pinned PXDesign extension without adding a Python search path."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

MODULE = "fastfold_layer_norm_cuda"
FIELD = "pxdesign_fast_layernorm"
BINDING = "pxdesign-layernorm-binding.json"
KEY = "pxdesign_layernorm_binding"  # runtime binding option naming the frozen record


def place(record: str, directory: Path) -> None:
    """Verify the frozen record the binding names and copy it into ``directory``.

    The kernel decision reads ``BINDING`` beside its receipt. A record or extension that
    is missing or differs raises here, so a bound extension never becomes the reference
    path silently.
    """
    source = Path(record)
    if not source.is_absolute():
        raise ValueError(f"runtime.{KEY} must be an absolute path: {record!r}")
    binding = json.loads(source.read_text(encoding="utf-8"))
    validate(binding)
    with (directory / BINDING).open("x", encoding="utf-8") as handle:
        json.dump(binding, handle, indent=2, sort_keys=True)
        handle.write("\n")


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
