"""Lazily loaded names of a fold package.

The confidence readers need numpy and gemmi, so an adapter package binds them on first
access instead of at import. `attach` makes the package behave as if they were bound: they
resolve by attribute, import by name, appear in `dir()` and are delivered by a star import.
"""

import importlib
import sys
from collections.abc import Mapping


def attach(package: str, names: Mapping[str, str], submodules=()) -> None:
    """Install `__getattr__`, `__dir__` and `__all__` on the module `package`.

    `names` maps an attribute to the submodule that defines it; `submodules` are the
    submodules that resolve as attributes of the package. `__all__` holds the public names
    the module has bound when `attach` runs plus the lazy ones.
    """
    module = sys.modules[package]
    lazy = {*names, *submodules}

    def __getattr__(name):
        if name in submodules:
            return importlib.import_module(f"{package}.{name}")
        if name in names:
            return getattr(importlib.import_module(f"{package}.{names[name]}"), name)
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__():
        return sorted({*vars(module), *lazy})

    module.__getattr__ = __getattr__
    module.__dir__ = __dir__
    module.__all__ = sorted({n for n in vars(module) if not n.startswith("_")} | lazy)
