"""Build the synthetic package ``_protrelay_native`` that carries a tool's driver modules.

A vendor process cannot import ``protrelay`` and must keep its module namespace to itself.
The loader gives a tool's helper modules one private namespace instead: a package whose
search path lists, in this order,

1. the directory of the tool's module, and
2. the directory of the shared native helpers (this directory).

A name found in the first root hides the same name in the second, so a tool may override a
shared helper. Neither directory stays on ``sys.path``: a vendor import of a top-level
module that shares a basename with a driver module (``resident``, ``supervise``,
``_kernel_policy``) always reaches the vendor module.

The module uses the standard library only. Callers load it by path, never by its package
name, because the process that needs it is the vendor interpreter.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

PACKAGE = "_protrelay_native"
RUNTIME = Path(__file__).resolve().parent


def search_roots(module: Path | str, runtime: Path | str = RUNTIME) -> list[str]:
    """The ordered, distinct search roots for a tool module."""
    roots = [str(Path(module).resolve(strict=True).parent), str(Path(runtime).resolve(strict=True))]
    return list(dict.fromkeys(roots))


def _hide(roots: list[str]) -> None:
    hidden = {Path(root).resolve() for root in roots}
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() not in hidden]


def install(
    module: Path | str, *, runtime: Path | str = RUNTIME, name: str = PACKAGE
) -> types.ModuleType:
    """Register the synthetic package for ``module`` and keep its roots off ``sys.path``.

    Installing the same roots again returns the registered package. A different set of roots
    under the same name is refused: one process holds one tool's namespace.
    """
    roots = search_roots(module, runtime)
    existing = sys.modules.get(name)
    if existing is not None:
        if list(existing.__path__) != roots:
            raise ValueError(f"{name} is already installed with other search roots")
        return existing
    package = types.ModuleType(name)
    package.__path__ = roots
    sys.modules[name] = package
    _hide(roots)
    return package


def load(
    module: Path | str, *, runtime: Path | str = RUNTIME, name: str = PACKAGE
) -> types.ModuleType:
    """Import the module file as a member of the synthetic package."""
    package = install(module, runtime=runtime, name=name)
    return importlib.import_module(f"{package.__name__}.{Path(module).stem}")
