"""Discover native adapters by their execution labels."""

from importlib import import_module

TOOLS = {
    "rfd4": "protrelay.tools.design.rfd4",
    "bindcraft2": "protrelay.tools.design.bindcraft2",
    "boltzgen": "protrelay.tools.design.boltzgen",
    "pxdesign": "protrelay.tools.design.pxdesign",
    "ligandmpnn": "protrelay.tools.sequence.ligandmpnn",
    "colabfold": "protrelay.tools.msa.colabfold",
    "esmfold2-fast": "protrelay.tools.fold.esmfold2",
    "esmfold2-full": "protrelay.tools.fold.esmfold2",
    "boltz": "protrelay.tools.fold.boltz",
    "protenix": "protrelay.tools.fold.protenix",
    "opendde": "protrelay.tools.fold.opendde",
    "bioemu2": "protrelay.tools.ensemble.bioemu2",
    "esm3dg": "protrelay.tools.stability.absolute_stability",
    "saprotdg": "protrelay.tools.stability.absolute_stability",
}
_VARIANTS = {
    "esmfold2-fast": "fast",
    "esmfold2-full": "full",
    "esm3dg": "esm3dg",
    "saprotdg": "saprotdg",
}


class _Variant:
    """Pin the native model variant when a caller selects its execution label."""

    def __init__(self, module, label):
        self.module = module
        self.variant = _VARIANTS[label]
        self.DECLARATION = declaration(label)

    def prepare(self, spec, workdir):
        if spec.get("variant", self.variant) != self.variant:
            raise ValueError("Requested model variant conflicts with the execution label")
        return self.module.prepare({**spec, "variant": self.variant}, workdir)

    def __getattr__(self, key):
        return getattr(self.module, key)


def package_name(name: str) -> str:
    """Resolve an execution label or adapter package name to its package."""
    if name in TOOLS:
        return TOOLS[name].rsplit(".", 1)[1]
    if any(module.rsplit(".", 1)[1] == name for module in TOOLS.values()):
        return name
    raise ValueError(f"Unknown tool {name!r}")


def declaration(name: str):
    """Return the adapter's declared inputs; only the declaration module is imported."""
    if name not in TOOLS:
        raise ValueError(f"Unknown tool {name!r}")
    module = import_module(f"{TOOLS[name]}._declaration")
    return getattr(module, "BY_LABEL", {}).get(name, module.DECLARATION)


def adapter(name: str):
    """Import just the selected adapter, without importing its GPU environment."""
    if name not in TOOLS:
        raise ValueError(f"Unknown tool {name!r}")
    module = import_module(TOOLS[name])
    return _Variant(module, name) if name in _VARIANTS else module
