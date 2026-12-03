"""Check files consumed through native CLI and cache paths against bound assets."""

import hashlib
from pathlib import Path


def verify_bound_assets(native_paths, assets):
    """Preserve native filenames and accept links or byte-identical local copies."""
    for role in native_paths.keys() & assets.keys():
        native = Path(native_paths[role])
        asset = assets[role]
        registered = Path(asset["path"] if isinstance(asset, dict) else asset)
        if not native.is_file() or not registered.is_file():
            raise FileNotFoundError(f"Missing bound {role}: {native} or {registered}")
        if native.samefile(registered):
            continue
        if native.stat().st_size == registered.stat().st_size:
            with native.open("rb") as left, registered.open("rb") as right:
                if (
                    hashlib.file_digest(left, "sha256").digest()
                    == hashlib.file_digest(right, "sha256").digest()
                ):
                    continue
        raise ValueError(f"Native {role} differs from the bound asset: {native}")


def snapshot_files(assets, prefix, directory):
    """Map snapshot-relative inventory roles to the filenames read by native loaders."""
    paths = {}
    for role in assets:
        if role.startswith(prefix + "/"):
            relative = role[len(prefix) + 1 :]
            if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError(f"Invalid snapshot asset role: {role}")
            paths[role] = Path(directory) / relative
    return paths
