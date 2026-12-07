"""Check files consumed through native CLI and cache paths against bound assets."""

import hashlib
from pathlib import Path


def verify_bound_assets(native_paths, assets):
    """Preserve native filenames and accept links or byte-identical local copies."""
    for role in native_paths.keys() & assets.keys():
        native = Path(native_paths[role])
        registered = Path(assets[role]["path"])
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


def verify_records(records, tool):
    """Refuse a recorded file whose size or SHA-256 differs; return the observed records."""
    observed = {}
    for role, record in records.items():
        path = Path(record["path"])
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        size = path.stat().st_size
        if digest != record.get("sha256") or size != record.get("size"):
            raise ValueError(f"{tool} {role} {path} has sha256 {digest} and size {size}")
        observed[role] = {"size": size, "sha256": digest}
    return observed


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
