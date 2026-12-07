"""Construct an explicit Apptainer execution namespace."""

from __future__ import annotations

import os
from pathlib import Path

from protrelay.contracts import NativeInvocation

from .bindings import Binding, Mount, conda_activate, observed_digest


def _namespace(
    binding: Binding, cwd: Path, additional: tuple[Mount, ...] = ()
) -> list[Mount]:
    """Merge the binding's mounts with the wheel resources, the working path and the assets."""
    package = Path(__file__).resolve().parent.parent
    mounts = list(binding.mounts)
    for mount in [
        *additional,
        Mount(str(package), "/opt/protrelay-resources"),
        Mount(str(cwd), str(cwd), True),
    ]:
        covering = [m for m in mounts if Path(mount.host).is_relative_to(m.host)]
        if covering:
            if (
                mount.writable
                and not max(covering, key=lambda m: len(Path(m.host).parts)).writable
            ):
                raise ValueError(f"Working path is read-only: {mount.host}")
        else:
            mounts.append(mount)
    for record in binding.assets.values():
        path = record["path"]
        if all(not Path(path).is_relative_to(m.host) for m in mounts):
            mounts.append(Mount(path, path))
    return mounts


def _check_outputs(mounts: list[Mount], cwd: Path, expected: dict[str, str]) -> None:
    """Require the innermost mount of every expected output to be writable."""
    for role, output in expected.items():
        path = Path(output)
        if not path.is_absolute():
            path = cwd / path
        covering = [m for m in mounts if path.is_relative_to(m.host)]
        if not covering:
            raise ValueError(f"Expected output {role!r} needs a writable mount")
        innermost = max(covering, key=lambda m: len(Path(m.host).parts))
        if not innermost.writable:
            raise ValueError(
                f"Expected output {role!r} needs a writable mount; "
                f"{innermost.host} is mounted read-only"
            )


def check_writable(
    binding: Binding, invocation: NativeInvocation, additional: tuple[Mount, ...] = ()
) -> None:
    """Check one member's working and output paths in the container view, without launching.

    The view is the one `sif_argv` builds: the binding's mounts, the wheel resources, the
    member's working path and the bound assets. Raises ValueError when the working path sits
    in a read-only mount, or when the innermost mount of an expected output is read-only
    (a read-only mount nested below a writable one) or absent. Other kinds are not checked.
    """
    if binding.kind != "sif":
        return
    cwd = Path(invocation.cwd).absolute()
    _check_outputs(_namespace(binding, cwd, additional), cwd, invocation.expected)


def sif_argv(
    binding: Binding, invocation: NativeInvocation, additional: tuple[Mount, ...] = ()
) -> list[str]:
    image = Path(binding.image)
    if observed_digest(image) != binding.image_sha256:
        raise ValueError(f"Changed SIF image: {image}")
    cwd = Path(invocation.cwd).absolute()
    mounts = _namespace(binding, cwd, additional)

    def translate(value: str) -> str:
        if not os.path.isabs(value):
            return value
        path = Path(value)
        for mount in sorted(mounts, key=lambda m: -len(Path(m.host).parts)):
            if path.is_relative_to(mount.host):
                return str(Path(mount.guest) / path.relative_to(mount.host))
        raise ValueError(f"Host path has no SIF mount: {value}")

    def argument(value: str) -> str:
        name, sep, rest = value.partition("=")
        return (
            name + sep + translate(rest)
            if sep and rest.startswith("/")
            else translate(value)
        )

    _check_outputs(mounts, cwd, invocation.expected)
    # Native JSON/YAML can itself reference absolute paths. Preserve those locators
    # explicitly in addition to the translated argv, without rewriting scientific inputs.
    targets: dict[str, tuple[str, bool]] = {}
    for m in mounts:
        host = Path(m.host)
        if not host.exists():
            raise FileNotFoundError(m.host)
        if m.host_sha256 and observed_digest(host) != m.host_sha256:
            raise ValueError(f"Changed file mount: {host}")
        for guest in (m.guest, m.host):
            if targets.setdefault(guest, (m.host, m.writable)) != (m.host, m.writable):
                raise ValueError(f"Conflicting SIF mount: {guest}")
    argv = [binding.apptainer, "exec", "--cleanenv", "--containall"]
    if binding.gpu:
        argv.append("--nv")
    for guest, (host, writable) in sorted(
        targets.items(), key=lambda item: len(Path(item[0]).parts)
    ):
        mode = "rw" if writable else "ro"
        argv += ["--bind", f"{host}:{guest}:{mode}"]
    env = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        **binding.env,
    }
    if binding.gpu and "CUDA_VISIBLE_DEVICES" in os.environ:
        env.setdefault("CUDA_VISIBLE_DEVICES", os.environ["CUDA_VISIBLE_DEVICES"])
    for key, value in env.items():
        argv += ["--env", f"{key}={value}"]
    return [
        *argv,
        "--pwd",
        translate(str(cwd)),
        str(image),
        *conda_activate(
            binding, [binding.entrypoint, *(argument(x) for x in invocation.argv)]
        ),
    ]
