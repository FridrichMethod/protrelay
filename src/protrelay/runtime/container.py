"""Construct an explicit Apptainer execution namespace."""

from __future__ import annotations

import os
from pathlib import Path

from protrelay.contracts import NativeInvocation

from .bindings import Binding, Mount, conda_activate, observed_digest


def sif_argv(
    binding: Binding, invocation: NativeInvocation, additional: tuple[Mount, ...] = ()
) -> list[str]:
    image = Path(binding.image)
    if observed_digest(image) != binding.image_sha256:
        raise ValueError(f"Changed SIF image: {image}")
    package = Path(__file__).resolve().parent.parent
    cwd = Path(invocation.cwd).absolute()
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
    for path in binding.assets.values():
        if all(not Path(path).is_relative_to(m.host) for m in mounts):
            mounts.append(Mount(path, path))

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

    for role, output in invocation.expected.items():
        path = Path(output)
        if not path.is_absolute():
            path = cwd / path
        covering = [m for m in mounts if path.is_relative_to(m.host)]
        if (
            not covering
            or not max(covering, key=lambda m: len(Path(m.host).parts)).writable
        ):
            raise ValueError(f"Expected output {role!r} needs a writable mount")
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
