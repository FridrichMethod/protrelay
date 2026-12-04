"""Fixture evidence for tool image builds.

The base image check reads the example Dockerfile as text. Nothing here builds an
image, starts a container or touches a GPU.
"""

import re
from pathlib import Path

DOCKERFILE = Path(__file__).parents[2] / "examples/containers/base/Dockerfile"
HEX64 = re.compile(r"[0-9a-f]{64}")


def _instructions(text: str) -> list[tuple[str, str]]:
    """Return (KEYWORD, arguments) per instruction, with continuations joined."""
    joined = re.sub(r"\\\n", " ", text)
    result = []
    for line in joined.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keyword, _, rest = line.partition(" ")
        result.append((keyword.upper(), rest.strip()))
    return result


def _args(instructions: list[tuple[str, str]]) -> dict[str, str]:
    values = {}
    for keyword, rest in instructions:
        if keyword == "ARG" and "=" in rest:
            name, _, value = rest.partition("=")
            values[name.strip()] = value.strip().strip('"')
    return values


def test_base_dockerfile_sets_no_python_or_conda_environment():
    text = DOCKERFILE.read_text()
    assert text.isascii()
    instructions = _instructions(text)
    args = _args(instructions)
    runs = " ".join(rest for keyword, rest in instructions if keyword == "RUN")

    # The upstream tag is an argument whose default is the Ubuntu 24.04 CUDA image.
    assert args["BASE"] == "nvidia/cuda:12.9.2-devel-ubuntu24.04"
    froms = [rest for keyword, rest in instructions if keyword == "FROM"]
    assert froms in (["${BASE}"], ["$BASE"])
    assert [keyword for keyword, _ in instructions].index("FROM") > 0

    # No ENV names Python or Conda, and none puts a library path under /opt/protrelay.
    for keyword, rest in instructions:
        if keyword == "ENV":
            assert not re.search(r"python|conda|mamba", rest, re.IGNORECASE), rest
            assert "/opt/protrelay" not in rest, rest

    # The build tools and the runtime libraries that wheels bundled in tool
    # environments link against (absent from the upstream CUDA image) come from apt.
    install = re.search(r"apt-get install ([^&;]*)", runs)
    assert install, runs
    packages = set(install.group(1).split())
    for package in (
        "git",
        "ca-certificates",
        "curl",
        "build-essential",
        "cmake",
        "ninja-build",
        "squashfs-tools",
        "libxrender1",
        "libxext6",
        "libx11-6",
        "libexpat1",
        "ocl-icd-libopencl1",
    ):
        assert package in packages, package

    # uv and micromamba are pinned by version and SHA-256, verified at build time,
    # and installed into /usr/local/bin.
    for tool in ("UV", "MICROMAMBA"):
        version = args[f"{tool}_VERSION"]
        assert re.fullmatch(r"\d+\.\d+\.\d+(-\d+)?", version), version
        assert HEX64.fullmatch(args[f"{tool}_SHA256"]), tool
        assert re.search(rf"\$\{{{tool}_SHA256\}}\s+\S+\"?\s*\|\s*sha256sum (-c|--check)", runs), (
            tool
        )
        assert re.search(rf"\$\{{{tool}_VERSION\}}", runs), tool
    assert "/usr/local/bin/micromamba" in runs
    assert re.search(r"-C /usr/local/bin\b", runs) or "/usr/local/bin/uv" in runs
    assert "uv --version" in runs and "micromamba --version" in runs

    # /opt/protrelay and /build exist as empty directories (bind targets of a
    # writable sandbox) that the unprivileged user who expands the image can write:
    # created with an explicit mode that grants the owner rwx and everyone r-x.
    made = re.search(r"install -d -m (0?[0-7]{3,4}) ((?:/\S+\s*)+)", runs)
    assert made, runs
    mode = int(made.group(1), 8)
    assert mode & 0o755 == 0o755, oct(mode)
    assert {"/opt/protrelay", "/build"} <= set(made.group(2).split())
    for keyword, rest in instructions:
        assert not re.search(r"/opt/protrelay/|/build/", rest), (keyword, rest)
        if keyword in ("COPY", "ADD", "VOLUME", "USER"):
            raise AssertionError(f"{keyword} {rest}")
    assert not re.search(r"chmod\b[^&;]*(/opt/protrelay|/build)\b", runs)
    assert not re.search(r"chown\b", runs)
