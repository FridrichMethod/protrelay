# Base image for ProtRelay tool images.
#
# The tool build script expands this image into a writable sandbox as an
# unprivileged user and installs one tool into /opt/protrelay/<tool>, with a
# build environment bound at /build. Both bind targets exist here as empty
# directories that the owner can write. The image sets no Python or Conda
# environment variable: each tool environment is addressed by its own prefix.
#
# The upstream tag is an argument, for example
#   --build-arg BASE=nvidia/cuda:12.9.2-devel-ubuntu22.04
# The uv and micromamba artifacts below are the x86_64 Linux releases; each is
# verified against its SHA-256 before it is installed.
#   https://github.com/astral-sh/uv/releases/download/<UV_VERSION>/uv-x86_64-unknown-linux-gnu.tar.gz
#   https://github.com/mamba-org/micromamba-releases/releases/download/<MICROMAMBA_VERSION>/micromamba-linux-64

ARG BASE=nvidia/cuda:12.9.2-devel-ubuntu24.04
FROM ${BASE}

ARG DEBIAN_FRONTEND=noninteractive
ARG UV_VERSION=0.13.12
ARG UV_SHA256=0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee
ARG MICROMAMBA_VERSION=2.10.0-0
ARG MICROMAMBA_SHA256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd

# The last five packages are runtime libraries that wheels bundled in tool environments link against and the upstream CUDA image lacks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates curl build-essential cmake ninja-build squashfs-tools \
        libxrender1 libxext6 libx11-6 libexpat1 ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu \
    && curl -fsSL -o /tmp/uv.tar.gz "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
    && echo "${UV_SHA256}  /tmp/uv.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tar.gz --strip-components=1 -C /usr/local/bin uv-x86_64-unknown-linux-gnu/uv uv-x86_64-unknown-linux-gnu/uvx \
    && rm /tmp/uv.tar.gz \
    && curl -fsSL -o /tmp/micromamba "https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}/micromamba-linux-64" \
    && echo "${MICROMAMBA_SHA256}  /tmp/micromamba" | sha256sum -c - \
    && install -m 0755 /tmp/micromamba /usr/local/bin/micromamba \
    && rm /tmp/micromamba \
    && uv --version \
    && micromamba --version

RUN install -d -m 0755 /opt/protrelay /build
