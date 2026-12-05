#!/bin/bash
# Prebuild of the PXDesign tool image: compile the fused LayerNorm extension of the pinned
# Protenix fork and freeze it. Pass this file to
# `protrelay container build-script pxdesign --prebuild`, which runs it with bash inside
# the writable sandbox after the installation, without a GPU.
#
# The extension is built by the fork's own compile helper and must carry device code for
# compute capability 7.0, 8.0, 8.6 and 9.0 and no PTX: an image is read-only at run time,
# and a driver older than the toolkit cannot compile PTX just in time. It is installed
# under the tool root, outside every directory the fork imports it from, so that only the
# digest-checked record written here loads it. The record is written only after the
# installed file has loaded and shown every function the fork calls.
#
# Usage: prebuild.sh [TOOL_ROOT]    TOOL_ROOT defaults to /opt/protrelay/pxdesign
set -euo pipefail

fail() {
    printf 'pxdesign prebuild: %s\n' "$1" >&2
    exit 1
}

root=${1:-/opt/protrelay/pxdesign}
python=$root/env/prefix/bin/python
module=fastfold_layer_norm_cuda
extensions=$root/extensions
destination=$extensions/layernorm
record=$extensions/pxdesign-layernorm-binding.json

[[ -x $python ]] || fail "$python is not an interpreter"
for tool in nvcc ninja; do
    command -v "$tool" >/dev/null || fail "$tool is not on PATH"
done
# The disassembler of the base toolkit, else the one that the environment's Triton ships.
cuobjdump=$(command -v cuobjdump) || cuobjdump=$("$python" -s -P -B -c '
from importlib.util import find_spec
spec = find_spec("triton")
print(spec.submodule_search_locations[0] + "/backends/nvidia/bin/cuobjdump" if spec else "")
')
[[ -x $cuobjdump ]] || fail "no cuobjdump on PATH or in the Triton of $python"
[[ ! -e $extensions ]] || fail "$extensions exists; the prebuild runs once on a fresh image"

# Objects and ninja files stay in a temporary directory outside the image.
build=$(mktemp -d "${TMPDIR:-/tmp}/$module.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT

CUDA_VISIBLE_DEVICES='' "$python" -s -P -B - "$build" "$module" <<'PY' ||
import runpy
import sys
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path

build, name = sys.argv[1:]
spec = find_spec("protenix")
if spec is None or spec.origin is None:
    sys.exit("protenix is not installed in this interpreter")
package = Path(spec.origin).parent / "model/layer_norm"
# Load the compile helper by file. Importing protenix.model.layer_norm would build into
# that package, from which the fork imports the extension by name. The helper imports what
# it builds (torch.utils.cpp_extension.load), so an unresolved symbol fails here.
compile_extension = runpy.run_path(str(package / "torch_ext_compile.py"))["compile"]
compile_extension(
    name=name,
    sources=[
        str(package / "kernel" / source)
        for source in ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu")
    ],
    extra_include_paths=[str(package / "kernel")],
    build_directory=build,
)
found = sorted(str(path) for path in package.rglob(name + "*.so"))
importable = PathFinder.find_spec(name)
if importable is not None:
    found.append(str(importable.origin))
if found:
    sys.exit(f"the fork would import {', '.join(found)} without a digest check")
PY
    fail "the extension did not compile and import from a directory of its own"

object=$build/$module.so
[[ -f $object ]] || fail "the compile left no $module.so"
elf=$("$cuobjdump" --list-elf "$object") || fail "cuobjdump cannot list the device code of $module.so"
for arch in sm_70 sm_80 sm_86 sm_90; do
    grep -q "\.$arch\.cubin[[:space:]]*\$" <<<"$elf" ||
        fail "$module.so holds no $arch device code: ${elf//$'\n'/; }"
done
ptx=$("$cuobjdump" --list-ptx "$object") || fail "cuobjdump cannot list the PTX of $module.so"
if grep -q '\.ptx' <<<"$ptx"; then
    fail "$module.so holds PTX: ${ptx//$'\n'/; }"
fi

# Readable by whoever runs the image, whatever the umask of the build.
install -d -m 0755 -- "$extensions" "$destination"
install -m 0755 -- "$object" "$destination/$module.so"
# Load the installed file by path as the adapter does, torch first, and require every
# function that the fork's layer_norm.py calls on the module.
CUDA_VISIBLE_DEVICES='' "$python" -s -P -B - "$destination/$module.so" "$module" <<'PY' ||
import sys
from importlib.util import module_from_spec, spec_from_file_location

import torch  # Its native libraries resolve the symbols of the extension.

path, name = sys.argv[1:]
spec = spec_from_file_location(name, path)
module = module_from_spec(spec)
spec.loader.exec_module(module)
calls = [
    f"{direction}_{operands}_affine"
    for direction in ("forward", "backward")
    for operands in ("none", "with_bias", "with_weight", "with_both")
]
missing = [call for call in calls if not callable(getattr(module, call, None))]
if missing:
    sys.exit(f"it has no {', '.join(missing)}")
PY
    fail "$destination/$module.so does not load as the extension the fork calls"
"$python" -s -P -B - "$destination/$module.so" "$record" <<'PY' || fail "cannot write $record"
import hashlib
import json
import os
import sys

path = os.path.realpath(sys.argv[1])
with open(path, "rb") as handle:
    digest = hashlib.file_digest(handle, "sha256").hexdigest()
with open(sys.argv[2], "x", encoding="utf-8") as handle:
    json.dump({"path": path, "size": os.path.getsize(path), "sha256": digest}, handle)
    handle.write("\n")
os.chmod(sys.argv[2], 0o644)
print(f"pxdesign prebuild: {path} sha256 {digest}")
PY
