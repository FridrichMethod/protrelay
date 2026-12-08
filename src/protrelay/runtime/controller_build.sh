# shellcheck shell=bash
# shellcheck disable=SC2153,SC2154  # the PR_* variables are assigned by the rendered header
#
# Body of a ProtRelay controller build. `protrelay.runtime.controller` renders a build
# script as `#!/bin/bash`, `set -euo pipefail`, assignments of the PR_* variables and then
# this body verbatim. Run it inside one allocation that reaches the network, on the host
# that holds PR_REPO. Every write goes under PR_WORK/<name>-<id> until the controller and
# its receipt are copied into PR_STORE:
#
#   build/src             the tree of PR_COMMIT, at /project; read-only there in the last read-back
#   build/uv-cache        the uv cache, at /build/uv-cache
#   home, tmp             the home and /tmp of the install
#   ctl                   at /ctl: the interpreter in python/ and the environment in venv/
#   check                 the home and /tmp of the read-back, under /cache
#   <name>-<id>.squashfs  the packed controller, and <name>-<id>.receipt.json its receipt
#
# The install runs in /project, so the environment holds the locked dependencies and the
# repository itself as an editable install whose links point at /project, where a launcher
# binds the project directory of the site.
#
# Steps: 1 verify the base image; 2 export the tree; 3 install inside the base image;
# 4 gate; 5 pack; 6 read back twice, with nothing at /project and with the tree bound
# read-only there, and write the receipt from the second; 7 store. Every refusal prints a
# `protrelay controller build:` message and exits 1; a command of a step that fails without
# a refusal ends the script with that command's own exit status. stdout carries only the
# final JSON line.

pr_fail() {
    printf 'protrelay controller build: %s\n' "$1" >&2
    exit 1
}

pr_digest() {
    local sum
    sum=$(sha256sum <"$1") || return 1
    printf '%s\n' "${sum%% *}"
}

pr_stem=$PR_NAME-$PR_ID
pr_work=$PR_WORK/$pr_stem
pr_ctl=$pr_work/ctl
pr_squashfs=$pr_work/$pr_stem.squashfs
pr_receipt=$pr_work/$pr_stem.receipt.json

# Options of the install: nothing of the host but the directories below, a clean
# environment and a home under the work directory. The tree is bound at /project and the
# install runs there, so the build backend writes editable links to /project. uv installs
# the interpreter into /ctl/python and the environment into /ctl/venv, copies files out of
# its cache and compiles bytecode, since the packed controller is mounted read-only.
pr_install=(
    --containall --cleanenv --home "$pr_work/home:/home/ctl"
    --bind "$pr_ctl:/ctl" --bind "$pr_work/build:/build"
    --bind "$pr_work/build/src:/project" --bind "$pr_work/tmp:/tmp"
    --pwd /project --env TMPDIR=/tmp --env XDG_CACHE_HOME=/home/ctl/.cache
    --env UV_CACHE_DIR=/build/uv-cache --env UV_PYTHON_INSTALL_DIR=/ctl/python
    --env UV_PROJECT_ENVIRONMENT=/ctl/venv --env UV_PYTHON_PREFERENCE=only-managed
    --env UV_COMPILE_BYTECODE=1 --env UV_LINK_MODE=copy
)

# Options of the read-back, as a container launcher runs an entry: the packed controller
# read-only at /ctl, the home at /cache/home and /tmp backed by a directory under the work
# directory, and nothing at /project.
pr_check=(
    --containall --cleanenv --home "$pr_work/check/home:/cache/home"
    --bind "$pr_squashfs:/ctl:image-src=/,ro" --bind "$pr_work/check:/cache"
    --bind "$pr_work/check/tmp:/tmp" --pwd /cache/home
    --env TMPDIR=/cache/tmp --env XDG_CACHE_HOME=/cache/home/.cache
)

pr_check_exec() {
    "$PR_APPTAINER" exec "${pr_check[@]}" "$PR_BASE" "$@"
}

# Run by the controller's python with the name, the commit, the inputs, the inputs id and
# the base image sha256 as arguments, with the tree bound read-only at /project: refuse an
# editable install that points outside /project and a project that is not installed
# editable, import ProtRelay and the project's package, refuse a package imported from
# outside /project, then print the receipt.
pr_receipt_code='
import importlib, json, platform, re, sys
from importlib.metadata import distributions, version

name, commit, inputs, inputs_id, base = sys.argv[1:]


def refuse(message):
    raise SystemExit("protrelay controller build: " + message)


def canonical(text):
    return re.sub(r"[-_.]+", "-", text).lower()


editable = set()
for dist in distributions():
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if not direct.get("dir_info", {}).get("editable"):
        continue
    url = direct["url"]
    if url != "file:///project" and not url.startswith("file:///project/"):
        refuse(f"the editable install of {dist.name} points outside /project: {url}")
    editable.add(canonical(dist.name))
if canonical(name) not in editable:
    refuse(f"{name} is not installed editable")
importlib.import_module("protrelay")
package = importlib.import_module(re.sub(r"[-.]", "_", name).lower())
location = getattr(package, "__file__", None)
if not isinstance(location, str) or not location.startswith("/project/"):
    refuse(f"the {name} package was imported from {location}, not from /project")
record = {
    "schema_version": 1,
    "name": name,
    "commit": commit,
    "inputs": json.loads(inputs),
    "inputs_id": inputs_id,
    "python": platform.python_version(),
    "base_image_sha256": base,
    "protrelay": version("protrelay"),
    "shk": version("sherlock-kit"),
    "package": version(name),
}
print(json.dumps(record, indent=2))
'

# check TARGET SHA: refuse a stored file at TARGET that has another digest.
pr_check_stored() {
    local target=$1 sha=$2 stored
    [[ -e $target ]] || return 0
    stored=$(pr_digest "$target") || pr_fail "cannot read $target"
    [[ $stored == "$sha" ]] || pr_fail "$target exists with sha256 $stored, not $sha"
}

# store SOURCE TARGET SHA SIZE: keep a TARGET that exists (pr_check_stored compared it);
# otherwise copy through TARGET.partial, verify the copy, make it read-only and rename it.
pr_store() {
    local source=$1 target=$2 sha=$3 size=$4
    [[ ! -e $target ]] || return 0
    rm -f -- "$target.partial"
    cp -- "$source" "$target.partial" || pr_fail "cannot copy $source to $target.partial"
    if [[ $(stat -c %s -- "$target.partial") != "$size" ||
        $(pr_digest "$target.partial") != "$sha" ]]; then
        rm -f -- "$target.partial"
        pr_fail "the copy of $source at $target differs from it"
    fi
    chmod 444 -- "$target.partial"
    mv -f -T -- "$target.partial" "$target"
}

# 1. Verify the base image and refuse the work directory of an earlier run.
[[ -f $PR_BASE ]] || pr_fail "the base image $PR_BASE is not a file"
pr_sum=$(pr_digest "$PR_BASE") || pr_fail "cannot read the base image $PR_BASE"
if [[ $pr_sum != "$PR_BASE_SHA256" ]]; then
    pr_fail "the base image $PR_BASE has sha256 $pr_sum, expected $PR_BASE_SHA256"
fi
[[ ! -e $pr_work ]] || pr_fail "$pr_work exists; use a fresh work directory"

# 2. The tree of the commit whose inputs the rendered id names.
mkdir -p -- "$pr_work/build/src" "$pr_work/build/uv-cache" "$pr_work/home" "$pr_work/tmp" \
    "$pr_ctl" "$pr_work/check/home" "$pr_work/check/tmp"
git -C "$PR_REPO" archive --format=tar "$PR_COMMIT" | tar -x -C "$pr_work/build/src"

# 3. The interpreter, the locked environment and the editable install of the repository,
# installed inside the base image.
"$PR_APPTAINER" exec "${pr_install[@]}" "$PR_BASE" uv sync --frozen --no-dev \
    --python "$PR_PYTHON" >&2

# 4. Gate: no file under /ctl names the work directory.
pr_found=0
pr_named=$(grep -rlF -- "$PR_WORK" "$pr_ctl") || pr_found=$?
case $pr_found in
0)
    pr_named=${pr_named//"$pr_ctl"//ctl}
    pr_fail "files under /ctl name $PR_WORK: ${pr_named//$'\n'/, }"
    ;;
1) ;;
*) pr_fail "cannot search $pr_ctl for $PR_WORK" ;;
esac

# 5. Pack. mksquashfs starts one thread per online processor of the node unless told
# otherwise; nproc honors the affinity mask, so the pack uses only the processors of the
# allocation.
"$PR_MKSQUASHFS" "$pr_ctl" "$pr_squashfs" -noappend -all-root -no-xattrs \
    -processors "$(nproc)" >&2
pr_sha=$(pr_digest "$pr_squashfs") || pr_fail "cannot read $pr_squashfs"
pr_size=$(stat -c %s -- "$pr_squashfs")

# 6. Read back from the packed controller mounted at /ctl: with nothing at /project,
# ProtRelay and the Kit start; with the tree bound read-only at /project, the editable
# check passes, the project's package imports from there and the receipt is written.
pr_check_exec /ctl/venv/bin/python -I -m protrelay --help >/dev/null ||
    pr_fail "python -m protrelay fails from the packed controller"
pr_check_exec /ctl/venv/bin/shk --version >&2 ||
    pr_fail "shk --version fails from the packed controller"
"$PR_APPTAINER" exec "${pr_check[@]}" --bind "$pr_work/build/src:/project:ro" "$PR_BASE" \
    /ctl/venv/bin/python -I -c "$pr_receipt_code" "$PR_NAME" "$PR_COMMIT" "$PR_INPUTS" \
    "$PR_ID" "$PR_BASE_SHA256" >"$pr_receipt" ||
    pr_fail "the packed controller cannot import protrelay and the $PR_NAME package"
pr_receipt_sha=$(pr_digest "$pr_receipt") || pr_fail "cannot read $pr_receipt"
pr_receipt_size=$(stat -c %s -- "$pr_receipt")

# 7. Store. A stored file of the same name and digest is kept; another digest is refused
# before anything is copied.
pr_target=$PR_STORE/controllers/$PR_NAME
pr_check_stored "$pr_target/$pr_stem.squashfs" "$pr_sha"
pr_check_stored "$pr_target/$pr_stem.receipt.json" "$pr_receipt_sha"
mkdir -p -- "$pr_target"
pr_store "$pr_squashfs" "$pr_target/$pr_stem.squashfs" "$pr_sha" "$pr_size"
pr_store "$pr_receipt" "$pr_target/$pr_stem.receipt.json" "$pr_receipt_sha" "$pr_receipt_size"
printf '{"path": "%s", "sha256": "%s", "size": %s, "inputs": %s, "receipt_sha256": "%s"}\n' \
    "controllers/$PR_NAME/$pr_stem.squashfs" "$pr_sha" "$pr_size" "$PR_INPUTS" \
    "$pr_receipt_sha"
