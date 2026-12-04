# shellcheck shell=bash
# shellcheck disable=SC2153,SC2154  # the PR_* variables are assigned by the rendered header
#
# Body of a ProtRelay tool image build. `protrelay.runtime.image` renders a build script as
# `#!/bin/bash`, `set -euo pipefail`, assignments of the PR_* variables and then this body
# verbatim. Run it inside one allocation. Every write goes under PR_WORK until the image
# and its receipt are copied into PR_STORE:
#
#   PR_WORK/sandbox         the writable sandbox expanded from the base image
#   PR_WORK/build           bound at /build: the build environment, its home, caches and
#                           temporary files, the resolution, the wheel and the prebuild file
#   PR_WORK/gate/home       the home of the read-only gates, at /cache/home
#   PR_WORK/<dir>.sif       the packed image
#
# Steps: 1 verify and expand the base image; 2 create the build environment in /build;
# 3 clone the tool's source; 4 install the tool; 5 run the prebuild file; 6 gates;
# 7 write the receipt; 8 pack, read back and store. Every refusal prints a
# `protrelay image build:` message and exits 1; a command of a step that fails without a
# refusal ends the script with that command's own exit status. stdout carries only the
# final JSON line.

pr_fail() {
    printf 'protrelay image build: %s\n' "$1" >&2
    exit 1
}

pr_digest() {
    local sum
    sum=$(sha256sum <"$1") || return 1
    printf '%s\n' "${sum%% *}"
}

pr_sandbox=$PR_WORK/sandbox
pr_build=$PR_WORK/build
pr_gate=$PR_WORK/gate
pr_tool=/opt/protrelay/$PR_DIR
pr_python=$pr_tool/env/prefix/bin/python

# Options of every apptainer exec that writes during the build: no host home directory, a
# clean environment, /build bound from the work directory as the working directory, and
# HOME, caches and temporary files under /build. Apptainer refuses HOME through --env;
# --home sets it, and with --no-home it mounts nothing.
pr_isolated=(
    --no-home --cleanenv --home /build/home --bind "$pr_build:/build" --pwd /build
    --env XDG_CACHE_HOME=/build/cache --env UV_CACHE_DIR=/build/cache/uv
    --env MAMBA_ROOT_PREFIX=/build/mamba --env TMPDIR=/build/tmp
)

# Run a command in the sandbox with the build isolation, leaving the image unchanged.
pr_build_exec() {
    "$PR_APPTAINER" exec "${pr_isolated[@]}" "$pr_sandbox" "$@" >&2
}

# Run a command in the writable sandbox with the build isolation.
pr_image_exec() {
    "$PR_APPTAINER" exec --writable "${pr_isolated[@]}" "$pr_sandbox" "$@" >&2
}

# Run a command in the read-only sandbox with the image's own environment, contained as the
# launcher runs a tool: no host directory is mounted, not even one a site binds into every
# container, and HOME is a writable directory under PR_WORK. A tool that writes a cache under
# its home when it is imported then neither fails nor writes outside PR_WORK.
pr_read_exec() {
    "$PR_APPTAINER" exec --containall --cleanenv --home "$pr_gate/home:/cache/home" \
        --env XDG_CACHE_HOME=/cache/home/.cache "$pr_sandbox" "$@"
}

# Print every path under /root, /home and /tmp of the sandbox, one per line, sorted.
pr_list_homes() {
    local dir
    for dir in root home tmp; do
        [[ -d $pr_sandbox/$dir ]] || continue
        find "$pr_sandbox/$dir" -mindepth 1 -printf "/$dir/%P\n"
    done | LC_ALL=C sort
}

# Fail when /root, /home or /tmp of the sandbox holds a path that the base image lacked.
pr_check_homes() {
    local stray
    pr_list_homes >"$PR_WORK/homes.after" ||
        pr_fail "cannot list /root, /home and /tmp of the sandbox"
    stray=$(LC_ALL=C comm -13 "$PR_WORK/homes.before" "$PR_WORK/homes.after")
    if [[ -n $stray ]]; then
        pr_fail "the $1 wrote outside /build into the image: ${stray//$'\n'/, }"
    fi
}

# copy SOURCE TARGET SHA SIZE: copy through TARGET.partial and verify the copy.
pr_store() {
    local source=$1 target=$2 sha=$3 size=$4
    rm -f -- "$target.partial"
    cp -- "$source" "$target.partial" || pr_fail "cannot copy $source to $target.partial"
    if [[ $(stat -c %s -- "$target.partial") != "$size" ||
        $(pr_digest "$target.partial") != "$sha" ]]; then
        rm -f -- "$target.partial"
        pr_fail "the copy of $source at $target differs from it"
    fi
    mv -f -T -- "$target.partial" "$target"
}

# 1. Verify and expand the base image.
[[ -f $PR_BASE ]] || pr_fail "the base image $PR_BASE is not a file"
pr_sum=$(pr_digest "$PR_BASE") || pr_fail "cannot read the base image $PR_BASE"
if [[ $pr_sum != "$PR_BASE_SHA256" ]]; then
    pr_fail "the base image $PR_BASE has sha256 $pr_sum, expected $PR_BASE_SHA256"
fi
for pr_entry in "$pr_sandbox" "$pr_build" "$pr_gate"; do
    [[ ! -e $pr_entry ]] || pr_fail "$pr_entry exists; use a fresh work directory"
done
mkdir -p -- "$PR_WORK"
"$PR_APPTAINER" build --sandbox "$pr_sandbox" "$PR_BASE" >&2
pr_list_homes >"$PR_WORK/homes.before" ||
    pr_fail "cannot list /root, /home and /tmp of the sandbox"

# 2. The build environment lives in /build, outside the image.
mkdir -p -- "$pr_build/home" "$pr_build/cache/uv" "$pr_build/mamba" "$pr_build/tmp"
cp -- "$PR_WHEEL" "$pr_build/"
if [[ -n $PR_RESOLUTION_DIR ]]; then
    mkdir -- "$pr_build/resolution"
    for pr_entry in resolution.json requirements.txt conda-explicit.txt; do
        cp -- "$PR_RESOLUTION_DIR/$pr_entry" "$pr_build/resolution/$pr_entry"
    done
    pr_resolution=/build/resolution
else
    pr_resolution=$PR_RESOLUTION
fi
# One Python minor version: given a range, uv takes the newest interpreter it can download,
# which can be newer than the wheels of ProtRelay's dependencies.
pr_build_exec uv venv /build/venv --python 3.12
pr_build_exec uv pip install --python /build/venv/bin/python "/build/${PR_WHEEL##*/}"

# 3. The tool's source at its registered revision.
pr_image_exec git clone -- "$PR_SOURCE_URL" "$pr_tool/src"
pr_image_exec git -C "$pr_tool/src" -c advice.detachedHead=false checkout --detach \
    "$PR_SOURCE_SHA"
pr_image_exec git config --system --add safe.directory "$pr_tool/src"

# 4. The locked installation.
pr_image_exec /build/venv/bin/protrelay install "$PR_LABEL" --resolution "$pr_resolution" \
    --resolution-sha256 "$PR_RESOLUTION_SHA256" --source "$pr_tool/src" \
    --destination "$pr_tool/env" --conda micromamba --apply

# 5. The prebuild file, with the prefix's bin first on PATH.
if [[ -n $PR_PREBUILD ]]; then
    cp -- "$PR_PREBUILD" "$pr_build/prebuild.sh"
    # shellcheck disable=SC2016  # expanded by the bash inside the sandbox
    pr_image_exec bash -c 'export PATH="$1:$PATH"; exec bash "$2"' prebuild \
        "$pr_tool/env/prefix/bin" /build/prebuild.sh
fi
pr_check_homes "install"

# 6. Gates.
mkdir -p -- "$pr_gate/home"
pr_environment=$(pr_read_exec env) || pr_fail "cannot read the image environment"
while IFS= read -r pr_line; do
    pr_name=${pr_line%%=*}
    case $pr_name in
    PYTHONPATH | PYTHONHOME | CONDA_*)
        pr_fail "the image environment sets $pr_name"
        ;;
    LD_LIBRARY_PATH)
        IFS=: read -ra pr_entries <<<"${pr_line#*=}"
        for pr_entry in "${pr_entries[@]}"; do
            if [[ $pr_entry == /opt/protrelay || $pr_entry == /opt/protrelay/* ]]; then
                pr_fail "LD_LIBRARY_PATH of the image environment holds $pr_entry"
            fi
        done
        ;;
    esac
done <<<"$pr_environment"
pr_status=$(pr_read_exec git -C "$pr_tool/src" status --porcelain --untracked-files=no) ||
    pr_fail "cannot read the status of $pr_tool/src"
[[ -z $pr_status ]] || pr_fail "the checkout $pr_tool/src has tracked changes"
if [[ -n $PR_MODULE ]]; then
    pr_read_exec "$pr_python" -I -c "import $PR_MODULE" >&2 ||
        pr_fail "$pr_python cannot import $PR_MODULE from the read-only image"
fi
pr_found=0
pr_named=$(grep -rlF -- "$PR_WORK" "$pr_sandbox$pr_tool") || pr_found=$?
case $pr_found in
0)
    pr_named=${pr_named//"$pr_sandbox"/}
    pr_fail "files under $pr_tool name $PR_WORK: ${pr_named//$'\n'/, }"
    ;;
1) ;;
*) pr_fail "cannot search $pr_tool for $PR_WORK" ;;
esac

# 7. The receipt.
pr_image_exec /build/venv/bin/protrelay container receipt "$PR_LABEL" --root "$pr_tool" \
    --base-sha256 "$PR_BASE_SHA256" --resolution-location "$PR_RESOLUTION" \
    --output "$pr_tool/receipt.json"
pr_check_homes "receipt"

# 8. Pack the sandbox into a SIF without `apptainer build`, read it back and store it.
# mksquashfs starts one thread per online processor of the node unless told otherwise;
# nproc honors the affinity mask, so the pack uses only the processors of the allocation.
pr_squashfs=$PR_WORK/$PR_DIR.squashfs
pr_sif=$PR_WORK/$PR_DIR.sif
rm -f -- "$pr_squashfs" "$pr_sif"
"$PR_MKSQUASHFS" "$pr_sandbox" "$pr_squashfs" -noappend -all-root -processors "$(nproc)" >&2
"$PR_APPTAINER" sif new "$pr_sif" >&2
"$PR_APPTAINER" sif add --datatype 4 --partfs 1 --parttype 2 --partarch 2 --groupid 1 \
    "$pr_sif" "$pr_squashfs" >&2
rm -f -- "$pr_squashfs"
"$PR_APPTAINER" exec --cleanenv --no-home "$pr_sif" "$pr_python" -c "import sys" >&2 ||
    pr_fail "the image $pr_sif cannot run $pr_python"
pr_sha=$(pr_digest "$pr_sif") || pr_fail "cannot read $pr_sif"
pr_size=$(stat -c %s -- "$pr_sif")
pr_stem=images/$PR_DIR/$PR_DIR-$PR_REVISION_ID-$PR_PROFILE-${pr_sha:0:12}
mkdir -p -- "$PR_STORE/images/$PR_DIR"
pr_store "$pr_sif" "$PR_STORE/$pr_stem.sif" "$pr_sha" "$pr_size"
pr_receipt=$pr_sandbox$pr_tool/receipt.json
pr_receipt_sha=$(pr_digest "$pr_receipt") || pr_fail "cannot read $pr_receipt"
pr_store "$pr_receipt" "$PR_STORE/$pr_stem.receipt.json" "$pr_receipt_sha" \
    "$(stat -c %s -- "$pr_receipt")"
printf '{"path": "%s", "sha256": "%s", "size": %s, "receipt_sha256": "%s"}\n' \
    "$pr_stem.sif" "$pr_sha" "$pr_size" "$pr_receipt_sha"
