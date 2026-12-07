# shellcheck shell=bash
# shellcheck disable=SC2153,SC2154  # the PR_* variables are assigned by the rendered header
#
# Body of a ProtRelay asset bundle build. `protrelay.runtime.bundle` renders a build script
# as `#!/bin/bash`, `set -euo pipefail`, assignments of the PR_* variables and then this
# body verbatim. Run it inside one allocation on the host that holds PR_SOURCE, the
# directory laid out as the guest /assets/PR_DIR shows it. The script writes
# PR_SOURCE/SHA256SUMS; every other write goes under PR_WORK/<dir>-<set> until the bundle
# and its receipt are copied into PR_STORE:
#
#   links, SHA256SUMS     the links of PR_SOURCE and the listing of its files
#   verify                the unpacked bundle, removed once it is checked
#   <stem>.squashfs       the packed bundle, and <stem>.receipt.json its receipt
#
# <stem> is <dir>-<set>-<sha12>, where <sha12> is the first twelve hex digits of the
# bundle's sha256. Steps: 1 check mksquashfs and the work directory; 2 check the links and
# the role files; 3 write SHA256SUMS; 4 pack; 5 unpack and check; 6 write the receipt;
# 7 store. Every refusal prints a `protrelay bundle build:` message and exits 1; a command of
# a step that fails without a refusal ends the script with that command's own exit status.
# stdout carries only the final JSON line.

pr_fail() {
    printf 'protrelay bundle build: %s\n' "$1" >&2
    exit 1
}

pr_digest() {
    local sum
    sum=$(sha256sum <"$1") || return 1
    printf '%s\n' "${sum%% *}"
}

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

# Print every regular file and link under the current directory but ./SHA256SUMS, relative,
# each ended by a NUL.
pr_list() {
    find . -mindepth 1 \( -type f -o -type l \) ! -path ./SHA256SUMS -printf '%P\0'
}

pr_guest=/assets/$PR_DIR
pr_work=$PR_WORK/$PR_DIR-$PR_SET
pr_sums=$pr_work/SHA256SUMS
pr_listed=$PR_SOURCE/SHA256SUMS
pr_pack=$pr_work/bundle.squashfs
pr_verify=$pr_work/verify

# 1. mksquashfs 4.6 or later, the first to know -action; a source directory, resolved, since
# mksquashfs packs a source that is a link as that link; no work directory of an earlier run.
pr_version=$("$PR_MKSQUASHFS" -version 2>&1) || true
pr_pattern='version ([0-9]+)\.([0-9]+)(\.[0-9]+)*'
[[ $pr_version =~ $pr_pattern ]] || pr_fail "cannot read the version of $PR_MKSQUASHFS"
pr_mksquashfs=${BASH_REMATCH[0]#version }
if ((10#${BASH_REMATCH[1]} < 4 || (10#${BASH_REMATCH[1]} == 4 && 10#${BASH_REMATCH[2]} < 6))); then
    pr_fail "mksquashfs $pr_mksquashfs is older than 4.6"
fi
[[ -d $PR_SOURCE ]] || pr_fail "the source $PR_SOURCE is not a directory"
pr_root=$(realpath -e -- "$PR_SOURCE")
[[ ! -e $pr_work ]] || pr_fail "$pr_work exists; use a fresh work directory"
mkdir -p -- "$pr_work"

# 2. Every link has a relative target that resolves to a file inside the source, so that it
# reads the same at the guest; every role file has the size and sha256 of its record.
(cd -- "$PR_SOURCE" && find . -mindepth 1 -type l -printf '%P\0') >"$pr_work/links"
while IFS= read -r -d '' pr_link; do
    pr_target=$(readlink -- "$PR_SOURCE/$pr_link")
    pr_resolved=$(realpath -e -- "$PR_SOURCE/$pr_link" 2>/dev/null) || pr_resolved=
    if [[ $pr_target == /* || $pr_resolved != "$pr_root"/* || ! -f $pr_resolved ]]; then
        pr_fail "the link $pr_link -> $pr_target does not resolve to a file inside $PR_SOURCE"
    fi
done <"$pr_work/links"
# PR_FILES holds one line per role file: its sha256, its size and its relative path.
while IFS= read -r pr_line; do
    pr_sha=${pr_line%% *}
    pr_line=${pr_line#* }
    pr_size=${pr_line%% *}
    pr_file=$PR_SOURCE/${pr_line#* }
    [[ -f $pr_file ]] || pr_fail "the role file $pr_file is missing"
    pr_found=$(stat -L -c %s -- "$pr_file")
    if [[ $pr_found != "$pr_size" ]]; then
        pr_fail "the role file $pr_file has $pr_found bytes, expected $pr_size"
    fi
    pr_sum=$(pr_digest "$pr_file") || pr_fail "cannot read the role file $pr_file"
    if [[ $pr_sum != "$pr_sha" ]]; then
        pr_fail "the role file $pr_file has sha256 $pr_sum, expected $pr_sha"
    fi
done <<<"$PR_FILES"

# 3. SHA256SUMS: the sha256 of every regular file and link but itself, by relative path in
# byte order. A SHA256SUMS the source already holds must be this listing.
rm -f -- "$pr_listed.partial"
(cd -- "$PR_SOURCE" && pr_list | LC_ALL=C sort -z | xargs -0 -r sha256sum --) >"$pr_sums" ||
    pr_fail "cannot list the files of $PR_SOURCE"
if [[ -e $pr_listed ]]; then
    cmp -s -- "$pr_sums" "$pr_listed" ||
        pr_fail "$pr_listed exists and differs from the listing of $PR_SOURCE"
else
    cp -- "$pr_sums" "$pr_listed.partial" || pr_fail "cannot write $pr_listed.partial"
    mv -f -T -- "$pr_listed.partial" "$pr_listed"
fi
pr_files=$(wc -l <"$pr_sums")

# 4. Pack: data blocks uncompressed, every owner root, everything readable by all and every
# time zero, so the same files give the same bytes. mksquashfs starts one thread per online
# processor of the node unless told otherwise; nproc honors the affinity mask, so the pack
# uses only the processors of the allocation.
"$PR_MKSQUASHFS" "$pr_root" "$pr_pack" -noappend -no-progress -noD -all-root -no-xattrs \
    -mkfs-time 0 -all-time 0 -action 'chmod(a+rX)@true' -processors "$(nproc)" >&2

# 5. Unpack the bundle and check every file against SHA256SUMS.
"$PR_UNSQUASHFS" -no-progress -d "$pr_verify" "$pr_pack" >&2
(cd -- "$pr_verify" && sha256sum --check --strict --quiet SHA256SUMS) >&2 ||
    pr_fail "the files unpacked from the bundle differ from SHA256SUMS"
cmp -s -- "$pr_sums" "$pr_verify/SHA256SUMS" ||
    pr_fail "the bundle holds another SHA256SUMS than $pr_sums"
pr_count=$(cd -- "$pr_verify" && pr_list | tr -cd '\0' | wc -c)
if [[ $pr_count != "$pr_files" ]]; then
    pr_fail "the bundle holds $pr_count files and links, SHA256SUMS lists $pr_files"
fi
chmod -R u+w -- "$pr_verify"
rm -rf -- "$pr_verify"

# 6. Name the bundle by its digest and write the receipt.
pr_sha=$(pr_digest "$pr_pack") || pr_fail "cannot read $pr_pack"
pr_size=$(stat -c %s -- "$pr_pack")
pr_stem=$PR_DIR-$PR_SET-${pr_sha:0:12}
pr_squashfs=$pr_work/$pr_stem.squashfs
mv -f -T -- "$pr_pack" "$pr_squashfs"
pr_sums_sha=$(pr_digest "$pr_sums") || pr_fail "cannot read $pr_sums"
pr_receipt=$pr_work/$pr_stem.receipt.json
pr_format='{"schema_version": 1, "labels": %s, "directory": "%s", "set": "%s", "guest": "%s", '
pr_format+='"roles": %s, "files": %s, "sha256sums_sha256": "%s", "mksquashfs": "%s"}\n'
# shellcheck disable=SC2059  # the format is the constant above
printf "$pr_format" "$PR_LABELS" "$PR_DIR" "$PR_SET" "$pr_guest" "$PR_ROLES" "$pr_files" \
    "$pr_sums_sha" "$pr_mksquashfs" >"$pr_receipt"
pr_receipt_sha=$(pr_digest "$pr_receipt") || pr_fail "cannot read $pr_receipt"
pr_receipt_size=$(stat -c %s -- "$pr_receipt")

# 7. Store. A stored file of the same name and digest is kept; another digest is refused
# before anything is copied.
pr_target=$PR_STORE/assets/$PR_DIR
pr_check_stored "$pr_target/$pr_stem.squashfs" "$pr_sha"
pr_check_stored "$pr_target/$pr_stem.receipt.json" "$pr_receipt_sha"
mkdir -p -- "$pr_target"
pr_store "$pr_squashfs" "$pr_target/$pr_stem.squashfs" "$pr_sha" "$pr_size"
pr_store "$pr_receipt" "$pr_target/$pr_stem.receipt.json" "$pr_receipt_sha" "$pr_receipt_size"
printf '{"path": "%s", "sha256": "%s", "size": %s, "guest": "%s", "receipt_sha256": "%s"}\n' \
    "assets/$PR_DIR/$pr_stem.squashfs" "$pr_sha" "$pr_size" "$pr_guest" "$pr_receipt_sha"
