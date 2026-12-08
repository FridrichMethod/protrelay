# shellcheck shell=bash
# shellcheck disable=SC2154  # the PR_* variables are assigned by the rendered header
#
# Body of a ProtRelay container launcher. `protrelay.runtime.launcher` renders a launcher
# as `#!/bin/bash`, `set -euo pipefail`, assignments of the PR_* variables and then this
# body verbatim. The body fetches and verifies the deployed objects into the node cache,
# prepares the job directory, applies a kernel seed for the allocated GPU model and runs
# the entry inside the image with `apptainer exec`.
#
# Exit codes: 78 configuration (no allocation, a site_runtime.project that does not expand
# to an absolute directory, a bind path holding ',' or ':'), 66 an object cannot be
# obtained.
#
# A list that can be rendered empty, such as the kernel seeds of a label with none, is
# expanded as `${NAME[@]+"${NAME[@]}"}`: under `set -u` bash before 4.4 reads plain
# `"${NAME[@]}"` of an empty array as an unbound variable, and compute nodes run the
# system bash (Sherlock's is 4.2.46).

pr_require_allocation() {
    local name=$1 value=$2
    if [[ -z $value || $value != /* ]]; then
        printf "protrelay launcher: requires an allocation (%s expands to '%s')\n" \
            "$name" "$value" >&2
        exit 78
    fi
}

pr_require_allocation PR_JOB_DIR "$PR_JOB_DIR"
pr_require_allocation PR_NODE_CACHE "$PR_NODE_CACHE"
pr_job=$PR_JOB_DIR

# The project directory, normalized as bash keeps $PWD: runs of '/' become one, and '.'
# segments and trailing slashes are dropped, so that the working directory rule compares
# like with like. Empty when the profile names none. An expression whose variable is
# unset expands to the empty string, which is refused rather than binding the wrong
# directory or starting without the bind. The root, `/`, is empty once normalized and is
# refused as well.
pr_project=""
# shellcheck disable=SC2153  # PR_PROJECT is the header's assignment, not pr_project misspelled
for pr_value in ${PR_PROJECT[@]+"${PR_PROJECT[@]}"}; do
    pr_project=$pr_value
    while [[ $pr_project == *//* ]]; do
        pr_project=${pr_project//\/\///}
    done
    while [[ $pr_project == */./* ]]; do
        pr_project=${pr_project//\/.\///}
    done
    while [[ $pr_project == */ || $pr_project == */. ]]; do
        pr_project=${pr_project%/}
        pr_project=${pr_project%/.}
    done
    if [[ -z $pr_project || $pr_value != /* || ! -d $pr_value ]]; then
        printf "protrelay launcher: site_runtime.project expands to '%s', %s\n" \
            "$pr_value" "which is not an absolute directory" >&2
        exit 78
    fi
done

pr_digest() {
    local sum
    sum=$(sha256sum <"$1") || return 1
    printf '%s\n' "${sum%% *}"
}

pr_cached() {
    local file=$1 size=$2 actual
    [[ -f $file && ! -L $file ]] || return 1
    actual=$(stat -c %s -- "$file") || return 1
    [[ $actual == "$size" ]]
}

pr_free_bytes() {
    local avail
    avail=$(df --output=avail -B1 -- "$1" 2>/dev/null) || avail=0
    avail=${avail##*$'\n'}
    avail=${avail//[[:space:]]/}
    [[ $avail =~ ^[0-9]+$ ]] || avail=0
    printf '%s\n' "$avail"
}

# fetch PATH SHA SIZE: print the local file to use for a deployed object.
pr_fetch() {
    local path=$1 sha=$2 size=$3
    local cache="$PR_NODE_CACHE/$sha" root source partial lock
    if pr_cached "$cache" "$size"; then
        printf '%s\n' "$cache"
        return 0
    fi
    if ! mkdir -p -- "$PR_NODE_CACHE" || ! exec {lock}>"$cache.lock" || ! flock "$lock"; then
        printf 'protrelay launcher: cannot lock %s in %s\n' "$sha" "$PR_NODE_CACHE" >&2
        exit 66
    fi
    if pr_cached "$cache" "$size"; then
        printf '%s\n' "$cache"
        return 0
    fi
    for root in ${PR_SOURCES[@]+"${PR_SOURCES[@]}"}; do
        [[ -n $root ]] || continue
        source="$root/$path"
        [[ -f $source ]] || continue
        if (($(pr_free_bytes "$PR_NODE_CACHE") >= size + 1073741824)); then
            find "$PR_NODE_CACHE" -maxdepth 1 -type f -name '*.partial.*' -mmin +1440 \
                -delete 2>/dev/null || true
            partial="$cache.partial.$$"
            if cp -- "$source" "$partial" && [[ $(pr_digest "$partial") == "$sha" ]] &&
                mv -f -- "$partial" "$cache"; then
                printf '%s\n' "$cache"
                return 0
            fi
            rm -f -- "$partial"
        elif [[ $(pr_digest "$source") == "$sha" ]]; then
            printf '%s\n' "$source"
            return 0
        fi
    done
    printf 'protrelay launcher: cannot obtain %s (%s)\n' "$path" "$sha" >&2
    exit 66
}

pr_image_file=$(pr_fetch "${PR_IMAGE[@]}")
pr_controller_file=$(pr_fetch "${PR_CONTROLLER[@]}")
pr_bundle_binds=()
pr_bundle_identity=""
for pr_entry in ${PR_BUNDLES[@]+"${PR_BUNDLES[@]}"}; do
    # Path, digest and size hold no spaces; the guest is the rest of the entry, verbatim.
    read -r pr_path pr_sha pr_size _ <<<"$pr_entry"
    pr_guest=${pr_entry#* * * }
    pr_file=$(pr_fetch "$pr_path" "$pr_sha" "$pr_size")
    pr_bundle_binds+=("$pr_file" "$pr_guest")
    pr_bundle_identity+="${pr_bundle_identity:+,}$pr_guest=$pr_sha"
done

mkdir -p -- "$pr_job/cache/home" "$pr_job/cache/tmp"

pr_model=""
pr_seed=""
if [[ $PR_GPU == 1 ]]; then
    pr_model=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || pr_model=""
    pr_model=${pr_model%%$'\n'*}
    pr_model=${pr_model//[!A-Za-z0-9._-]/_}
    for pr_entry in ${PR_KERNELS[@]+"${PR_KERNELS[@]}"}; do
        read -r pr_token pr_path pr_sha pr_size <<<"$pr_entry"
        [[ -n $pr_model && $pr_token == "$pr_model" ]] || continue
        pr_marker="$pr_job/cache/.seed-$pr_sha"
        if [[ ! -e $pr_marker ]]; then
            exec {pr_seed_lock}>"$pr_marker.lock"
            flock "$pr_seed_lock"
            if [[ ! -e $pr_marker ]] && pr_file=$(pr_fetch "$pr_path" "$pr_sha" "$pr_size"); then
                tar -xf "$pr_file" -C "$pr_job/cache" --no-same-owner
                : >"$pr_marker"
            fi
            exec {pr_seed_lock}>&-
        fi
        [[ -e $pr_marker ]] && pr_seed=$pr_sha
        break
    done
fi

# Values reach the container only through APPTAINERENV_ variables; drop foreign ones.
for pr_name in $(compgen -e); do
    case $pr_name in
    APPTAINERENV_* | SINGULARITYENV_*) unset "$pr_name" ;;
    esac
done
for pr_name in $(compgen -e); do
    case $pr_name in
    APPTAINER* | SINGULARITY* | PROTRELAY_CONTAINER_*) continue ;;
    esac
    for pr_pattern in ${PR_PASS_ENV[@]+"${PR_PASS_ENV[@]}"}; do
        # shellcheck disable=SC2053  # each entry is a glob pattern
        if [[ $pr_name == $pr_pattern ]]; then
            export "APPTAINERENV_$pr_name=${!pr_name}"
            break
        fi
    done
done
export APPTAINERENV_TMPDIR=/cache/tmp
export APPTAINERENV_XDG_CACHE_HOME=/cache/home/.cache
export APPTAINERENV_PROTRELAY_CONTAINER_LABEL="$PR_LABEL"
export APPTAINERENV_PROTRELAY_CONTAINER_IMAGE="${PR_IMAGE[1]}"
export APPTAINERENV_PROTRELAY_CONTAINER_CONTROLLER="${PR_CONTROLLER[1]}"
export APPTAINERENV_PROTRELAY_CONTAINER_BUNDLES="$pr_bundle_identity"
export APPTAINERENV_PROTRELAY_CONTAINER_SEED="$pr_seed"
export APPTAINERENV_PROTRELAY_CONTAINER_GPU_MODEL="$pr_model"
# The kernel host name: bash keeps an inherited HOSTNAME, such as the submit host's.
pr_node=$(cat /proc/sys/kernel/hostname 2>/dev/null || hostname)
export APPTAINERENV_PROTRELAY_CONTAINER_NODE="$pr_node"
export APPTAINERENV_PROTRELAY_CONTAINER_PROJECT="$pr_project"

# The working directory: the same path below /project when the current one is the project
# directory or below it, compared by whole path components; else the current one when it
# lies under a binds entry; else /cache/home.
pr_pwd=/cache/home
if [[ -n $pr_project && $PWD == "$pr_project" ]]; then
    pr_pwd=/project
elif [[ -n $pr_project && $PWD == "$pr_project"/* ]]; then
    pr_pwd=/project/${PWD#"$pr_project"/}
else
    for pr_bind_path in ${PR_BINDS[@]+"${PR_BINDS[@]}"}; do
        if [[ $PWD == "$pr_bind_path" || $PWD == "${pr_bind_path%/}"/* ]]; then
            pr_pwd=$PWD
            break
        fi
    done
fi

# bind SOURCE DESTINATION [OPTIONS]: Apptainer splits a --bind value at ',' into binds
# and at ':' into fields, so a path holding either would bind something else.
pr_bind() {
    local path
    for path in "$1" "$2"; do
        if [[ $path == *[,:]* ]]; then
            printf "protrelay launcher: cannot pass '%s' as an Apptainer bind path " "$path" >&2
            printf "(',' and ':' separate Apptainer bind fields)\n" >&2
            exit 78
        fi
    done
    pr_args+=(--bind "$1:$2${3:+:$3}")
}

pr_args=(exec --containall --cleanenv)
if [[ $PR_GPU == 1 ]]; then
    pr_args+=(--nv)
fi
# Apptainer refuses APPTAINERENV_HOME, so the home is set with --home.
pr_args+=(--home "$pr_job/cache/home:/cache/home")
for ((pr_i = 0; pr_i < ${#pr_bundle_binds[@]}; pr_i += 2)); do
    pr_bind "${pr_bundle_binds[pr_i]}" "${pr_bundle_binds[pr_i + 1]}" "image-src=/,ro"
done
pr_bind "$pr_controller_file" /ctl "image-src=/,ro"
if [[ -n $pr_project ]]; then
    pr_bind "$pr_project" /project ro
fi
pr_bind "$pr_job/cache" /cache
# Under --containall /tmp is a small tmpfs; back it with the job's tmp directory.
pr_bind "$pr_job/cache/tmp" /tmp
for pr_bind_path in ${PR_BINDS[@]+"${PR_BINDS[@]}"}; do
    pr_bind "$pr_bind_path" "$pr_bind_path"
done
pr_args+=(--pwd "$pr_pwd" "$pr_image_file" "${PR_ENTRY[@]}")
exec "$PR_APPTAINER" "${pr_args[@]}" "$@"
