# Slurm workers

## Run a shard in your allocation

On the compute node, put the installed `protrelay` on `PATH` and make the
shard, its inputs and its bound tool installation accessible. The manifest's
`output_dir` must be writable there. The same command runs on a workstation.

```sh
protrelay worker "/path/to/shard.json"
```

On sites that use native Slurm submission, pass the
[worker script](../examples/slurm/worker.sh) and the manifest to `sbatch`.
Select the account, partition, resources and time limit for your site.
The job needs the worker on `PATH` and access to the same files as above.

```sh
sbatch examples/slurm/worker.sh "/path/to/shard.json"
```

For a local check or inside an existing allocation, run
`sh examples/slurm/worker.sh "/path/to/shard.json"`. Both paths use the same
worker without installing sherlock-kit or providing a Kit site profile. The
[worker guide](execution.md) includes a runnable CPU shard.

## Dispatch through sherlock-kit

For workstation-driven remote dispatch, monitoring, recovery and collection,
ProtRelay includes an optional adapter for the external `shk` CLI. Install
sherlock-kit 0.13 or newer once on the workstation and put `shk` on `PATH`.
The consuming project supplies the site profile and remote worker installation.
The first match determines which executable `KitClient` checks and records.

1. An explicit `--shk` or `KitClient(profile, executable=...)`.
2. A nonempty `SHK` environment variable.
3. The `shk` in the current venv or Conda environment's scripts directory,
   even when its activation script was skipped.
4. The first `shk` on `PATH`.

Each override names one executable. A bare name searches `PATH` directly.
An invalid selection fails without trying a different install. The client
resolves symlinks once and checks the version. Keep the selected installation
available for the lifetime of the client. Each dispatch records the version
line, executable and source identity. Kit responses use schema version 1.

Copy the three source templates for your site into the consuming repository.

| Site | Site profile | Kit project | Runtime bindings |
| --- | --- | --- | --- |
| Sherlock | [profile.json](../examples/sherlock-kit/sherlock/profile.json) | [sherlock-kit.toml](../examples/sherlock-kit/sherlock/sherlock-kit.toml) | [sherlock-bindings.json](../examples/sherlock-kit/sherlock/sherlock-bindings.json) |
| Marlowe | [profile.json](../examples/sherlock-kit/marlowe/profile.json) | [sherlock-kit.toml](../examples/sherlock-kit/marlowe/sherlock-kit.toml) | [marlowe-bindings.json](../examples/sherlock-kit/marlowe/marlowe-bindings.json) |

The templates use placeholder scratch paths and, on Marlowe, an example
account. Set the actual project settings and populate the tool binding map
before dispatch. An empty map provides zero eligible tools. Each profile
resolves `kit_project` (the directory containing `sherlock-kit.toml`) and
`runtime_bindings` relative to the profile's own directory. Another
Kit-supported site can use the same JSON format.

Use your local Kit executable and the profile file to validate an offline
request through `shk submit --dry-run`.

```sh
protrelay sherlock-kit dry-run deployment/sherlock/profile.json
```

Use `--project-dir DIR` to override `kit_project`. In Python load the
same profile with `SiteProfile.load(path)`.

Read the bound Kit's `shk --site SITE rules workstation` before site work. For
Sherlock, verify the user's existing master with `shk doctor`, then
read `/etc/agents/AGENTS.md` and its storage, Slurm, software and policy topics
through that master. Marlowe follows its documentation. Scheduling snapshots
describe observed capacity. Marlowe test-only start times do not predict queue
delay. Billed jobs require authorization of a stated CPU-hour and GPU-hour upper
bound covering the whole array, any allowed restarts, and other assignments.
Marlowe retains its scheduler requeue policy. The restart guard bounds worker
execution. Starting and stopping a requeued allocation may itself incur charges;
include that overhead in an authorized budget. Actual costs come from allocation
accounting.

### Kit dispatch, recovery and return

```python
from pathlib import Path
from protrelay.integrations.sherlock_kit import KitClient, SiteProfile, SlurmBackend

profile = SiteProfile.load(Path("deployment/sherlock/profile.json"))
client = KitClient(profile)
```

`SlurmBackend` implements the [backend protocol](execution.md#execution-backends):
`submit` and `status`, the batched `status_many`, and `collect`, which refuses until the
backend has a `ReturnLocation` (or the campaign passes a collector). It depends on
`protrelay.contracts.attempts` and is the Kit implementation behind
`protrelay.integrations.sherlock_kit`. The worker and local coordinator run independently of Kit.

1. Call `client.capacity(job)` to read the union of configured partitions
   for the job shape.
   Supply eligible tools/protocols and resource observations to the coordinator.
   Use `SlurmBackend(client, prepare)` for that site's dispatch callbacks.
2. The coordinator writes each shard, owner and unique attempt token to its
   database before calling the backend. Its preparation callback receives an
   `Assignment`. Call `stage_workers(client, assignment, remote_inputs=...,
   remote_outputs=..., local_scratch=...)` with existing input and local scratch
   roots. It verifies registered inputs, translates artifact locators, checks
   task identity and pushes one attempt-scoped tree through Kit. For native
   documents with relative file references, staging preserves the declared files'
   relative layout and checks the assembled bundle before transfer. A literal
   path that cannot resolve in the bundle is rejected. An inline specification
   can address the same input by artifact role. The returned
   `StagedWorkers` contains the remote manifests, output paths and input digest.
   Pass `returns=location, roles=["backbone"]` for a selected native
   return, or `roles=[], requires_score=True` with that location for on-site scoring.
   It distributes unfinished members across disjoint array elements and keeps a
   native replay unit on a single worker. For other export trees use
   `KitClient.stage(local, remote)`.
3. Render the remote script with `render_worker_script(worker, manifests,
   restarts=n, input_bundle=(remote, digest))`. The script checks the bound
   manifest digest, verifies each input, enforces the restart limit and selects
   exactly one shard by array index. Both workstation and allocation use the
   installed `protrelay worker SHARD` entry. Return a `Submission` from
   `prepare` with this script, walltime in minutes, CPU/GPU/memory requirements,
   and the same restart count. If using an array, set `slurm_array_count` in
   the frozen shard and supply `count` and optional `throttle` in the job.
   Whole-array capacity and cost use the count including unstarted elements.

   For same-site dependencies, pass `after_ok=("123", "124_3")` to wait for
   successful jobs or individual array elements. Pass `after_corr=("125",)`
   to release each downstream array element when the corresponding upstream
   element succeeds. Supply both to require both conditions. Identifiers
   belong to the site handling this submission. A whole-array ID in
   `after_ok` waits for the entire array. The selected Kit must expose
   `shk submit --after-corr` for index-matched dependencies. The offline
   CLI accepts `--array-count 4 --after-ok 123 124_3 --after-corr 125`.
   Workers still require their registered manifests and staged inputs.
4. The attempt token serves as both the Kit task label and submission token.
   Recovery reads the same site/project, task and campaign; it does not stage
   inputs again. An unknown submit reply retains the hint and its deadline.
   A batched read via `status_many(assignments)` joins by token regardless of
   returned order. Live, requeued, anomalous, incomplete, or absent records
   retain ownership. A terminal observation requires the expected element count,
   complete accounting, zero live elements and a final job cost. Reconcile the
   verified member returns before assigning unfinished work elsewhere.
5. To score at the folding site, supply `score_commands` to the script renderer.
   Each element has its own argv for the installed scientific consumer, which
   reads native arrays and writes compact export files. Supply one distinct
   `returns` directory per element, the absolute `remote_kit` and `site`.
   The batch shell runs the cluster's `shk` after successful scoring to write
   SHA256SUMS for the selected export. Use the resolved cluster executable
   and keep it available through queued jobs and requeues.
   For a registered checkpoint use the consumer scorer's publish flag or
   `protrelay.execution.checkpoints.checkpoint_return(envelope, config,
   derived=member_scores)` to attach the
   compact score artifacts to the worker envelope. The worker publishes an
   initial snapshot and refreshes it after each result. A site scorer publishes
   the final evaluated snapshot. A pointer switch exposes a complete SHA256SUMS
   and envelope together, even after an interruption. Snapshot directories
   share immutable objects via hard links and live under the attempt's return
   root until its receiving evidence is settled.
   Raw model files stay in their registered location. The site's `collect`
   callback fetches each element's snapshot, verifies ownership, rebinds each
   artifact to its pulled object and admits partial terminal returns. It reads each
   `return.json` once, checks those bytes against the digest the transfer verified
   and refuses a document that is malformed, repeats a member or names an artifact
   outside the payload with `ValueError`. Supply a
   specialized collector to `Coordinator.advance` for other formats; use
   `KitClient.pull(remote, local, validator=...)` for an explicit pull. A fresh pull
   validates against the remote SHA256SUMS and records a local file-digest
   index. On repeated pulls ProtRelay rehashes local bytes, including when Kit
   returns an existing transfer receipt. Import the verified compact records
   with their attempt/member and scientific protocol identities.

A failed or interrupted transfer may leave partial staging data. Do not submit a
worker until its input transfer succeeds. Kit owns remote transport timeouts,
staging and atomic output transfer. Its optional `--executor local` refers to
Slurm commands already inside the cluster. The workstation worker launches
directly through ProtRelay.

See the [Kit command contract](https://github.com/FridrichMethod/sherlock-kit/blob/main/docs/cli.md),
[placement guide](https://github.com/FridrichMethod/sherlock-kit/blob/main/docs/campaign-throughput.md)
and [site configuration](https://github.com/FridrichMethod/sherlock-kit/blob/main/docs/install.md).

## Container deployment

A runtime profile can deploy labels as Apptainer images. Three sections next to `bindings`
describe the deployment; they are all present or all absent, and a profile without them
binds each label's installation directly, as [runtime bindings](environments.md) describe.
The [portable example](../examples/containers/profile.json) deploys one label:

```json
{
  "schema_version": 1,
  "bindings": {
    "opendde": {
      "kind": "conda",
      "prefix": "/opt/protrelay/opendde/env/prefix",
      "entrypoint": "python",
      "assets": {
        "checkpoint": {
          "path": "/assets/opendde/opendde_v2.pt",
          "sha256": "4444444444444444444444444444444444444444444444444444444444444444",
          "size": 1
        },
        "ccd_components_file": {
          "path": "/assets/opendde/components.cif",
          "sha256": "5555555555555555555555555555555555555555555555555555555555555555",
          "size": 1
        },
        "ccd_components_rdkit_mol_file": {
          "path": "/assets/opendde/components.cif.rdkit_mol.pkl",
          "sha256": "6666666666666666666666666666666666666666666666666666666666666666",
          "size": 1
        }
      }
    }
  },
  "site_runtime": {
    "apptainer": "/usr/bin/apptainer",
    "sources": ["/path/to/protrelay-runtime"],
    "node_cache": "$TMPDIR/protrelay-objects",
    "job_dir": "$TMPDIR/protrelay-job",
    "binds": [],
    "pass_env": [],
    "project": "/path/to/consuming-repository"
  },
  "controller": {
    "path": "controller/protrelay-controller",
    "sha256": "1111111111111111111111111111111111111111111111111111111111111111",
    "size": 1
  },
  "containers": {
    "opendde": {
      "image": {
        "path": "images/opendde",
        "sha256": "2222222222222222222222222222222222222222222222222222222222222222",
        "size": 1
      },
      "bundles": [
        {
          "path": "bundles/opendde-weights",
          "sha256": "3333333333333333333333333333333333333333333333333333333333333333",
          "size": 1,
          "guest": "/assets/opendde"
        }
      ],
      "kernels": {},
      "gpu": true,
      "compute_capabilities": ["7.0", "8.0", "8.6", "8.9", "9.0"]
    }
  }
}
```

Every deployed object is a `{path, sha256, size}` record: `path` is relative to a source
root (segments of `[A-Za-z0-9._+-]` that start with a letter or digit), `sha256` is 64
lowercase hexadecimal characters and `size` is a positive byte count. `Deployment.load(path)`
in `protrelay.runtime.deployment` validates the sections and returns `None` for a profile
without them. Every refusal is a `ValueError` that names the key path; unknown keys are
refused at every level. A binding's `assets` are `{path, sha256, size}` records too, but
their `path` is the absolute path that the native process reads, here inside the bundle
mounted at `/assets/opendde` ([runtime bindings](environments.md)).

### Lifecycle

A deployment takes these steps in order; the linked sections hold the details.

1. Resolution freeze: freeze each label's environment at a registered revision for the CUDA
   release its devices need ([freeze a resolution](../examples/resolutions/README.md#freeze-a-resolution)).
2. Tool image: the script of `protrelay container build-script` builds the image of a label
   from the base image and the resolution and prints its record ([build a tool image](installation.md#build-a-tool-image)).
3. Bundle: the script of `protrelay container bundle-script` checks the files that the
   bindings' asset records place under `/assets/<dir>`, packs the source directory laid out
   as that guest and prints its record ([build a bundle](installation.md#build-a-bundle)).
4. Controller: the script of `protrelay container controller-script` builds the consuming
   repository's environment, with the repository itself as an editable install that points
   at `/project`, at a committed `HEAD` from the input paths of the profile's
   `controller.inputs` and prints its record ([build a controller](installation.md#build-a-controller)).
5. Profile: commit the printed records, without their `receipt_sha256`, as the `image`,
   `bundles` and `controller` of the profile ([profile sections](#profile-sections)).
6. Launchers: `protrelay container launchers` writes the entries of each label, and
   `protrelay container mirror` the scripts of an optional campaign mirror ([commands](#commands)).
7. Preflight: `protrelay preflight SHARD --binding FILE` checks each shard against the binding
   that `load_binding` derives from the profile ([preflight](execution.md#preflight)).
8. Acceptance: the real runs that the [acceptance rules](#acceptance-rules) name for the
   changes since the last accepted deployment.
9. Object retirement: once those runs pass, delete the stored objects and receipts that no
   committed profile names and no attempt still to be resumed is bound to, since a worker runs
   a shard only under the objects its binding states ([container identity](environments.md#container-identity-in-bindings)).

#### Acceptance rules

An acceptance run proves that the deployed environment runs on the GPU models that jobs may
be scheduled on: under its launcher, a label starts and completes a forward there. The run is
judged on execution alone: [preflight](execution.md#preflight) and the worker exit 0, the
worker ran under the objects its binding states, `kernel-selection.json` records the route
and dtype that the device's compute capability admits, and the logs name no load or kernel
error. An acceptance run asserts nothing about the content of an input or an output. That
correctness belongs to `tests/`: a behavior worth asserting gets a test there, and a content
defect that a real run exposes is fixed with a test, not judged by another run.

A real run is needed only for a change to what executes inside a job, and then only the
runs its row names:

| Change | Real runs |
| --- | --- |
| Adapter, worker or readback code | That label, once per [kernel route](environments.md#kernel-routes-by-compute-capability) the change affects. |
| Kernel, dtype or route selection | The affected label on each affected compute capability. |
| Launcher, or runtime code that runs inside jobs | One smoke run of one label. |
| Tool image, resolution or bundle | That label on each affected compute capability. |

Every other change, such as other code, a new ProtRelay pin or a new controller digest,
needs the unit tests and `make check`, a controller rebuilt when its inputs change, and the
deployment; it needs no real run. The full matrix of labels by kernel routes is never the
default.

### Profile sections

`site_runtime` states how a launcher on the site finds its tools and objects.

| Key | Meaning |
| --- | --- |
| `apptainer` | Absolute path of the Apptainer executable, without `..`. |
| `sources` | Non-empty list of source roots, searched in order for `ROOT/PATH`. |
| `node_cache` | Directory on the node that caches verified objects by digest. |
| `job_dir` | Directory of one job; its `cache/` becomes `/cache` in the container. |
| `binds` | Absolute host paths bound at the same path in the container. |
| `pass_env` | Names of host variables passed into the container; a trailing `*` matches a prefix. Names starting with `PROTRELAY_CONTAINER_`, `APPTAINER` or `SINGULARITY` are refused. |
| `project` | Optional. The host directory that holds the consuming repository's tree; the launcher binds it read-only at `/project`. |

`sources`, `node_cache`, `job_dir` and `project` are site expressions: a path that starts with `/` or a
variable and holds only `[A-Za-z0-9_./-]` and variables (`$NAME` or `${NAME}`), with no `..`
segment. The variables expand when the launcher runs. An expression expands to the empty
string when a variable it names is unset or empty, so `$TMPDIR/protrelay-job` cannot
become `/protrelay-job` outside an allocation.

`controller` is the object record of the controller mounted at `/ctl`, with an optional
`inputs` object that records what it was built from: each input path of the consuming
repository and its git object id. `protrelay container controller-script` builds from the
paths, which must include `pyproject.toml`, `uv.lock` and `.python-version`, and prints the
record with its `receipt_sha256`. The controller holds the repository as an editable install
that reads its source at `/project`, so the source directories are not inputs and a source
change needs no build ([build a controller](installation.md#build-a-controller)).

`containers` maps a label to its container. A label matches `[A-Za-z0-9][A-Za-z0-9._-]*`
and must be a key of `bindings`; that binding must not be `kind: sif`.

| Key | Meaning |
| --- | --- |
| `image` | Object record of the tool image. |
| `bundles` | Object records with a `guest`: a read-only image mounted at that absolute, normalized path. A guest is not `/`, not `/ctl`, `/cache`, `/tmp` or `/project` or under them, unique within the container and not under another guest. `protrelay container bundle-script` builds a bundle and prints its record with its `receipt_sha256` ([build a bundle](installation.md#build-a-bundle)). |
| `kernels` | Kernel seed records keyed by GPU model token: the GPU name with every character outside `[A-Za-z0-9._-]` replaced by `_`, such as `NVIDIA_A100-SXM4-80GB`. |
| `gpu` | `true` to run with `--nv` and apply kernel seeds. |
| `compute_capabilities` | Unique, ascending compute capabilities such as `8.0`; non-empty when `gpu` is true. |

### Commands

Each command prints one JSON object on success. A refused profile, label, path or value
(a `ValueError` or `OSError`) prints `protrelay: <message>` and exits 2, as does a profile
without the deployment sections (`no container deployment`) given to a command that reads
them; `controller-script` reads only `controller.inputs`, `bundle-script` only the bindings,
and `build-script` and `receipt` read no profile.

```sh
protrelay container launchers PROFILE LABEL --output DIR [--mirror DIR]
protrelay container mirror PROFILE LABEL [LABEL ...] --mirror DIR --output DIR
protrelay container kernel-seed CACHE --output FILE [--label L] [--image-sha256 HEX] [--gpu-model M] [--include PATH ...]
protrelay container controller-script PROFILE REPO --base FILE --base-sha256 HEX --store DIR --work DIR --output FILE [--apptainer PATH] [--mksquashfs PATH]
protrelay container bundle-script PROFILE LABEL [LABEL ...] --source DIR --set NAME --store DIR --work DIR --output FILE [--mksquashfs PATH] [--unsquashfs PATH]
```

- `launchers` writes `DIR/protrelay` and `DIR/python` with mode 0755 and prints
  `{"label", "launchers": {"protrelay", "python"}}` with their absolute paths. The entries
  run `/ctl/venv/bin/python -m protrelay` and `/ctl/venv/bin/python` inside the image.
  `--mirror` names an absolute campaign mirror that becomes the first source root.
- `mirror` writes `DIR/fill.sh` and `DIR/remove.sh` with mode 0755 for the named labels and
  prints `{"fill", "remove", "objects", "bytes"}`: the script paths, the number of distinct
  objects and their total size.
- `kernel-seed` exports a kernel seed archive from a job cache (its format is under
  [kernel seeds](environments.md#kernel-seeds)) and prints `{"path", "sha256",
  "size", "gpu_model"}`. Inside a launcher `--label`, `--image-sha256` and `--gpu-model`
  default to `PROTRELAY_CONTAINER_LABEL`, `PROTRELAY_CONTAINER_IMAGE` and
  `PROTRELAY_CONTAINER_GPU_MODEL`. A value that is neither given nor set, or an empty GPU
  model, is a usage error. `--include` lists paths relative to the cache (default `home`).
- `controller-script` writes the bash script that builds the controller of the clean git
  checkout `REPO` at its `HEAD` from the input paths of the profile's `controller.inputs`,
  with mode 0755, and prints `{"name", "id", "script"}`. The script prints one JSON line,
  `{"path", "sha256", "size", "inputs", "receipt_sha256"}`; without `receipt_sha256` it is
  the profile's `controller` record ([build a controller](installation.md#build-a-controller)).
- `bundle-script` writes the bash script that builds the bundle `/assets/<dir>` of labels
  that share the image directory `<dir>` from the source directory `--source`, with mode
  0755, and prints `{"labels", "directory", "script"}`. A name that is not a ProtRelay label
  is another binding of the same tool. The roles it checks are the asset records of the
  named bindings under `/assets/<dir>`. The script prints one JSON line,
  `{"path", "sha256", "size", "guest", "receipt_sha256"}`; without `receipt_sha256` it is
  one record of a label's `bundles` ([build a bundle](installation.md#build-a-bundle)).
- `build-script` writes the bash script that builds the tool image of one label from a frozen
  resolution and prints `{"label", "script"}`; the script prints the image record with its
  `receipt_sha256`, and `receipt` writes the receipt inside that build and prints it
  ([build a tool image](installation.md#build-a-tool-image)).

In Python, `write_launchers`, `render_mirror_fill` and `render_mirror_remove` in
`protrelay.runtime.launcher`, `export_seed` in `protrelay.runtime.seeds`,
`render_controller_script` in `protrelay.runtime.controller` and `render_bundle_script` in
`protrelay.runtime.bundle` do the same.

### Launcher

A launcher is a bash script: `#!/bin/bash`, `set -euo pipefail`, assignments that carry one
label's deployment, then a static body. On the host it needs only bash, coreutils, `flock`,
`sha256sum`, `tar`, `df` and Apptainer; it never runs Python there. It takes these steps:

1. Expand `job_dir` and `node_cache`. Either one empty or not absolute exits 78:
   `protrelay launcher: requires an allocation (<name> expands to '<value>')`. Then expand
   `project` when the profile names one and normalize it: runs of `/` become one, and `.`
   segments and trailing slashes are dropped. A value that is empty, not absolute or not a
   directory, or the root `/`, exits 78 before any object is fetched: `protrelay launcher:
   site_runtime.project expands to '<value>', which is not an absolute directory`.
2. Obtain the image, the controller and every bundle. An object already in the node cache
   at `NODE_CACHE/<sha256>` with the right size is used. Otherwise the launcher holds a
   `flock` on `NODE_CACHE/<sha256>.lock`, checks again and tries each source root that holds
   `ROOT/PATH` in order. With at least the object size plus 1 GiB free in the node cache it
   copies the object to a `.partial.<pid>` file, compares its sha256 and renames it into the
   cache; a wrong digest discards the copy and moves to the next root. With less space it
   verifies the source file in place and uses it directly. Partial files are never used,
   and those older than one day are deleted before a copy. An object that no root yields
   verified exits 66: `protrelay launcher: cannot obtain <PATH> (<SHA>)`.
3. Create `JOB_DIR/cache/home` and `JOB_DIR/cache/tmp`.
4. For a container with `gpu`, read the GPU model token of the first GPU from
   `nvidia-smi` (empty when it is missing or fails). When `kernels` has that token and the
   marker `JOB_DIR/cache/.seed-<sha256>` is absent, fetch the seed, unpack it into
   `JOB_DIR/cache` with `--no-same-owner` and create the marker. A seed that cannot be
   obtained is skipped.
5. Pass values only through `APPTAINERENV_` variables: every host variable that matches
   `pass_env`, `TMPDIR=/cache/tmp`, `XDG_CACHE_HOME=/cache/home/.cache` and the identity
   `PROTRELAY_CONTAINER_LABEL`, `_IMAGE`, `_CONTROLLER`, `_BUNDLES` (`guest=sha256` joined
   by `,` in ascending guest order), `_SEED` (the applied seed's sha256 or empty),
   `_GPU_MODEL`, `_NODE` (the kernel host name) and `_PROJECT` (the normalized host path of
   the project directory, or empty when the profile names none).
   Inherited `APPTAINERENV_` and `SINGULARITYENV_` variables are dropped.
6. `exec` `apptainer exec --containall --cleanenv`, with `--nv` for a GPU container, the home
   `JOB_DIR/cache/home` at `/cache/home`, every bundle read-only at its guest, the controller
   read-only at `/ctl`, the project directory read-only at `/project` when the profile names
   one, `JOB_DIR/cache` at `/cache`, `JOB_DIR/cache/tmp` at `/tmp` and every `binds` entry
   at its own path. The working directory is the same path below `/project` when the
   current one is the project directory or below it, compared by whole path components;
   otherwise the current one when it lies under a `binds` entry; otherwise `/cache/home`. A
   project directory under a `binds` entry is read-only at `/project` and stays writable at
   its own host path. The launcher's arguments follow the entry. A bind path that holds `,`
   or `:` exits 78, because Apptainer splits bind values at those characters.

Exit codes: 78 configuration (no allocation, a `project` that is not an absolute directory,
a bind path that holds `,` or `:`), 66 an object cannot be obtained; otherwise the entry's own
status. The worker compares the identity variables with the `source.container` its binding
states before any member starts. It refuses the shard when the image, the controller or the
bundles differ, or when only one of the two states an identity; otherwise it records the
observed identity as `execution["container"]` of every member result.
That record also holds `project`: the host path of the project directory that the launcher
reports as `PROTRELAY_CONTAINER_PROJECT`, or null when it reports none. The project is no
part of the identity a binding states and its content is mutable, so a consuming repository
that needs the commit of a run records it itself.

### Campaign mirror

A mirror holds copies of the objects a set of labels needs, at their paths relative to a
source root: the controller and, per label, its image, its bundles and every kernel seed,
each once. Launchers rendered with `--mirror DIR` read it before the site sources.

`fill.sh` creates the marker `DIR/.protrelay-mirror` first. It keeps an object whose mirror
copy has the right size and digest; otherwise it copies the object from the first source
root that holds it to `DIR/PATH.partial`, verifies size and digest and renames it over
`DIR/PATH`. An object that no source yields verified, a marker that is not a regular file
and a symbolic link between the mirror and an object exit 66 with a `protrelay mirror:`
message naming the object. Running it again copies only what is missing or wrong.

`remove.sh` refuses with exit 78, removing nothing, unless `DIR/.protrelay-mirror` is a
regular file. It removes exactly the listed paths and their `.partial` files, then the
marker, then the directories this leaves empty; it never deletes a path it does not list.
The mirror directories must not be writable by untrusted users: the scripts guard against
links and files already present, not against a concurrent writer.

### Workers in containers

With launchers written to an absolute site directory `DIR`, run
`DIR/protrelay worker SHARD` from a batch script. For optional
[Kit dispatch](#kit-dispatch-recovery-and-return), call `render_worker_script` with
`worker` set to `DIR/protrelay` and start each entry of `score_commands` with `DIR/python`.
When using `returns`, set `remote_kit` to the cluster executable outside the container.
The runtime bindings that the worker manifests carry come
from `load_binding` on the same profile, so each states the container identity its launcher
reports. When `site_runtime.project` names a project directory, code of the consuming
repository runs through `DIR/python`, as a module (`DIR/python -m <package> ...`) or as a
script under `/project`; updating that directory changes what later imports read.
