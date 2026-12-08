# Install the CPU package and optional native tools

Build the CPU wheel with `make wheel`. In the consuming project's Python
3.11+ environment, install that artifact by its full filename.

```sh
python -m pip install /path/to/protrelay-0.2.0-py3-none-any.whl
```

For a deployment pinned to published source, install the exact Git commit.
The installed `direct_url.json` records the resolved revision. For development,
`make check` builds and installs a wheel in an isolated test environment.
Test a specific artifact with `make WHEEL=/absolute/path/to/FILENAME.whl check`.
CPU installation includes adapter code,
native drivers and small input resources. Supply upstream sources, model weights,
databases, frozen environment resolutions and any required license separately.

`protrelay install TOOL` prints the adapter's native installation instructions, its
`lock`, the registered source `revisions` (id, source sha and adapter API level) and
`resolution_backend`, the backend a frozen resolution of the tool records (null for a
tool without a resolution build), as described in
[native revisions](revisions.md#provisioning). Existing local installations
or Apptainer images can be bound directly as described in [environments](environments.md).
Record actual source, assets, dtype, device and runtime provenance for each run.

## Build a locked Conda environment

For a tool whose `resolution_backend` is not null, such as RFD4, an operator can
build a hash-locked Conda environment from an existing, clean upstream checkout and a
frozen resolution: `resolution.json`, `requirements.txt` and `conda-explicit.txt`
resolved for exactly that checkout. A tool installs with `--apply` once its backend is
registered in `protrelay.provision.BACKENDS`; the registered tools are those with
resolutions in the standard set. The wheel ships no resolution. The repository keeps
a standard set under [examples/resolutions](../examples/resolutions/), one directory per
tool, registered revision id and label (`<tool>/<id>/<label>/`, where the label is the
resolution's `profile`). In the standard set the label names the CUDA release of the pinned
GPU wheels: `cuda12`, `cuda13`, or the minor release where a tool has a second CUDA 12
resolution (`cuda12.8`, `cuda12.9`). Choose one that the host's driver supports and whose
PyTorch or JAX build has device code for the GPU. For BoltzGen and ESMFold2, `cuda12` serves
compute capability 9.0 and below, and `cuda12.8` serves 7.5 to 12.0 but not 7.0. OpenDDE
divides the devices in the same way between `cuda12` and `cuda12.9`
([OpenDDE installation](../src/protrelay/tools/fold/opendde/INSTALL.md#cuda-12)). A
resolution from elsewhere is checked the same way.

The backend states the kind of project the checkout is, and the resolution's
`project_file` must name the same file:

| Project | `project_file` | Identified by | Installed |
| --- | --- | --- | --- |
| `pyproject.toml` | `"pyproject.toml"`, or absent | its sha256 as `pyproject_sha256` | the locked requirements and the editable checkout |
| `setup.py` | `"setup.py"` | its sha256 as `pyproject_sha256` | the locked requirements and the editable checkout |
| none | `null` | `pyproject_sha256` null | the locked requirements only; the policy names no extra |

`--conda EXECUTABLE` names the program that creates the prefix from
`conda-explicit.txt`, such as `micromamba`; the default is `conda`.

A vendor dependency that has no hashed wheel is a Git source. `resolution.json` lists them
under `git_sources`, ordered by `name`; absent means none:

```json
"git_sources": [
  {"name": "<distribution name>", "url": "https://<host>/<repository>.git", "sha": "<40 hex commit>"}
]
```

Each `(url, sha)` must be one of the `transitive_sources` that the selected revision
registers ([native revisions](revisions.md#lock-file)); `name` is the distribution name, which need not
equal the label the registry gives the source. The `url` starts with `https://`, the `name`
is a package name as in `requirements.txt`, and no Git source may share its name with a
locked package. `requirements.txt` stays hash-only. The install runs in this order:

1. the hashed requirements of `requirements.txt`;
2. each Git source, as `uv pip install --python <prefix>/bin/python --no-deps --constraint
   requirements.txt "<name> @ git+<url>@<sha>"`, which needs network access to its host;
3. the editable checkout, offline, for a checkout with a project file.

After the install, the `direct_url.json` of each Git source must record `vcs_info.commit_id`
equal to its `sha`; any other commit refuses the prefix before `installed.json` is written.

A resolution may reproduce an environment that differs from the upstream metadata, such as
a checkout whose project file pins another PyTorch than the validated one. Its
`policy` then holds `overrides`, the replaced requirements as `NAME==VERSION`, each a locked
package at its locked version; absent means none:

```json
"overrides": ["torch==2.9.0", "triton==3.5.0"]
```

The editable install receives them as `uv pip install --override`; the hashed install does
not, so the locked distributions must agree with one another. The final `uv pip check` then
accepts only version conflicts on the overridden packages, besides the exclusions below,
and `installed.json` lists them as `metadata_conflicts`, each with `package`, `requires`
and `installed`; without overrides or exclusions the check must pass
([freezing with overrides](../examples/resolutions/README.md#overrides)).

A resolution may also leave out a distribution that a locked package declares, such as a
wheel for another CUDA major version. Its `policy.excluded_requirements` names them:

```json
"excluded_requirements": ["cuequivariance-ops-cu13", "cuda-python"]
```

A name must be neither a locked package nor a Git source. The hashed and editable installs
receive each as the override `NAME ; sys_platform == "never"`, so it is neither resolved nor
installed. `uv pip check` may then report it as a missing dependency, which
`metadata_conflicts` lists with `installed` null, and `installed.json` records the names as
`excluded_requirements`. A prefix that holds an excluded distribution is refused.

`policy.requires_prebuild` (`true`) declares that the locked packages do not make a complete
environment: a [prebuild file](#prebuild-files) must run after the installation. `protrelay
install` does not run it; `protrelay container build-script` refuses such a resolution
without `--prebuild`.

A destination is dedicated to one source checkout and one resolution. This operation
invokes Conda and uv and may download large dependencies. Run it only during explicit
deployment. Pass a resolution directory, for example from a ProtRelay checkout:

```sh
protrelay install rfd4 \
  --resolution /path/to/protrelay/examples/resolutions/rfd4/<id>/cuda13 \
  --source /deploy/RFD4-Proteina --destination /deploy/envs/rfd4 --apply
```

or the raw URL of its `resolution.json` at a stated ProtRelay commit, together with the
sha256 of that file:

```sh
protrelay install rfd4 \
  --resolution https://raw.githubusercontent.com/FridrichMethod/protrelay/<commit>/examples/resolutions/rfd4/<id>/cuda13/resolution.json \
  --resolution-sha256 <sha256> \
  --source /deploy/RFD4-Proteina --destination /deploy/envs/rfd4 --apply
```

`<id>` is the registered revision id of the checkout's HEAD, which `protrelay install
rfd4` lists. `<sha256>` is the `sha256sum` of that `resolution.json`; a URL requires it,
and `requirements.txt` and `conda-explicit.txt` are fetched from the same base URL only
after it matches.

`--apply` selects the registered revision whose source sha equals the checkout's HEAD,
requires the adapter to serve its `adapter_api`, and refuses a HEAD that no revision
registers or a resolution resolved for another checkout (its `source_sha`, `source_tree`
and `pyproject_sha256`, the sha256 of the project file, must equal the checkout's). The
resolution's `profile` is a free label. The source, revision and resolution checks run
before anything is written at the destination; the complete rules and exit statuses are in
[native revisions](revisions.md#provisioning). The destination then holds:

| Path | Content |
| --- | --- |
| `installation.json` | `source` (the resolved checkout path), `resolution` (the sha256 of `resolution.json`) and `profile` (its label). A later run into the same destination must match it. |
| `resolution/` | Copies of `resolution.json`, `requirements.txt` and `conda-explicit.txt`, from which the prefix is built. A resumed run verifies them and never replaces them. |
| `prefix/` | The Conda prefix from `resolution/conda-explicit.txt`, with the packages of `resolution/requirements.txt`, the resolution's Git sources and, for a checkout with a project file, the editable checkout installed by its own `uv`. |
| `installed.json` | The interpreter, installed distributions, isolated import origin (null for a backend without a module) and checkout identity of the prefix; for a resolution with overrides or exclusions, also the accepted `metadata_conflicts`, and for exclusions the `excluded_requirements`. |
| `requirements.resolved.txt` | The `uv pip freeze` of the prefix. |
| `binding.json` | The binding the command prints. |

A lock file `<destination>.install.lock` beside the destination serializes concurrent
runs. A run into an existing destination of the same checkout and resolution resumes it.

The returned binding is of kind `conda` and names the interpreter prefix and entry
point; its `source` names the checkout, the revision and the resolution (`profile` and
`sha256`). Complete its native and asset fields from the chosen adapter's guide. Keep
the source checkout at its declared path for the editable upstream installation and the
drivers that run from it.
Installing or updating the CPU wheel and running an ordinary worker do not run this
recipe.

## Build a tool image

A tool image is an Apptainer image that holds one tool at `/opt/protrelay/<dir>`, the
layout of [container images](environments.md#container-images). `<dir>` is the name of the
label's adapter package with `_` written `-`, so the labels of one family share a directory:
`esmfold2-fast` and `esmfold2-full` use `esmfold2`, and `esm3dg` and `saprotdg` use
`absolute-stability`. A tool image is built for a label that installs with `--apply`, from a
base image and a frozen resolution.

### Base image

[examples/containers/base/Dockerfile](../examples/containers/base/Dockerfile) defines the
base image: an upstream CUDA development image (the argument `BASE`, by default
`nvidia/cuda:12.9.2-devel-ubuntu24.04`; pass the Ubuntu 22.04 tag for that variant), the
build tools `git`, `curl`, `build-essential`, `cmake`, `ninja-build` and `squashfs-tools`,
runtime libraries that wheels in tool environments link against, and `uv` and
`micromamba` in `/usr/local/bin` at stated versions, each verified against its stated
SHA-256. It sets no Python or Conda environment variable, and it creates `/opt/protrelay`
and `/build` as empty directories. Build it where Docker or Podman runs and convert it to
a file that Apptainer expands, such as a SIF; the build script takes that file and its
sha256.

### Build script

```sh
protrelay container build-script rfd4 \
  --resolution /path/to/protrelay/examples/resolutions/rfd4/<id>/cuda12 \
  --resolution-sha256 <sha256 of resolution.json> \
  --base /images/base.sif --base-sha256 <sha256 of base.sif> \
  --protrelay-wheel /path/to/protrelay-<version>-py3-none-any.whl \
  --store /store --work /scratch/build-rfd4 --output build-rfd4.sh \
  [--prebuild prebuild.sh] [--apptainer PATH] [--mksquashfs PATH]
```

The command stages and validates the resolution, selects the registered revision it was
resolved for and writes an executable bash script. `--resolution` is a resolution
directory or the http(s) URL of its `resolution.json`, as for `protrelay install`. A
resolution whose `policy.requires_prebuild` is true is refused without `--prebuild`. The
base image, wheel, store, work directory and prebuild file are paths on the host that
runs the script; the work directory must not contain `,` or `:`. Run the script inside
one allocation that reaches the network. Every write goes under the work directory until
the image and its receipt are copied into the store; the work directory must hold no
`sandbox`, `build` or `gate` from an earlier run, and the script leaves them for the
operator to delete. The script:

1. verifies the base image against its sha256 and expands it with `apptainer build
   --sandbox` into `WORK/sandbox`, then records the paths under `/root`, `/home` and
   `/tmp` of the sandbox;
2. creates a build environment outside the image: `WORK/build` is bound at `/build`,
   receives copies of the wheel, a local resolution and the prebuild file, and holds
   `/build/venv`, a Python 3.12 environment that `uv` creates and installs the wheel
   into (one minor version, so that the wheels of ProtRelay's dependencies exist for it);
3. clones the revision's `source.url` into `/opt/protrelay/<dir>/src`, checks out its
   `source.sha` and adds the checkout to the system Git `safe.directory`;
4. installs the tool with `/build/venv/bin/protrelay install LABEL ... --source
   /opt/protrelay/<dir>/src --destination /opt/protrelay/<dir>/env --conda micromamba
   --apply`;
5. runs the prebuild file, when given, with bash and the prefix's `bin` first on `PATH`;
6. runs the gates;
7. writes the receipt with `protrelay container receipt`;
8. packs the sandbox with `mksquashfs ... -noappend -all-root -processors "$(nproc)"`
   (the processors of the allocation, not of the node) and `apptainer sif new` and
   `apptainer sif add` (the script never asks `apptainer build` for a SIF), runs the
   prefix python from the SIF, and copies the SIF to
   `STORE/images/<dir>/<dir>-<revision id>-<profile>-<sha12>.sif` and the receipt beside
   it as `<dir>-<revision id>-<profile>-<sha12>.receipt.json`, each through a `.partial`
   name and verified. `<sha12>` is the first twelve hex digits of the SIF's sha256.

Steps 2 to 5 and 7 run `apptainer exec` with `--no-home`, `--cleanenv`, `--bind
WORK/build:/build` and `--pwd /build`; `--home /build/home` sets `HOME` (Apptainer refuses
it through `--env`) and `--env` sets `XDG_CACHE_HOME`, `UV_CACHE_DIR`,
`MAMBA_ROOT_PREFIX` and `TMPDIR` under `/build`, so downloads, caches and temporary files
stay out of the image. Steps 3 to 5 and 7 add `--writable`.

stdout carries one JSON line, `{"path", "sha256", "size", "receipt_sha256"}`, with `path`
relative to the store. Its `path`, `sha256` and `size` are the object record of the image for
a profile's `containers`, which takes no other key; `receipt_sha256` is the digest of the
receipt.

A tool image build holds 40 to 49 GiB of resident memory at its peak. Request about 64 GB
of memory for the allocation that runs a tool image build.

### Prebuild files

Some adapters package a prebuild file for their tool image. Pass it to `--prebuild`; an
installed distribution holds it at `importlib.resources.files(PACKAGE) / "prebuild.sh"`, and
the wheel holds it at the member path below. Each needs no GPU and stops the build when it
fails.

| Image | Wheel member | Effect |
| --- | --- | --- |
| OpenDDE, `cuda12` (required) | `protrelay/tools/fold/opendde/prebuild.sh` | Compiles OpenDDE-Kernel's CUDA core for compute capability 8.0 and 9.0 and its `sm80` member, device code only, installs them into the `opendde_kernel` package and loads them back ([OpenDDE installation](../src/protrelay/tools/fold/opendde/INSTALL.md)). |
| PXDesign | `protrelay/tools/design/pxdesign/prebuild.sh` | Compiles the Protenix fork's fused LayerNorm extension with device code for `sm_70`, `sm_80`, `sm_86` and `sm_90`; fails on a missing architecture, on any PTX or on an installed extension that does not load with the functions the fork calls; writes the record that `native.pxdesign_layernorm_binding` names ([PXDesign installation](../src/protrelay/tools/design/pxdesign/install.md)). |
| BindCraft2 | `protrelay/tools/design/bindcraft2/prebuild.sh` | A check: the cuEquivariance Triton kernels of a triangle update compile to device code for compute capability 8.0, 8.6, 8.9 and 9.0 ([BindCraft2 installation](../src/protrelay/tools/design/bindcraft2/install.md)). |
| BoltzGen and ESMFold2, `cuda12` | `protrelay/tools/design/boltzgen/prebuild.sh` | A check: PyTorch, cuBLAS, cuBLASLt, the cuDNN operators and cuSOLVER carry device code for compute capability 7.0, 8.0, 8.6, 8.9 and 9.0, and the NVRTC library that PyTorch loads compiles device code for each. A `cuda12.8` image does not pass it. |

### Gates

Each gate stops the script with a `protrelay image build:` message and status 1 before
anything is packed:

- after the install and the prebuild file, and again after the receipt, `/root`, `/home`
  and `/tmp` of the sandbox hold no path that was absent after step 1; the message names
  the paths;
- the image environment sets no `PYTHONPATH`, `PYTHONHOME` or `CONDA_*` and no
  `LD_LIBRARY_PATH` entry under `/opt/protrelay`;
- `git status --porcelain --untracked-files=no` of the checkout is empty;
- with the sandbox read-only, the prefix python imports the backend's module (skipped for
  a backend without one);
- no file under `/opt/protrelay/<dir>` names the work directory.

The gates that run a command in the sandbox (the environment, the checkout's status and the
import) run it as the launcher runs a tool: `apptainer exec --containall --cleanenv --home
WORK/gate/home:/cache/home --env XDG_CACHE_HOME=/cache/home/.cache`. No host directory is
mounted, not even one that the site's Apptainer configuration binds into every container,
and a tool that writes a cache under its home when it is imported writes it under
`WORK/gate`.

### Receipt

```sh
protrelay container receipt LABEL --root /opt/protrelay/<dir> --base-sha256 HEX \
  --resolution-location TEXT --output /opt/protrelay/<dir>/receipt.json
```

runs inside the sandbox from the build environment. It reads `env/installation.json`,
`env/binding.json` and `env/installed.json` under the root, writes the receipt and prints
it. Its keys are listed under [image receipts](environments.md#image-receipts).

## Build a bundle

A bundle is the squashfs file that a container launcher mounts read-only at its guest,
`/assets/<dir>` ([container images](environments.md#container-images)): the model files of
the labels whose image directory is `<dir>`, with `SHA256SUMS` at its root. Lay the files
out in a source directory on the site exactly as the guest shows them, then render the
build script:

```sh
protrelay container bundle-script PROFILE esm3dg saprotdg \
  --source /site/assets/absolute-stability --set v1 \
  --store /store --work /scratch/build-bundles --output build-bundle.sh \
  [--mksquashfs PATH] [--unsquashfs PATH]
```

Each LABEL names a binding of `PROFILE`. The ProtRelay labels among them, at least one, must
share one directory, `<dir>` of [build a tool image](#build-a-tool-image); any other name is
another binding of the same tool, such as one that loads another checkpoint, and its records
are checked with theirs. The roles of the bundle are the asset records of these bindings
whose path lies under `/assets/<dir>`; a record elsewhere, such as a file of the tool image
under `/opt/protrelay`, belongs to no bundle. A name without a binding, a binding that does
not parse, a binding without such a record, two records that state one path with another
sha256 or size and a record at `/assets/<dir>/SHA256SUMS` are refused. `--set` names the set
of files; it matches `[A-Za-z0-9][A-Za-z0-9._+-]*`. The source, store and work directory are
paths on the host that runs the script, and the store and work directory lie outside the
source. The command does not read the source. It writes an executable bash script and prints
`{"labels", "directory", "script"}`.

Run the script inside one allocation on the host that holds the source; it needs bash,
coreutils, findutils (`find`, `xargs`), `cmp` and squashfs-tools 4.6 or later. It writes
`SOURCE/SHA256SUMS`; every other write goes under `WORK/<dir>-<set>` until the bundle and
its receipt are copied into the store. That directory must not exist from an earlier run, it
needs about twice the size of the source, and the script leaves the packed bundle and its
receipt there for the operator to delete. The script:

1. refuses a `mksquashfs` older than 4.6, whose `-version` it reads;
2. refuses a link whose target is absolute or does not resolve to a file inside the source,
   and checks the size and sha256 of every role file against its record;
3. lists the sha256 of every regular file and link under the source but `SHA256SUMS`, by
   relative path in `LC_ALL=C` order, in `sha256sum` format; it writes the listing to
   `SOURCE/SHA256SUMS`, and a `SHA256SUMS` already there must be the same listing;
4. packs the source by its resolved path, since `mksquashfs` packs a source that is a link
   as that link, with `mksquashfs SOURCE ... -noappend -no-progress -noD -all-root -no-xattrs
   -mkfs-time 0 -all-time 0 -action 'chmod(a+rX)@true' -processors "$(nproc)"`: data blocks
   uncompressed, every owner root, everything readable by all and every time zero, so the
   same files give the same bytes;
5. unpacks the bundle with `unsquashfs -no-progress -d WORK/<dir>-<set>/verify`, runs
   `sha256sum --check --strict` on its `SHA256SUMS` there, compares that file and the number
   of files and links with the listing and removes the unpacked tree;
6. writes the receipt;
7. copies the bundle to `STORE/assets/<dir>/<dir>-<set>-<sha12>.squashfs` and the receipt
   beside it as `<dir>-<set>-<sha12>.receipt.json`, each through a `.partial` name, verified
   and made read-only (mode 0444). `<sha12>` is the first twelve hex digits of the bundle's
   sha256. A stored file of the same name and digest is kept; one with another digest is
   refused before anything is copied.

Every refusal prints a `protrelay bundle build:` message and exits 1. stdout carries one
JSON line, `{"path", "sha256", "size", "guest", "receipt_sha256"}`, with `path` relative to
the store. Without `receipt_sha256` it is one record of the label's `bundles` in the
profile's `containers`. The receipt's keys are listed under
[bundle receipts](environments.md#bundle-receipts).

For the labels above, the command prints `{"labels": ["esm3dg", "saprotdg"], "directory":
"absolute-stability", "script": "<absolute path of build-bundle.sh>"}`. Run the script inside
an allocation:

```sh
bash build-bundle.sh > bundle.json
```

`bundle.json` holds `{"path": "assets/absolute-stability/absolute-stability-v1-<sha12>.squashfs",
"sha256": ..., "size": ..., "guest": "/assets/absolute-stability", "receipt_sha256": ...}`;
without `receipt_sha256` it is the bundle record of both `esm3dg` and `saprotdg`.

In Python, `render_bundle_script(profile, labels, directory=..., set_name=..., source=...,
store=..., work=...)` in `protrelay.runtime.bundle` returns the script and
`bundle_roles(profile, labels, directory)` the roles, `{label: {role: {"path", "sha256",
"size"}}}` with `path` relative to the guest.

## Build a controller

A controller is the squashfs file that a container launcher mounts read-only at `/ctl`
([container images](environments.md#container-images)): the Python environment of one
consuming repository, with the interpreter in `/ctl/python` and the environment in
`/ctl/venv`. The environment holds the repository's locked dependencies and the repository
itself as an editable install whose links point at `/project`, where a
[launcher](slurm.md#launcher) binds the project directory of the site. Render and run its
build script on the host that holds a clone of the repository:

```sh
protrelay container controller-script PROFILE REPO \
  --base /images/base.sif --base-sha256 <sha256 of base.sif> \
  --store /store --work /scratch/build-controller --output build-controller.sh \
  [--apptainer PATH] [--mksquashfs PATH]
```

The command reads the build from the profile and the repository and writes an executable
bash script. `REPO` must be the top level of a clean git checkout (`git status --porcelain`
prints nothing), since `git archive` run below it exports only that directory.
The build takes the full sha of its `HEAD` commit, the project name from `[project].name` of
`pyproject.toml` at that commit and the interpreter from its `.python-version`. The input
paths are the keys of the profile's `controller.inputs` (their values are not read): paths
relative to the repository root, written without `./`, a trailing `/` or `..`. Their git
object ids at the commit (`git rev-parse <commit>:<path>`) are the inputs, and the first
twelve hex digits of the sha256 of their `<path> <oid>` lines, each ended by a newline, in
sorted path order are the inputs id. The command reads nothing else of the profile, so the
first build of a deployment can start from a profile whose `controller` holds only
`inputs`; the record the build prints replaces it.

`controller.inputs` names `pyproject.toml`, `uv.lock` and `.python-version`, and every
other file that decides the interpreter, the resolved dependencies, the editable links or
the entry points, such as a `setup.py` that maps packages to directories. It names neither
source directories, which the editable install reads at `/project`, nor files whose text
the build only copies into the installed metadata, such as the readme and the license
files. The controller's name, `<name>-<id>`, is derived from these entries only: two builds
of one inputs id do the same and may differ in that copied text, and the store keeps the
first, refusing the second because it holds a controller of that name with another digest.
Keep the profile itself outside the input paths, since recording a build changes it.

A dependency that the repository keeps in an ordinary tracked directory of its tree and
declares as an editable path source, such as `{ path = "vendor/vend", editable = true }`, is
installed the same way, with its link under `/project`. One outside the tree fails the
build: the install of step 3 does not find its path in the base image, or the editable
check of step 6 refuses it. One inside a git submodule is not supported, because the export
of the commit holds no submodule content.

A profile without input paths or whose input paths lack `pyproject.toml`, `uv.lock` or
`.python-version`, a path the commit does not hold, a commit without `.python-version` and
a project name that is not a valid name are refused. The
repository, base image, store and work directory are paths on the host that runs the
script; the work directory must not contain `,` or `:`. The command prints `{"name", "id",
"script"}`.

Run the script inside one allocation that reaches the network. Every write goes under
`WORK/<name>-<id>` until the controller and its receipt are copied into the store; that
directory must not exist from an earlier run, and the script leaves it for the operator to
delete. The script:

1. verifies the base image against its sha256;
2. exports the tree of the commit with `git archive` into `WORK/<name>-<id>/build/src`;
3. runs `uv sync --frozen --no-dev --python <interpreter>` inside the base image, with
   `apptainer exec --containall --cleanenv`, the exported tree bound at `/project` as the
   working directory, a home and `/tmp` under the work directory and
   `WORK/<name>-<id>/ctl` bound at `/ctl`; uv installs a managed interpreter into
   `/ctl/python` and the environment into `/ctl/venv`, copies files out of its cache and
   compiles bytecode; the repository and every path source it declares editable become
   editable installs whose links point at `/project`;
4. refuses a file under `/ctl` that names the work directory;
5. packs `/ctl` with `mksquashfs ... -noappend -all-root -no-xattrs -processors "$(nproc)"`;
6. mounts the packed file read-only at `/ctl` in the base image, as a launcher runs an
   entry, and runs it twice. With nothing at `/project`,
   `/ctl/venv/bin/python -I -m protrelay --help` and `/ctl/venv/bin/shk --version` succeed.
   With the exported tree bound read-only at `/project`, the controller's python runs the
   editable check: every distribution installed editable (`dir_info.editable` in its
   `direct_url.json`) has the URL `file:///project` or one below it, and the repository's
   own distribution is among them (names compared in lowercase with runs of `-`, `_` and
   `.` written `-`). It then imports `protrelay` and the project's package (the name in
   lowercase with `-` and `.` written `_`), refuses a package whose file does not lie
   under `/project/` and writes the receipt;
7. copies the controller to `STORE/controllers/<name>/<name>-<id>.squashfs` and the receipt
   beside it as `<name>-<id>.receipt.json`, each through a `.partial` name, verified and
   made read-only (mode 0444). A stored file of the same name and digest is kept; one with
   another digest is refused before anything is copied.

Every refusal prints a `protrelay controller build:` message and exits 1. stdout carries one
JSON line, `{"path", "sha256", "size", "inputs", "receipt_sha256"}`, with `path` relative to
the store. Without `receipt_sha256` it is the profile's `controller` record. The receipt's
keys are listed under [controller receipts](environments.md#controller-receipts).

For example, a repository whose project is `consumer`, with its package under
`src/consumer` and its profile at `configs/profile.json`, renders and runs the build from
its root:

```sh
protrelay container controller-script configs/profile.json . \
  --base /images/base.sif --base-sha256 <sha256 of base.sif> \
  --store /store --work /scratch/build-controller --output /scratch/build-controller.sh
bash /scratch/build-controller.sh > /scratch/controller.json
```

The first command prints `{"name": "consumer", "id": "<inputs id>", "script":
"/scratch/build-controller.sh"}`; run the second inside an allocation. Without
`receipt_sha256`, the line in `controller.json` becomes the profile's `controller`:

```json
{
  "path": "controllers/consumer/consumer-<inputs id>.squashfs",
  "sha256": "<sha256 of the controller>",
  "size": 123456789,
  "inputs": {
    ".python-version": "<blob id>",
    "pyproject.toml": "<blob id>",
    "uv.lock": "<blob id>"
  }
}
```

In Python, `render_controller_script(profile, repo, base=..., base_sha256=..., store=...,
work=...)` in `protrelay.runtime.controller` returns the script. `controller_inputs(repo,
paths, commit)` returns the inputs and `inputs_id(inputs)` their id, so a consuming
repository's test can compare its profile's `controller.inputs` with
`controller_inputs(repo, inputs, "HEAD")`.
