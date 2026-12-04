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
resolution's `profile`). In the standard set the label names the CUDA major version of
the pinned GPU wheels (`cuda12`, `cuda13`); choose the one the host's driver supports. A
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
| `installed.json` | The interpreter, installed distributions, isolated import origin (null for a backend without a module) and checkout identity of the prefix. |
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
