# Native revisions

Every tool with a vendor source declares the source revision its adapter supports in
one place: the `revisions` list of the `lock.json` beside the adapter. The list holds the
current revision of the tool; upgrading a tool replaces it (see
[Upgrade a revision](#upgrade-a-revision)). A revision is
selected by the full 40-hex `source.sha` of the vendor checkout. The `id` is only a
label. Source shas, checkpoint digests, guarded file digests and registered model ids
live in the lock, not in Python; the remaining revision-bound literals are listed under
[Limits](#limits).

`colabfold` is a search service with no vendor source and has no registry. Its
`lock.json` records `implementation`, `protocol_reference`, `requires_python` and
`database_revision`, without `schema_version` or `revisions`.

## Lock file

`schema_version` is 2. Tool-level keys are revision independent: `binding_kinds` and
`entrypoint`. Everything else belongs to a revision.

| Revision key | Meaning |
| --- | --- |
| `id` | Label matching `[A-Za-z0-9._+-]+`, never a hex digest, unique in the lock. The upstream tag when the sha is exactly a tag (`v2.0.0`), else `git describe --tags --long` (`v0.3.2-153-g6472b44`), else `g` plus the 7-hex abbreviation when the upstream has no tags. |
| `adapter_api` | Positive integer naming the native interface the adapter code must serve. An adapter refuses a revision whose level is not in its `ADAPTER_API` set. |
| `source` | `url`, `branch`, `sha` (40 lowercase hex, unique in the lock) and `provenance_url`. |
| `code_license`, `python` | License of the source and the interpreter the revision targets. |
| `models` | Registered model ids. |
| `artifacts` | Weights and data with `id`, `kind` and `sha256` (64 hex or null). |
| `guarded_files` | `root` (relative to the checkout) and `files` (relative path to sha256). Used where an adapter must prove source bytes. |
| `bundled_source_weights`, `asset_policy`, `transitive_sources`, `metadata_overrides`, `source_snapshot_exceptions` | Upstream facts carried verbatim. |

The validator is strict. It rejects duplicate keys, non-finite numbers, booleans where
an integer is required, unknown keys, absolute or non-normalized paths, duplicate ids and
duplicate source shas. Every malformed lock raises `ValueError`.

The source sha, artifacts and `adapter_api` of a registered revision never change in
place: requests, receipts, bindings and installed prefixes name them. A change is a new
revision that replaces it. `FROZEN_REVISIONS` in `tests/contracts/test_revisions.py`
freezes the registry: it holds the id and the digest of the canonical JSON of every
registered revision and must equal the registry, so a changed, added or removed revision
fails until its row is updated. A lock names no environment resolution, and no table
freezes resolution digests: a frozen resolution is supplied at installation and checked
against the registered revision then (see [Provisioning](#provisioning)).

An earlier revision is not kept in the tree. Git history holds every revision ProtRelay
has registered: a study that must replay or read an earlier tool version pins the ProtRelay
commit that registered it. A lock may still hold several revisions when one adapter has to
serve a transition; the mechanism below is the same for one revision or several.

## Selecting a revision

There is no implicit default at execution time. A caller declares `runtime.source_sha`
(the bound checkout's HEAD). With exactly one registered revision an omitted declaration
resolves to it; with several, the adapter refuses to choose and lists the registered
`id=sha` pairs.

```python
from protrelay import revisions

registry = revisions.lock("opendde")        # None only for colabfold
revision = registry.select("c6e3cdb41795fed8948e68999991c8779a642131")
revision.id, revision.adapter_api, revision.model_ids
revision.artifact("opendde.pt")["sha256"]
registry.by_id("v2.0.0-2-gc6e3cdb")         # secondary lookup by label
registry.sole()                             # ValueError when several are registered
```

`protrelay.revisions` uses the standard library only and does not import an adapter.
Unregistered values raise `UnregisteredRevision` (a `ValueError`) that names the tool,
the observed value and every registered `id=sha` pair.

## Reading a lock

`Revision` and `Lock` expose the lock through read-only accessors; each returns a copy, so
a caller cannot change the cached registry.

| Accessor | Meaning |
| --- | --- |
| `Revision.python`, `source_url`, `source_branch`, `provenance_url` | Declared source facts (`None` when absent). |
| `Revision.artifacts`, `artifact_ids`, `artifact(id)`, `models`, `model_ids`, `guarded` | Registered assets, models and guard table. |
| `Revision.documentation` | The properties carrying upstream facts that the revision states, by key: `bundled_source_weights`, `asset_policy`, `transitive_sources`, `metadata_overrides` and `source_snapshot_exceptions` (`DOCUMENTATION_KEYS`); each also has a property of its own. `transitive_sources` bounds the Git sources a resolution of the revision may install ([Git sources](installation.md#build-a-locked-conda-environment)); no code decides anything from the other keys. |
| `Lock.binding_kinds` | The binding kinds the tool states (empty when it states none). |
| `Lock.entry` | The interpreter entry name from `entrypoint`. |

Source facts are selected by the exact 40-hex `source.sha` (`Lock.select`) and checked
against the adapter's `ADAPTER_API`; no accessor selects by label, prefix or range.
`protrelay install --apply` reads the binding entry from `Lock.entry`.

## Native-side readers

A vendor process loads the adapter modules as the synthetic package `_protrelay_native`
and cannot import `protrelay`. The drivers that need a revision fact read the sibling
`lock.json` with the standard library: `_opendde_driver.py`, `_bioemu2_driver.py` and
`_resident_ligandmpnn.py`. Each carries the same `read_lock_revisions` function with its
strict JSON hooks. It refuses duplicate keys and non-finite numbers, and requires
`schema_version` to be the integer 2, a non-empty `revisions` list, unique non-empty
ids, an integer `adapter_api` of at least 1, unique 40-hex source shas, and `models`
and `artifacts` lists of objects with string ids. Every failure is a `ValueError`
naming the lock. `tests/contracts/test_native_readers.py` requires the three copies to
be identical, to refuse every document of a malformed-lock corpus that
`protrelay.revisions` refuses, and to read every shipped lock as `protrelay.revisions`
reads it. A driver copied out of the package must be copied with its `lock.json`.

## What each tool checks

Before preparing a shard, the worker calls `check_source_revision` for every tool. When
the binding declares a checkout and a `source.revision`, that revision must be
registered for the tool at an `adapter_api` the adapter serves, and `native.source_sha`
and `native.model_name`, when present, must equal `source.revision` and
`source.model_name`. At launch `Binding.check_source` requires the checkout HEAD to
equal `source.revision`. A bound checkout of any registry tool therefore runs only at a
registered revision. The adapters add these checks:

| Tool | Checked at preparation or launch |
| --- | --- |
| OpenDDE | Preparation resolves `runtime.source_sha` to a registered revision with a served `adapter_api`. `runtime.model_name`, when set, must be one of that revision's `models`; otherwise the first model listed for the revision is the default. The packaged revision lists `opendde_v2` first and also registers `opendde_v1` (the v1 weights under the v2 code). The adapter refuses a protein sequence containing `X` (OpenDDE reads it as a masked design position) and the job name `ERR` in any case (reserved for the error directory). At launch the driver also requires the checkout HEAD to equal the declared sha, a clean tree, exactly the three expected asset roles, a checkpoint digest registered for the launched model (`opendde_v2.pt` or `opendde_v2_co.pt` for `opendde_v2`, `opendde.pt` for `opendde_v1`), and every asset re-hashed. |
| BioEmu2 | Preparation requires the model `source_sha` to be registered with a served `adapter_api`, the model `name`, when given, to be one of the revision's models, and the `checkpoint` and `config` asset digests to equal the revision's `checkpoint.ckpt` and `config.yaml` artifacts. The driver requires the checkout HEAD to equal the sha the request declares, a clean tree and a registered revision with a served `adapter_api`. |
| BoltzGen | Every preparation, with or without `controls`, selects a registered revision with a served `adapter_api` whose guard root names `boltzgen`. With `controls`, the request embeds that revision's `guarded_files` table as `vendor_sha256`, and the native process compares it with the imported `boltzgen` package. |
| LigandMPNN | The upstream `run.py` digest selects the revisions that guard it (`root` `.`). Every other file those revisions guard must have its registered digest, and every matching revision's `adapter_api` must be served, before the resident patch is applied. |
| RFD4, BindCraft2 | `protrelay install --apply` selects the revision from the checkout HEAD, requires a served `adapter_api`, and requires the supplied frozen resolution to be resolved for exactly that checkout ([Provisioning](#provisioning)). At launch the BindCraft2 driver requires the checkout HEAD to equal the declared `--source_sha` and the tracked tree to be clean; RFD4 records the declared revision as `source_revision`. |
| Boltz, ESMFold2, Protenix, PXDesign, absolute stability | The worker check above. |

Readback verifies a receipt against the revision recorded in the stored request, never
against the current registry head. BioEmu2 `collect` requires that recorded sha to be
registered and the receipt to carry the same sha, so a result of a replaced revision is
read with the ProtRelay commit that registered it.

## Provisioning

`protrelay install TOOL` prints `tool`, `instructions` (the adapter's installation
guide), `resolution_backend`, `revisions` (one row per registered revision with `id`,
`source_sha` and `adapter_api`) and the full `lock`. `resolution_backend` is the `backend`
a frozen resolution of the tool must record, or null for a tool that `--apply` does not
build. Without `--apply` the command prints this plan and ignores the other install
options.

```sh
protrelay install TOOL --resolution LOCATION [--resolution-sha256 HEX] \
  --source CHECKOUT --destination DIR [--conda EXECUTABLE] --apply
```

`--apply` builds a hash-locked Conda environment for a tool in
`protrelay.provision.BACKENDS`, the table of tools it builds; every other tool is
installed with its upstream recipe. Each `Backend` entry names the `backend` its
resolutions record, the `module` whose isolated import origin must lie inside the
checkout (None when nothing is importable from it) and the `project` file of the
checkout: `pyproject.toml` (the default), `setup.py`, or None for a checkout without one.
Labels of one family, such as `esmfold2-fast` and `esmfold2-full`, share one backend, so
one resolution serves both. A label enters `BACKENDS` together with its example
resolutions. The wheel ships no resolution: the operator supplies one, and the repository
keeps a standard set under [examples/resolutions](../examples/resolutions/), one directory
per tool, registered revision id and label (`<tool>/<revision id>/<label>/`, where the
label is the resolution's `profile`).

### Resolution location

`LOCATION` is one of:

- a local directory holding `resolution.json`, `requirements.txt` and
  `conda-explicit.txt`;
- the local path of such a `resolution.json`, whose directory is read;
- the `http` or `https` URL of a `resolution.json`, without credentials, query or
  fragment, whose path ends in `/resolution.json`. The two other files are fetched from
  the same base URL.

A `LOCATION` containing `://` is a URL. A URL requires `--resolution-sha256`, the sha256 of
`resolution.json`, which is compared before the other files are fetched. For a local
location the digest is optional and compared when given. Each fetched file is at most
64 MiB, and connecting or waiting for data times out after 60 seconds; a failed request,
including an HTTP protocol error, is reported as `cannot fetch URL: REASON`. `resolution.json` records the sha256 of the other two files,
so its digest pins all three: a plain `http` server delivers the same bytes or the
resolution is refused.

### Resolution files

| File | Requirement |
| --- | --- |
| `resolution.json` | A JSON object without duplicate members, with the members below. Other members, such as `resolver_command` and `resolver_version`, are provenance and are not checked; `git_sources` is a checked member. |
| `requirements.txt` | At least one requirement. Each is `name==version`, an optional environment marker and one or more `--hash=sha256:` digests; names are unique after normalization. Options, URLs, editable and direct references are refused. |
| `conda-explicit.txt` | `@EXPLICIT`, then at least one `https` package URL with a host and without credentials, query or fragment, each followed by `#` and its sha256, and no line twice. Each URL names a file `<name>-<version>-<build>.conda` or `.tar.bz2`. |

| `resolution.json` member | Requirement |
| --- | --- |
| `schema_version` | The integer 1. |
| `backend` | The tool's `resolution_backend`. |
| `gpu_validation` | `"pending"`. |
| `profile` | A free label matching `[A-Za-z0-9][A-Za-z0-9._+-]*`. It is recorded in the installation and the binding and never compared with a list. |
| `source_sha`, `source_tree` | 40 lowercase hex digits: the HEAD commit and tree of the checkout the resolution was resolved for. `source_sha` must be a registered revision of the tool. |
| `project_file` | Optional. The backend's `project`: `"pyproject.toml"` (also when absent), `"setup.py"`, or null for a backend without a project file. |
| `pyproject_sha256` | 64 lowercase hex digits: the sha256 of that checkout's project file; null exactly when `project_file` is null. |
| `requirements_sha256`, `conda_explicit_sha256` | The sha256 of `requirements.txt` and `conda-explicit.txt`. |
| `packages` | Normalized distribution name (lowercase, each run of `-`, `_` and `.` replaced by `-`) to version: exactly the pins of `requirements.txt`. |
| `conda_packages` | Objects with `name`, `url` and `sha256` (a `version` member is provenance): exactly the packages of `conda-explicit.txt`, each `name` the package name of its URL. The names include `python` and `uv`, because the build runs the interpreter and `uv` of the created prefix. |
| `policy` | An object whose `torch_backend` and `extra` are null or a token matching `[A-Za-z0-9][A-Za-z0-9._-]*`. `torch_backend` is passed to `uv pip install --torch-backend`; `extra` is the extra of the editable checkout installation and must be null without a project file. An optional `overrides` is a non-empty list of `NAME==VERSION`, each naming one locked package once at its locked version (a local version suffix may be left out). An optional `excluded_requirements` is a non-empty list of distribution names that the environment must not hold, none a locked package or a Git source and none twice. An optional `requires_prebuild` is `true`: the environment is complete only after a prebuild file ([installation](installation.md#prebuild-files)). |
| `git_sources` | Optional; absent means none. A list of objects with `name`, a package name as in `requirements.txt` that names no package of `packages` and no other entry; `url`, which starts with `https://`; and `sha`, 40 lowercase hex digits. The list is ordered by `name`, and each `(url, sha)` must be one of the `transitive_sources` of the revision that `source_sha` selects ([Git sources](installation.md#build-a-locked-conda-environment)). |

`provision.validate_resolution(tool, directory)` performs these checks without a source
checkout and returns the parsed `resolution.json`. It raises `ValueError` for a tool not
in `BACKENDS` and for every malformed or inconsistent resolution, `UnregisteredRevision`
for an unregistered `source_sha`, and `OSError` for a file it cannot read.
`provision.stage_resolution(location, expected_sha256, staging)` copies or downloads a
`LOCATION` into the directory `staging` and compares the sha256 of its `resolution.json`
with `expected_sha256` when given; a URL requires it.

### Installation

`--apply` calls `provision.install_runtime(tool, resolution, source, destination,
resolution_sha256=None, *, conda="conda")`, with `conda` taken from `--conda`. It
proceeds in this order and writes nothing at the destination before step 6:

1. The tool must be in `BACKENDS`, checked before the source is read.
2. The source must exist and be the root of a git checkout without tracked changes
   (untracked files are ignored). Its identity is its HEAD `source_sha`, its
   `source_tree` and the sha256 of the backend's project file (null without one).
3. HEAD must be a registered revision of the tool, or `UnregisteredRevision` is raised
   before any resolution is read, and the adapter must serve its `adapter_api`.
4. The resolution is staged in a temporary directory, the sha256 of its
   `resolution.json` is compared with `resolution_sha256` when given, and it is checked
   as `validate_resolution` does.
5. Its `source_sha`, `source_tree` and `pyproject_sha256` must equal the checkout's.
6. Under an exclusive lock on the file `DIR.install.lock` beside the destination, a new
   destination is created with `installation.json`. An existing destination must hold an
   `installation.json` equal to the one this run would write; any other destination,
   including an empty directory or a symbolic link, is refused. The three resolution
   files are copied into `DIR/resolution/`; a resumed run verifies the copies and never
   replaces them. `CONDA create -y --prefix DIR/prefix --file
   DIR/resolution/conda-explicit.txt`, where `CONDA` is the `conda` executable, runs
   unless the prefix already holds `conda-meta/history`. The prefix's `uv` installs
   `DIR/resolution/requirements.txt` with `--require-hashes` (and `--torch-backend` when
   the policy sets one). It then installs each Git source at its pinned commit, without
   its dependencies and constrained by the same requirements, which needs network access
   to its host ([Git sources](installation.md#build-a-locked-conda-environment)). For a
   backend with a project file it installs the checkout editable (with the policy's extra
   when set), offline, without build isolation and constrained by the same requirements;
   a checkout without one is not installed. A resolution with `policy.overrides` passes
   them to the editable install as `--override`. Each name of
   `policy.excluded_requirements` reaches the hashed and the editable install as the
   override `NAME ; sys_platform == "never"`. It then runs `uv pip check`, which must pass
   without overrides and exclusions. With them it may report version conflicts on the
   overridden packages, each with the locked version installed, and excluded
   distributions as missing dependencies; any other missing dependency, a conflict on
   another package or a report of another shape than uv's count line followed by that
   many conflicts refuses the prefix. The isolated import origin of the backend module
   must lie inside the checkout (a backend without a module skips this check and records
   `import_origin` null), every version in `packages` must be installed and no excluded
   distribution may be, and the `direct_url.json` of each Git source must record its
   `sha` as `vcs_info.commit_id`. `installed.json`, `requirements.resolved.txt` and
   `binding.json` are written last. `--apply` runs no prebuild file, also for a
   resolution with `policy.requires_prebuild`.

`installation.json` holds `source` (the resolved checkout path), `resolution` (the sha256
of `resolution.json`) and `profile` (its label), so a resume with another checkout or
resolution is refused. `installed.json` records the interpreter, the installed
distributions, the import origin, the checkout identity and, for a resolution with
overrides or exclusions, the accepted conflicts as `metadata_conflicts` and the excluded
names as `excluded_requirements`; `requirements.resolved.txt` is the `uv pip freeze` of
the prefix. The command prints the binding that `binding.json` holds:

```json
{
  "kind": "conda",
  "entrypoint": "python",
  "prefix": "DIR/prefix",
  "source": {
    "checkout": "CHECKOUT",
    "revision": "SOURCE_SHA",
    "resolution": {"profile": "LABEL", "sha256": "RESOLUTION_JSON_SHA256"}
  }
}
```

`entrypoint` is `Lock.entry`, or `python` when the lock declares none.

| Exit status | Meaning |
| --- | --- |
| 0 | The binding was printed. |
| 2 | Usage error: `--resolution`, `--source` or `--destination` is missing, the tool is not in `BACKENDS` (`Use the upstream installation recipe for TOOL`), `--resolution-sha256` is not 64 lowercase hex digits, a URL lacks `--resolution-sha256`, or the checkout HEAD or the resolution's `source_sha` is not registered (`UnregisteredRevision`). |
| 1 | Any other `ValueError` or `OSError`, reported as the single line `protrelay: cannot install TOOL: REASON`: a missing source or resolution file, a source below its checkout root or with tracked changes, an unserved `adapter_api`, a refused URL, a failed fetch, a digest mismatch, a malformed or inconsistent resolution, a resolution for another checkout, or a destination that holds another installation. A source that is not a readable git checkout is reported the same way, and a failing `conda` (or `--conda` executable) or `uv` command as `protrelay: cannot install TOOL: COMMAND exited with status N`. |

## Upgrade a revision

1. Replace the tool's revision entry in `lock.json` with the new one. Keep `adapter_api`
   equal to a level the adapter serves. Add `guarded_files` or artifacts with their
   digests as the adapter requires. For a tool in `BACKENDS`, replace its example
   resolutions under `examples/resolutions/<tool>/<id>/<label>/` with resolutions of the
   new revision, each recording its `source_sha`, `source_tree` and `pyproject_sha256`.
   The examples contract test `tests/contracts/test_example_resolutions.py` requires a
   resolution for every registered revision of every tool in `BACKENDS`, and refuses an
   example whose tool is not in `BACKENDS`, whose revision id is not registered, whose
   `source_sha` is not that revision's, whose `profile` differs from its label directory,
   or that fails `validate_resolution`. Adding a tool to `BACKENDS` adds its resolutions
   in the same change.
2. Replace the revision's rows in `FROZEN_REVISIONS` in `tests/contracts/test_revisions.py`,
   one per tool label that reads the lock, its entries in `HISTORY` and the digests that
   freeze its guarded files.
3. Replace the `THIRD_PARTY_NOTICES.md` row with one for the new source sha and the
   revision's `code_license`; a contract test compares that table with the registry.
4. Update the adapter's installation guide where it names a revision or asset.
5. Move every consumer to the new revision: `source.revision` and `native.source_sha` (or
   `runtime.source_sha`) equal to its sha, the provisioned checkout and environment, and
   the weights the revision registers. A consumer that still names the replaced sha is
   refused as unregistered.
6. Run `make check`, then qualify the native run on the target hardware.

A revision whose native interface differs from every served `adapter_api` first needs
adapter code and a new level in that adapter's `ADAPTER_API`; the adapter serves only the
levels of the revisions it registers.

## Limits

- Some revision-bound literals remain in Python: the Boltz adapter names the
  `boltz2_conf` model and its `boltz2_conf.ckpt` cache file, and the Protenix adapter
  and resident accept a fixed set of model names. A revision that changes those names
  needs adapter code.
- The identity of a revision is its source sha. A weights-only update of a fixed source
  revision is not expressible as a second revision.
- The registry does not record the LigandMPNN resident patch. A revision with an
  unchanged `run.py` digest but different upstream hunks fails when the patch is applied.
- The registry carries no GPU qualification. Native execution evidence belongs to the
  study that produced it.
