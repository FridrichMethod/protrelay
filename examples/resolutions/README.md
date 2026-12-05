# Frozen resolutions

This directory holds the standard set of frozen resolutions that
`protrelay install TOOL --apply --resolution LOCATION` builds a tool environment from,
and `freeze.py`, the script that freezes one. The wheel ships none of it: an operator
supplies a resolution from a checkout of this repository, from its raw URL, or from
elsewhere, and `protrelay.provision.validate_resolution` checks it the same way.

## Layout

```
examples/resolutions/<label>/<revision id>/<profile>/
    resolution.json
    requirements.txt
    conda-explicit.txt
```

- `<label>` is a key of `protrelay.provision.BACKENDS`. Every label has its own directory,
  also when it shares a backend with another label.
- `<revision id>` is the id of a registered revision of the label (its `lock.json`).
- `<profile>` is the resolution's `profile`. In the standard set it names the CUDA release
  of the pinned GPU wheels: `cuda12` and `cuda13` name the major version. A minor release
  names a second CUDA 12 resolution, for a tool whose `cuda12` PyTorch build has no device
  code for compute capability 10.0 and 12.0. `cuda12.8` (BoltzGen, ESMFold2) freezes the
  same policy as `cuda12` with `--torch-backend cu128`; `cuda12.9` (OpenDDE) freezes
  PyTorch built for CUDA 12.9 without the project's `gpu` extra. BoltzGen has no CUDA 13
  resolution: its project requires the CUDA 12 cuEquivariance operations, which bring a
  CUDA 12 NVRTC that PyTorch for CUDA 13.0 preloads in place of its own, so the kernels that
  PyTorch compiles at run time fail.

The labels of one family share one `Backend`, so one resolution serves them all, and their
directories hold identical files, byte for byte: `esmfold2-fast` and `esmfold2-full`;
`esm3dg` and `saprotdg`. Freeze the resolution once and copy the directory to every label
of the family.

A label enters `provision.BACKENDS` in the commit that adds its directory here. The
contract tests `tests/contracts/test_example_resolutions.py` and
`tests/contracts/test_freeze_example.py` require a resolution for every registered revision
of every label in `BACKENDS`, refuse a directory of any other label, revision id or profile,
and compare the directories of the labels of one family.

## Freeze a resolution

Start from a clean checkout of the tool at a registered revision, and a Conda explicit file
of the base prefix. Produce that file from a prefix that holds the interpreter, `uv`, `pip`,
`setuptools`, `wheel` and `packaging`:

```bash
conda create --prefix P python=3.12 uv pip setuptools wheel packaging
conda list --prefix P --explicit --sha256 > conda-explicit.txt
```

Then run, from the repository root, with an environment that has `protrelay` installed:

```bash
python examples/resolutions/freeze.py LABEL --source DIR --profile cuda12 --python 3.12 \
    --conda-explicit conda-explicit.txt --output examples/resolutions/LABEL/REVISION_ID/cuda12 \
    [--platform x86_64-manylinux_2_28] [--torch-backend cu128] [--extra NAME] \
    [--constraint SPEC ...] [--requirement SPEC ...] [--override NAME==VERSION ...] \
    [--exclude NAME ...] [--requires-prebuild] [--uv uv]
```

| Option | Meaning |
| --- | --- |
| `LABEL` | A key of `provision.BACKENDS`. |
| `--source DIR` | The clean checkout root; its HEAD must be a registered revision of `LABEL`. |
| `--profile` | The resolution's `profile` and the last directory of `--output`. |
| `--python` | The Python version passed to `uv pip compile --python-version`. |
| `--conda-explicit FILE` | The Conda explicit file, copied as `conda-explicit.txt`. |
| `--output` | `.../LABEL/REVISION_ID/PROFILE`, where `REVISION_ID` is the registered id of the checkout's HEAD; empty or absent. |
| `--platform` | `uv pip compile --python-platform`; default `x86_64-manylinux_2_28`. |
| `--torch-backend` | `uv pip compile --torch-backend`, such as `cu128`; none by default. |
| `--extra NAME` | The project extra to resolve; refused for a label without a project file. |
| `--constraint SPEC` | A constraint, written to `constraints.txt`; repeatable. |
| `--requirement SPEC` | An additional requirement, written to `requirements.in`; repeatable. |
| `--override NAME==VERSION` | A pin that replaces every requirement on `NAME`, written to `overrides.txt`; repeatable. See [overrides](#overrides). |
| `--exclude NAME` | A distribution that the environment must not hold, written to `overrides.txt` with a marker that never holds; repeatable. See [exclusions](#exclusions). |
| `--requires-prebuild` | Record `policy.requires_prebuild`: the environment needs a [prebuild file](../../docs/installation.md#prebuild-files). The compile does not change. |
| `--uv` | The `uv` executable; default `uv`. |

The script works in a scratch directory where `upstream` links to the checkout. It runs

```bash
uv pip compile upstream/PROJECT requirements.in --constraint constraints.txt \
    --python-version PYTHON --python-platform PLATFORM --generate-hashes \
    [--torch-backend BACKEND] [--extra NAME] [--override overrides.txt]
```

where `PROJECT` is the label's project file (`pyproject.toml` or `setup.py`), or the
checkout's `requirements.txt` for a label without one. From the printed requirements:

- a line `NAME @ git+URL@SHA` (a 40-hex commit) moves to `git_sources`, ordered by name;
  `validate_resolution` accepts it only when the revision registers that `URL` and `SHA`
  under `transitive_sources`;
- every other package line must carry a `--hash=sha256:` and stays in `requirements.txt`.

`resolution.json` then records `schema_version`, `backend`, `profile`,
`gpu_validation: "pending"`, `source_sha`, `source_tree`, `pyproject_sha256`,
`project_file`, the digests of the other two files, `packages`, one `conda_packages` entry
`{"name", "version", "url", "sha256"}` per line of the explicit file, the `policy`
(`python`, `platform`, `torch_backend`, `extra`, `constraints`, `requirements` and, when
there are any, `overrides`, `excluded_requirements` and `requires_prebuild`),
`resolver_command`, `resolver_version` and, when there are any, `git_sources`.

The script refuses, before it writes anything, a label outside `BACKENDS`, a checkout with
tracked changes or an unregistered HEAD, an output path for another label, revision or
profile, an output directory that already holds files, an explicit file that lists a
line or a package name twice or lacks `python` or `uv`, an `--override` that is not
`NAME==VERSION`, an `--exclude` that is not a package name, and a printed package line
without a hash. It writes the three files to
`OUTPUT` only after `validate_resolution` accepts them, so a refused resolution, such as one
whose `--override` names a package the lock does not hold, leaves `OUTPUT` as it was. A
frozen resolution is not GPU-qualified: its `gpu_validation` is `pending`.

## Overrides

A constraint narrows what the resolver may choose; an override replaces what a package
declares. `--override torch==2.9.0` makes the resolver ignore every requirement on `torch`,
the tool's own included, and lock that version. Use one only to reproduce an environment
that a downstream has run and validated and that differs from the upstream metadata, for
example a checkout whose `setup.py` pins an older PyTorch than the one it is run with. Do
not use one to silence a conflict in an environment nobody has run.

`policy.overrides` records the list. `validate_resolution` requires each entry to name a
locked package at its locked version (the local version suffix may be left out:
`torch==2.9.0` names the locked `2.9.0+cu128`). `protrelay install --apply` passes the
overrides to the editable install of the checkout and then accepts from `uv pip check` only
version conflicts on the overridden packages (and the missing dependencies of the
[exclusions](#exclusions)); `installed.json` lists them as `metadata_conflicts`. A
resolution without overrides and exclusions has none, and its `uv pip check` must pass.

An override acts where requirements are read: in `uv pip compile` at the freeze, and at the
install in the editable install of the checkout. Git sources install without their
dependencies, so what they require never applies. The hashed install of `requirements.txt`
receives no override and resolves the locked distributions against one another, so it
refuses a lock in which a distribution's own metadata excludes a locked version. Override
together the packages that pin one another: with `--override torch==2.9.0` alone, the
resolver locks the `torchvision` that the checkout names, whose metadata requires another
`torch`. A tool without a project file has no editable install; its overrides record how
the lock was resolved.

## Exclusions

`--exclude NAME` leaves out a distribution that a locked package declares and that the
environment cannot or must not hold, such as a wheel for another CUDA major version. The
compile receives the override `NAME ; sys_platform == "never"`, so the lock holds no such
package. `policy.excluded_requirements` records the names, and `validate_resolution` refuses
one that is a locked package or a Git source. `protrelay install --apply` passes the same
override to the hashed and the editable install, accepts the missing dependency from
`uv pip check` and refuses a prefix that holds an excluded distribution. As with an override,
use one only for an environment that has been run: what the excluded distribution provided is
absent.
