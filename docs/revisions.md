# Native revisions

Every tool with a vendor source declares the source revisions its adapter supports in
one place: the `revisions` list of the `lock.json` beside the adapter. A revision is
selected by the full 40-hex `source.sha` of the vendor checkout. The `id` is only a
label. No revision-bound value (source sha, checkpoint digest, guarded file digest,
model name) is written in Python.

`colabfold` is a search service with no vendor source and has no registry. Its
`lock.json` keeps the pre-registry layout.

## Lock file

`schema_version` is 2. Tool-level keys are revision independent: `binding_kinds`,
`binding_entry` and `entrypoint`. Everything else belongs to a revision.

| Revision key | Meaning |
| --- | --- |
| `id` | Label matching `[A-Za-z0-9._+-]+`, never a hex digest, unique in the lock. The upstream tag when the sha is exactly a tag (`v1.2.0`), else `git describe --tags --long` (`v0.3.2-150-gbbf7e8f`), else `g` plus the 7-hex abbreviation when the upstream has no tags. |
| `adapter_api` | Positive integer naming the native interface the adapter code must serve. An adapter refuses a revision whose level is not in its `ADAPTER_API` set. |
| `source` | `url`, `branch`, `sha` (40 lowercase hex, unique in the lock) and `provenance_url`. |
| `code_license`, `python` | Licence of the source and the interpreter the revision targets. |
| `models` | Registered model ids. |
| `artifacts` | Weights and data with `id`, `kind` and `sha256` (64 hex or null). |
| `guarded_files` | `root` (relative to the checkout) and `files` (relative path to sha256). Used where an adapter must prove source bytes. |
| `environments` | Profile name to a directory of frozen resolution files, relative to the adapter. |
| `bundled_source_weights`, `asset_policy`, `transitive_sources`, `metadata_overrides`, `source_snapshot_exceptions` | Upstream facts carried verbatim. |

The validator is strict. It rejects duplicate keys, non-finite numbers, booleans where
an integer is required, unknown keys, absolute or non-normalized paths, duplicate ids and
duplicate source shas. Every malformed lock raises `ValueError`.

Registered revisions are append-only. A released revision is never edited or removed,
because requests and receipts name it. The frozen-history table in
`tests/contracts/test_revisions.py` fails when a registered sha, checkpoint digest or
guard digest disappears or changes.

## Selecting a revision

There is no implicit default at execution time. A caller declares `runtime.source_sha`
(the bound checkout's HEAD). With exactly one registered revision an omitted declaration
resolves to it; with several, the adapter refuses to choose and lists the registered
`id=sha` pairs.

```python
from protrelay import revisions

registry = revisions.lock("opendde")        # None only for colabfold
revision = registry.select("9d0d9c975178074c1ce722d2d6eefac8b7057062")
revision.id, revision.adapter_api, revision.model_ids
revision.artifact("opendde.pt")["sha256"]
registry.by_id("v1.2.0")                    # secondary lookup by label
registry.sole()                             # ValueError when several are registered
```

`protrelay.revisions` uses the standard library only and does not import an adapter.
Unregistered values raise `UnregisteredRevision` (a `ValueError`) that names the tool,
the observed value and every registered `id=sha` pair.

## Native-side readers

A vendor process loads the adapter modules as the synthetic package `_protrelay_native`
and cannot import `protrelay`. The drivers that need a revision fact read the sibling
`lock.json` with the standard library: `_opendde_driver.py`, `_bioemu2_driver.py` and
`_resident_ligandmpnn.py`. These readers parse only the fields they use and fail closed.
A driver copied out of the package must be copied with its `lock.json`. The shipped
locks are validated in full by `protrelay.revisions` in the test suite.

`_opendde_driver.SOURCE_SHA` and `.CHECKPOINT_SHA`, and `_bioemu2_driver.SOURCE_SHA`,
are read-only module attributes computed on access from the only registered revision.
They raise `AttributeError` naming `registered_revision(source_sha)` when several
revisions are registered.

## What each tool checks

| Tool | Checked at preparation or launch |
| --- | --- |
| OpenDDE | `runtime.source_sha` is registered. The bound checkout HEAD equals it, the revision's `adapter_api` is served, the model id is one of the revision's `models`, the tree is clean, the asset roles are exactly the three expected ones, the checkpoint digest equals artifact `opendde.pt`, and every asset is re-hashed. `runtime.model_name` overrides the model name; otherwise it is the revision's only model. |
| BioEmu2 | The model `source_sha` is registered and its `adapter_api` is served. The driver also requires the checkout HEAD to equal the sha the request declares, a clean tree and a registered revision. |
| BoltzGen | With `controls`, the request embeds the `guarded_files` table of the selected revision as `vendor_sha256`, and the native process compares it with the imported `boltzgen` package. The guard root must name `boltzgen`. |
| LigandMPNN | The upstream `run.py` digest must equal the `guarded_files` entry (`root` `.`, file `run.py`) of a revision whose `adapter_api` is served, before the resident patch is applied. |
| RFD4, BindCraft2 | `protrelay install --apply` selects the revision from the checkout HEAD and validates its frozen resolution. At launch the BindCraft2 driver requires the checkout HEAD to equal the declared `--source_sha` and the tracked tree to be clean; RFD4 records the declared revision as `source_revision`. Neither matches the declared sha against the registry. |
| Boltz, ESMFold2, Protenix, PXDesign, absolute stability | The revision is declared in the lock and reported by `protrelay install`. Launch does not match the bound checkout against it. |

For every tool whose binding declares a checkout, `Binding.check_source` also requires the
checkout HEAD to equal the binding's `source.revision` before launch.

Readback verifies a receipt against the revision recorded in the stored request, never
against the current registry head. BioEmu2 `collect` requires that recorded sha to be
registered and the receipt to carry the same sha, so results from an earlier revision
stay readable after a later one is added.

## Provisioning

`protrelay install TOOL` prints `instructions`, `locked_profiles` (the profiles any
revision provides), `revisions` (one row per revision with `id`, `source_sha`,
`adapter_api` and `profiles`) and the full `lock`.

With `--apply`, the revision is the registered one whose `source.sha` equals the clean
source checkout's HEAD, and `--profile` must be a profile that revision declares in
`environments`. The frozen files of a profile (`resolution.json`, `requirements.txt`,
`conda-explicit.txt`) are byte-stable: their digests are recorded in the
`installation.json` marker of every prefix built from them.

## Add a revision

1. Append a revision entry to the tool's `lock.json`. Keep `adapter_api` equal to a level
   the adapter already serves. Add `guarded_files` or artifacts with their digests as the
   adapter requires, and `environments` plus the frozen resolution directories for
   RFD4 and BindCraft2 (the `source_sha` in each `resolution.json` equals the revision's).
2. Extend the frozen-history table in `tests/contracts/test_revisions.py`.
3. Declare `runtime.source_sha` in every binding and request of the tool. A caller that
   omits it is refused once two revisions are registered.
4. Run `make check`, then qualify the native run on the target hardware.

A revision whose native interface differs from every served `adapter_api` first needs
adapter code and a new level in that adapter's `ADAPTER_API`.

## Limits

- The identity of a revision is its source sha. A weights-only update of a fixed source
  revision is not expressible as a second revision.
- The registry does not record the LigandMPNN resident patch. A revision with an
  unchanged `run.py` digest but different upstream hunks fails when the patch is applied.
- The registry carries no GPU qualification. Native execution evidence belongs to the
  study that produced it.
