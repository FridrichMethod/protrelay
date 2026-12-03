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
`lock.json` keeps the pre-registry layout.

## Lock file

`schema_version` is 2. Tool-level keys are revision independent: `binding_kinds`,
`binding_entry` and `entrypoint`. Everything else belongs to a revision.

| Revision key | Meaning |
| --- | --- |
| `id` | Label matching `[A-Za-z0-9._+-]+`, never a hex digest, unique in the lock. The upstream tag when the sha is exactly a tag (`v2.0.0`), else `git describe --tags --long` (`v0.3.2-153-g6472b44`), else `g` plus the 7-hex abbreviation when the upstream has no tags. |
| `adapter_api` | Positive integer naming the native interface the adapter code must serve. An adapter refuses a revision whose level is not in its `ADAPTER_API` set. |
| `source` | `url`, `branch`, `sha` (40 lowercase hex, unique in the lock) and `provenance_url`. |
| `code_license`, `python` | License of the source and the interpreter the revision targets. |
| `models` | Registered model ids. |
| `artifacts` | Weights and data with `id`, `kind` and `sha256` (64 hex or null). |
| `guarded_files` | `root` (relative to the checkout) and `files` (relative path to sha256). Used where an adapter must prove source bytes. |
| `environments` | Profile name to a directory of frozen resolution files, relative to the adapter. |
| `bundled_source_weights`, `asset_policy`, `transitive_sources`, `metadata_overrides`, `source_snapshot_exceptions` | Upstream facts carried verbatim. |

The validator is strict. It rejects duplicate keys, non-finite numbers, booleans where
an integer is required, unknown keys, absolute or non-normalized paths, duplicate ids and
duplicate source shas. Every malformed lock raises `ValueError`.

A registered revision is never edited in place: requests, receipts and installed prefixes
name its source sha, digests and frozen resolution bytes. A change is a new revision that
replaces it. Two complete tables freeze the registry: `FROZEN_REVISIONS` in
`tests/contracts/test_revisions.py` holds the id and the digest of the canonical JSON of
every registered revision, and `FROZEN_RESOLUTION_SHA256` in `tests/contracts/test_public.py`
holds the digest of every packaged `resolution.json`. Both must equal the registry, so a
changed, added or removed revision fails until its rows are updated.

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
| `Revision.artifacts`, `artifact_ids`, `artifact(id)`, `models`, `model_ids`, `environments`, `guarded` | Registered assets, models, environment profiles and guard table. |
| `Revision.documentation` | The documentation-only properties the revision states, by key: `bundled_source_weights`, `asset_policy`, `transitive_sources`, `metadata_overrides` and `source_snapshot_exceptions` (`DOCUMENTATION_KEYS`). No code decides anything from them; each also has a property of its own. |
| `Lock.binding_kinds` | The binding kinds the tool states (empty when it states none). |
| `Lock.entry` | The interpreter entry name, whichever spelling the lock uses (`entrypoint` or `binding_entry`). A lock that states both must state one value. |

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

The only module-level shims are `_opendde_driver.SOURCE_SHA`,
`_opendde_driver.CHECKPOINT_SHA` and `_bioemu2_driver.SOURCE_SHA`. They are read-only
attributes computed on access from the only registered revision, and raise
`AttributeError` naming `registered_revision(source_sha)` when several revisions are
registered.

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
| RFD4, BindCraft2 | `protrelay install --apply` selects the revision from the checkout HEAD, requires a served `adapter_api`, and validates the frozen resolution of the profile. At launch the BindCraft2 driver requires the checkout HEAD to equal the declared `--source_sha` and the tracked tree to be clean; RFD4 records the declared revision as `source_revision`. |
| Boltz, ESMFold2, Protenix, PXDesign, absolute stability | The worker check above. |

Readback verifies a receipt against the revision recorded in the stored request, never
against the current registry head. BioEmu2 `collect` requires that recorded sha to be
registered and the receipt to carry the same sha, so a result of a replaced revision is
read with the ProtRelay commit that registered it.

## Provisioning

`protrelay install TOOL` prints `instructions`, `locked_profiles` (the profiles any
revision provides), `revisions` (one row per revision with `id`, `source_sha`,
`adapter_api` and `profiles`) and the full `lock`.

With `--apply`, the revision is the registered one whose `source.sha` equals the clean
source checkout's HEAD, the adapter must serve its `adapter_api`, and `--profile` must be
a profile that revision declares in `environments`. That profile's `resolution.json` must
record the same profile and source sha. An unknown profile or an unregistered checkout
is a usage error (exit status 2). The frozen files of a profile (`resolution.json`, `requirements.txt`,
`conda-explicit.txt`) are byte-stable: their digests are recorded in the
`installation.json` marker of every prefix built from them.

## Upgrade a revision

1. Replace the tool's revision entry in `lock.json` with the new one. Keep `adapter_api`
   equal to a level the adapter serves. Add `guarded_files` or artifacts with their
   digests as the adapter requires. For RFD4 and BindCraft2 replace `environments` and the
   frozen resolution directory `locks/<id>/<profile>` (each `resolution.json` records its
   profile and the revision's `source_sha`).
2. Replace the revision's rows in `FROZEN_REVISIONS` in `tests/contracts/test_revisions.py`,
   one per tool label that reads the lock, its entries in `HISTORY` and the digests that
   freeze its guarded files and environments, and the environment rows in
   `FROZEN_RESOLUTION_SHA256` in `tests/contracts/test_public.py`.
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
