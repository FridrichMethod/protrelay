# Compatibility gate

`tests/compat` compares the installed distribution with the bytes and documents
written by the legacy writer. It runs inside `make check` on CPU fixtures. It
shows that identities, frozen files and archived documents have not moved. It
does not qualify native or GPU execution.

## What is frozen

| Contract | Frozen value |
| --- | --- |
| Identity | `task_id`, `prediction_id`, `score_id`, `result_id`, the score receipt digest, the hash algorithm behind them and the order and spelling of artifact roles |
| Lock files | `resolution.json`, `requirements.txt` and `conda-explicit.txt` of every existing `locks/<environment>` directory |
| Driver sources | `_boltzgen_driver.py`, `_boltzgen_hard.py` and `_boltzgen_protocol.py`, whose digests BoltzGen controls embed |
| Adapter bytes | Request, native input, controls and placeholder files and the prepared invocation of each adapter fixture |
| Vocabulary | Roles emitted per adapter, document keys with `schema_version`, SQLite columns and accepted states |
| Archived data | Documents written by the baseline wheel read back, re-accept and re-emit under the installed build |

An artifact role is part of identity: the same bytes under another role are
another result. A new lock directory, revision or role alias is additive; the
tests pin the entries that exist and tolerate others.

## Baselines

Two historical writers are pinned as reference data. Both wheels carry
distribution version 0.1.1, so they are identified by source SHA and wheel
digest, which the tests record as data.

| Baseline | Role in the gate | Source SHA | Wheel SHA-256 |
| --- | --- | --- | --- |
| Legacy writer | Wrote the archived samples in `tests/compat/legacy`; defines every frozen format | `75cc0f72264754cf9bb6e29a8a85395b436c04ee` | `e9875fdb22598c0b0a6445b199d060e8f7236d3adea266047d822fee713dae00` |
| Frozen candidate | Second writer of the same formats; its observations are compared with the legacy writer's | `20672cdde065247f1a33a29699b84bb12786649d` | `360c4f88d63cf4b57cf7bd691fd9c5738526bb2598418631a17afeae573f3399` |

`frozen_bytes.json` and `vocabulary.json` hold the value observed with each
wheel. The two writers agree on every probed entry, which are the adapter bytes,
emitted roles, lock and driver digests and document vocabulary described below;
`legacy_differences` in both files lists any probed entry on which they do not,
and the tests require it to be empty. The probes do not cover every source file.

### Differences between the writers' sources

The packaged sources of the two writers differ in the areas below. The readers
accept the output of both writers. No probed byte, role, key set, state or lock
file differs between them.

| Area | Legacy writer | Frozen candidate | Accepted by the readers |
| --- | --- | --- | --- |
| `revisions.py`, every `lock.json` | Locks list one source revision | Locks use schema 2: a list of registered revisions selected by the full source SHA | A legacy revision stays registered with the same models, environment profiles and guarded hashes |
| `execution/worker.py`, `execution/protocol.py` | The worker checks the binding only | The worker checks the binding, then the source revision | A binding without `source.checkout` or `source.revision` runs. A checkout at an unregistered revision, or a binding whose `source.revision` and `native.source_sha` (or the two model names) disagree, is refused before preparation |
| `tools/design/boltzgen` | The controls take vendor hashes from an in-code table | The controls take vendor hashes from the guarded files of the selected revision | The hashes and the controls bytes are the same |
| `tools/*/__init__.py`, `ADAPTER_API` | The adapters declare no `ADAPTER_API` and select no revision | The adapters name the registry levels they serve and select a revision, by `runtime.source_sha` or as the only registered one | A spec without `source_sha` selects the legacy revision while it is the sole registered revision; with two revisions it must declare `source_sha` |
| `provision.py`, `cli.py` | The plan carries one `source_sha` | `install_plan` lists the registered `revisions`, and `install_runtime` requires the checkout at a registered revision that declares the profile | `locked_profiles` and the resolution directories are the same |
| `opendde`, `ligandmpnn`, `bioemu2` drivers and `opendde/resident.py` | The native-side drivers do not read `lock.json` | The native-side drivers read the sibling `lock.json` and select a registered revision | Not exercised on CPU; no native or GPU qualification |

`tests/compat/registry_baseline.json` holds the legacy source SHA, models,
profiles and BoltzGen vendor hashes of each tool as the baseline declared them.
`tests/compat/test_registry_bindings.py` runs bindings and specs of that shape
through the worker and the adapters on fixtures and pins the accepted and the
refused cases.

## Legacy samples

`tests/compat/legacy` holds the output of one run of
`tests/compat/legacy_writer.py` with the legacy wheel imported first:

| Path | Content |
| --- | --- |
| `shard.json` | The registered shard |
| `worker/<attempt>/` | Request, member and prepared records, `results.json` and the native member files of two attempts |
| `checkpoint/` | A checkpoint bundle: `objects/<sha256>` without suffix, `return.json` and `SHA256SUMS` |
| `scores/` | A score receipt with a pass, a negative and a missing outcome, and an observation summary with a missing value |
| `staged/` | A staged-parent bundle with two parents |
| `store.sqlite` | A `ResultStore` with a complete, a twice failed, a repeated and a missing member |
| `coordinator.sqlite` | A `Coordinator` with a registered shard, two attempts and their returns |
| `manifest.json` | Writer source SHA and wheel digest, logical root, the digest of every file and the identities the writer computed |

The writer unpacks the pinned wheel below a scratch root and records every path
below one logical root, so no host path enters a sample. Fixed attempt tokens,
a fixed clock and fixed native scratch names make a rerun repeat every
document. Regenerate with:

```bash
python tests/compat/legacy_writer.py \
    --wheel protrelay-0.1.1-py3-none-any.whl --out tests/compat/legacy
```

The wheel digest is checked before the wheel is imported. `--site DIR` writes
with an existing old install, and without either option the installed package
writes, which the vocabulary snapshot and the candidate comparison use.

## Shards with consumer members

`tests/compat/legacy_extension` is the same sample set written with a registered shard that also
carries top-level members of a consumer: `metadata`, `state`, `artifacts`, `results`,
`outcomes` and a `kind` that is null. Each name is also a member that another document kind
declares; `kind` is the tag member of an explicit document. The 75cc0f72 readers ignored every
top-level member they did not use, so such a shard is a valid historical document and the
installed build reads it by the context of its reader and by its shape. A `kind` that is not a
string is no tag: the shard is untagged version 1, a worker answers it with untagged bytes, and
`test_legacy_extension.py` runs the same shard with `kind` set to a number, a float, a boolean,
a list and a mapping, through the installed build and, with `PROTRELAY_LEGACY_SITE`, through the
old install. A `kind` string names a document kind: the old readers ignored a string too, and the
installed build refuses one that names no kind, and one that names another kind, at the member
`kind`. Regenerate with:

```bash
python tests/compat/legacy_writer.py --extension \
    --wheel protrelay-0.1.1-py3-none-any.whl --out tests/compat/legacy_extension
```

`replay.py` runs every check of the plain sample over it and five checks of its own: the task
identity, `Coordinator.population` over the committed SQLite file, `partial_return` of both
finished attempts and of an attempt whose member receipt never left the worker, and a worker
resume of both. `test_legacy_extension.py` also has the installed build run the same shard
and reread what it wrote.

`tests/compat/extension_sweep.py` adds each member name that another document kind declares to a
legacy document of every kind, one at a time and with four extension values, and reads it through
the public reader of its kind (`members_of` and `task_identity`, `read_worker_results`,
`read_scores`, `read_staged_parents`, `read_observation_summary`, `ResultStore.manifest`).
`test_wire_extensions.py` requires every case to read. `sweep_kind` does the same for a top-level
`kind` member: every value that is not a string reads in every reader, and a string is refused
where it is found. A legacy document merged with the members of another kind is refused exactly
when it also reads as that kind.

## Replay

`tests/compat/replay.py` holds the checks. They read only a scratch copy of the
samples and assert that the installed build:

- reads the worker envelope and recomputes the same `task_id`, `prediction_id`,
  `score_id`, `result_id` and score receipt digest;
- accepts the same attempt again without changing members or counts, and rejects
  a contradictory return, another attempt's return and a changed registration;
- re-emits a score receipt at the same path and at a new path with identical
  bytes, and refuses a different receipt at an existing path;
- stages the same parents into an existing bundle and refuses another manifest;
- consumes checkpoint objects named `objects/<sha256>` through
  `collect_returns`;
- keeps negative and missing outcomes and the observation denominators;
- keeps result identity when artifacts move to new names, and raises the
  original conflict when content, a role or scientific metadata changes;
- changes `score_id` with the evaluator, its parameters, its inputs or the
  parent, and rejects a receipt edited behind its `score_id`.

The installed build also writes the same identities itself, and the same checks
run over its own samples.

### Live replay

Set `PROTRELAY_LEGACY_SITE` to a directory that holds an old `protrelay`
package. `tests/compat/test_live_replay.py` then rewrites the samples with that
install in a subprocess and runs every check over the result;
`test_legacy_extension.py` does the same for the shard with consumer members, and
`test_wire_extensions.py` runs the old install's own readers over every sweep case and requires
the installed build to read each case the old one did. Without the variable the run reports a
skip that names the variable.

## Frozen bytes

`tests/compat/probes.py` runs the adapters on the inputs in
`tests/compat/fixtures` below one root. It hashes every file the adapters write
and the prepared invocation after replacing the root and the installed package
directory by fixed logical paths, and expresses a recorded digest of a written
file as the digest of the normalized bytes. A digest is therefore the SHA-256 of
the bytes the adapter writes at the logical path, and an observation does not
depend on the root. A refresh runs both builds at the same real path in turn:

```bash
python tests/compat/probes.py freeze \
    --legacy-wheel PATH/legacy.whl --candidate-wheel PATH/candidate.whl
```

The scenarios cover ColabFold, OpenDDE, Protenix, Boltz, ESMFold2, LigandMPNN,
the stability scorers, RFD4, BindCraft2, PXDesign, BoltzGen and BioEmu2.
BoltzGen `features.json` is written by the native driver, so the contract pins
the controls that name the driver digests and the driver sources instead.

Placeholder structures come from the mmCIF writer of gemmi. The exact digests of
the structure files are asserted only when the installed gemmi version equals
the recorded one; the placeholder receipt without the structure digest is
asserted for every version.

## Vocabulary

`vocabulary.json` records:

- the roles each adapter emits on its collect fixtures, in emission order. The
  fixtures are complete-state collects over stand-in native outputs for every
  adapter, and the states that change the role list (`rejected`, `failed`,
  `missing`) where an adapter has them. Single-draw and `draw_{draw}_` layouts
  are both recorded, and a batch records each member;
- the key set and `schema_version` of the shard request, worker results,
  checkpoint return, score receipt, staged manifest, observation summary and
  stored manifest, the member and prepared records, and the tables and columns
  of both SQLite files;
- the result states `complete`, `rejected`, `failed` and `missing`, and the
  attempt observation states `pending`, `running`, `terminal`, `unknown` and
  `not_submitted`.

The placeholder receipts of BoltzGen and PXDesign declare
`output_artifact_roles` `placeholder_structure` and, for BoltzGen,
`boltzgen_native_metadata`. The adapters emit `placeholder` and
`native_metadata`. The snapshot freezes this difference as a fact. Changing
either side changes artifact digests, so the choice belongs to a deliberate
change that updates the snapshot with it. The declarations of the two adapters
list the receipt names as aliases that resolve only for the format
`placeholder.json/1` and the direction `to_emitted`
([interfaces](interfaces.md#declared-outputs)).

`checkpoint_return` selects artifacts by role. An exact role string selects
only the role it spells, so existing role lists keep their meaning; a template
entry such as `draw_{draw}_structure` additionally selects every draw of that
role.

`tests/compat/test_declared_outputs.py` shows that the declared output roles of
every adapter equal the emitted roles: the snapshot roles, CPU collect fixtures
for the fold draw layouts and the role literals in the adapter sources are each
declared, and every declared role is emitted by one of them. The same file runs
every legacy replay check with `protrelay.tools.declaration` refusing, which
shows that no identity, hash or legacy reader consults a declaration.

## Documents the readers refuse

The readers accept every document a baseline writer emits and refuse malformed
documents that no baseline writer emits. A refusal is an exception raised
before an identity is computed. The refused shapes are:

- an explicit `null` in a member that is not nullable, and a member of the wrong
  type;
- a `schema_version` that is not an integer, including floats and booleans;
- a missing required member, such as a member of a stored result manifest;
- an extra member in a staged-parent row;
- an explicit `kind` string or `schema_version` that no reader knows (documents without a tag
  are read by type and shape). A `kind` member that is not a string is a consumer extension
  of an untagged document and is read; a `kind` string that names no kind is refused although
  the 75cc0f72 and 20672cd readers ignored it, because an explicit unknown kind is the
  forward-compatibility rejection;
- an untagged document that also holds every member another document kind requires, each valid
  and the members beyond its own kind not empty collections: it is two kinds at once, and the
  reader that is handed it cannot tell which one it is. The 75cc0f72 readers took such a
  document. A name alone is no reason: `metadata`, `state`, `results` and every other member
  name of another kind is an extension unless the whole other document is present;
- an `execution_mode` that is `null` or not one of the known modes.

On mutated baseline documents the current readers accept no document that the
baseline readers refuse. A document that only the baseline readers accept is of
one of the refused shapes above, and no archived or sample document is of a
refused shape. Tightening a reader further, or accepting one of these shapes, is a
deliberate change under the next section.

## Changing a frozen value

A change to a frozen value is deliberate. Keep the old resource byte for byte
and add a new explicitly selected one. When a value must change, refresh the
affected file with the commands above in the same commit and state the reason in
its message. Never rewrite `tests/compat/legacy`: it is evidence of the baseline
build.
