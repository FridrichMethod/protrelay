# Slurm workers

## Run a shard in your allocation

On the compute node, put the installed `protrelay` on `PATH` and make the
shard, its inputs and its bound tool installation accessible. The manifest's
`output_dir` must be writable there. The same command runs on a workstation.

```sh
protrelay worker "/path/to/shard.json"
```

You can also pass the [worker script](../examples/slurm/worker.sh) and the
manifest path to your site's submission command, with the account, partition,
resources and time limit selected by your project. To try the script on a
workstation or inside an existing allocation, download it and run
`sh worker.sh "/path/to/shard.json"`. The script uses only the installed
worker. The [worker guide](execution.md) includes a runnable CPU shard.

## Dispatch through sherlock-kit

For workstation-driven remote dispatch, monitoring, recovery and collection,
ProtRelay includes an optional Python adapter. The consuming project supplies
its `shk` executable (sherlock-kit 0.13 or newer), site profile and remote
worker installation. Constructing a `KitClient` checks the executable version.
Each dispatch records the version line, executable and source identity. Kit
responses use schema version 1.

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
protrelay sherlock-kit dry-run deployment/sherlock/profile.json --shk /path/to/shk
```

Both `protrelay slurm dry-run FILE` and
`python -m protrelay.execution.slurm dry-run FILE` accept the same
`--shk` option. Use `--project-dir DIR` to override `kit_project`.
To migrate a bare `sherlock` or `marlowe` argument, replace it with the path
to your copy of `profile.json`. Replace `SiteProfile.example(site)` with
`SiteProfile.load(Path("deployment") / site / "profile.json")`.

Read the bound Kit's `shk --site SITE rules workstation` before site work. For
Sherlock, verify the user's existing master with the project Kit's doctor, then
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
client = KitClient(profile, "/path/to/shk")
```

`SlurmBackend` implements the [backend protocol](execution.md#execution-backends):
`submit` and `status`, the batched `status_many`, and `collect`, which refuses until the
backend has a `ReturnLocation` (or the campaign passes a collector). It depends on
`protrelay.contracts.attempts` and is the Kit implementation behind
`protrelay.integrations.sherlock_kit`. The modules of `protrelay.execution.slurm` and
`python -m protrelay.execution.slurm` remain as compatibility imports of the same objects.
The worker and the coordinator do not import either package, so a workstation or allocation
without Kit never loads them.

1. Call `client.capacity(job)` to read the union of configured partitions
   for the job shape.
   Supply eligible tools/protocols and resource observations to the coordinator.
   Use `SlurmBackend(client, prepare)` for that site's dispatch callbacks.
2. The coordinator writes each shard, owner and unique attempt token to its
   database before calling the backend. Its preparation callback receives an
   `Assignment`. Call `stage_workers(client, assignment, remote_inputs=...,
   remote_outputs=..., local_scratch=...)` with existing input and local scratch
   roots. It verifies registered inputs, translates artifact locators, checks
   task identity and pushes one attempt-scoped tree through Kit. The returned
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
   `returns` directory per element, the absolute `remote_kit` and `site`:
   Kit writes SHA256SUMS for the selected export after successful scoring.
   For a registered checkpoint use the consumer scorer's publish flag or
   `checkpoint_return(envelope, config, derived=member_scores)` to attach the
   compact score artifacts to the worker envelope. The worker publishes an
   initial snapshot and refreshes it after each result. A site scorer publishes
   the final evaluated snapshot. A pointer switch exposes a complete SHA256SUMS
   and envelope together, even after an interruption. Snapshot directories
   share immutable objects via hard links and live under the attempt's return
   root until its receiving evidence is settled.
   Raw model files stay in their registered location. The site's `collect`
   callback fetches each element's snapshot, verifies ownership, rebinds local
   artifacts by content digest and admits partial terminal returns. It reads each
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

See the [Kit command contract](https://github.com/FridrichMethod/sherlock-kit/blob/v0.13.0/docs/cli.md),
[placement guide](https://github.com/FridrichMethod/sherlock-kit/blob/v0.13.0/docs/campaign-throughput.md)
and [site configuration](https://github.com/FridrichMethod/sherlock-kit/blob/v0.13.0/docs/install.md).
