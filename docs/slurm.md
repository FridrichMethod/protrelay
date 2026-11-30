# Remote workers

A workstation dispatches disjoint finite shards to configured Slurm resources through
the public `shk` CLI. Install a supported upstream Git release into a separate local
environment or bind an existing executable. A deployment supplies its remote worker
executable, installation bindings and Kit configuration. The CPU package installs
independently. Version negotiation accepts sherlock-kit 0.13 and newer releases.
Each dispatch records the version line, executable and source identity reported by
the installation. Responses use schema version 1.

## Offline request

With a compatible local Kit executable, the following commands validate the complete
batch request through `shk submit --dry-run`. They read the example deployment
configuration shipped in the wheel. To validate a deployment, pass the path
to the consuming project's site profile.

```sh
python -m protrelay.execution.slurm dry-run sherlock --shk /path/to/shk
python -m protrelay.execution.slurm dry-run marlowe --shk /path/to/shk
python -m protrelay.execution.slurm dry-run ./configs/sites/sherlock/profile.json --shk /path/to/shk
```

The [packaged site templates](../src/protrelay/execution/slurm/profiles)
declare the Kit project, partition, billing, requeue behavior and runtime-binding
file. The example account and scratch paths are for offline validation. In the
consuming repository, set `kit_project` to the directory containing its
`sherlock-kit.toml` and
`runtime_bindings` to its tool binding map. The site profile resolves both
paths relative to its own directory. An empty map provides zero eligible tools.
A site supported by another Kit release uses the same JSON profile format.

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

## Worker dispatch, recovery and return

1. Load a `SiteProfile` and construct `KitClient(profile, executable)`. Its
   `capacity(job)` reads the union of configured partitions for the job shape.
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
   artifacts by content digest and admits partial terminal returns. Supply a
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
