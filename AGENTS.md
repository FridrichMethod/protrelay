# ProtRelay

ProtRelay owns target-independent tool adapters, runtime bindings, shard execution,
lineage and measurements. Place native preparation, invocation and readback together
under the tool family. Use one public implementation per purpose. Consuming
repositories own their runtime bindings, Kit projects, site profiles, targets,
thresholds, controls and study permissions. Use portable examples to document
the public interfaces.

Install the CPU distribution independently of native environments. Package driver
resources with their adapters. Bind existing installations explicitly. Never modify
a project installation to run a test. Keep workers, ordinary Slurm jobs,
controllers and container launchers independent of sherlock-kit. Only the optional
sherlock-kit integration uses the external `shk` CLI (minimum 0.13). Discover
it through `KitClient`, keep site profiles explicit and follow site rules.
Billed or live work requires explicit authorization. Python requirements for
native drivers follow their upstream environments. Adapters default to
`use_kernels="auto"`: each serves the allocated
GPU with the fastest kernel route its compute capability and dtype admit, after an
isolated smoke, and records that route ([kernel routes](docs/environments.md#kernel-routes-by-compute-capability)).

Give each writer a separate ignored .worktrees/ checkout. Preserve unique outputs.
Write English ASCII project text. Test installed distributions outside the checkout.
Distinguish fixture evidence, actual runtime execution and native GPU qualification.
An acceptance run proves only that the deployed environment runs on the GPU models its
jobs may be scheduled on; `tests/` establishes the correctness of inputs and outputs
([acceptance rules](docs/slurm.md#acceptance-rules)).
Start with the [guide index](docs/README.md).
