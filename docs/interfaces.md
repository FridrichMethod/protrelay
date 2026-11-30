# Adapter and worker interfaces

Each tool package exports prepare(spec: dict, workdir: Path) -> NativeInvocation
and collect(invocation: NativeInvocation, member_id: str) -> ToolResult. Where
a family supports variants, name the variant in the spec. Use absolute host paths
for prepared inputs, outputs and packaged drivers. NativeInvocation.argv follows
the binding's entry point (for example, the interpreter for a Python driver).
Keep site names and campaign policies outside adapters. A JSON object representation
of each shared record uses its dataclass fields. Passing native options is supported
where the upstream interface allows it. Keep failed, missing and rejected distinct.

The shared runtime exports launch(binding, invocation, *, timeout) for an existing
binding. The installed CLI exposes protrelay worker SHARD; local and Slurm use
that same entry point. Execution owns shard schema, dispatch and ownership.
Pipeline owns lineage, ingest, per-parent results and export. Record content
digests and protocol inputs in identity keys; physical paths are locators.
