# Experiment directory layout

Give each scientific comparison one directory under
`results/experiments/<study-id>/`. Its index entry links to the study README.
Keep runs from different tools, sites, seeds and controls together when they
answer the same study question. The consuming project chooses the study ID,
scientific protocol and manifest fields.

| Study file | What a reader should find |
| --- | --- |
| `README.md` | The question and links to the plan and handoff. Once observations exist, include the result and its limitations, the sampling unit and denominator, and links to the report, manifest and significant artifacts. |
| `PLAN.md` | Design, inputs and dependencies, controls, sampling unit and endpoints. Identify open choices when the work is a proposal. |
| `HANDOFF.md` | What actually ran, what remains, and where a reader can verify each result. Record zero scientific observations during preparation. |
| Manifest and report | The manifest identifies the protocol, inputs, planned and observed counts, significant artifacts, provenance and physical locators. The report interprets the observations, including missing results and exclusions. |

Keep native files under the study's payload directory or declare an external
payload root. Record member paths relative to that root, with the byte count
and digest for the representation the reader will open. Document how to bind
the root on a new host. For a member inside an indexed file, also record its
offset and length. Preserve original archive identifiers and use the project's
existing reader to resolve them. The convention can be adopted by linking
existing studies and archives in place.

The [worked study](../examples/experiment-layout/results/experiments/paired-protocols/README.md)
uses a synthetic paired comparison and includes a runnable checksum verification.
See [archive readback](archive.md) for the file, byte-range and Git readers.
