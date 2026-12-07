# Sequence design, alignments, ensembles and stability

Each package exports prepare(spec, workdir) and collect(invocation, member_id).
The worker resolves spec.runtime from the site's native binding. Collect returns
a ToolResult with per-member artifacts and native metadata. Each tool package
contains its deployment instructions and source/model references.

## LigandMPNN

Supply a PDB or mmCIF backbone, chains_to_design, positive seed, and fixed_residues
or redesigned_residues (PDB chain and author numbering). The omit_AA string
defaults to empty. The consumer chooses residue exclusions. Use batch_size,
number_of_batches and temperature, or a draw_plan containing count, batches,
seed_offset and temperature per group. Each group starts its own native RNG
schedule after the model has loaded; its native seed is the base seed plus the
offset (either sign) and lies in 1..2147483647. The adapter reads the original FASTA
and verifies the native record and numbered draws against the prepared structure.
Use `sequence_view(result).draw(group, draw_id).sequences` for chain-separated readback; it
calls `designed_sequences`, which the package exports next to prepare and collect. A draw
may change only the residues the request released for design: collect refuses a draw
that changes a fixed residue, a residue outside redesigned_residues or a chain that is
not designed, and names the chain, the position and the residue.
Only compatible requests share the native checkpoint. A resident session
can contain multiple separate native invocations.

## ColabFold

Supply ordered chains with id and sequence. For a local alignment include
a3m in each chain and select mode unpaired or paired. Normalized paired
rows carry explicit matching key= identifiers; query-only writes one row
per chain. The CLI worker can run all three paths offline. For example,
the following spec gives two alignments for two molecular instances that
share a sequence.

```json
{"mode": "query-only", "chains": [{"id": "A", "sequence": "DAAG"}, {"id": "B", "sequence": "DAAG"}]}
```

Set search=true explicitly to request remote alignments and specify the
provider endpoint and declared db_revision. The cache key includes mode,
chain order, query, provider and actual search settings. Ticket IDs survive
polling interruptions. The journal retains original archive bytes and row
pairing decisions. Offline mode permits reuse of verified downloads.
Campaign owners set their permission policy for external queries.

## A3M alignments

`protrelay.tools.a3m` reads and checks the A3M alignment inputs of the tools: ColabFold
`chains[].a3m`, BioEmu2 `msa`, and the `paired`, `unpaired` and Boltz `native`
alignments of the [fold tools](fold.md). It uses the standard library only. A Protenix
`templates` search alignment (`.a3m`, `.hhr`) is outside these rules: preparation checks
its suffix and that it is nonempty, and the native reader parses it.

A record is a `>` line with a nonempty identifier, followed by sequence lines of
letters, `-` and `.`. Trailing whitespace is dropped from every line and blank lines
are skipped. A `#` line is skipped before the first record and refused after it. A
NUL character is refused. The first record is the query and equals the requested
sequence exactly. Every record has one aligned column per query residue: uppercase
letters and `-` are columns, lowercase letters and `.` are insertions.

| Function | Result |
| --- | --- |
| `a3m_records(text, *, anonymous=False)` | The `(identifier, sequence)` records. `anonymous` admits an empty identifier. |
| `validate_a3m(text, query)` | The canonical text, one identifier line and one sequence line per record. |
| `read_a3m(path, query, *, sequence_only=False)` | The identifiers and the aligned rows of a file. `sequence_only` admits an empty identifier and drops `.` from every row; Boltz reads its `unpaired` rows this way. |
| `validate_paired_a3ms(alignments, sequences)` | The canonical text of two or more alignments whose homolog rows state the same `key=<token>` identifiers, unique within an alignment, in the same order. ColabFold checks supplied paired alignments this way. |
| `validate_paired_alignments(sources, queries)` | The `(key, row)` pairs of two or more `.a3m` files by protein instance, the query first under key -1. Every homolog row states exactly one `key=N`, a positive integer that is unique within its file, and aligns at least one residue; the keys agree in order across the files. The fold tools check `paired` alignments this way. |

Every refusal is a `ValueError`.

## BioEmu2

Pass components, local msa paths keyed by protein instance ID,
reference_structure, and a chemistry_contract containing the reference
source_sha256 and atom_order rows. Each atom row records chain, residue
number, residue name, atom and element. The driver checks the installed
source and model, the reference atom order and per-chain inputs.

A profile declares precision, batch_size, num_steps and seeds. Equilibrium
specifies samples_per_seed with disjoint native batch seed ranges.
Propagation specifies trajectory_steps and lag_time_ns. Output roles include
topology, native trajectory, reference coordinates, raw coordinates in nm,
times in ps, atom maps and physicality per seed. The consumer interprets
the ensemble. A published native sampler result and a complete worker
run are separate evidence.

## Absolute stability

Specify variant esm3dg or saprotdg, one structure and a chain. Complex
mode takes binder_chain and target_chain. Ensemble may be augmented (default)
or plain. The three checkpoint predictions, their mean and sample standard
deviation are retained with consumed-structure evidence. The units are
kcal/mol. Complex output dg_AB estimates complex folding stability.

The colabfold.quality.alignment_quality reader reports per-alignment coverage,
duplicate rows and a gap-aware inverse-neighbor effective count with an
explicit identity threshold and a deterministic bound on the number of rows.
