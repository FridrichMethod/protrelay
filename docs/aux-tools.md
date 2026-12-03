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
Use `sequence_view(result).draw(group, draw_id).sequences` for chain-separated readback. A draw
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
