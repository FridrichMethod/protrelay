# Native design adapters

Each package under `protrelay.tools.design` exports `prepare(spec, workdir)`
and `collect(invocation, member_id)`. Use a new attempt directory. Prepare
writes native inputs and returns the executable argument vector for a Python
binding. Collect reads the upstream files and returns checksummed artifacts and
a disposition. The worker owns attempts and timeouts. A caller can provide
already prepared native YAML or JSON when its upstream accepts that format.
Portable specifications address input files by artifact role. Raw documents
use the paths their vendor format reads. Use
`protrelay.tools.design.boltzgen.load_yaml` when editing a native design
before submission. It rejects repeated explicit keys in each mapping and
accepts explicit overrides of YAML merge keys. BoltzGen resolves files named
in an included design relative to that design's directory. Preserve the
chain and residue identifiers used by its bond and leaving-atom selections.

BindCraft2 reads a scaffold in the `params.scaffold` field of its
`Scaffold_Framework_RMSD` and `Scaffold_Sequence_Retained_Fraction` filters.

| Tool | Native request | Readback |
|---|---|---|
| RFD4 | Ordered `members`, positive `seed`, native `batch_size`, `recycle_strategy`, and `runtime.bundle_dir`. A member supplies `member_id`, optional `requested_seed`, and either `annotated_cif` or a native `source_spec` with an optional molecular `contract`. | One checksummed generated CIF (`backbone`) per member, sequence, native batch position, Hydra config, and observed precision. Conditioned sources include materialization and chemistry evidence. Supply `binder_chain` for a native output with ambiguous design-chain annotations. |
| BindCraft2 | A protein-only `native` settings object with explicit targets and one bounded trajectory. Choose `endpoint` as `generation` (post-MPNN) or `ranked`. Bind the locked native source and AF2/MPNN weights. | Native trajectory CSV and receipt distinguish an observed filter rejection from missing output. The native endpoint determines which sequences and structures are available. |
| BoltzGen | `native.entities` from the native YAML, explicit checkpoints, molecule data and cache. Optional `controls` supplies geometry, projection mode, target chains, motif residues and fixed atoms. | Validate the executed design-only protocol and retain its native design. For atom14 UNK outputs, provide `binder_length`, `target_sequences` and any `motif_mapping` to label a lossless ALA placeholder derivative for sequence design. |
| PXDesign | `native` design JSON, `binder_length`, and bound `data_dir` and `checkpoints`. Configure `num_steps`, `dtype` and `use_kernels` as needed. This route supports hotspot conditioning. | Validate the xpb chain and create a coordinate-preserving GLY backbone derivative for sequence design. The native structure remains a separate artifact. |

The RFD4 seed belongs to the whole ordered unit. One model invocation consumes
its complete input list, including previously completed members. Its observations
record padded width and actual token counts. Resume with the same seed, width,
condition bytes and order. After each native writer finishes, the observer atomically publishes a digest-bound completion record and any required chemistry inspection. An interrupted unit can admit those complete members and replay missing ones. A single-member unit can
use the same keys directly at the top level. The other three adapters expose
model-side resident drivers to the runtime. Compatible requests share native
model instances but retain individual seeds, inputs and writers.

The RFD4 writer stores values that it leaves undefined as the token `nan`, which
is not a CIF number. Before the chemistry inspection and the digest, the observer
encodes them:

- The B factor of an atom that is not coordinate-conditioned becomes `.`. The
  model computes no B factor: an indexed atom keeps the one of its input atom,
  and an atom that the model adds, to a designed or a source residue, has none. A
  coordinate-conditioned atom without a B factor fails the run.
- The ideal coordinates of a component without them (a single ion) become `?`.
- Missing sequence probabilities and missing rows of the sparse condition and
  reference-coordinate categories are left out, and the vendor loader reads them
  as unspecified. Coordinate group membership says where a row may be missing:
  an absolute coordinate target outside group 0, internal coordinates outside the
  positive groups, a reference coordinate outside any condition or on an unindexed
  guide atom. A chain centroid is missing for a whole chain or for none of it.

Coordinates, occupancies and every other token keep their spelling; any other
non-finite value fails the run. The writer's own file stays next to the structure
with the suffix `.vendor`, and the batch observation records its digest and the
number of encoded values under `missing_values`. The `backbone` role keeps the
`raw_native` mode: no value differs from the writer's.

gemmi reads a missing B factor as 20.0 and biotite as 0.0, so read it from the raw
token or with `protrelay.analysis.structure.read_structure`, which keeps it NaN.
The vendor loader also reads it as 0.0, so a structure that RFD4 writes again from
an encoded input states 0.0 where the input had `.`.

The RFD4 source contract carries the raw atom inventory, authored formal charges,
bonds, required CCDs and optional explicit target selections. For a constrained
unindexed binder, the campaign declares the hotspot author chain and residues,
optional Cys exclusion, spacer labels, and fixed atom and residue masks. The
native program applies its own contig and condition language. A pre-annotated
file uses its existing annotations without source reconstruction.

Call `protrelay.tools.design.rfd4.verify_source_projection(path)` with the path
to a source mmCIF to check its RFD4 label and entity mapping before native
materialization. The CPU operation checks protected literal atom and chemistry
fields and resolves both endpoints of each authored connection against the atom
inventory. It performs the projection in memory and returns `None` on success.

Source and model locks (`lock.json`), installation recipes and applicable license
texts live beside each adapter. Model environments are provisioned separately from
the CPU wheel, and the wheel ships no frozen environment resolution: an operator
supplies one to `protrelay install --apply`, and the repository keeps a standard set
under [examples/resolutions](../examples/resolutions/). Native implementation and
source-level regression fixtures provide no current GPU qualification for a changed
runtime.

A BoltzGen binding pairs the native design checkpoint, configuration-time folding
checkpoint and molecule archive with the corresponding registered asset roles.
The native molecule path retains its ZIP filename. The design stage records the
checkpoint on the instantiated prediction task. For PXDesign the adapter checks
the design checkpoint, the three evaluator prerequisites, the CCD pair and the
cluster file at their actual cache locations. The native config receives explicit
CCD and cluster paths. A cache layout may contain links or distinct files with
identical bytes.
