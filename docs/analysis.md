# Coordinate, confidence and diversity measurements

## Coordinate correspondence

`protrelay.analysis.structure.read_structure` reads one model and requires unique
author chain IDs. A B factor that an mmCIF does not give, such as that of an atom
a design model added, is NaN instead of gemmi's default of 20.0. Write such a
structure with `mmcif_document` (".") or `pdb_text` (blank). Reading such a PDB with
gemmi gives 0.0, and an mmCIF without any B factor column still reads as 20.0. An mmCIF
with a missing B factor needs unique integer `_atom_site.id` values. Select chains by
their IDs. A residue ID consists of its author
number and insertion code, for example `"54A"`. `coordinates` extracts one named
atom per amino acid; `select_coordinates(chain, residue_ids, atom_names)` extracts
a residue-major ordered selection. `backbone_coordinates` uses N, CA, C, O.
An absent selected atom, unresolved alternate location or duplicate ID fails the
selection. For positional correspondence across two structures, the caller checks
the ordered sequences or supplies explicit residue pairs before fitting.

```python
from protrelay.analysis.structure import (
    coordinates, fitted_pose_rmsd, pair_geometry, read_structure, residue_sequence,
    protein_residues,
)

model = read_structure(prediction)[0]
design = read_structure(parent)[0]
assert residue_sequence(protein_residues(model["P"])) == residue_sequence(protein_residues(design["X"]))
rmsd_A = fitted_pose_rmsd(
    coordinates(model["T"], model_core), coordinates(design["R"], parent_core),
    coordinates(model["P"]), coordinates(design["X"]),
)
contacts = pair_geometry(model["P"], model["T"], contact_cutoff=4.5)
```

`fitted_pose_rmsd` fits a proper rotation and translation to the matched anchors,
then measures the second atom selection in that frame. The anchors must span at
least a plane. `rmsd(p,q,align=True)` measures self-aligned shape. Length units
are angstroms. `pair_geometry` measures distinct residue contacts, heavy-atom
contacts strictly below the given distance and severe van der Waals overlaps
strictly greater than the specified overlap cutoff. Its selected atoms can be
restricted, for example to `atom_names=("N","CA","C","O")`.

## Token confidence

`protrelay.analysis.confidence.confidence_metrics` takes a square residue-token
PAE matrix in angstroms, a pLDDT vector with declared scale and a token map
with role, polymer, chain instance and residue ID. The adapter aligns native
axes to this map before calling the measurement. The keyword arguments
`binder_role` and `target_role` select the first and second protein roles.
`plddt_scale` declares the units of the input vector: `"0-1"`, `"0-100"` or
`"unknown"`. It defaults to `"0-100"` and is never inferred from the values, so a
caller that holds fractions declares `"0-1"`; a vector outside the declared scale
is refused. pLDDT output uses 0-100 units and `raw_plddt_units` echoes the scale.
An unknown scale is never guessed: the entry validates the axes, reports no pLDDT
measurement, sets `plddt_units` to `None` and marks `availability["plddt"]` as
`"unknown_scale"`. Missing PAE and missing pLDDT give
independently unavailable measurements. Invalid numeric values on the selected
PAE/protein axes raise an error.

`confidence_metrics_from_reading(reading, *, binder_role, target_role, pae_cutoff,
low_confidence_threshold, interface_residues=None, comparison="<",
frame_policy="ignore", instances=None)` measures the `ConfidenceReading` returned by
`protrelay.tools.fold.read_confidence`. Token map, PAE, pLDDT, frame mask and
pLDDT scale come from the reading, so a 0-1 value of 0.9 is reported as 90 and no
scale is assumed. The thresholds are required keyword arguments because the
consumer owns them. Roles are token labels: role names when
`reading.addressing == "role"`, instance IDs when it is `"instance"` (a repeated
role is not an address). The reading is refused when it carries no instance map,
when a token does not map to its declared instance, when a role is not a declared
label, or when its PAE or frame mask contradicts the declared availability. A
reading from `describe_confidence` has no instance map and is measured only when
the caller supplies the trusted `{instance_id: role}` map as `instances`; the map
must agree with every token and with the map of a reading that has one. The
result states under `confidence_source["content_verification"]` whether the
reading comes from a verified draw (`draw-files-verified`) or has no draw
evidence (`no content-verification evidence`).
A missing PAE gives unavailable ipSAE and PAE statistics while pLDDT is still
measured. A missing frame mask follows `frame_policy`: `"ignore"` scores every
row and `"valid_rows"` gives a missing score.

The result holds every key of `confidence_metrics` with the same values as the
array entry on the same inputs. It adds `evaluator`, `producer`,
`plddt_definition`, `parameters` (roles, cutoffs, comparison, frame policy,
interface residues, formula), `inputs` (`confidence_group_digest`) and
`confidence_source`, which echoes the evidence of the reading: producer, variant,
model, revision and where each comes from: `observed` (the checkout revision the worker
checked), `binding` (the model name the binding declared), `declared` (the caller's
statement) or `unknown` (`model_basis`, `revision_basis`), layout, pLDDT definition and scale, PAE unit and availability,
pair ipTM and frame availability, global ipTM and pTM, draw, native rank, result
state, group digest, addressing and the instance map. The consumer persists
these fields with its measurement. A pLDDT of definition `native_token` and one
of definition `atom_mean` are not comparable across producers.

`interface_residues` takes any iterable of residue IDs, a list, a set, an iterator or a
generator, and the token stream of the array entry takes any iterable of token maps. Each is
read once: the interface that is measured and the `interface_residues` of `parameters` are the
same residues, and an empty iterable is an empty selection, which differs from `None`. The array
entry checks the cutoff, comparison, frame policy, pLDDT scale and threshold before it reads
the token stream, and reads a residue selection where it applies it, so a call that is invalid
in two ways raises the exception of the published entry: a `ValueError` for the invalid
argument, not a `TypeError` for a stream or selection that cannot be read.

The recorded `interface_residues` is canonical: the unique residue IDs as strings, integer IDs
in numeric order followed by any other ID in text order. The order, the repeats and the
container of the call (a list, a set, a generator) therefore do not change the record, and a
set of strings gives the same serialized Measurement under every `PYTHONHASHSEED`.

For each aligned residue, ipSAE retains partner residues satisfying the PAE
cutoff. With partner count n, use d0 = max(1, 1.24 * (max(26,n)-15)^(1/3)-1.8).
Average 1/(1+(PAE/d0)^2) over retained partners, with a zero score for a row
containing zero partners. Take the maximum row score within each direction.
The report includes the winning partner count, both directional scores and
their minimum. Pair mean and quantiles include all partners on the eligible
rows. `comparison="<"` and `frame_policy="ignore"` use the strict-cutoff
definition. `comparison="<="` includes equality. Both comparisons accept finite,
nonnegative cutoffs. At zero, `"<"` selects no partners and `"<="` selects only
partners with exactly zero PAE. With `frame_policy="valid_rows"`,
`has_frame` selects the aligned rows independently in each direction; the partner
axis stays complete. A missing mask or an empty eligible direction gives a
missing score. The result identifies the formula, units, threshold, comparison
and frame policy.

## Structural diversity

`protrelay.analysis.diversity.tmalign(left_path, right_path, left_chain="X",
right_chain="B", executable="/path/to/TMalign")` extracts the selected protein
C-alpha coordinates in residue order to temporary PDB files. The native
text format uses three decimal places for coordinates. The report includes
both input SHA-256 identities and author residue lists, native executable
identity and reported version, aligned length, lengths, and paired `tm_scores`
and `coverage` arrays in left/right order. Each coverage is aligned length
divided by its own chain length.

`single_linkage(member_ids, comparisons, minimum_tm=..., minimum_coverage=...)`
requires one score record per unordered pair. An edge requires both TM-scores
and both alignment coverages to reach the caller's cutoffs. The lexically
first member names each connected component. `cluster_foldseek` accepts
a mapping of member IDs to (structure path, chain ID), explicit TM and
coverage cutoffs, an executable and a finite timeout for the native
easy-cluster process group. It reports each input's representative, validates
all members against the input aliases and uses Foldseek two-sided coverage.
A missing executable raises FileNotFoundError. The consumer owns the choice
of thresholds and the scientific interpretation.

`cluster_foldseek_report` takes the same arguments and returns a JSON-ready mapping that
holds the map of `cluster_foldseek` under `assignments` and the record of the run:

| Member | Content |
| --- | --- |
| `evaluator` | `foldseek-easy-cluster-v1` |
| `executed` | False for an empty input set, which runs nothing and needs no executable |
| `executable_sha256` | SHA-256 of the resolved executable, `null` when nothing ran |
| `software_version` | First line of `foldseek version`, `null` when the executable reports none or nothing ran |
| `parameters` | `minimum_tm`, `minimum_coverage`, the fixed `alignment_type` 1 and `coverage_mode` 0, `threads` and `timeout_s` |
| `inputs` | One row for each member in member order: `member`, structure `sha256`, `chain` and the `author_residues` extracted in order |
| `input_set_digest` | The identity digest of the `inputs` rows, independent of the order the caller listed the members |

`cluster_foldseek` returns the plain map unchanged and neither hashes nor probes the
executable. The report is a separate record; store it next to the clustering result, not
inside a published row.

## Measurement projection

`protrelay.analysis.measurement` turns persisted scalar results into
`protrelay.contracts.Measurement` records. A projection reads a result and returns
records; it changes neither the result nor any published document, so scores, receipts and
identities keep their values.

A `Measurement` has `name`, `value`, `units`, `evaluator`, `parameters`, `inputs`,
`availability` and `reason`. `inputs` are `name=digest` strings. The `availability` is one
of three states:

| State | Meaning | Value |
| --- | --- | --- |
| `measured` | The evaluator produced the value | A finite number; zero and negative values are values; a boolean is refused |
| `not_applicable` | The configuration makes the quantity undefined, for example an interface pLDDT without an interface selection | `None` |
| `unavailable` | An input needed for the quantity is missing | `None` |

`reason` says why a value is absent (`pae_unavailable`, `plddt_unknown_scale`,
`plddt_unavailable`, `frame_mask_unavailable`, `no_eligible_frame_rows`,
`one_direction_unavailable`, `no_interface_selection`, `empty_interface_selection`,
`missing_in_outcome`, `not_measured`). Under the `valid_rows` frame policy,
`frame_mask_unavailable` marks a reading whose producer defines no frame mask (frame
availability `unavailable` or `absent`), and `no_eligible_frame_rows` a mask that exists but
selects no row for the direction; both leave the record in the denominator as `unavailable`.
A record built from six fields reads as `measured` for a value and as
`unavailable` for `None`.

A `Measurement` validates when it is built. A value is `None` or a finite integer or
floating-point number; numpy integer and floating scalars (`np.int64`, `np.float32`,
`np.float64`) are accepted and stored as Python `int` and `float`, so a numpy value and the
Python number it stands for give equal records, equal documents and equal identities. A
`bool` (including `np.bool_`), NaN and infinity are refused, and so is an integer beyond the
float range. The availability must agree with the value, so
`dataclasses.replace(record, value=None)` of a measured record raises; change the value and
the `availability` together. A record pickled with the six original fields (no `availability`
or `reason`) unpickles as `measured` for a value and `unavailable` for `None`, with an empty
reason; a pickled state that is not a valid record is refused. `dataclasses.asdict` of a
record has eight members (`name`, `value`, `units`, `evaluator`, `parameters`, `inputs`,
`availability`, `reason`). A record whose digest or identity is persisted uses the wire
document form of `measurement_document`, which carries the same eight members and the
explicit `kind` and `schema_version`, not the output of `asdict`.

Units are `dimensionless`, `fraction` (0 to 1), `plddt_0_100`, `angstrom` and `count`.
A value outside the closed range of its unit is an error. A projection always returns
one record for each declared scalar, whatever its state, so a missing observation stays in
the denominator and a negative observation stays a value.

| Function | Source | Records |
| --- | --- | --- |
| `project_confidence(result)` | `confidence_metrics_from_reading` | The 18 scalars: `ipsae_forward`, `ipsae_reverse`, `ipsae_min`, `ipsae_n0_<direction>`, four `pair_pae_<direction>_*` for each direction, `binder_plddt`, `target_plddt`, `binder_interface_plddt`, `binder_interface_residue_count`, `binder_low_confidence_fraction` |
| `confidence_measurements(reading, **arguments)` | A `ConfidenceReading` | Measures with `confidence_metrics_from_reading`, then projects |
| `restore_selection(record, reading)` | A confidence record and its `ConfidenceReading` | The token axes of the record's selection |
| `project_pair_geometry(record, inputs=...)` | `pair_geometry` | `min_distance_A`, `max_vdw_overlap_A`, `contact_atom_pairs`, `severe_overlap_atom_pairs` |
| `project_tmalign(record)` | `tmalign` | `tm_score_left`, `tm_score_right`, `coverage_left`, `coverage_right`, `aligned_length` |
| `project_rmsd(value, mode=..., inputs=...)` | `rmsd`, `fitted_pose_rmsd` | `rmsd_A` under `kabsch-rmsd-v1` (`aligned`), `fixed-frame-rmsd-v1` (`fixed`) or `fitted-pose-rmsd-v1` (`fitted_pose`) |
| `project_outcome(outcome, units=...)` | A persisted `ParentOutcome` | One record for each key of `measurements`, in name order |

The name of a confidence or geometry record is the key of the result it comes from, with
the value of that key. The `parameters` of a record state what defines it: the roles of the
direction (`row_role` supplies the frames and `column_role` the partners), `pae_cutoff_A`,
`comparison`, `frame_policy`, `formula` and `pae_unit` for ipSAE, the cutoff and comparison for a
PAE coverage, the frame policy for PAE statistics, and for pLDDT the `plddt_definition`, the
declared scale `plddt_scale_declared`, the reported scale `plddt_scale_reported` and the
low-confidence threshold. Every confidence record also names the producer, variant, model and
revision with their bases, draw, native rank and the `content_verification` label of the reading. The input
identity is `confidence_group_digest`; a reading without draw evidence has no input digest and
says `no content-verification evidence`.

A role label is not an instance: two readings of the same native files can name different
instances `binder` and `target`, and their scores then differ. Every confidence record
therefore carries the selection it was computed on under `parameters["selection"]`:
`addressing` (`role` or `instance`), the `instances` map `{instance_id: role}` of the reading,
and for the `binder` and the `target` side its `label`, the `instances` behind the label, the
`token_count` and the `token_indices_sha256` (`identity` of the ordered token indices) of
its token axis. A directed record (`ipsae_forward`, `ipsae_reverse`, their partner counts and
the PAE statistics) adds `row_instances` and `column_instances`, the instances that supply the
frames and the partners; `ipsae_min` names both directions. The records of the interface
(`binder_interface_plddt`, `binder_interface_residue_count`) add `interface_instance`, the
binder instance to which `interface_residues` refer. Two records of the same native files with
a different binder instance, direction or interface selection therefore differ in `parameters`
as well as in `value`. `project_confidence` refuses a result whose reading lost its instance
map or addressing.

`restore_selection(record, reading)` rebuilds the token axes of a record from the
`ConfidenceReading` of its native group: it returns the token indices of the `binder` and the
`target` side and, for a directed record, of the `rows` and the `columns`. Every refusal is a
`ValueError`: a record without a selection, a selection that is not in the shape above (a
member missing or of the wrong type, rows without columns or without a direction), a record
without a `confidence_group_digest` input, a reading whose group digest or instance map
differs from the record, an instance without tokens in the reading and a token axis whose
count or digest differs. A record without the digest input, which is what a measurement of a
reading without draw evidence has, is refused because the native group it was computed on
cannot be verified; the restore never falls back to checking only the token axes of whatever
reading it is given. A record of a document that carries no selection is read and written back
byte-for-byte like any other record; no reader adds to or drops a member of its `parameters`.

The pLDDT scale comes from the reading. `project_confidence` refuses a result that carries no
`confidence_source`, which is what a bare `confidence_metrics` call returns, and a result whose
`raw_plddt_units` differs from the scale of its reading. A 0-1 reading of 0.9 and a 0-100
reading of 90 give the same `binder_plddt` of 90 in `plddt_0_100`. An unknown scale gives
unavailable pLDDT records with the reason `plddt_unknown_scale`.

An array, a mapping or categorical evidence keeps its own type
and is not projected: token indices and the instance map of a confidence result, the
`contact_residue_pairs` of `pair_geometry`, the `single_linkage` and `cluster_foldseek`
membership maps, and boolean decisions such as `disposition`. `project_pair_geometry` and
`project_rmsd` need the digests of the structures the caller read, because these functions see
coordinates and not files; `project_outcome` takes its inputs from the outcome and adds the
`parent_id` and `prediction_id`. `units` of `project_outcome` maps measurement names to the
consumer's units; a name without one has the units `unspecified`, and a name that is not a
measurement of the outcome is an error.

### Sidecar document

`measurement_document(measurements, source=None)` returns the explicit `measurement_set` document
(`kind`, `schema_version` 2, `measurements`, optional `source`) of any records.
`read_measurement_document(path_or_document_or_text)` reads it as a list of `Measurement`
records, refuses an untagged document, a wrong kind or version, an unexpected member in a record
and a record whose state contradicts its value. A consumer writes the serialized document next
to the result it describes; a published score receipt or result row is never rewritten.
