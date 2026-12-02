# Coordinate, confidence and diversity measurements

## Coordinate correspondence

`protrelay.analysis.structure.read_structure` reads one model and requires unique
author chain IDs. Select chains by their IDs. A residue ID consists of its author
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
`plddt_scale` declares the units of the input vector: `"0-1"`, `"0-100"` (the
default) or `"unknown"`. pLDDT output uses 0-100 units and `raw_plddt_units`
echoes the declaration. An unknown scale is never guessed: the entry validates
the axes, reports no pLDDT measurement, sets `plddt_units` to `None` and marks
`availability["plddt"]` as `"unknown_scale"`. Missing PAE and missing pLDDT give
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
model, revision, layout, pLDDT definition and scale, PAE unit and availability,
pair ipTM and frame availability, global ipTM and pTM, draw, native rank, result
state, group digest, addressing and the instance map. The consumer persists
these fields with its measurement. A pLDDT of definition `native_token` and one
of definition `atom_mean` are not comparable across producers.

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
