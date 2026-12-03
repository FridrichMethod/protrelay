# Handoff fixtures

Tiny, hand-checkable inputs for the LigandMPNN structure conversion, FASTA reader
and checkpoint object views. They are fixture evidence only: no native tool
produced them and they say nothing about model behavior.

All files are ASCII text. Every mmCIF file was written by one small script that
emits one `_atom_site` loop with the columns group_PDB, id, type_symbol,
label_atom_id, label_alt_id, label_comp_id, label_asym_id, label_entity_id,
label_seq_id, pdbx_PDB_ins_code, Cartn_x/y/z, occupancy, B_iso_or_equiv,
auth_seq_id, auth_comp_id, auth_asym_id, auth_atom_id and pdbx_PDB_model_num.
Occupancy is 1.00 and B is 20.00 unless stated.

Geometry rule: residue k (0-based) of a chain has N, CA, C at x = 3.8k - 1, 3.8k,
3.8k + 1 and O at (3.8k + 1, +1), all at z = 0. The chain's y offset is 0, 10, 20
for its first, second and third chain. A residue therefore reads off its index at a
glance, and a swapped chain or number shows up as a different coordinate. Ligand and
ion atoms are placed by hand: ACT at (5, 5, 0), (6, 5, 0), (4.5, 6, 0), (4.5, 4, 0)
and MG at (8, 5, 0).

| File | Purpose | Content |
| --- | --- | --- |
| multichar_chains.cif | Multi-character author chains and an explicit chain map | Author chains AA (ALA GLY SER, label asym A), A (VAL LEU, label B) and BB (LYS ASP, label C). AA and BB cannot be PDB chains; A keeps its ID. The converter maps AA to B and BB to C. |
| negative_insertion.cif | Negative author numbers and insertion codes | Chain A, residues author numbers -2, -1, 0, 1, 1A, 1B, 2 (ALA GLY SER VAL LEU ILE THR); label_seq_id runs 1 to 7. |
| identical_chains.cif | Chains with identical sequences | Chains A and B, both ALA GLY SER, at y = 0 and y = 10. |
| ligand_mg.cif | Ligand and magnesium | Chain A: ALA GLY. HETATM acetate ACT 101 (label asym B, 4 atoms) and MG 102 (label asym C), both with author chain A. |
| label_auth.cif | Label versus author identifiers | Author chain P: ALA GLY SER, author numbers 10 to 12, label asym A and label_seq_id 1 to 3. Author chain Q: VAL LEU, numbers 20 and 21, label asym B. MG 300 in author chain P has label asym C and no label_seq_id. |
| shared_author_chain.cif | Two label chains in one author chain | Author chain A holds label asym A (ALA GLY, author numbers 1 and 2, label_seq_id 1 and 2, y = 0) and label asym Y (SER VAL, author numbers 3 and 4, label_seq_id 1 and 2, y = 10). The PDB chain A carries all four residues, so a native request that designs chain A designs them all. |
| altloc_models.cif | Model and alternate-location policy | Two models. Model 1: GLY 1, ALA 2 whose CA has conformer A (occupancy 0.40, y = 0.0) and conformer B (occupancy 0.60, y = 0.5). Model 2 repeats it shifted by +50 in x. |
| microheterogeneity.cif | Several residue names at one residue identity | Chain A: ALA 1, then author number 2 held by SER (conformer A, occupancy 0.40, with OG) and THR (conformer B, occupancy 0.60, with OG1 and CG2), then GLY 3. The conformer policy decides the residue: `first` keeps SER, `highest-occupancy` keeps THR. |
| altloc_size.cif | Conformer rule: occupancy against atom count | Chain A: GLY 1, then author number 2 held by ARG (conformer A, occupancy 0.40, 11 atoms) and SER (conformer B, occupancy 0.60, 6 atoms), then GLY 3. The summed occupancy of ARG (4.4) exceeds that of SER (3.6) but its mean (0.40) does not: `highest-occupancy` keeps SER and `first` keeps ARG. |
| modified_residue.cif | Modified amino acids written as HETATM | Chain A: ALA -5 (ATOM), MSE -4 and HYP -3 (HETATM, each with a CA atom), GLY -2 (ATOM), and MG 101 (HETATM). ProDy's `protein` selection reads ALA, MSE and GLY, so the sequence is `AXG`; HYP is not selected and follows the TER. |
| precision.cif | PDB coordinate precision | One ALA with coordinates of five decimals (for example 1.23456, 2.34567, -1.11111). |
| design_clean.pdb | PDB pass-through | The identical_chains.cif atoms as PDB ATOM records without REMARK lines: single model, no alternate locations, chains A and B. |
| fasta/group0.fa, fasta/group1.fa | LigandMPNN FASTA with fixed and designed chains | Written in the layout of the pinned LigandMPNN run.py: a native record, then draws with `id=1..N`. Chains P (designed) and Q (fixed) in sorted order, as for label_auth.cif. Group 0: seed 111, T 0.1, 2 draws. Group 1: seed 112, T 0.5, 3 draws. Q is VL in every record. |

## Producer fixtures

`producers/` holds the native outputs of the four design producers in the same mmCIF
layout and geometry rule (chain y offsets 0, 10, 20; magnesium at (8, 5 + y offset, 0)).
They feed `tests/pipeline/conftest.py`, which builds `ToolResult`s from them: BoltzGen and
PXDesign run their real `prepare` and `collect`, so the placeholder structures and
`placeholder.json` receipts are produced by the adapters from these native files; RFD4
and BindCraft2 results carry the declared raw native role.

| File | Producer and case | Content |
| --- | --- | --- |
| producers/rfd4_backbone.cif | RFD4 `backbone` (raw native) | Binder A: GLY at 1 to 4. Target B: SER LEU VAL at author numbers -1, 0, 1 and THR at 1A. Acetate ACT 201 (label asym C) and MG 202 (label asym D) in author chain B. |
| producers/bindcraft2_ranked_structure_1.cif | BindCraft2 `ranked_structure_1` (raw native) | Binder A: TYR LEU GLU at 1 to 3. Target chains B and C, both SER LEU at 10 and 11 (one sequence, two instances). |
| producers/boltzgen_native_resolved.cif | BoltzGen with no replaced residue (`backbone` and `native_structure` are one file) | Binder A: ALA GLY SER with CB atoms. Target chain TT (two characters): LYS ASP. MG in chain M. |
| producers/boltzgen_native_unk.cif | BoltzGen with free atom14 UNK residues | Binder A: three UNK residues (N, CA, C, O, CB). Target TT: LYS ASP. MG in chain M. The placeholder renames UNK to ALA. |
| producers/pxdesign_native_xpb.cif | PXDesign (always a placeholder) | Binder A: three xpb residues (N, CA, C, O). Target B: LYS ASP at 5 and 6, MG 101 in chain B. The placeholder renames xpb to GLY. |

Error cases (duplicate residue identity, numbers outside -999 to 9999, residue
names of four characters, non-finite or overflowing coordinates, 63 chains, a
missing author column, FASTA records with duplicate, missing or surplus draw IDs
and wrong chain counts) are produced inside the tests from these files and small
inline text, so each failing input is visible next to its assertion.
