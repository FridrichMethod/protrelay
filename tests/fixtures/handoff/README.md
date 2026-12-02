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
| altloc_models.cif | Model and alternate-location policy | Two models. Model 1: GLY 1, ALA 2 whose CA has conformer A (occupancy 0.40, y = 0.0) and conformer B (occupancy 0.60, y = 0.5). Model 2 repeats it shifted by +50 in x. |
| precision.cif | PDB coordinate precision | One ALA with coordinates of five decimals (for example 1.23456, 2.34567, -1.11111). |
| design_clean.pdb | PDB pass-through | The identical_chains.cif atoms as PDB ATOM records without REMARK lines: single model, no alternate locations, chains A and B. |
| fasta/group0.fa, fasta/group1.fa | LigandMPNN FASTA with fixed and designed chains | Written in the layout of the pinned LigandMPNN run.py: a native record, then draws with `id=1..N`. Chains P (designed) and Q (fixed) in sorted order, as for label_auth.cif. Group 0: seed 111, T 0.1, 2 draws. Group 1: seed 112, T 0.5, 3 draws. Q is VL in every record. |

Error cases (duplicate residue identity, numbers outside -999 to 9999, residue
names of four characters, non-finite or overflowing coordinates, 63 chains, a
missing author column, FASTA records with duplicate, missing or surplus draw IDs
and wrong chain counts) are produced inside the tests from these files and small
inline text, so each failing input is visible next to its assertion.
