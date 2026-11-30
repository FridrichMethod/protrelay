"""Compare native atom and bond inventories in deposited target roles."""

import gemmi


def _canonical_snapshot(
    snapshot: dict, target_sequences: dict[str, str]
) -> tuple[dict, set]:  # ruff: ignore[complex-structure]
    chains: dict[str, dict[tuple, str]] = {}
    for atom in snapshot["atoms"]:
        chain, residue, name, _atom = atom["key"]
        if gemmi.find_tabulated_residue(name).is_amino_acid():
            chains.setdefault(chain, {})[residue, name] = gemmi.find_tabulated_residue(
                name
            ).one_letter_code
    roles = {}
    for role, sequence in target_sequences.items():
        matching = [
            chain
            for chain, residues in chains.items()
            if "".join(residues.values()) == sequence
        ]
        if len(matching) != 1 or matching[0] in roles:
            raise ValueError(
                f"RFD4 output changed or ambiguously mapped exact target sequence: {role}"
            )
        roles[matching[0]] = role
    positions = {
        chain: {key: i for i, key in enumerate(residues, 1)}
        for chain, residues in chains.items()
    }
    chemical_positions: dict[str, dict[tuple, int]] = {}
    atoms, index_keys, protein_keys = {}, {}, set()
    key: tuple
    for i, atom in enumerate(snapshot["atoms"]):
        chain, residue, name, atom_name = atom["key"]
        if chain in roles:
            key = (
                "protein",
                roles[chain],
                positions[chain][residue, name],
                name,
                atom_name,
            )
            protein_keys.add(key)
        elif not gemmi.find_tabulated_residue(name).is_amino_acid():
            molecule = (chain, residue)
            chemical_positions.setdefault(name, {}).setdefault(
                molecule, len(chemical_positions.get(name, {})) + 1
            )
            key = ("chemical", name, chemical_positions[name][molecule], atom_name)
        else:
            continue
        if key in atoms:
            raise ValueError("RFD4 native atom identities are duplicated")
        atoms[key], index_keys[i] = atom, key
    bonds = set()
    for left, right, order in snapshot["bonds"]:
        if left not in index_keys and right not in index_keys:
            continue
        # External endpoint identities keep the complete retained-atom incident graph visible.
        a, b = sorted(
            index_keys.get(index, ("external", *snapshot["atoms"][index]["key"]))
            for index in (left, right)
        )
        bonds.add((a, b, int(order)))
    return {"atoms": atoms, "bonds": bonds}, protein_keys


def verify_target_chemistry(
    before: dict, after: dict, target_sequences: dict[str, str]
) -> dict:
    """Check identically selected atom identities, formal charges and bond orders."""
    source, protein = _canonical_snapshot(before, target_sequences)
    generated, generated_protein = _canonical_snapshot(after, target_sequences)
    if (
        source["atoms"].keys() != generated["atoms"].keys()
        or protein != generated_protein
        or source["bonds"] != generated["bonds"]
    ):
        raise ValueError(
            "RFD4 target atom/CCD inventory or bond-order/coordination graph changed"
        )
    for key, atom in source["atoms"].items():
        actual = generated["atoms"][key]
        if (
            atom["element"].upper() != actual["element"].upper()
            or atom["charge"] != actual["charge"]
        ):
            raise ValueError("RFD4 changed target elements or formal charges")
    return {
        "charges_and_bonds_preserved": True,
        "target_atom_count": len(source["atoms"]),
    }
