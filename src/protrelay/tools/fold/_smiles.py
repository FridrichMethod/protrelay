"""Map the original RDKit molecule onto the pinned adapters' native atom names."""

from collections import Counter


def source_atoms(smiles, tool):
    from rdkit import Chem

    params = Chem.SmilesParserParams()
    params.parseName = False
    params.removeHs = False
    original = Chem.MolFromSmiles(smiles, params)
    if original is None or not original.GetNumHeavyAtoms():
        raise ValueError("Expected a literal SMILES with at least one heavy atom")
    for atom in original.GetAtoms():
        atom.SetIntProp("source_index", atom.GetIdx())
    molecule = Chem.RemoveHs(original)
    if any(atom.GetAtomicNum() == 1 for atom in molecule.GetAtoms()):
        raise ValueError("Retained explicit hydrogen atoms lack a common native token mapping")
    ranks = None
    if tool == "boltz" or tool.startswith("esmfold2"):
        # The native parsers name atoms before removing the added hydrogens.
        ranks = Chem.CanonicalRankAtoms(Chem.AddHs(molecule))
    counts = Counter()
    atoms = {}
    for atom in molecule.GetAtoms():
        index = atom.GetIdx()
        element = atom.GetSymbol().upper()
        counts[element] += 1
        number = ranks[index] + 1 if ranks is not None else counts[element]
        atoms[str(atom.GetIntProp("source_index"))] = {
            "atom": element + str(number),
            "element": element,
        }
    return atoms


def source_ligands(molecule, tool):
    """Bind each SMILES instance to its expected native residue and atom names."""
    ligands = {}
    unique = {}
    for component in molecule.components:
        if component.encoding != "smiles":
            continue
        value = component.value
        if tool == "boltz":
            number = unique.setdefault(value, len(unique) + 1)
            residue = f"LIG{number}"
        elif tool.startswith("esmfold2"):
            residue = "LIG"
        else:
            residue = f"l{len(ligands) + 1:02d}"
        ligands[component.instance_id] = {
            "smiles": value,
            "residue": residue,
            "atoms": source_atoms(value, tool),
        }
    return ligands


def map_tokens(ligands, confidence, tool):
    """Verify a one-to-one CIF atom/PAE token correspondence per ligand copy."""
    result = {}
    for chain, source in ligands.items():
        observed = {}
        for index, token in enumerate(confidence.tokens):
            if token["chain"] != chain:
                continue
            name = token["atom"]
            if (
                name in observed
                or token.get("resname", token.get("ccd")) != source["residue"]
                or token["polymer"] == "protein"
            ):
                raise ValueError(f"Unexpected native SMILES residue or atom on {chain}")
            observed[name] = (token["element"].upper(), index)
        expected = source["atoms"]
        if set(observed) != {a["atom"] for a in expected.values()}:
            raise ValueError(f"Native SMILES atom set differs on {chain}")
        if (tool == "boltz" or tool.startswith("esmfold2")) and list(observed) != [
            expected[key]["atom"] for key in sorted(expected, key=int)
        ]:
            # These two writers retain RDKit atom order. Ranks assigned by the
            # native RDKit must agree even if a permutation preserves the set.
            raise ValueError(f"Native SMILES atom order or canonical ranking differs on {chain}")
        if tool.startswith("esmfold2"):
            rows = confidence.summary.get("consumed", {}).get("chains", [])
            if [r.get("smiles") for r in rows if r["id"] == chain] != [source["smiles"]]:
                raise ValueError(f"Native consumed SMILES differs on {chain}")
        result[chain] = {}
        for original, atom in expected.items():
            element, token_index = observed[atom["atom"]]
            if element != atom["element"]:
                raise ValueError(f"Native SMILES element differs on {chain}")
            result[chain][original] = {**atom, "token_index": token_index}
    return result
