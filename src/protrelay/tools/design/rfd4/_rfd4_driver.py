"""Model-environment-only AtomWorks materialization and chemistry inspection.

The core imports no vendor libraries. This standalone driver imports the condition
registry before parsing and never invokes an installer or a checkpoint downloader.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

ROUNDTRIP_TOLERANCE_A = 0.002
RAW_PARSE_TOLERANCE_A = 0.0002
RAW_UNKNOWN_CHARGE_POLICY = "locked-CCD-canonical-protomer/raw-unknown-only-v1"


def resolve_charge_columns(
    categories: dict, inventory: dict, references: dict
) -> tuple[dict, list]:
    """Resolve only explicitly unknown source values; preserve every known literal charge."""
    resolved = copy.deepcopy(categories)
    source = categories["atom_site"].get(
        "pdbx_formal_charge", ["?"] * len(inventory["atoms"])
    )
    charges, changes = list(source), []
    for index, atom in enumerate(inventory["atoms"]):
        if atom["formal_charge"] is not None:
            if int(source[index]) != int(atom["formal_charge"]):
                raise ValueError(
                    "RFD4 charge resolution differs from a known authored value"
                )
            continue
        if not _missing(source[index]):
            raise ValueError(
                "RFD4 charge resolution may only replace raw unknown values"
            )
        charge = references[atom["residue_name"]][atom["atom_name"]]
        if type(charge) is not int or abs(charge) > 16:
            raise ValueError("Locked CCD formal charge must be a known integer")
        charges[index] = str(charge)
        changes.append(
            {
                "atom_index": index,
                "ccd": atom["residue_name"],
                "atom_name": atom["atom_name"],
                "author_chain": atom.get("author_chain"),
                "author_residue": atom.get("author_residue"),
                "raw": source[index],
                "resolved": charge,
            }
        )
    resolved["atom_site"]["pdbx_formal_charge"] = charges
    return resolved, changes


def _resolve_unknown_charges(
    source: Path, output: Path, inventory: dict, mirror: Path
) -> dict:
    import biotite
    import biotite.structure.info as info
    from biotite.structure.io import pdbx

    file = pdbx.CIFFile.read(source)
    categories = {
        name: {key: column.as_array(str).tolist() for key, column in category.items()}
        for name, category in file.block.items()
    }
    references, files = {}, {}
    for ccd in sorted(
        {
            atom["residue_name"]
            for atom in inventory["atoms"]
            if atom["formal_charge"] is None
        }
    ):
        path = mirror / ccd[0] / ccd / (ccd + ".cif")
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(
                f"RFD4 unknown-charge resolution requires a locked local CCD: {path}"
            )
        atoms = pdbx.CIFFile.read(path).block["chem_comp_atom"]
        if "charge" not in atoms or any(
            _missing(value) for value in atoms["charge"].as_array(str)
        ):
            raise ValueError("Locked CCD charge table contains unknown values")
        references[ccd] = dict(
            zip(
                atoms["atom_id"].as_array(str),
                map(int, atoms["charge"].as_array(str)),
                strict=True,
            )
        )
        files[ccd] = {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    resolved, changes = resolve_charge_columns(categories, inventory, references)
    for category, columns in categories.items():
        for column, values in columns.items():
            if (category, column) != ("atom_site", "pdbx_formal_charge") and resolved[
                category
            ][column] != values:
                raise ValueError(
                    "RFD4 charge resolution changed another literal atom/chemistry field"
                )
    for name, category in resolved.items():
        file.block[name] = pdbx.CIFCategory(category)
    if output.exists():
        raise ValueError("RFD4 charge-resolution derivative must be fresh")
    file.write(output)
    actual = {
        name: {key: column.as_array(str).tolist() for key, column in category.items()}
        for name, category in pdbx.CIFFile.read(output).block.items()
    }
    if actual != resolved:
        raise ValueError(
            "RFD4 charge-resolution serialization changed literal CIF values"
        )
    biotite_ccd = Path(info.__file__).with_name("components.bcif")
    return {
        "policy": RAW_UNKNOWN_CHARGE_POLICY,
        "path": str(output.resolve()),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "resolved_atoms": changes,
        "ccd_files": files,
        "all_other_literal_fields_verified": True,
        "biotite_version": biotite.__version__,
        "biotite_ccd_path": str(biotite_ccd),
        "biotite_ccd_sha256": hashlib.sha256(biotite_ccd.read_bytes()).hexdigest(),
    }


def _missing(value: str | None) -> bool:
    return value in {None, False, ".", "?", ""}


def _connection_endpoint(
    connection: dict, index: int, partner: int, atoms: list, *, native: bool = False
) -> int:
    prefix = f"ptnr{partner}_"
    matches = list(range(len(atoms)))
    fields = (
        ("auth_asym_id", "author_chain"),
        ("auth_seq_id", "author_seq_id"),
        ("label_comp_id", "residue_name"),
        ("label_atom_id", "atom_name"),
        ("label_asym_id", "label_chain" if native else "raw_label_chain"),
        ("label_seq_id", "label_seq_id" if native else "raw_label_seq_id"),
    )
    for suffix, field in fields:
        if prefix + suffix not in connection:
            continue
        value = connection[prefix + suffix][index]
        if not _missing(value):
            matches = [i for i in matches if str(atoms[i][field]) == str(value)]
    key = f"pdbx_ptnr{partner}_PDB_ins_code"
    if key in connection and not _missing(connection[key][index]):
        matches = [
            i
            for i in matches
            if atoms[i]["raw_insertion_code"] == connection[key][index]
        ]
    if len(matches) != 1:
        raise ValueError(
            "RFD4 struct_conn endpoint is ambiguous or contradicts the author/label map"
        )
    return matches[0]


def verify_projection_literals(  # ruff: ignore[complex-structure]
    source: dict, projected: dict, inventory: dict | None = None
) -> None:
    """Independently prohibit physical-field changes in the metadata-only projection."""
    allowed = {
        "atom_site": {"label_asym_id", "label_seq_id", "label_entity_id"},
        "entity": {"id", "type"},
        "struct_asym": set(projected.get("struct_asym", {})),
        "struct_conn": {
            f"ptnr{p}_label_{suffix}"
            for p in (1, 2)
            for suffix in ("asym_id", "seq_id")
        },
    }
    if source.keys() - projected.keys():
        raise ValueError("RFD4 projection dropped a literal CIF category")
    for category, columns in source.items():
        if columns.keys() - projected[category].keys():
            raise ValueError("RFD4 projection dropped a literal CIF column")
        for column, values in columns.items():
            if (
                column in allowed.get(category, set())
                or column == "entity_id"
                or column.endswith("_entity_id")
            ):
                continue
            observed = projected[category][column]
            if category == "entity":
                observed = observed[: len(values)]
            if observed != values:
                raise ValueError(
                    "RFD4 projection changed a protected literal atom/chemistry field"
                )
    if "entity" in source:
        raw_entities = source["entity"]["id"]
        native_entities = projected["entity"]["id"][: len(raw_entities)]
        entity_map = dict(zip(raw_entities, native_entities, strict=True))
        if len(set(native_entities)) != len(raw_entities):
            raise ValueError("RFD4 projection merged distinct physical entities")
        for category, columns in source.items():
            if category == "struct_asym":
                continue
            for column, values in columns.items():
                if column != "entity_id" and not column.endswith("_entity_id"):
                    continue
                for index, value in enumerate(values):
                    if (
                        not _missing(value)
                        and projected[category][column][index] != entity_map[value]
                    ):
                        raise ValueError(
                            "RFD4 projection changed a physical entity membership"
                        )
    if inventory is not None and "struct_conn" in source:
        connection = source["struct_conn"]
        for index in range(len(next(iter(connection.values())))):
            for partner in (1, 2):
                if _connection_endpoint(
                    connection, index, partner, inventory["atoms"]
                ) != _connection_endpoint(
                    projected["struct_conn"],
                    index,
                    partner,
                    inventory["atoms"],
                    native=True,
                ):
                    raise ValueError(
                        "RFD4 projection changed a physical bond/coordination endpoint"
                    )


def project_categories(categories: dict, inventory: dict) -> dict:  # ruff: ignore[complex-structure]
    """Only adapt explicit label/entity metadata; preserve literal atom and chemistry fields."""
    projected = copy.deepcopy(categories)
    site = projected["atom_site"]
    atoms = inventory["atoms"]
    if len(site["label_asym_id"]) != len(atoms):
        raise ValueError("RFD4 projection atom count differs from the frozen source")
    entity_types: dict[str, str] = {}
    asym_entities: dict[str, str] = {}
    added_entities: set[str] = set()
    for index, atom in enumerate(atoms):
        if (site["label_asym_id"][index], site["label_seq_id"][index]) != (
            atom["raw_label_chain"],
            atom["raw_label_seq_id"],
        ):
            raise ValueError("RFD4 projection raw author/label map differs from source")
        chain, label = atom["label_chain"], atom["label_seq_id"]
        site["label_asym_id"][index] = chain
        site["label_seq_id"][index] = str(label) if label is not None else "."
        entity = site["label_entity_id"][index]
        if _missing(entity):
            entity = "RRProjection" + chain
            if entity in projected["entity"]["id"]:
                raise ValueError(
                    "RFD4 generated entity ID collides with authored metadata"
                )
            site["label_entity_id"][index] = entity
            added_entities.add(entity)
        kind = "polymer" if label is not None else "non-polymer"
        if entity in entity_types and entity_types[entity] != kind:
            raise ValueError(
                "RFD4 source entity mixes polymer and nonpolymer chemistry"
            )
        if chain in asym_entities and asym_entities[chain] != entity:
            raise ValueError("RFD4 native label chain maps to multiple source entities")
        entity_types[entity], asym_entities[chain] = kind, entity
    entity = projected["entity"]
    for entity_id in sorted(added_entities):
        for key, values in entity.items():
            values.append(
                entity_id
                if key == "id"
                else entity_types[entity_id]
                if key == "type"
                else "?"
            )
    for index, entity_id in enumerate(entity["id"]):
        if entity_id in entity_types:
            entity["type"][index] = entity_types[entity_id]
    if set(entity_types) - set(entity["id"]):
        raise ValueError("RFD4 source atom entity lacks an explicit entity row")
    old_asym = projected.get("struct_asym", {"id": [], "entity_id": []})
    new_asym: dict[str, list[str]] = {key: [] for key in old_asym}
    for chain, entity_id in asym_entities.items():
        original = old_asym["id"].index(chain) if chain in old_asym["id"] else None
        for key in new_asym:
            new_asym[key].append(
                chain
                if key == "id"
                else entity_id
                if key == "entity_id"
                else old_asym[key][original]
                if original is not None
                else "?"
            )
    projected["struct_asym"] = new_asym
    if len(set(entity["id"])) != len(entity["id"]):
        raise ValueError("RFD4 source contains duplicate entity identifiers")
    numeric_entities = {
        value: str(index) for index, value in enumerate(entity["id"], 1)
    }
    for category in projected.values():
        for column, values in category.items():
            if column == "entity_id" or column.endswith("_entity_id"):
                category[column] = [
                    numeric_entities[value] if not _missing(value) else value
                    for value in values
                ]
    entity["id"] = [numeric_entities[value] for value in entity["id"]]
    connection = projected.get("struct_conn", {})
    for partner in (1, 2):
        prefix = f"ptnr{partner}_"
        if prefix + "label_atom_id" not in connection:
            continue
        for index, _name in enumerate(connection[prefix + "label_atom_id"]):
            match = atoms[
                _connection_endpoint(categories["struct_conn"], index, partner, atoms)
            ]
            for suffix, value in (
                ("label_asym_id", match["label_chain"]),
                (
                    "label_seq_id",
                    str(match["label_seq_id"])
                    if match["label_seq_id"] is not None
                    else ".",
                ),
            ):
                if prefix + suffix in connection:
                    connection[prefix + suffix][index] = value
    return projected


def _project_source(source: Path, output: Path, inventory: dict) -> dict:
    from biotite.structure.io import pdbx

    opener = gzip.open if str(source).endswith(".gz") else open
    with opener(source, "rt", encoding="utf-8") as handle:
        file = pdbx.CIFFile.read(handle)
    block = file.block
    categories = {
        name: {key: column.as_array(str).tolist() for key, column in category.items()}
        for name, category in block.items()
    }
    projected = project_categories(categories, inventory)
    verify_projection_literals(categories, projected, inventory)
    for name, category in projected.items():
        block[name] = pdbx.CIFCategory(category)
    if output.exists():
        raise ValueError("RFD4 native source projection must be fresh")
    file.write(output)
    reloaded = pdbx.CIFFile.read(output).block
    actual = {
        name: {key: column.as_array(str).tolist() for key, column in category.items()}
        for name, category in reloaded.items()
    }
    if actual != projected:
        raise ValueError(
            "RFD4 native projection changed literal CIF values on serialization"
        )
    changed = {
        name: {"source": categories.get(name), "native": category}
        for name, category in projected.items()
        if category != categories.get(name)
    }
    return {
        "schema": "rfd4-native-source-projection-v1",
        "path": str(output.resolve()),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "changed_metadata_categories": changed,
        "literal_atom_and_chemistry_fields_verified": True,
        "raw_struct_conn": categories.get("struct_conn"),
        "raw_to_native_entity_ids": dict(
            zip(
                categories["entity"]["id"],
                projected["entity"]["id"][: len(categories["entity"]["id"])],
                strict=True,
            )
        ),
        "atom_author_label_entity_map": [
            {
                "atom_index": index,
                "author_chain": atom["author_chain"],
                "author_residue": atom["author_residue"],
                "raw_label_chain": atom["raw_label_chain"],
                "native_label_chain": atom["label_chain"],
                "raw_entity_id": categories["atom_site"]["label_entity_id"][index],
                "native_entity_id": projected["atom_site"]["label_entity_id"][index],
            }
            for index, atom in enumerate(inventory["atoms"])
        ],
    }


def compare_snapshots(before: dict, after: dict) -> None:
    """Reject atom, charge, bond or condition changes even when counts are equal."""
    if (
        before.keys() != after.keys()
        or sorted((*sorted((a, b)), order) for a, b, order in before["bonds"])
        != sorted((*sorted((a, b)), order) for a, b, order in after["bonds"])
        or before["conditions"] != after["conditions"]
    ):
        raise ValueError("RFD4 annotated-CIF bonds/conditions changed on reload")
    if len(before["atoms"]) != len(after["atoms"]):
        raise ValueError("RFD4 annotated-CIF atom count changed on reload")
    for left, right in zip(before["atoms"], after["atoms"], strict=True):
        if any(left[key] != right[key] for key in left if key != "coord"):
            raise ValueError(
                "RFD4 annotated-CIF atom identities or charges changed on reload"
            )
        for a, b in zip(left["coord"], right["coord"], strict=True):
            if (a is None) != (b is None) or (
                a is not None and abs(a - b) > ROUNDTRIP_TOLERANCE_A
            ):
                raise ValueError("RFD4 annotated-CIF coordinates changed on reload")


def _json_values(array: Any) -> Any:
    import numpy as np

    values = np.asarray(array)
    if values.dtype.kind in "fc":
        result = values.astype(object)
        result[~np.isfinite(values)] = None
        return result.tolist()
    return values.tolist()


def capture_array(array: Any) -> dict[str, Any]:
    """Capture exact indexed arrays, including intentional expandable NaN placeholders."""
    import numpy as np
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from rfproteina.conditions import (
        C_CRDGRP,
        C_HOT,
        C_IDXGRP,
        C_INTCRD,
        C_SEQ_PROB_CYS,
    )

    categories = array.get_annotation_categories()
    if "charge" not in categories or array.bonds is None:
        raise ValueError(
            "Native RFD4 chemistry requires explicit charge and bond arrays"
        )
    atoms = []
    for i in range(array.array_length()):
        charge = int(array.charge[i])
        if abs(charge) > 16:
            raise ValueError("Native RFD4 contains unresolved formal charge")
        atoms.append(
            {
                "key": [
                    str(array.chain_id[i]),
                    int(array.res_id[i]),
                    str(array.res_name[i]),
                    str(array.atom_name[i]),
                ],
                "element": str(array.element[i]),
                "charge": charge,
                "coord": [float(x) if np.isfinite(x) else None for x in array.coord[i]],
            }
        )
    conditions = {
        cls.__name__: _json_values(cls.annotation(array, default="generate"))
        for cls in (
            C_SEQ,
            C_CRD,
            C_CRDGRP,
            C_HOT,
            C_INTCRD,
            C_IDX,
            C_IDXGRP,
            C_SEQ_PROB_CYS,
        )
    }
    return {
        "atoms": atoms,
        "bonds": array.bonds.as_array().astype(int).tolist(),
        "conditions": conditions,
    }


def _verify_loaded_source(inventory: dict, snapshot: dict) -> None:
    expected = {
        (r["label_chain"], r["native_residue_id"], r["residue_name"], r["atom_name"]): r
        for r in inventory["atoms"]
    }
    observed = {tuple(row["key"]): row for row in snapshot["atoms"]}
    if len(expected) != len(inventory["atoms"]) or set(expected) != set(observed):
        raise ValueError(
            "ANNOTATED_CIF parser changed source atom names/counts/numbering"
        )
    for key, raw in expected.items():
        native = observed[key]
        if raw["element"].upper() != native["element"].upper() or any(
            x is None or abs(a - x) > RAW_PARSE_TOLERANCE_A
            for a, x in zip(raw["coord"], native["coord"], strict=True)
        ):
            raise ValueError(
                "ANNOTATED_CIF parser changed authored elements/coordinates"
            )
        if (
            raw["formal_charge"] is not None
            and int(raw["formal_charge"]) != native["charge"]
        ):
            raise ValueError("ANNOTATED_CIF parser changed a known authored charge")
    verify_authored_connections(inventory, snapshot)


def verify_resolved_charges(inventory: dict, snapshot: dict, resolved: list) -> None:
    """Prove native parsing consumed every declared CCD resolution without changing it."""
    unknown = {
        index
        for index, atom in enumerate(inventory["atoms"])
        if atom.get("formal_charge") is None
    }
    if {change["atom_index"] for change in resolved} != unknown or len(resolved) != len(
        unknown
    ):
        raise ValueError(
            "RFD4 resolved charge map does not cover exactly the raw unknown atoms"
        )
    observed = {tuple(atom["key"]): atom["charge"] for atom in snapshot["atoms"]}
    for change in resolved:
        atom = inventory["atoms"][change["atom_index"]]
        key = (
            atom["label_chain"],
            atom["native_residue_id"],
            atom["residue_name"],
            atom["atom_name"],
        )
        if observed.get(key) != change["resolved"]:
            raise ValueError(
                "RFD4 native parser changed a declared CCD resolved charge"
            )


def verify_authored_connections(inventory: dict, snapshot: dict) -> None:
    """Every explicit covalent/metal edge must survive parsing with its known bond order."""
    connection = inventory.get("authored_chemistry", {}).get("_struct_conn.") or {}
    native_indices = {
        tuple(atom["key"]): index for index, atom in enumerate(snapshot["atoms"])
    }
    graph = {tuple(sorted((a, b))): order for a, b, order in snapshot["bonds"]}
    for index, kind in enumerate(connection.get("conn_type_id", [])):
        if kind not in {"covale", "metalc"}:
            continue
        endpoints = []
        for partner in (1, 2):
            raw = inventory["atoms"][
                _connection_endpoint(connection, index, partner, inventory["atoms"])
            ]
            endpoints.append(
                native_indices[
                    raw["label_chain"],
                    raw["native_residue_id"],
                    raw["residue_name"],
                    raw["atom_name"],
                ]
            )
        actual = graph.get(tuple(sorted(endpoints)))
        raw_order = connection.get(
            "pdbx_value_order", [None] * len(connection["conn_type_id"])
        )[index]
        expected = (
            8
            if kind == "metalc"
            else {"SING": 1, "DOUB": 2, "TRIP": 3}.get(str(raw_order).upper())
        )
        if actual is None or (expected is not None and actual != expected):
            raise ValueError(
                "ANNOTATED_CIF changed an authored bond/coordination edge or order"
            )


def _heavy_component(snapshot: dict, indices: list[int]) -> tuple[dict, set]:
    atoms = {
        i: snapshot["atoms"][i]
        for i in indices
        if snapshot["atoms"][i]["element"].upper() != "H"
    }
    names = {i: row["key"][3] for i, row in atoms.items()}
    if len(set(names.values())) != len(names):
        raise ValueError("Required CCD has duplicated heavy atom names")
    bonds = set()
    for a, b, order in snapshot["bonds"]:
        if a in atoms and b in atoms:
            # Compare the explicit Kekule order; aromaticity tagging may differ
            # between CCD parsing and the prepared AtomWorks array.
            normalized = order - 4 if order in {5, 6, 7} else order
            if normalized in {0, 9}:
                raise ValueError("Required CCD lacks a resolved Kekule bond order")
            bonds.add((*sorted((names[a], names[b])), normalized))
    return {
        row["key"][3]: (row["element"].upper(), row["charge"]) for row in atoms.values()
    }, bonds


def verify_ccd_component(snapshot: dict, reference: dict, ccd: str) -> int:
    """Require complete heavy atoms, formal charges and resolved bonds for each required CCD."""
    groups: dict[tuple, list[int]] = {}
    for i, atom in enumerate(snapshot["atoms"]):
        chain, residue, name, _atom = atom["key"]
        if name == ccd:
            groups.setdefault((chain, residue), []).append(i)
    if not groups:
        raise ValueError(f"Required CCD is absent from native source: {ccd}")
    expected = _heavy_component(reference, list(range(len(reference["atoms"]))))
    for indices in groups.values():
        if _heavy_component(snapshot, indices) != expected:
            raise ValueError(
                f"Native source {ccd} is partial or changes the locked CCD charges/bonds"
            )
    return len(groups)


def _ccd_evidence(snapshot: dict, required: list[str], mirror: Path) -> dict:
    from atomworks.io.utils.ccd import atom_array_from_ccd_code

    evidence = {}
    for ccd in required:
        path = mirror / ccd[0] / ccd / (ccd + ".cif")
        if not path.is_file():
            raise FileNotFoundError(
                f"Required offline CCD file missing; no fallback allowed: {path}"
            )
        reference = atom_array_from_ccd_code(ccd, ccd_mirror_path=str(mirror))
        if "charge" not in reference.get_annotation_categories():
            raise ValueError(
                "Locked CCD must contain explicit formal charges and bond orders"
            )
        if reference.bonds is None and reference.array_length() != 1:
            raise ValueError("Multi-atom reference CCD has no bond table")
        table = {
            "atoms": [
                {
                    "key": ["CCD", 1, ccd, str(reference.atom_name[i])],
                    "element": str(reference.element[i]),
                    "charge": int(reference.charge[i]),
                }
                for i in range(reference.array_length())
            ],
            "bonds": reference.bonds.as_array().astype(int).tolist()
            if reference.bonds is not None
            else [],
        }
        instances = verify_ccd_component(snapshot, table, ccd)
        evidence[ccd] = {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "complete_heavy_atom_instances_verified": instances,
        }
    return evidence


def _parse(path: Path) -> Any:
    import rfproteina.conditions  # noqa: F401 -- register before parsing
    from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs

    return load_condition_spec_inputs([path], as_annotated_cif=True)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def strict_native_checks(array: Any) -> list[str]:
    """Run every native input validator on the finalized graph; no exception is suppressed."""
    from rfproteina.conditions_reporting import (
        check_index_group_molecule_consistency,
        check_index_group_res_id_gaps,
        run_pipeline_validation,
    )

    checks = (
        run_pipeline_validation,
        check_index_group_res_id_gaps,
        check_index_group_molecule_consistency,
    )
    violations = [message for check in checks for message in check(array)]
    if violations:
        raise ValueError("RFD4 finalized native validation failed: " + repr(violations))
    return [check.__name__ for check in checks]


def _check_preprocessed_target(aa: Any, metadata: dict, phase: str) -> int:
    import numpy as np
    from atomworks.ml.conditions import C_IDX, C_SEQ
    from rfproteina.conditions import C_CRDGRP, C_HOT, C_SEQ_PROB_CYS

    params = metadata["params"]
    source_atoms = metadata["source_inventory"]["atoms"]
    target_roles = params["target_roles"]
    target_chains = {
        a["label_chain"]
        for a in source_atoms
        if a["author_chain"] in target_roles.values()
    }
    chemical = set(params["required_ccds"])
    indexed = C_IDX.mask(aa, default="generate")
    group = C_CRDGRP.annotation(aa)
    seq = C_SEQ.mask(aa)
    cys = C_SEQ_PROB_CYS.annotation(aa)
    target = np.isin(aa.chain_id, list(target_chains))
    ligand = np.isin(aa.res_name, list(chemical))
    expected = {
        (a["label_chain"], a["native_residue_id"], a["residue_name"], a["atom_name"])
        for a in source_atoms
        if a["label_chain"] in target_chains or a["residue_name"] in chemical
    }
    actual = {
        (str(chain), int(res), str(name), str(atom))
        for chain, res, name, atom in zip(
            aa.chain_id[target | ligand],
            aa.res_id[target | ligand],
            aa.res_name[target | ligand],
            aa.atom_name[target | ligand],
            strict=True,
        )
    }
    if (
        actual != expected
        or not np.all(seq[target | ligand])
        or not np.all(indexed[target | ligand])
    ):
        raise ValueError(
            "RFD4 preprocessing changed target or chemical atom identities"
        )
    target_backbone = target & np.isin(aa.atom_name, ["N", "CA", "C", "O"])
    if not np.array_equal(
        group[target | ligand] == 1, (target_backbone | ligand)[target | ligand]
    ):
        raise ValueError(
            "Target backbone and chemistry must share the motif spatial group"
        )
    if phase == "annotated" and np.any(np.isfinite(cys[target | ligand])):
        raise ValueError("Binder Cys exclusion is applied outside the design chain")
    hotspot_label = next(
        a["label_chain"]
        for a in source_atoms
        if a["author_chain"] == params["hotspot_chain"]
    )
    hotspot = (aa.chain_id == hotspot_label) & np.isin(
        aa.res_id, params["hotspot_residues"]
    )
    if not np.array_equal(C_HOT.mask(aa, default="generate"), hotspot):
        raise ValueError(
            "Native hotspot atom set differs from requested hotspot residues"
        )
    return len(actual)


def _check_preprocessed_donors(
    aa: Any,
    components: Any,
    donors: list[dict],
    labels: dict,
    phase: str,
    exclude_cys: bool,
) -> tuple[list[int], int]:
    import numpy as np
    from atomworks.ml.conditions import C_SEQ
    from rfproteina.conditions import C_CRDGRP, C_SEQ_PROB_CYS

    group = C_CRDGRP.annotation(aa)
    seq = C_SEQ.mask(aa)
    cys = C_SEQ_PROB_CYS.annotation(aa)
    positions, count = [], 0
    for row in donors:
        mask = components == labels[row["source_residue"]]
        names = row["backbone_atoms"] + row["sidechain_atoms"]
        if sorted(aa.atom_name[mask & (group == 1)]) != sorted(names):
            raise ValueError(
                "Native coordinate-conditioned atom mask disagrees with donor"
            )
        identity = row["fixed_identity"]
        if identity:
            from biotite.sequence import ProteinSequence

            residue = ProteinSequence.convert_letter_1to3(identity)
            if not np.all(C_SEQ.annotation(aa)[mask] == residue):
                raise ValueError("Native donor anchor lost its fixed identity")
        elif np.any(seq[mask]) or (exclude_cys and not np.all(cys[mask] == 0)):
            raise ValueError(
                "Native designable donor lost its sequence freedom or Cys exclusion"
            )
        positions.append(int(np.unique(aa.res_id[mask]).item()))
        count += len(names)
    if (
        phase == "preprocessed"
        and donors
        and [p - positions[0] for p in positions]
        != [int(r["source_residue"]) - int(donors[0]["source_residue"]) for r in donors]
    ):
        raise ValueError(
            "Native relative placement lost donor order or required interval"
        )
    return positions, count


def _preprocess_design(array: Any, metadata: dict) -> dict:
    """Read the actual collapsed and fully preprocessed native arrays before admission."""
    import numpy as np
    from atomworks.ml.conditions import C_IDX, C_SEQ
    from rfproteina.conditions import C_IDXGRP, C_SEQ_PROB_CYS
    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.transforms.inference_annotations import (
        build_src_component_annotation,
    )
    from rfproteina.utils.standard_annotations import SA_SRC

    params = metadata["params"]
    length = params["binder_length"]
    donors = params["motif_mapping"].get("residues", [])
    source_atoms = metadata["source_inventory"]["atoms"]
    source = {
        (a["author_chain"], a["author_residue"], a["atom_name"]): a
        for a in source_atoms
    }
    collapsed_labels = build_src_component_annotation(array)
    labels = {}
    # Bind the new contig labels to original donor atoms by their preserved source coordinates.
    for row in donors:
        key = row["source_chain"], row["source_residue"], "CA"
        ca = source[key]
        indices = np.flatnonzero(
            (array.chain_id == ca["label_chain"])
            & (array.atom_name == "CA")
            & np.all(np.isclose(array.coord, ca["coord"], rtol=0, atol=0.002), axis=1)
        )
        if len(indices) != 1:
            raise ValueError(
                "Unindexed donor lacks a unique source coordinate in the annotated CIF"
            )
        labels[row["source_residue"]] = str(collapsed_labels[indices[0]])
    pipeline = build_design_validation_pipeline(
        expandable_segment_rng=np.random.default_rng(0)
    )
    processed = pipeline({"atom_array": array.copy()})["atom_array"]
    native_labels = SA_SRC.annotation(processed)
    binder_label = f"{length}-{length}"
    groups = {}
    snapshots = {}
    for phase, aa, components in (
        ("annotated", array, collapsed_labels),
        ("preprocessed", processed, native_labels),
    ):
        indexed = C_IDX.mask(aa, default="generate")
        seq = C_SEQ.mask(aa)
        cys = C_SEQ_PROB_CYS.annotation(aa)
        target_count = _check_preprocessed_target(aa, metadata, phase)
        design = components == binder_label
        residues = set(zip(aa.chain_id[design], aa.res_id[design], strict=True))
        if (
            len(residues) != (1 if phase == "annotated" else length)
            or len(set(aa.chain_id[design])) != 1
            or not np.all(indexed[design])
            or np.any(seq[design])
            or (params.get("exclude_cys", False) and not np.all(cys[design] == 0))
        ):
            raise ValueError(
                "Native indexed, Cys-free binder length or membership mismatch"
            )
        binder_chain = str(aa.chain_id[design][0])
        all_labels = set(components[~indexed])
        expected_labels = set(labels.values())
        if phase == "annotated":
            expected_labels.update(params.get("annotated_spacer_labels", []))
        if all_labels != expected_labels or np.any(
            aa.chain_id[~indexed] != binder_chain
        ):
            raise ValueError(
                "Native unindexed token or core spacer membership mismatch"
            )
        index_groups = set(C_IDXGRP.annotation(aa)[~indexed].tolist())
        if len(index_groups) != int(bool(donors)):
            raise ValueError(
                "Unindexed donor tokens must share a single native index group"
            )
        groups[phase] = next(iter(index_groups), None)
        positions, count = _check_preprocessed_donors(
            aa, components, donors, labels, phase, params.get("exclude_cys", False)
        )
        snapshots[phase] = {
            "binder_chain": binder_chain,
            "indexed_binder_residues": len(residues),
            "donor_res_ids": positions,
            "selected_donor_atoms": count,
            "target_and_chemical_atoms": target_count,
            "hotspot_query": params["hotspot_residues"],
            "donor_index_group": groups[phase],
        }
    return {**snapshots, "donor_component_labels": labels}


def materialize(spec: Path, contract: Path, output: Path, receipt: Path) -> None:
    """Build via the native condition API and verify the saved native input without repairs."""
    import rfproteina.conditions  # noqa: F401 -- register before parsing
    from atomworks.constants import CCD_MIRROR_PATH
    from atomworks.io.utils.io_utils import to_cif_file
    from rfproteina.inference_utils.condition_spec import (
        build_annotated_atom_array_from_condition_spec,
        is_legacy_dialect,
    )

    specification = json.loads(spec.read_text(encoding="utf-8"))
    metadata = json.loads(contract.read_text(encoding="utf-8"))
    policy = metadata.get(
        "raw_unknown_charge_policy", metadata["params"].get("raw_unknown_charge_policy")
    )
    if policy != RAW_UNKNOWN_CHARGE_POLICY:
        raise ValueError(
            "RFD4 requires the explicit raw-unknown-only canonical CCD charge policy"
        )
    if not CCD_MIRROR_PATH or not Path(CCD_MIRROR_PATH).is_dir():
        raise FileNotFoundError(
            "RFD4 requires an explicit existing offline CCD_MIRROR_PATH"
        )
    if len(specification) != 1 or is_legacy_dialect(specification):
        raise ValueError("Exactly one native RFD4 condition example is required")
    example_id, example = next(iter(specification.items()))
    if example.get("input_as_annotated_cif") is not True:
        raise ValueError("The per-example annotated CIF flag is required")
    source = Path(example["input"])
    identity = metadata["source_inventory"]["source"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != identity["sha256"]:
        raise ValueError("RFD4 source bytes differ from the frozen contract")
    projection_path = output.with_name("native-source.cif")
    projection = _project_source(source, projection_path, metadata["source_inventory"])
    chemistry_path = output.with_name("chemistry-source.cif")
    resolution = _resolve_unknown_charges(
        projection_path,
        chemistry_path,
        metadata["source_inventory"],
        Path(CCD_MIRROR_PATH),
    )
    source_array = _parse(chemistry_path)
    loaded = capture_array(source_array)
    _verify_loaded_source(metadata["source_inventory"], loaded)
    verify_resolved_charges(
        metadata["source_inventory"], loaded, resolution["resolved_atoms"]
    )
    required_ccds = metadata["params"]["required_ccds"]
    ccd_files = _ccd_evidence(loaded, required_ccds, Path(CCD_MIRROR_PATH))
    native_example = {**example, "input": str(chemistry_path.resolve())}
    built = build_annotated_atom_array_from_condition_spec(
        native_example,
        spec_dir=spec.parent,
        example_id=example_id,
        strict=True,
        validate=False,
    )["atom_array"]
    pre_save_checks = strict_native_checks(built)
    before = capture_array(built)
    if output.exists():
        raise ValueError("RFD4 materialized native input must be fresh")
    to_cif_file(
        built,
        str(output),
        save_standard_annotations=True,
        chain_disambiguation="chain_iid",
    )
    reloaded = _parse(output)
    after = capture_array(reloaded)
    compare_snapshots(before, after)
    post_reload_checks = strict_native_checks(reloaded)
    experiment = {}
    if metadata["params"].get("motif_policy") == "unindexed-full-anchor-v1":
        experiment["design_preprocessing"] = _preprocess_design(reloaded, metadata)
    _write(
        receipt,
        {
            "schema": "rfd4-native-materialization-v1",
            **experiment,
            "materialization_source": str(source.resolve()),
            "source_inventory": metadata["source_inventory"],
            "native_source_projection": projection,
            "canonical_ccd_charge_resolution": resolution,
            "params": metadata["params"],
            "parser": "ANNOTATED_CIF",
            "loaded_source": loaded,
            "conditioned_input": before,
            "reloaded_input": after,
            "roundtrip_verified": True,
            "finalized_validation": {
                "pre_save": pre_save_checks,
                "post_reload": post_reload_checks,
                "all_checks_passed": True,
                "source_api": "official finalized-array path; premature pre-finalize IID validation is not used",
            },
            "raw_parse_tolerance_A": RAW_PARSE_TOLERANCE_A,
            "roundtrip_tolerance_A": ROUNDTRIP_TOLERANCE_A,
            "raw_unknown_charge_policy": RAW_UNKNOWN_CHARGE_POLICY,
            "atomworks_version": importlib.metadata.version("atomworks"),
            "ccd_mirror_path": str(CCD_MIRROR_PATH),
            "ccd_files": ccd_files,
            "annotated_cif_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        },
    )


def inspect(native: Path, receipt: Path, output: Path) -> None:
    """Save complete native output chemistry before the core creates canonical derivatives."""
    candidates = [
        p
        for p in native.rglob("*")
        if p.is_file()
        and any(
            p.name.endswith("_generated" + suffix)
            for suffix in (".cif", ".cif.gz", ".cif.zst")
        )
    ]
    if len(candidates) != 1:
        raise ValueError(f"RFD4 expected one generated output, got {len(candidates)}")
    source = json.loads(receipt.read_text(encoding="utf-8"))
    if source.get("roundtrip_verified") is not True:
        raise ValueError("RFD4 lacks a verified materialization receipt")
    snapshot = capture_array(_parse(candidates[0]))
    if any(
        not all(value is not None and math.isfinite(value) for value in atom["coord"])
        for atom in snapshot["atoms"]
    ):
        raise ValueError("RFD4 generated atoms contain nonfinite coordinates")
    _write(
        output,
        {
            "schema": "rfd4-native-output-chemistry-v1",
            "native_structure": str(candidates[0].resolve()),
            "native_sha256": hashlib.sha256(candidates[0].read_bytes()).hexdigest(),
            "snapshot": snapshot,
            "input_receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
        },
    )


def main() -> None:
    """Run only the explicit model-side materialization or output inspection action."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("materialize")
    for key in ("spec", "contract", "output", "receipt"):
        prepare.add_argument("--" + key, type=Path, required=True)
    verify = sub.add_parser("inspect")
    for key in ("native", "receipt", "output"):
        verify.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "materialize":
        materialize(**args)
    else:
        inspect(**args)


if __name__ == "__main__":
    main()
