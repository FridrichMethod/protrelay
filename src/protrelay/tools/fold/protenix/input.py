"""Native entity, template and local MSA encoding shared with OpenDDE."""

from __future__ import annotations

import json
from pathlib import Path

from protrelay.tools.msa.colabfold import validate_a3m

from .. import _request
from .._pairing import paired_rows, protenix_pair_file


def validate_template(path, sequence):
    if path.suffix.lower() not in {".json", ".a3m", ".hhr"} or path.stat().st_size == 0:
        raise ValueError(
            "Protenix templates require an embedded mmCIF JSON or MSA search alignment"
        )
    if path.suffix.lower() != ".json":
        return
    hits = json.loads(path.read_text())
    if not isinstance(hits, list) or not hits:
        raise ValueError("Expected a nonempty Protenix template list")
    for hit in hits:
        q, t = hit["queryIndices"], hit["templateIndices"]
        if (
            not isinstance(hit.get("mmcif"), str)
            or not hit["mmcif"].strip()
            or not q
            or len(q) != len(t)
            or len(set(q)) != len(q)
            or len(set(t)) != len(t)
            or any(type(i) is not int or i < 0 for i in [*q, *t])
            or max(q) >= len(sequence)
        ):
            raise ValueError("Invalid embedded mmCIF or template alignment indices")


def entities(spec, workdir):
    mol = _request.system(spec)
    msa = _request.features(spec, mol, "msa")
    templates = _request.features(spec, mol, "templates")
    result = []
    pairs = paired_rows(msa, mol)
    for index, c in enumerate(mol.components):
        base = {"id": [c.instance_id], "count": 1}
        if c.kind == "ligand":
            if c.encoding == "smiles" and c.value.startswith(("CCD_", "FILE_")):
                raise ValueError("SMILES must not start with a reserved native ligand prefix")
            value = c.value if c.encoding == "smiles" else "CCD_" + c.value
            result.append({"ligand": {**base, "ligand": value}})
            continue
        protein = {
            **base,
            "sequence": c.value,
            "unpairedMsaPath": "",
            "pairedMsaPath": "",
        }
        for kind, ref in msa.get(c.instance_id, {}).items():
            if kind not in {"unpaired", "paired"}:
                raise ValueError(f"Unknown alignment kind {kind}")
            path = Path(ref).resolve(strict=True)
            validate_a3m(path.read_text(), c.value)
            protein[kind + "MsaPath"] = (
                protenix_pair_file(
                    Path(workdir) / f"paired-{index}.a3m", pairs[c.instance_id]
                )
                if kind == "paired"
                else str(path)
            )
        if c.instance_id in templates:
            path = Path(templates[c.instance_id]).resolve(strict=True)
            validate_template(path, c.value)
            protein["templatesPath"] = str(path)
        result.append({"proteinChain": protein})
    return result


def native_job(spec, settings, workdir):
    name, seed = _request.name_and_seed(spec)
    sequences = entities(spec, workdir)
    job = {"name": name, "sequences": sequences, "modelSeeds": [seed]}
    if spec.get("constraint"):
        job["constraint"] = spec["constraint"]
    if "native" in spec:
        payload = spec["native"]
        if not isinstance(payload, list) or len(payload) != 1:
            raise ValueError("Expected one native request")
        supplied = payload[0]
        if any(supplied.get(k) != v for k, v in job.items()):
            raise ValueError(
                "Native fields disagree with input instances, features, seed or name"
            )
        job = dict(supplied)
    if bool(spec.get("msa")) != settings["use_msa"] or bool(
        spec.get("templates")
    ) != settings.get("use_template", False):
        raise ValueError("MSA or template setting differs from supplied feature paths")
    return [job]
