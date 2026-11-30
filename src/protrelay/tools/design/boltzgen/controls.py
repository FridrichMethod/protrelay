"""Pinned projection support and validation of serialized coordinates."""

import json
from pathlib import Path
from typing import Any

import gemmi

VENDOR_HASHES = {
    "model/modules/utils.py": "4e495117a75f93a2d79b43e53a0192ae5d85946341201bd02fd2216e5d326bfc",
    "model/models/boltz.py": "349dd853fcf06d5816a44ec1b9f86c8f96f471d33a050d4ece1908dd7e2c0109",
    "data/parse/schema.py": "5cc43df8eed3f6717f79581305d3c6f2c01cc63aededd346c351e808df2c0e0e",
    "data/tokenize/tokenizer.py": "1de1517cb927e7f4b10c4199dd25f90b948d0a136db0c16b01f9b000d16fa9b6",
    "model/modules/masker.py": "d5d151cc49ec99820a170860825fb3a86fa22062f1120aa575e43a12fad0fb58",
    "model/modules/trunk.py": "873f8e7515041f31c1700dcee67e19255908706ddb465f7abf54a7dedb0f0257",
    "model/modules/encoders.py": "8a3cd3fab8480226b7666d3c0c5f53b42c0c8650f5bd47d94da1be7f958a0e7d",
    "data/parse/mmcif.py": "20c5e19a70915cdd30fdca3a7537777ac5d55762de39f28fec9c02c6d86678bc",
    "data/data.py": "214d7346745e4f0f652ce982dd2b70635272cb2380a3eb068a88de778b631951",
    "data/write/mmcif.py": "135d1b1d046cda4488b1cc60a96a548d82477058553c424902a5ee1bdd7f88c3",
    "model/modules/diffusion.py": "dc9b4a686cfc82578228956970b18dfcbcc272e0a33b4c6006c169c5395cfb3c",
    "data/feature/featurizer.py": "c5064e7a8419b7bbf6907bc00ee7026d3f864f42f9c954990c3469b4b373258b",
    "task/predict/data_from_yaml.py": "4dd518849cf70569d0c2005d6e34623ce547f7768981a180bf2b88c1f483f789",
    "task/predict/writer.py": "0723f59d6ef1fe1a288c03193023a9b36ae8b2eabcc733f881b5889e007ccf77",
    "model/loss/diffusion.py": "91a175d7506ab7e435271a9061b3e54e624aa29388265a5ee068495f575409de",
}


def validate_output(structure: Path, receipt: Path) -> dict[str, Any]:
    """Re-read fixed output atoms and require native serialization accuracy."""
    evidence = json.loads(receipt.read_text(encoding="utf-8"))
    observed = {}
    for chain in gemmi.read_structure(str(structure))[0]:
        for residue in chain:
            for atom in residue:
                key = (chain.name, residue.seqid.num, residue.name, atom.name)
                if key in observed:
                    raise ValueError(f"Duplicate BoltzGen output atom: {key}")
                observed[key] = atom.pos
    maximum = 0.0
    for atom in evidence["fixed_atoms"]:
        key = (atom["output_chain"], atom["residue"], atom["name"], atom["atom"])
        if key not in observed:
            raise ValueError(f"Missing fixed BoltzGen output atom: {key}")
        error = observed[key].dist(gemmi.Position(*atom["xyz"]))
        maximum = max(maximum, error)
    if maximum > 0.002:
        raise ValueError(f"BoltzGen fixed output error {maximum:.6g} A exceeds 0.002 A")
    return {
        "fixed_atoms": len(evidence["fixed_atoms"]),
        "max_fixed_atom_error_A": maximum,
    }
