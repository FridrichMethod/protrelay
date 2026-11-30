"""The pinned PXDesign inference CLI's checkpoint and data cache layout."""

from pathlib import Path

CHECKPOINTS = {
    "checkpoint": "pxdesign_v0.1.0.pt",
    "evaluator/base_default": "protenix_base_default_v0.5.0.pt",
    "evaluator/mini_default": "protenix_mini_default_v0.5.0.pt",
    "evaluator/mini_tmpl": "protenix_mini_tmpl_v0.5.0.pt",
}
DATA_FILES = {
    "ccd_components_file": "components.v20240608.cif",
    "ccd_components_rdkit_mol_file": "components.v20240608.cif.rdkit_mol.pkl",
    "pdb_cluster_file": "clusters-by-entity-40.txt",
}


def native_assets(checkpoints, data_dir):
    return {
        **{role: Path(checkpoints) / name for role, name in CHECKPOINTS.items()},
        **{"ccd/" + name: Path(data_dir) / name for name in DATA_FILES.values()},
    }
