"""Calls and stand-in native FASTA files for the selection tests.

`prepare` runs the real `ligandmpnn.prepare`; `write_fasta` leaves the file(s) a native run
would leave at the paths that call expects, so the real `collect` reads them. No model runs:
fixture evidence for the connections between stages only.
"""

import dataclasses
from pathlib import Path

from protrelay.contracts import Artifact
from protrelay.tools.sequence import ligandmpnn

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "handoff"
OMIT = object()


def prepare(tmp_path, backbone, *, seed=111, chains=("A",), plan=None, **extra):
    """The invocation of `ligandmpnn.prepare` for a fixture backbone and its selectors."""
    spec = {
        "backbone": str(FIXTURES / backbone),
        "seed": seed,
        "chains_to_design": list(chains),
        "runtime": {
            "source_dir": str(tmp_path / "source"),
            "assets": {"checkpoint": {"path": "w"}},
        },
        **extra,
    }
    if plan is not None:
        spec["draw_plan"] = plan
    return ligandmpnn.prepare(spec, tmp_path / "lm")


_ATOMS = (("N", " N  ", -1.0, 0.0), ("CA", " CA ", 0.0, 0.0), ("C", " C  ", 1.0, 0.0))


def write_pdb(path, residues):
    """A PDB with N, CA, C and O atoms for `residues`, `(chain, number, icode, name)` in order.

    A fifth item `True` writes the residue on HETATM records. Residue k of a chain sits at
    x = 3.8k, the chain's y offset is 10 per chain: the geometry rule of the handoff fixtures.
    """
    lines, serial, counter, offsets = [], 0, {}, {}
    for chain, number, icode, name, *flag in residues:
        k = counter[chain] = counter.get(chain, -1) + 1
        y = offsets.setdefault(chain, 10.0 * len(offsets))
        record = "HETATM" if flag and flag[0] else "ATOM  "
        atoms = [*_ATOMS, ("O", " O  ", 1.0, 1.0)]
        for atom, field, dx, dy in atoms:
            serial += 1
            x = 3.8 * k + dx
            lines.append(
                f"{record}{serial:5d} {field} {name:>3s} {chain}{number:4d}{icode:1s}   "
                f"{x:8.3f}{y + dy:8.3f}{0.0:8.3f}  1.00 20.00          {atom[0]:>2s}  "
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*lines, "END", ""]))
    return path


_CIF_HEADER = (
    "data_t\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
    "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
    "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
    "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
    "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
    "_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
)


def write_cif(path, residues):
    """The mmCIF of the residues of `write_pdb` (label chain = author chain, label_seq_id = k).

    Each residue carries N, CA, C and O atoms at the coordinates `write_pdb` uses; a fifth item
    `True` writes it on HETATM records.
    """
    rows, serial, counter, offsets = [], 0, {}, {}
    for chain, number, icode, name, *flag in residues:
        k = counter[chain] = counter.get(chain, -1) + 1
        y = offsets.setdefault(chain, 10.0 * len(offsets))
        group = "HETATM" if flag and flag[0] else "ATOM"
        entity = list(offsets).index(chain) + 1
        for atom, _, dx, dy in (*_ATOMS, ("O", " O  ", 1.0, 1.0)):
            serial += 1
            rows.append(
                f"{group} {serial} {atom[0]} {atom} . {name} {chain} {entity} {k + 1} "
                f"{icode or '?'} {3.8 * k + dx:.3f} {y + dy:.3f} 0.000 1.00 20.00 {number} "
                f"{chain} 1\n"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_CIF_HEADER + "".join(rows) + "#\n")
    return path


BACKBONE = ("N", "CA", "C", "O")
_BACKBONE_GEOMETRY = {
    "N": (-1.0, 0.0),
    "CA": (0.0, 0.0),
    "C": (1.0, 0.0),
    "O": (1.0, 1.0),
    "CB": (0.0, -1.5),
    "OG": (0.5, -2.5),
    "SG": (0.5, -2.5),
}


def conformer(altloc=" ", occupancy=1.0, atoms=BACKBONE):
    """Atom rows `(atom, altloc, occupancy)` of one conformer; a blank `altloc` is no conformer."""
    return [(atom, altloc, occupancy) for atom in atoms]


def write_conformers(path, residues):
    """A PDB, or for a `.cif` path an mmCIF, whose residues carry alternate locations.

    `residues` lists `(chain, number, name, rows)` in file order, `rows` being the atom rows
    `(atom, altloc, occupancy)` of the residue in file order (`conformer` builds them); two
    items with one chain and number are the residues of a microheterogeneity. The geometry is
    that of `write_pdb`: the k-th item of a chain sits at x = 3.8k.
    """
    lines, serial, counter, offsets = [], 0, {}, {}
    for chain, number, name, rows in residues:
        k = counter[chain] = counter.get(chain, -1) + 1
        y = offsets.setdefault(chain, 10.0 * len(offsets))
        entity = list(offsets).index(chain) + 1
        for atom, altloc, occupancy in rows:
            serial += 1
            dx, dy = _BACKBONE_GEOMETRY[atom]
            x = 3.8 * k + dx
            if path.suffix == ".cif":
                lines.append(
                    f"ATOM {serial} {atom[0]} {atom} {'.' if altloc == ' ' else altloc} {name} "
                    f"{chain} {entity} {k + 1} ? {x:.3f} {y + dy:.3f} 0.000 {occupancy:.2f} "
                    f"20.00 {number} {chain} 1\n"
                )
            else:
                field = f" {atom:<3s}"
                lines.append(
                    f"ATOM  {serial:5d} {field}{altloc}{name:>3s} {chain}{number:4d}    "
                    f"{x:8.3f}{y + dy:8.3f}{0.0:8.3f}{occupancy:6.2f} 20.00"
                    f"          {atom[0]:>2s}  "
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".cif":
        path.write_text(_CIF_HEADER + "".join(lines) + "#\n")
    else:
        path.write_text("\n".join([*lines, "END", ""]))
    return path


def edit_ca(path, chain, number, occupancy=None):
    """Give the CA atom of residue `number` of `chain` the `occupancy`, or drop it when None.

    Works on a file of `write_pdb` or `write_cif`. LigandMPNN reads a residue without a CA atom
    of positive occupancy as no residue at all: it is not in the FASTA sequence of its chain.
    """
    lines, edited = [], 0
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            fields = line.split()
            if path.suffix == ".pdb":
                hit = line[12:16] == " CA " and line[21] == chain and int(line[22:26]) == number
            else:
                hit = fields[3] == "CA" and fields[15:17] == [str(number), chain]
            if hit:
                edited += 1
                if occupancy is None:
                    continue
                if path.suffix == ".pdb":
                    line = line[:54] + f"{occupancy:6.2f}" + line[60:]
                else:
                    fields[13] = f"{occupancy:.2f}"
                    line = " ".join(fields)
        lines.append(line)
    assert edited == 1, (chain, number, edited)
    path.write_text("\n".join(lines) + "\n")
    return path


def fasta_text(native, draws, *, temperature, seed, stem="design"):
    """One native FASTA file: the native record then `id=1..N`; `temperature` may be OMIT."""
    temp = [] if temperature is OMIT else [f"T={temperature}"]
    lines = [">" + ", ".join([stem, *temp, f"seed={seed}", "num_res=3"]), native]
    for number, text in enumerate(draws, 1):
        lines += [">" + ", ".join([stem, f"id={number}", *temp, f"seed={seed}", "x=1"]), text]
    return "\n".join(lines) + "\n"


def write_fasta(invocation, native, groups, *, temperature=None, seeds=None):
    """Write the FASTA file of every group of the call.

    `native` is the native record (chains joined by `:`), `groups` the draws of each group.
    The header temperature is the declared one unless `temperature` gives a value, a mapping
    from group to value or OMIT; the header seed is the declared native seed unless `seeds`
    maps a group to another one.
    """
    plan = invocation.settings["groups"]
    for index, (path, entry, draws) in enumerate(
        zip(invocation.expected.values(), plan, groups, strict=True)
    ):
        value = temperature.get(index) if isinstance(temperature, dict) else temperature
        if value is None:
            value = entry["temperature"]
        seed = (seeds or {}).get(
            index, invocation.settings["requested"]["seed"] + entry["seed_offset"]
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(fasta_text(native, draws, temperature=value, seed=seed))


def collect(invocation, native, groups, **kwargs):
    """The real `ligandmpnn.collect` of a call whose native FASTA files are written."""
    write_fasta(invocation, native, groups, **kwargs)
    return ligandmpnn.collect(invocation, "m")


def reregister(result, tmp_path, texts):
    """The result with FASTA files replaced by other text and re-hashed (`{role: text}`).

    The metadata stays as collect wrote it: these results model files that changed after
    collection and were registered again, or results assembled by an older collector.
    """
    artifacts = []
    for artifact in result.artifacts:
        if artifact.role in texts:
            path = tmp_path / "reregistered" / f"{artifact.role}.fa"
            path.parent.mkdir(exist_ok=True)
            path.write_text(texts[artifact.role])
            artifact = Artifact.from_path(artifact.role, path)
        artifacts.append(artifact)
    return dataclasses.replace(result, artifacts=tuple(artifacts))
