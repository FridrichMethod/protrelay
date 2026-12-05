"""Native pairwise TM-align, coverage-aware connected components and Foldseek clusters."""

from __future__ import annotations

import itertools
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

import gemmi

from protrelay.analysis.structure import (
    pdb_text,
    protein_residues,
    read_structure,
    residue_atoms,
    residue_key,
)
from protrelay.contracts import file_digest, identity


def _write_chain(path, chain_id, destination, *, ca_only):
    """Give native tools one ordered protein chain with contiguous PDB identifiers."""
    source = read_structure(path)[0]
    if chain_id not in [chain.name for chain in source]:
        raise ValueError(f"Missing selected protein chain {chain_id!r}")
    chain = gemmi.Chain("A")
    mapping = []
    for position, residue in enumerate(protein_residues(source[chain_id]), 1):
        atoms = residue_atoms(residue)
        if "CA" not in atoms:
            raise ValueError(f"Missing CA in {chain_id}:{residue.seqid}")
        extracted = gemmi.Residue()
        extracted.name = residue.name
        extracted.het_flag = "A"
        extracted.seqid = gemmi.SeqId(position, " ")
        for atom in [atoms["CA"]] if ca_only else atoms.values():
            extracted.add_atom(atom.clone())
        chain.add_residue(extracted)
        mapping.append(residue_key(residue))
    if not mapping or len(mapping) > 9999:
        raise ValueError("Selected chain must fit in an ordinary PDB")
    output, model = gemmi.Structure(), gemmi.Model(1)
    model.add_chain(chain)
    output.add_model(model)
    Path(destination).write_text(pdb_text(output), encoding="ascii", newline="")
    return mapping


def _tmalign_output(text, expected_lengths):
    chain_re = r"(?:Chain|Structure)_([12])"
    lengths = re.findall(r"Length of " + chain_re + r":\s*(\d+)", text)
    lengths = sorted((int(axis), int(n)) for axis, n in lengths)
    scores = []
    for line in text.splitlines():
        match = re.match(r"\s*TM-score=\s*([\d.]+)", line)
        if match:
            axis = re.search(chain_re, line)
            scores.append((int(axis[1]) if axis else None, float(match[1])))
    if len(scores) != 2 or lengths != list(enumerate(expected_lengths, 1)):
        raise ValueError("Unexpected TM-align lengths or normalization count")
    if all(axis is not None for axis, _ in scores):
        scores.sort()
        if [axis for axis, _ in scores] != [1, 2]:
            raise ValueError("Ambiguous TM-align score normalization")
    elif any(axis is not None for axis, _ in scores):
        raise ValueError("Partially labeled TM-align score normalization")
    aligned_match = re.search(r"Aligned length=\s*(\d+)", text)
    if aligned_match is None:
        raise ValueError("TM-align omitted aligned length")
    aligned = int(aligned_match[1])
    tm_scores = [value for _, value in scores]
    if not 0 < aligned <= min(expected_lengths) or not all(
        0 <= s <= 1 for s in tm_scores
    ):
        raise ValueError("Invalid TM-align score or alignment length")
    version = re.search(r"TM-align\s*\(Version\s+([^)]*)\)", text, re.IGNORECASE)
    return {
        "tm_scores": tm_scores,
        "lengths": expected_lengths,
        "coverage": [aligned / n for n in expected_lengths],
        "aligned_length": aligned,
        "software_version": version[1] if version else None,
    }


def tmalign(
    left_path, right_path, *, left_chain, right_chain, executable="TMalign", timeout=60
):
    """Compare two selected chains using both native length normalizations."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("TM-align requires a finite positive timeout")
    binary = shutil.which(str(executable))
    if binary is None:
        raise FileNotFoundError(f"TM-align executable unavailable: {executable}")
    with tempfile.TemporaryDirectory(prefix="protrelay-tmalign-") as directory:
        pdbs = [Path(directory) / name for name in ("left.pdb", "right.pdb")]
        paths = (left_path, right_path)
        chains = (left_chain, right_chain)
        inputs = []
        for path, chain, dest in zip(paths, chains, pdbs, strict=True):
            mapping = _write_chain(path, chain, dest, ca_only=True)
            inputs.append(
                {
                    "sha256": file_digest(path),
                    "chain": chain,
                    "author_residues": mapping,
                }
            )
        command = [binary, *(str(p) for p in pdbs)]
        run = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=True
        )
    return {
        **_tmalign_output(run.stdout, [len(i["author_residues"]) for i in inputs]),
        "inputs": inputs,
        "executable_sha256": file_digest(Path(binary)),
        "evaluator": "tmalign-chain-ca-v1",
    }


def single_linkage(member_ids, comparisons, *, minimum_tm, minimum_coverage):
    """Return deterministic components of a complete table of unordered pair measurements."""
    for cutoff in (minimum_tm, minimum_coverage):
        if not 0 <= cutoff <= 1:
            raise ValueError("Score and coverage thresholds must be in [0, 1]")
    ids = sorted(member_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate structure identities")
    normalized = {tuple(sorted(pair)): row for pair, row in comparisons.items()}
    if len(normalized) != len(comparisons) or set(normalized) != set(
        itertools.combinations(ids, 2)
    ):
        raise ValueError("Expected one comparison for each unordered pair")
    neighbors = {member: [] for member in ids}
    for (left, right), pair in normalized.items():
        scores, fractions = pair["tm_scores"], pair["coverage"]
        if (
            len(scores) != 2
            or len(fractions) != 2
            or not all(0 <= x <= 1 for vector in (scores, fractions) for x in vector)
        ):
            raise ValueError("Expected two valid TM-scores and two alignment coverages")
        if min(scores) >= minimum_tm and min(fractions) >= minimum_coverage:
            neighbors[left].append(right)
            neighbors[right].append(left)
    assignments = {}
    for first in ids:
        if first in assignments:
            continue
        pending = [first]
        assignments[first] = first
        while pending:
            for member in neighbors[pending.pop()]:
                if member not in assignments:
                    assignments[member] = first
                    pending.append(member)
    return assignments


FOLDSEEK_EVALUATOR = "foldseek-easy-cluster-v1"


def _foldseek_version(binary, timeout):
    """The version line of the executable, or None when it does not report one."""
    try:
        run = subprocess.run(
            [binary, "version"],
            capture_output=True,
            text=True,
            timeout=min(timeout, 60),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = run.stdout.strip().splitlines()
    return lines[0].strip() if run.returncode == 0 and lines else None


def _cluster_foldseek(
    inputs, *, executable, minimum_tm, minimum_coverage, threads, timeout, record
):
    """Run easy-cluster once; with ``record`` also return the provenance of the run."""
    if not 0 < minimum_tm <= 1 or not 0 < minimum_coverage <= 1:
        raise ValueError("Foldseek thresholds must be in (0, 1]")
    if (
        type(threads) is not int
        or threads < 1
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Invalid Foldseek threads or timeout")
    provenance = {
        "evaluator": FOLDSEEK_EVALUATOR,
        "executed": False,
        "executable_sha256": None,
        "software_version": None,
        "parameters": {
            "minimum_tm": minimum_tm,
            "minimum_coverage": minimum_coverage,
            "alignment_type": 1,
            "coverage_mode": 0,
            "threads": threads,
            "timeout_s": timeout,
        },
        "inputs": [],
        "input_set_digest": identity([]),
    }
    if not inputs:
        return {}, provenance
    binary = shutil.which(str(executable))
    if binary is None:
        raise FileNotFoundError(f"Foldseek executable unavailable: {executable}")
    if record:
        provenance["executable_sha256"] = file_digest(Path(binary))
        provenance["software_version"] = _foldseek_version(binary, timeout)
    with tempfile.TemporaryDirectory(prefix="protrelay-foldseek-") as directory:
        root = Path(directory)
        source = root / "structures"
        source.mkdir()
        aliases = {}
        for index, (member, (path, chain_id)) in enumerate(sorted(inputs.items())):
            alias = f"chain{index:09d}"
            mapping = _write_chain(path, chain_id, source / f"{alias}.pdb", ca_only=False)
            aliases[alias] = member
            if record:
                provenance["inputs"].append(
                    {
                        "member": member,
                        "sha256": file_digest(path),
                        "chain": chain_id,
                        "author_residues": mapping,
                    }
                )
        command = [
            binary,
            "easy-cluster",
            str(source),
            str(root / "groups"),
            str(root / "tmp"),
            "--alignment-type",
            "1",
            "--tmscore-threshold",
            str(minimum_tm),
            "-c",
            str(minimum_coverage),
            "--cov-mode",
            "0",
            "--threads",
            str(threads),
        ]
        with (
            (root / "foldseek.log").open("w+") as log,
            subprocess.Popen(
                command, start_new_session=True, stdout=log, stderr=subprocess.STDOUT
            ) as process,
        ):
            try:
                status = process.wait(timeout=timeout)
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
            if status:
                log.seek(0)
                raise RuntimeError(f"Foldseek exit {status}: {log.read()[-1000:]}")
        result = {}
        for line in (root / "groups_cluster.tsv").read_text().splitlines():
            representative, member = [
                Path(name).stem.removesuffix("_A") for name in line.split("\t")
            ]
            if (
                representative not in aliases
                or member not in aliases
                or aliases[member] in result
            ):
                raise ValueError("Unknown or duplicate Foldseek cluster member")
            result[aliases[member]] = aliases[representative]
        if result.keys() != inputs.keys():
            raise ValueError("Incomplete Foldseek cluster assignments")
    provenance["executed"] = True
    provenance["input_set_digest"] = identity(provenance["inputs"]) if record else None
    return result, provenance


def cluster_foldseek(
    inputs,
    *,
    executable="foldseek",
    minimum_tm,
    minimum_coverage,
    threads=1,
    timeout=3600,
):
    """Cluster declared (path, chain) inputs using Foldseek easy-cluster with two-sided coverage."""
    return _cluster_foldseek(
        inputs,
        executable=executable,
        minimum_tm=minimum_tm,
        minimum_coverage=minimum_coverage,
        threads=threads,
        timeout=timeout,
        record=False,
    )[0]


def cluster_foldseek_report(
    inputs,
    *,
    executable="foldseek",
    minimum_tm,
    minimum_coverage,
    threads=1,
    timeout=3600,
):
    """Cluster as ``cluster_foldseek`` does and record how, as a JSON-ready mapping.

    ``assignments`` is the map ``cluster_foldseek`` returns. The record holds the evaluator,
    the executable SHA-256 and the version line it reports (``None`` when it reports none),
    the thresholds and options of the run, and the selected input set: one row for each member
    with the structure SHA-256, chain and author residue identifiers, in member order, and the
    digest of those rows. An empty input set runs nothing and names no executable
    (``executed`` is false).
    """
    assignments, provenance = _cluster_foldseek(
        inputs,
        executable=executable,
        minimum_tm=minimum_tm,
        minimum_coverage=minimum_coverage,
        threads=threads,
        timeout=timeout,
        record=True,
    )
    return {"assignments": assignments, **provenance}
