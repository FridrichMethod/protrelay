"""Native-process hooks for pinned BoltzGen; never import this as a model dependency.

The diffusion loop stays vendor-owned. Exact, checked source substitutions add
projection at each state transition; no vendor checkout is edited on disk.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import textwrap
from pathlib import Path


def _replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Pinned BoltzGen hook anchor changed: {old[:80]}")
    return source.replace(old, new)


def _rigid_transform(source, target, mask):
    """Return the same proper least-squares transform for coordinates and anchors."""
    import torch

    weights = mask.double().unsqueeze(-1)
    a, b = source.double(), target.double()
    if (
        not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
        or (mask.bool().sum(-1) < 3).any()
    ):
        raise ValueError(
            "Rigid alignment requires finite coordinates and >=3 anchor atoms"
        )
    ac = (a * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True)
    bc = (b * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True)
    covariance = (a - ac).transpose(-1, -2) @ ((b - bc) * weights)
    u, singular, vh = torch.linalg.svd(covariance)
    if (singular[:, 1] <= singular[:, 0].clamp_min(1.0) * 1e-10).any():
        raise ValueError(
            "Degenerate rigid-alignment anchors: fewer than two independent directions"
        )
    correction = torch.eye(3, dtype=a.dtype, device=a.device).unsqueeze(0)
    correction[:, -1, -1] = torch.linalg.det(u @ vh)
    rotation = u @ correction @ vh
    return rotation, bc - ac @ rotation


class Projector:
    """Keep a single anchor frame through centering, SE(3), and reverse alignment."""

    def __init__(self, feats, atom_mask, multiplicity, report):
        import torch

        if atom_mask.shape[0] != 1 or multiplicity != 1:
            raise ValueError(
                "BoltzGen hard projection v1 requires batch=1, multiplicity=1"
            )
        self.atom_mask = atom_mask.bool()
        self.mask = feats["protrelay_fixed_mask"].bool()
        if self.mask.shape != atom_mask.shape or not self.mask.any():
            raise ValueError("Missing or malformed hard atom mask")
        if (self.mask & ~atom_mask.bool()).any():
            raise ValueError("Hard atom mask includes padding")
        self.gauge_mask = feats["protrelay_target_fixed_mask"].bool()
        if (
            self.gauge_mask.shape != self.mask.shape
            or not self.gauge_mask.any()
            or (self.gauge_mask & ~self.mask).any()
        ):
            raise ValueError(
                "Target frame mask must be a nonempty subset of resolved hard atoms"
            )
        self.original = feats["protrelay_fixed_coords"].double()
        self.reference = self.original.clone()
        self.rotation = torch.eye(
            3, dtype=torch.float64, device=atom_mask.device
        ).unsqueeze(0)
        self.translation = torch.zeros(
            (1, 1, 3), dtype=torch.float64, device=atom_mask.device
        )
        self.events = []
        self.step_index = -1
        self.report = Path(report)

    def project(self, coordinates, label):
        """Project only selected real atoms, recording both displacement and error."""
        import torch

        reference = self.reference.to(coordinates)
        before = torch.linalg.vector_norm(
            coordinates[self.mask] - reference[self.mask], dim=-1
        ).max()
        projected = torch.where(self.mask.unsqueeze(-1), reference, coordinates)
        error = torch.linalg.vector_norm(
            projected[self.mask].double() - self.reference[self.mask], dim=-1
        ).max()
        if not torch.isfinite(projected).all() or error.item() > 1e-4:
            raise ValueError(
                "Hard projection nonfinite coordinates or tensor error > 1e-4 A"
            )
        self.events.append(
            {
                "event": label,
                "step": self.step_index,
                "max_displacement_A": before.item(),
                "max_error_A": error.item(),
            }
        )
        return projected

    def transform(self, rotation, translation):
        """Apply a shared rigid transform and recompute anchors without accumulated drift."""
        rotation, translation = rotation.double(), translation.double()
        self.rotation = self.rotation @ rotation
        self.translation = self.translation @ rotation + translation
        self.reference = self.original @ self.rotation + self.translation

    def center(self, coordinates, atom_mask):
        """Center coordinates and anchors using the identical masked centroid."""
        import torch

        self.step_index += 1
        mean = (coordinates * atom_mask.unsqueeze(-1)).sum(
            1, keepdim=True
        ) / atom_mask.sum(1, keepdim=True).unsqueeze(-1)
        identity = torch.eye(
            3, dtype=coordinates.dtype, device=coordinates.device
        ).unsqueeze(0)
        self.transform(identity, -mean)
        return self.project(coordinates - mean, "center")

    def augment(self, coordinates, rotation, translation):
        """Apply the same SE(3) to every atom and the anchors, outside mixed precision."""
        self.transform(rotation, translation)
        # The native loop may run under bf16 autocast. Keep coordinate arithmetic
        # in double until the single output cast, matching the anchor transform.
        transformed = (
            coordinates.double() @ rotation.double() + translation.double()
        ).to(coordinates)
        return self.project(transformed, "augmentation")

    def denoised(self, coordinates):
        """Fix the denoiser's free rigid-body gauge before imposing hard coordinates.

        Native training aligns ground truth to the prediction before its MSE
        loss. The prediction therefore has no unique absolute translation or
        rotation. Fit only the fixed target and ligand anchors, apply ONE SE(3) to every atom,
        then project. Internal denoised geometry is unchanged by the gauge fit.
        """
        import torch

        raw = coordinates.double()
        rotation, translation = _rigid_transform(raw, self.reference, self.gauge_mask)
        aligned = raw @ rotation + translation
        before = torch.linalg.vector_norm(
            raw[self.mask] - self.reference[self.mask], dim=-1
        )
        after = torch.linalg.vector_norm(
            aligned[self.mask] - self.reference[self.mask], dim=-1
        )
        free = ~self.mask & self.atom_mask
        free_displacement = torch.linalg.vector_norm(aligned[free] - raw[free], dim=-1)
        projected = self.project(aligned.to(coordinates), "denoised")
        self.events[-1].update(
            {
                "frame_fit": "proper-rigid-target-and-ligand",
                "raw_fixed_rmsd_A": before.square().mean().sqrt().item(),
                "raw_fixed_max_error_A": before.max().item(),
                "aligned_fixed_rmsd_A": after.square().mean().sqrt().item(),
                "aligned_fixed_max_error_A": after.max().item(),
                "free_rigid_displacement_max_A": free_displacement.max().item()
                if free.any()
                else 0.0,
                "frame_fit_rotation": rotation.tolist(),
                "frame_fit_translation_A": translation.tolist(),
            }
        )
        for name, mask in [
            ("target", self.gauge_mask),
            ("motif", self.mask & ~self.gauge_mask),
        ]:
            for prefix, value in [("raw", raw), ("aligned", aligned)]:
                errors = torch.linalg.vector_norm(
                    value[mask] - self.reference[mask], dim=-1
                )
                self.events[-1][f"{prefix}_{name}_rmsd_A"] = (
                    errors.square().mean().sqrt().item() if mask.any() else None
                )
                self.events[-1][f"{prefix}_{name}_max_error_A"] = (
                    errors.max().item() if mask.any() else None
                )
        return projected

    def reverse_align(self, noisy, denoised, atom_mask):
        """Check the constrained target frame, applying one shared SE(3) to noisy.

        Hard targets remove the native unrestricted rigid gauge. Both inputs
        already share identical target anchors, so this target-only fit is
        identity up to roundoff. Native all-atom reverse fitting would move free
        atoms relative to targets when followed by projection; that unrestricted
        heuristic is deliberately replaced in opt-in hard sampling.
        """
        import torch

        if (self.gauge_mask & ~atom_mask.bool()).any():
            raise ValueError(
                "Target frame mask includes absent reverse-alignment atoms"
            )
        rotation, translation = _rigid_transform(noisy, denoised, self.gauge_mask)
        aligned = (noisy.double() @ rotation + translation).to(noisy)
        displacement = torch.linalg.vector_norm(aligned - noisy, dim=-1)
        projected = self.project(aligned, "reverse_alignment")
        self.events[-1].update(
            {
                "frame_fit": "proper-rigid-target-and-ligand",
                "all_atom_rigid_displacement_max_A": displacement.max().item(),
                "frame_fit_rotation": rotation.tolist(),
                "frame_fit_translation_A": translation.tolist(),
            }
        )
        return projected

    def restore(self, coordinates):
        """Return the final sample in the original source frame and persist the audit."""
        import torch

        restored = (
            (coordinates.double() - self.translation) @ torch.linalg.inv(self.rotation)
        ).to(coordinates)
        self.reference = self.original
        restored = self.project(restored, "restore_source_frame")
        self.report.write_text(
            json.dumps(
                {
                    "schema": "protrelay-boltzgen-projection-v3",
                    "frame_contract": "shared-center-augmentation; target-only-denoised-gauge; constrained-target-only-reverse",
                    "events": self.events,
                },
                indent=2,
            )
        )
        return restored


def patched_sample(original, report):
    """Compile a checked instrumentation of the pinned sampler in its native globals."""
    source = textwrap.dedent(inspect.getsource(original))
    source = _replace_once(
        source,
        'feats = network_condition_kwargs["feats"]',
        'feats = network_condition_kwargs["feats"]\n    projector = _Projector(feats, atom_mask, multiplicity, _projection_report)\n    atom_coords = projector.project(atom_coords, "initial")',
    )
    source = _replace_once(
        source,
        "atom_coords = center(atom_coords, atom_mask)",
        "atom_coords = projector.center(atom_coords, atom_mask)",
    )
    source = _replace_once(
        source,
        """atom_coords = (
                torch.einsum("bmd,bds->bms", atom_coords, random_R) + random_tr
            )""",
        "atom_coords = projector.augment(atom_coords, random_R, random_tr)",
    )
    source = _replace_once(
        source,
        "atom_coords_noisy = atom_coords + eps",
        'atom_coords_noisy = projector.project(atom_coords + eps, "noisy")',
    )
    source = _replace_once(
        source,
        "if self.alignment_reverse_diff:",
        "atom_coords_denoised = projector.denoised(atom_coords_denoised)\n\n        if self.alignment_reverse_diff:",
    )
    source = _replace_once(
        source,
        """weighted_rigid_align(
                    atom_coords_noisy.float(),
                    atom_coords_denoised.float(),
                    atom_mask.float(),
                    atom_mask.float(),
                )""",
        """projector.reverse_align(
                    atom_coords_noisy.float(), atom_coords_denoised.float(), atom_mask.float()
                )""",
    )
    source = _replace_once(
        source,
        "# note here I believe",
        'atom_coords_denoised = projector.project(atom_coords_denoised, "denoised_aligned")\n\n        # note here I believe',
    )
    source = _replace_once(
        source,
        "coords_traj.append(atom_coords_next)",
        'atom_coords_next = projector.project(atom_coords_next, "step")\n        coords_traj.append(atom_coords_next)',
    )
    source = _replace_once(
        source,
        "sample_atom_coords=atom_coords,",
        "sample_atom_coords=projector.restore(atom_coords),",
    )
    namespace = dict(
        original.__globals__, _Projector=Projector, _projection_report=str(report)
    )
    exec(compile(source, "<protrelay-pinned-boltzgen-sample>", "exec"), namespace)
    return namespace[original.__name__]


def _feature_controls(data, features, config, report):  # ruff: ignore[complex-structure]
    """Resolve native feature indices from real atoms, never positions in atom14."""
    import torch

    tokens = data.tokens
    targets = set(config["target_chains"])
    motif = {(r["chain"], r["residue"]): r["name"] for r in config["motif_residues"]}
    requested = {
        (a["chain"], a["residue"], a["name"], a["atom"]): a
        for a in config["fixed_atoms"]
    }
    if len(requested) != len(config["fixed_atoms"]):
        raise ValueError("Duplicate hard atom identities")
    token_keys = []
    seen_motif = set()
    groups = torch.zeros_like(features["structure_group"])
    for i, token in enumerate(tokens):
        chain = str(data.structure.chains[int(token["asym_id"])]["name"])
        key = (chain, int(token["res_idx"]) + 1)
        token_keys.append(key)
        if chain in targets:
            groups[i] = 1
        if key in motif:
            if str(token["res_name"]) != motif[key] or token["design_mask"]:
                raise ValueError(f"Motif sequence identity is not fixed: {key}")
            seen_motif.add(key)
            groups[i] = {"G0": 0, "G1": 1, "G2": 2}[config["geometry"]]
    if seen_motif != set(motif):
        raise ValueError("Native parser lost required motif residues")
    features["structure_group"] = groups
    features["token_distance_mask"] = (
        (groups[:, None] == groups[None, :]) & (groups[:, None] > 0)
    ).to(features["token_distance_mask"])
    fixed_mask = torch.zeros_like(features["atom_pad_mask"], dtype=torch.bool)
    target_fixed_mask = torch.zeros_like(fixed_mask)
    fixed_coords = torch.zeros((*fixed_mask.shape, 3), dtype=torch.float64)
    identities = []
    name_reconciliations = []
    found = set()
    indices = features["atom_to_token"].long().argmax(-1)
    for i in features["atom_pad_mask"].bool().nonzero().flatten().tolist():
        token_index = int(indices[i])
        token = tokens[token_index]
        old = int(features["new_to_old_atomidx"][i])
        if old < 0 or bool(features["fake_atom_mask"][i]):
            continue
        atom = data.structure.atoms[old]
        key = (*token_keys[token_index], str(token["res_name"]), str(atom["name"]))
        if key not in requested:
            continue
        if key in found or not bool(features["atom_resolved_mask"][i]):
            raise ValueError(f"Duplicate or unresolved hard atom: {key}")
        expected = requested[key]
        native = torch.as_tensor(
            data.structure.coords[old]["coords"].copy(), dtype=torch.float64
        )
        xyz = torch.tensor(expected["xyz"], dtype=torch.float64)
        if torch.linalg.vector_norm(native - xyz).item() > 0.002:
            # The pinned parser swaps ARG NH1/NH2 according to the CD distance.
            # Restore the requested source atom names, and report that explicit
            # reconciliation; all other unrequested coordinate changes fail.
            partner_name = {"NH1": "NH2", "NH2": "NH1"}.get(key[-1])
            partner = requested.get((*key[:-1], partner_name))
            if (
                key[-2] != "ARG"
                or partner is None
                or torch.linalg.vector_norm(
                    native - torch.tensor(partner["xyz"], dtype=torch.float64)
                ).item()
                > 0.002
            ):
                raise ValueError(f"Native parser changed hard atom coordinates: {key}")
            name_reconciliations.append(
                {
                    "chain": key[0],
                    "residue": key[1],
                    "atom": key[-1],
                    "native_source_atom": partner_name,
                }
            )
        asym = int(token["asym_id"])
        if asym >= 26:
            raise ValueError("Hard projection v1 only supports <=26 native chains")
        fixed_mask[i] = True
        target_fixed_mask[i] = key[0] in targets
        fixed_coords[i] = xyz
        found.add(key)
        identities.append(
            {**expected, "feature_index": i, "output_chain": chr(65 + asym)}
        )
    if found != set(requested):
        raise ValueError(
            f"Native feature conversion lost fixed atoms: {set(requested) - found}"
        )
    features["protrelay_fixed_mask"] = fixed_mask
    features["protrelay_target_fixed_mask"] = target_fixed_mask
    features["protrelay_fixed_coords"] = fixed_coords
    Path(report).write_text(
        json.dumps(
            {
                "schema": config["schema"],
                "geometry": config["geometry"],
                "mode": config["mode"],
                "fixed_atoms": identities,
                "target_frame_atom_indices": target_fixed_mask.nonzero()
                .flatten()
                .tolist(),
                "native_name_reconciliations": name_reconciliations,
                "motif_residues": config["motif_residues"],
                "vendor_sha256": config["vendor_sha256"],
                "adapter_sha256": config["adapter_sha256"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return features


def install(config=None, report_dir=None):  # ruff: ignore[complex-structure]
    """Seed every featurizer call and optionally install verified experimental controls."""
    import boltzgen
    import numpy as np
    from boltzgen.data.feature.featurizer import Featurizer

    if config is not None:
        if (
            config["schema"] != "protrelay-boltzgen-controls-v1"
            or config["batch_size"] != 1
            or config["multiplicity"] != 1
        ):
            raise ValueError(
                "Unsupported BoltzGen controls schema or batch/multiplicity"
            )
        root = Path(boltzgen.__file__).parent
        for name, expected in config["vendor_sha256"].items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"BoltzGen vendor hash mismatch: {name}")
        Path(report_dir).mkdir(parents=True, exist_ok=True)
    original = Featurizer.process

    def process(self, data, random, *args, **kwargs):  # ruff: ignore[unused-function-argument]
        # default_rng(None) ignores Lightning/NumPy seeds. Draw from the seeded
        # legacy generator, which Lightning also seeds separately in each worker.
        seeded = np.random.default_rng(
            int(np.random.randint(0, 2**32, dtype=np.uint64))
        )  # ruff: ignore[numpy-legacy-random]
        features = original(self, data, seeded, *args, **kwargs)
        return (
            features
            if config is None
            else _feature_controls(
                data, features, config, Path(report_dir) / "features.json"
            )
        )

    Featurizer.process = process
    if config is not None and config["mode"] != "soft":
        from boltzgen.model.modules.diffusion import AtomDiffusion
        from boltzgen.model.modules.masker import BoltzMasker

        original_mask = BoltzMasker.forward

        def mask(self, feats):
            masked = original_mask(self, feats)
            for key in (
                "protrelay_fixed_mask",
                "protrelay_target_fixed_mask",
                "protrelay_fixed_coords",
            ):
                masked[key] = feats[key]
            return masked

        BoltzMasker.forward = mask
        AtomDiffusion.sample = patched_sample(
            AtomDiffusion.sample, Path(report_dir) / "projection.json"
        )
