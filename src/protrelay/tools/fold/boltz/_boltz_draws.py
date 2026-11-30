"""Observe Boltz2's native confidence permutation and actual diffusion widths."""

from __future__ import annotations

import importlib
import json
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch


class _WriterTorch:
    """Delegate writer tensor operations and retain its actual confidence permutation."""

    def __init__(self, torch, scores):
        self.torch = torch
        self.scores = scores
        self.order = None

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def argsort(self, values, *args, **kwargs):
        order = self.torch.argsort(values, *args, **kwargs)
        if values is self.scores:
            if self.order is not None or kwargs.get("descending") is not True:
                raise ValueError("Unexpected confidence sorting in native Boltz writer")
            self.order = order.tolist()
        return order


@contextmanager
def observe_draws(native, out: Path, count: int, seed: int | None):
    """Observe a single native predict/writer invocation without re-sorting tied scores."""
    writer_module = importlib.import_module(native.BoltzWriter.__module__)
    diffusion = importlib.import_module("boltz.model.modules.diffusionv2").AtomDiffusion
    native_forward = diffusion.preconditioned_network_forward
    native_write = native.BoltzWriter.write_on_batch_end
    widths: Counter[int] = Counter()

    @wraps(native_forward)
    def forward(self, noised_atom_coords, *args, **kwargs):
        widths[int(noised_atom_coords.shape[0])] += 1
        return native_forward(self, noised_atom_coords, *args, **kwargs)

    @wraps(native_write)
    def write(
        self,
        trainer,
        pl_module,
        prediction,
        batch_indices,
        batch,
        batch_idx,
        dataloader_idx,
    ):
        if prediction["exception"]:
            return native_write(
                self,
                trainer,
                pl_module,
                prediction,
                batch_indices,
                batch,
                batch_idx,
                dataloader_idx,
            )
        coordinates = prediction["coords"]
        if len(batch["record"]) != 1 or coordinates.shape[0] != count:
            raise ValueError(
                "Native Boltz draw group must have one complex and the requested count"
            )
        observed = _WriterTorch(writer_module.torch, prediction["confidence_score"])
        with patch.object(writer_module, "torch", observed):
            result = native_write(
                self,
                trainer,
                pl_module,
                prediction,
                batch_indices,
                batch,
                batch_idx,
                dataloader_idx,
            )
        if observed.order is None or sorted(observed.order) != list(range(count)):
            raise ValueError(
                "Native Boltz writer did not expose a complete draw permutation"
            )
        if not widths:
            raise ValueError("No native Boltz diffusion forward was observed")
        draw_to_rank = [0] * count
        for rank, ordinal in enumerate(observed.order):
            draw_to_rank[ordinal] = rank
        receipt = {
            "record_id": batch["record"][0].id,
            "seed": seed,
            "samples_per_seed": count,
            "draw_to_rank": draw_to_rank,
            "diffusion_forward_width_counts": dict(sorted(widths.items())),
            "peak_diffusion_forward_width": max(widths),
        }
        with (out / "draw-ranks.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, allow_nan=False)
            stream.write("\n")
        return result

    with (
        patch.object(diffusion, "preconditioned_network_forward", forward),
        patch.object(native.BoltzWriter, "write_on_batch_end", write),
    ):
        yield
