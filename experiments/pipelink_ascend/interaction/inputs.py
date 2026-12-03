"""Freeze the correctness inputs before any device run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from interaction.design import G_KINDS, R_KINDS, RANDOM_SEEDS
from targets.gemm_relu import make_inputs as gemm_inputs
from targets.rmsnorm import make_inputs as rms_inputs


def case_seeds(kind: str) -> tuple[int, ...]:
    if kind == "random":
        return tuple(RANDOM_SEEDS)
    if kind == "small":
        return (RANDOM_SEEDS[0],)
    return (0,)


def input_path(run: Path, quartet_id: str) -> Path:
    return run / "inputs" / f"{quartet_id}.pt"


def freeze_inputs(run: Path, manifest: dict[str, Any]) -> None:
    """Write one CPU tensor file per quartet. Existing files are left untouched."""
    dest = run / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    for quartet in manifest["quartets"]:
        path = input_path(run, quartet["quartet_id"])
        if path.exists():
            continue
        cases = []
        if quartet["family"] == "G":
            m, n, k = quartet["shape"]
            for kind in G_KINDS:
                for seed in case_seeds(kind):
                    a, b, bias = gemm_inputs(kind, m, n, k, seed)
                    cases.append({"kind": kind, "seed": seed, "a": a, "b": b, "bias": bias})
        else:
            m, n = quartet["shape"]
            for kind in R_KINDS:
                for seed in case_seeds(kind):
                    x, residual, weight = rms_inputs(kind, m, n, seed)
                    cases.append({"kind": kind, "seed": seed, "x": x, "residual": residual, "weight": weight})
        torch.save({"quartet_id": quartet["quartet_id"], "family": quartet["family"], "cases": cases}, path)


def load_inputs(run: Path, quartet_id: str) -> dict[str, Any]:
    return torch.load(input_path(run, quartet_id), map_location="cpu", weights_only=False)
