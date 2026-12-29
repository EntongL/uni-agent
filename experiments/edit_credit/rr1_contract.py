"""RR1 legal-domain contracts: P1/P2 main points plus independent holdout.

Holdout sizes are chosen only from the trusted reference and the frozen
fallback table. Candidate kernels never participate in point selection.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.edit_credit.cudallm_points import (
    MAX_ELEMENTS,
    MIN_AXIS,
    POINTS,
    SEED as M_SEED,
    SHAPE_POINTS,
    all_finite,
    build_contract,
    build_model,
    candidate_moves,
    forward,
    init_args,
    materialize,
    tensor_leaves,
)
from experiments.edit_credit.io_util import sha256_text
from experiments.verification_budget import p2_measure

H_POINTS = ("h1", "h2", "h3", "h4")
H_SEED0 = 20261228
ANCHORS = ("s0", "s0_reseed")
M_POINTS = SHAPE_POINTS
ALL_MEASURE_POINTS = (*ANCHORS, *M_POINTS, *H_POINTS)
K2_POINTS = ("plus17", "plus1")
K1_POINTS = ("plus17",)


def holdout_seed(name: str) -> int:
    return H_SEED0 + H_POINTS.index(name) + 1


def shape_signature(point: dict, *, reference_hash: str, mode: str, init: list) -> str:
    payload = {
        "tensors": point.get("tensors"),
        "move": point.get("move"),
        "size": point.get("size"),
        "seed": point.get("seed"),
        "resample": point.get("resample"),
        "reference_hash": reference_hash,
        "mode": mode,
        "init_args": init,
        "protocol": "cudallm_points.materialize",
    }
    return sha256_text(json.dumps(payload, sort_keys=True, default=str))


def tensor_shape_key(point: dict) -> tuple:
    return tuple(tuple(item.get("shape") or []) for item in point.get("tensors") or [])


def _numel(point: dict) -> int:
    total = 0
    for item in point.get("tensors") or []:
        count = 1
        for dim in item.get("shape") or []:
            count *= int(dim)
        total += count
    return total


def _try_point(module, model, state, name: str, move: list, size: int, seed: int) -> dict | None:
    import torch

    point = {"seed": seed, "resample": True, "move": move, "size": size}
    try:
        inputs = materialize(module, point)
        if sum(tensor.numel() for tensor in tensor_leaves(inputs)) > MAX_ELEMENTS:
            return None
        model.load_state_dict(state)
        outputs = forward(model, inputs, 0)
        model.load_state_dict(state)
        again = forward(model, inputs, 1)
    except Exception:  # noqa: BLE001
        return None
    if not outputs or not all_finite(outputs) or not all_finite(again):
        return None
    if [list(item.shape) for item in outputs] != [list(item.shape) for item in again]:
        return None
    return {
        "input_id": name,
        "seed": seed,
        "resample": True,
        "move": move,
        "size": size,
        "tensors": [{"shape": list(tensor.shape)} for tensor in tensor_leaves(inputs)],
        "expected_output": {"shape": [sum(tensor.numel() for tensor in outputs)]},
        "output_shapes": [list(item.shape) for item in outputs],
    }


def _second_axis(shipped, primary_move: list) -> dict | None:
    primary = {tuple(item) for item in primary_move}
    for option in candidate_moves(shipped):
        spots = {tuple(item) for item in option["move"]}
        if spots and spots != primary:
            return option
    return None


def _legal_size(size: int) -> bool:
    return isinstance(size, int) and size >= 1


def extend_holdout(reference: Path, contract: dict) -> dict:
    """Add four independent holdout points to an existing M contract."""
    import torch

    if not contract.get("ok"):
        return {**contract, "holdout_ok": False, "holdout_reason": contract.get("reason") or "m_contract_failed"}
    module = p2_measure._load_module(reference, "rr1_reference")
    args = init_args(module)
    torch.manual_seed(M_SEED)
    shipped = module.get_inputs()
    modes = contract.get("modes") or ["eval"]
    model = build_model(module, "Model", args, "cpu", modes[0])
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    primary_move = contract["move"]
    n = int(contract["size"])
    second = _second_axis(shipped, primary_move)
    m = int(second["size"]) if second else None
    second_move = second["move"] if second else None

    existing = [point for point in contract["points"]]
    used_shapes = {tensor_shape_key(point) for point in existing}

    def accept(name: str, move: list, size: int) -> dict | None:
        if not _legal_size(size):
            return None
        built = _try_point(module, model, state, name, move, size, holdout_seed(name))
        if built is None:
            return None
        key = tensor_shape_key(built)
        if key in used_shapes:
            return None
        if _numel(built) > MAX_ELEMENTS:
            return None
        return built

    planned = {
        "h1": [(primary_move, size) for size in (2 * n, 3 * n, n // 4)],
        "h2": [(primary_move, size) for size in (n + 7, n + 31, n - 7, n - 31)],
        "h3": (
            [(second_move, size) for size in (2 * m, m // 2, m + 7)]
            if second_move is not None and m is not None
            else []
        )
        + [(primary_move, size) for size in (3 * n, n // 4, (3 * n) // 2)],
        "h4": (
            [(second_move, size) for size in (m + 31, m - 7, (3 * m) // 2)]
            if second_move is not None and m is not None
            else []
        )
        + [(primary_move, size) for size in (2 * n + 7, 2 * n - 7, n + 31, n - 31)],
    }
    holdout = []
    chosen = {}
    for name in H_POINTS:
        picked = None
        for move, size in planned[name]:
            if move is None:
                continue
            picked = accept(name, move, int(size))
            if picked is not None:
                break
        if picked is None:
            return {
                **contract,
                "holdout_ok": False,
                "holdout_reason": f"no_legal_unique_{name}",
                "holdout_attempted": chosen,
            }
        used_shapes.add(tensor_shape_key(picked))
        holdout.append(picked)
        chosen[name] = {"size": picked["size"], "move": picked["move"]}

    points = list(contract["points"]) + holdout
    return {
        **contract,
        "holdout_ok": True,
        "holdout_reason": None,
        "second_axis": {"size": m, "move": second_move} if second else None,
        "holdout_rule": "v5-15.3-A3",
        "holdout_seeds": {name: holdout_seed(name) for name in H_POINTS},
        "points": points,
        "m_points": [point["input_id"] for point in contract["points"]],
        "h_points": list(H_POINTS),
    }


def build_rr1_contract(reference: Path, frozen_m: dict | None = None) -> dict:
    base = frozen_m if frozen_m and frozen_m.get("ok") else build_contract(reference)
    if not base.get("ok"):
        return {**base, "holdout_ok": False, "holdout_reason": base.get("reason") or "m_contract_failed"}
    missing = [name for name in POINTS if name not in {point["input_id"] for point in base.get("points") or []}]
    if missing:
        return {"ok": False, "reason": "incomplete_m_points", "missing": missing, "holdout_ok": False}
    return extend_holdout(reference, base)


def contract_public_view(contract: dict) -> dict:
    """Drop concrete holdout sizes before any repository return files."""
    points = []
    for point in contract.get("points") or []:
        item = {"input_id": point["input_id"], "seed": point["seed"], "resample": point.get("resample")}
        if point["input_id"] in H_POINTS:
            item["shape_sha256"] = hashlib.sha256(
                json.dumps(point.get("tensors"), sort_keys=True).encode("utf-8")
            ).hexdigest()
        else:
            item["tensors"] = point.get("tensors")
            item["move"] = point.get("move")
            item["size"] = point.get("size")
        points.append(item)
    return {
        "ok": contract.get("ok"),
        "holdout_ok": contract.get("holdout_ok"),
        "reason": contract.get("reason") or contract.get("holdout_reason"),
        "modes": contract.get("modes"),
        "size": contract.get("size"),
        "move": contract.get("move"),
        "breaks_equality": contract.get("breaks_equality"),
        "n_points": len(points),
        "points": points,
        "min_axis": MIN_AXIS,
    }
