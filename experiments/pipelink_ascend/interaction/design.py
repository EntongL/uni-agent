"""Frozen quartet design, block order, and reversal labels.

Nothing in this module reads device latencies from a run. The classifier is
checked with the synthetic fixtures from the experiment plan.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
INTERACTION = Path(__file__).resolve().parent

PLAN_SEED = 1701
SMOKE_ORDER_SEED = 1700
RANDOM_SEEDS = (11, 29, 47)
G_KINDS = ("random", "zeros", "relu_cutoff", "bias_only")
R_KINDS = ("random", "zeros", "large", "small")
G_ATOL, G_RTOL = 0.25, 0.05
R_ATOL, R_RTOL = 0.004, 0.002
R_EPS = 1e-6
G_TILES = {0: {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, 1: {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}}
R_BLOCKS = {0: 1024, 1: 512}
AB_LABELS = ("c0e0", "c0e1", "c1e0", "c1e1")
AA_LABELS = ("aa-c0-g0", "aa-c0-g1", "aa-c1-g0", "aa-c1-g1")
DELTA_FLOOR = math.log(1.03)
BLOCKS_PER_SESSION = 12
CYCLE = 4
WARMUP = 3
CAPTURES = 20
TIMEOUT_S = 300


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(raw)


def m_band(m: int) -> str:
    if m <= 32:
        return "le32"
    if m <= 256:
        return "33_256"
    return "gt256"


def source_files() -> dict[str, Path]:
    names = [
        "interaction/gemm_cells.py",
        "interaction/rmsnorm_cells.py",
        "interaction/design.py",
        "interaction/runner.py",
        "interaction/pilot.py",
        "kernels/gemm_relu_b1.py",
        "kernels/gemm_relu_b2.py",
        "kernels/rmsnorm_b2.py",
        "evaluate.py",
        "configs/l1_gemm_relu.json",
        "configs/l1_rmsnorm.json",
    ]
    return {name: ROOT / name for name in names}


def source_hashes() -> dict[str, str]:
    return {name: sha256_file(path) for name, path in source_files().items()}


def load_shapes() -> list[dict[str, Any]]:
    gemm = json.loads((ROOT / "configs/l1_gemm_relu.json").read_text())
    rms = json.loads((ROOT / "configs/l1_rmsnorm.json").read_text())
    rows: list[dict[str, Any]] = []
    for split, cases in (("main", gemm["main_shapes"]), ("holdout", gemm["holdout_shapes"])):
        for case in cases:
            m, n, k = int(case["M"]), int(case["N"]), int(case["K"])
            rows.append({
                "quartet_id": f"g_{case['case_id']}",
                "family": "G",
                "split": split,
                "case_id": case["case_id"],
                "shape": [m, n, k],
                "M": m,
                "m_band": m_band(m),
            })
    for split, cases in (("main", rms["main_shapes"]), ("holdout", rms["holdout_shapes"])):
        for m, n in cases:
            m, n = int(m), int(n)
            rows.append({
                "quartet_id": f"r_{split}_{m}x{n}",
                "family": "R",
                "split": split,
                "case_id": f"{m}x{n}",
                "shape": [m, n],
                "M": m,
                "m_band": m_band(m),
            })
    rows.extend([
        {
            "quartet_id": "smoke_g",
            "family": "G",
            "split": "smoke",
            "case_id": "smoke_128x128x128",
            "shape": [128, 128, 128],
            "M": 128,
            "m_band": m_band(128),
        },
        {
            "quartet_id": "smoke_r",
            "family": "R",
            "split": "smoke",
            "case_id": "smoke_4x1024",
            "shape": [4, 1024],
            "M": 4,
            "m_band": m_band(4),
        },
    ])
    return rows


def cell_defs(quartet: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    for c in (0, 1):
        for e in (0, 1):
            if quartet["family"] == "G":
                compile_args = dict(G_TILES[c])
                compile_args["vector_block"] = 1024 if e == 0 else None
                launches = 2 if e == 0 else 1
                source = "interaction/gemm_cells.py"
            else:
                compile_args = {"BLOCK": R_BLOCKS[c], "eps": R_EPS}
                launches = 1 if e == 0 else 2
                source = "kernels/rmsnorm_b2.py" if e == 0 else "interaction/rmsnorm_cells.py"
            cells.append({
                "quartet_id": quartet["quartet_id"],
                "c": c,
                "e": e,
                "label": f"c{c}e{e}",
                "launches": launches,
                "compile_args": compile_args,
                "source": source,
            })
    return cells


def build_manifest(seed: int) -> dict[str, Any]:
    if seed != PLAN_SEED:
        raise SystemExit(f"P1 plan seed is frozen at {PLAN_SEED}, got {seed}.")
    quartets = load_shapes()
    planned = [q for q in quartets if q["split"] != "smoke"]
    if len(planned) != 21:
        raise SystemExit(f"expected 21 planned quartets, found {len(planned)}")
    cells = [cell for q in quartets for cell in cell_defs(q)]
    keys = [(cell["quartet_id"], cell["c"], cell["e"]) for cell in cells]
    if len(keys) != len(set(keys)):
        raise SystemExit("quartet cell (quartet_id, c, e) is not unique")
    planned_cells = [cell for cell in cells if not cell["quartet_id"].startswith("smoke_")]
    if len(planned_cells) != 84:
        raise SystemExit(f"expected 84 planned cells, found {len(planned_cells)}")
    manifest = {
        "experiment": "p1_conditional_optimization",
        "protocol_version": 1,
        "plan_seed": seed,
        "random_seeds": list(RANDOM_SEEDS),
        "g_kinds": list(G_KINDS),
        "r_kinds": list(R_KINDS),
        "tolerances": {"G": {"atol": G_ATOL, "rtol": G_RTOL}, "R": {"atol": R_ATOL, "rtol": R_RTOL}},
        "protocol": {
            "warmup": WARMUP,
            "captures": CAPTURES,
            "blocks": BLOCKS_PER_SESSION,
            "cycle": CYCLE,
            "timeout_s": TIMEOUT_S,
            "infra_retries": 1,
            "delta_floor": DELTA_FLOOR,
            "timing_case": {"kind": "random", "seed": RANDOM_SEEDS[0]},
        },
        "contexts": {
            "G": {"c0": G_TILES[0], "c1": G_TILES[1], "e0": "fp32_gemm_plus_one_vector_epilogue", "e1": "fused_epilogue"},
            "R": {"c0_block": R_BLOCKS[0], "c1_block": R_BLOCKS[1], "e0": "one_kernel_two_passes", "e1": "two_kernels_partial_sums"},
        },
        "quartets": quartets,
        "cells": cells,
        "source_hashes": source_hashes(),
        "sessions": ["smoke", "discovery", "replication"],
        "order_seeds": {"smoke": SMOKE_ORDER_SEED, "discovery": 1702, "replication": 1703},
    }
    manifest["manifest_hash"] = sha256_json({k: v for k, v in manifest.items() if k != "manifest_hash"})
    return manifest


def parse_label(label: str) -> dict[str, Any]:
    if label.startswith("aa-"):
        # aa-c0-g0
        context = int(label[4])
        graph = int(label[-1])
        return {"control_kind": "aa", "c": context, "e": 0, "graph_id": label, "label": label}
    c = int(label[1])
    e = int(label[3])
    return {"control_kind": "ab", "c": c, "e": e, "graph_id": label, "label": label}


def latin_rows(rng: random.Random, labels: Sequence[str]) -> list[list[str]]:
    """One Latin square. Each label appears once in each row and each column."""
    n = len(labels)
    base = [[labels[(i + j) % n] for j in range(n)] for i in range(n)]
    row_perm = list(range(n))
    col_perm = list(range(n))
    renamed = list(labels)
    rng.shuffle(row_perm)
    rng.shuffle(col_perm)
    rng.shuffle(renamed)
    mapping = dict(zip(labels, renamed))
    return [[mapping[base[r][c]] for c in col_perm] for r in row_perm]


def make_block_orders(rng: random.Random, n_blocks: int = BLOCKS_PER_SESSION) -> list[list[dict[str, Any]]]:
    if n_blocks % CYCLE != 0:
        raise ValueError("block count must be a multiple of the cycle length")
    orders = []
    for _cycle in range(n_blocks // CYCLE):
        ab_rows = latin_rows(rng, AB_LABELS)
        aa_rows = latin_rows(rng, AA_LABELS)
        for row in range(CYCLE):
            phase = rng.randrange(2)
            steps = []
            for rank in range(CYCLE):
                pair = [parse_label(ab_rows[row][rank]), parse_label(aa_rows[row][rank])]
                if phase == 1:
                    pair.reverse()
                for item in pair:
                    item = dict(item)
                    item["rank"] = rank
                    steps.append(item)
            for position, item in enumerate(steps):
                item["position"] = position
            orders.append(steps)
    return orders


def build_session_schedule(quartets: Sequence[dict[str, Any]], order_seed: int, include_smoke: bool) -> dict[str, Any]:
    chosen = [q for q in quartets if (q["split"] == "smoke") == include_smoke]
    rng = random.Random(order_seed)
    ids = [q["quartet_id"] for q in chosen]
    rng.shuffle(ids)
    blocks = []
    for quartet_id in ids:
        # A fresh cycle stream per quartet keeps the Latin property inside the quartet.
        # The order seed still determines every permutation.
        q_rng = random.Random(rng.randrange(1 << 63))
        for block_id, order in enumerate(make_block_orders(q_rng)):
            blocks.append({
                "type": "block",
                "quartet_id": quartet_id,
                "block_id": block_id,
                "cycle_id": block_id // CYCLE,
                "order": order,
            })
    return {"order_seed": order_seed, "quartet_order": ids, "blocks": blocks}


def median(values: Sequence[float]) -> float:
    xs = sorted(values)
    if not xs:
        raise ValueError("median of an empty sample")
    mid = len(xs) // 2
    if len(xs) % 2:
        return float(xs[mid])
    return float(0.5 * (xs[mid - 1] + xs[mid]))


def percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of an empty sample")
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] * (hi - pos) + xs[hi] * (pos - lo))


def block_effects(t00: float, t01: float, t10: float, t11: float) -> tuple[float, float, float]:
    d0 = math.log(t00 / t01)
    d1 = math.log(t10 / t11)
    return d0, d1, d1 - d0


def session_pattern(d0: float, d1: float, delta: float) -> str:
    if d0 > delta and d1 < -delta:
        return "reversal_pos"
    if d0 < -delta and d1 > delta:
        return "reversal_neg"
    if (d0 > delta and d1 > delta) or (d0 < -delta and d1 < -delta):
        return "same_direction"
    return "weak"


def classify_quartet(pattern_a: str | None, pattern_b: str | None, *, failed: bool, missing: bool) -> str:
    if failed:
        return "infeasible"
    if missing or pattern_a is None or pattern_b is None:
        return "indeterminate"
    if pattern_a == pattern_b and pattern_a in ("reversal_pos", "reversal_neg"):
        return "stable_reversal"
    if pattern_a == pattern_b == "same_direction":
        return "same_direction"
    return "weak_or_unstable"


def decide(n_planned: int, n_complete: int, stable_strata: set[tuple[str, str]], n_stable: int, drift: bool) -> str:
    if drift or n_complete < 16 or n_planned != 21:
        return "inconclusive"
    if n_stable >= 3 and len(stable_strata) >= 2:
        return "go"
    return "stop"


def _assert_latin(rows: Sequence[Sequence[str]], labels: Sequence[str]) -> None:
    wanted = sorted(labels)
    for row in rows:
        if sorted(row) != wanted:
            raise AssertionError(f"row is not a permutation: {row}")
    for pos in range(len(labels)):
        column = [row[pos] for row in rows]
        if sorted(column) != wanted:
            raise AssertionError(f"column {pos} is not a permutation: {column}")


def _simulate_partial_rmsnorm(x, residual, weight, eps: float, block: int):
    import torch

    u = x.float() + residual.float()
    m, n = u.shape
    nblocks = math.ceil(n / block)
    partial = torch.zeros(m, nblocks)
    for blk in range(nblocks):
        sl = u[:, blk * block:(blk + 1) * block]
        if sl.shape[1] < block:
            sl = torch.nn.functional.pad(sl, (0, block - sl.shape[1]))
        partial[:, blk] = (sl * sl).sum(dim=-1)
    mean = partial.sum(dim=-1) / n
    scale = torch.rsqrt(mean + eps)
    return (u * scale[:, None] * weight.float()).to(torch.float16)


def self_check() -> None:
    from targets.rmsnorm import reference

    left, right = __import__("interaction.gemm_cells", fromlist=["dot_loop_texts"]).dot_loop_texts()
    if left != right:
        raise AssertionError("GEMM e=0 and e=1 dot loops differ")

    rng = random.Random(0)
    rows = latin_rows(rng, AB_LABELS)
    _assert_latin(rows, AB_LABELS)
    schedule_a = build_session_schedule(load_shapes(), 1702, include_smoke=False)
    schedule_b = build_session_schedule(load_shapes(), 1703, include_smoke=False)
    if schedule_a["quartet_order"] == schedule_b["quartet_order"] and schedule_a["blocks"] == schedule_b["blocks"]:
        raise AssertionError("discovery and replication schedules are identical")
    by_cycle: dict[tuple[str, int], list[list[str]]] = {}
    for block in schedule_a["blocks"]:
        ranks = [""] * CYCLE
        seen_ab = []
        seen_aa = []
        for step in block["order"]:
            if step["control_kind"] == "ab":
                ranks[step["rank"]] = step["label"]
                seen_ab.append(step["label"])
            else:
                seen_aa.append(step["graph_id"])
        if sorted(seen_ab) != sorted(AB_LABELS) or len(seen_aa) != 4:
            raise AssertionError(f"block {block['quartet_id']}#{block['block_id']} is not one of each cell")
        by_cycle.setdefault((block["quartet_id"], block["cycle_id"]), []).append(ranks)
    for key, rows in by_cycle.items():
        _assert_latin(rows, AB_LABELS)

    delta = DELTA_FLOOR
    d0, d1, _interaction = block_effects(10, 8, 10, 12)
    if not (d0 > 0 and d1 < 0 and session_pattern(d0, d1, delta) == "reversal_pos"):
        raise AssertionError(f"fixture (10,8,10,12) signs failed: {d0}, {d1}")
    if classify_quartet("reversal_pos", "reversal_pos", failed=False, missing=False) != "stable_reversal":
        raise AssertionError("paired reversal fixture was not stable_reversal")
    d0, d1, _interaction = block_effects(10, 8, 12, 9)
    if session_pattern(d0, d1, delta) != "same_direction":
        raise AssertionError(f"fixture (10,8,12,9) was {session_pattern(d0, d1, delta)}")
    if classify_quartet("same_direction", "same_direction", failed=False, missing=False) != "same_direction":
        raise AssertionError("same-direction fixture mismatched")
    if classify_quartet("reversal_pos", None, failed=False, missing=True) != "indeterminate":
        raise AssertionError("missing cell was not indeterminate")
    if classify_quartet(None, None, failed=True, missing=True) != "infeasible":
        raise AssertionError("failed cell was not infeasible")
    if decide(21, 16, {("G", "le32"), ("R", "gt256")}, 3, False) != "go":
        raise AssertionError("go threshold mismatched")
    if decide(21, 16, {("G", "le32")}, 3, False) != "stop":
        raise AssertionError("single-stratum case should stop")
    if decide(21, 15, {("G", "le32"), ("R", "gt256")}, 4, False) != "inconclusive":
        raise AssertionError("low coverage should be inconclusive")
    if decide(21, 18, {("G", "le32"), ("R", "33_256")}, 3, True) != "inconclusive":
        raise AssertionError("drift should be inconclusive")

    import torch

    torch.manual_seed(0)
    for shape, block in (((3, 1000), 512), ((5, 4097), 1024), ((4, 1024), 512)):
        x = torch.randn(*shape, dtype=torch.float16)
        residual = torch.randn(*shape, dtype=torch.float16)
        weight = torch.randn(shape[1], dtype=torch.float16)
        got = _simulate_partial_rmsnorm(x, residual, weight, R_EPS, block)
        ref = reference(x, residual, weight, R_EPS)
        mismatch = (got.float() - ref.float()).abs().max().item()
        if mismatch > 0:
            raise AssertionError(f"partial RMSNorm simulation diverged for {shape} block {block}: max_abs={mismatch}")


def iter_planned(manifest: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for quartet in manifest["quartets"]:
        if quartet["split"] != "smoke":
            yield quartet
