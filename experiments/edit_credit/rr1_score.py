"""RR1 terminal-reward replay scoring, concordance, bootstrap, and gates.

Formulas are frozen before any new labels. UNKNOWN never becomes 0 or 1.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict

from experiments.edit_credit.rr1_contract import H_POINTS, K1_POINTS, K2_POINTS, M_POINTS
from experiments.edit_credit.score_edits import CRASH, FAIL, PASS, UNKNOWN

FAILS = (FAIL, CRASH)
BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 20261228
MIN_COMPLETE_GROUPS = 20
MIN_REFERENCE_ORDER_GROUPS = 12
DELTA_REPLAY = 0.05
DELTA_QUANT = 0.03
HIGH_REWARD = 0.9


def trainer_advantages(rewards: list[float], dtype: str = "float32", eps: float = 1e-6) -> list[float]:
    import sys
    from pathlib import Path

    import numpy as np
    import torch

    verl_root = Path(__file__).resolve().parents[2] / "verl"
    if str(verl_root) not in sys.path:
        sys.path.insert(0, str(verl_root))
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    torch_dtype = torch.float64 if dtype == "float64" else torch.float32
    tok = torch.tensor(rewards, dtype=torch_dtype).unsqueeze(-1)
    mask = torch.ones_like(tok)
    index = np.array(["g"] * len(rewards))
    adv, _ = compute_grpo_outcome_advantage(
        tok, mask, index, epsilon=eps, norm_adv_by_std_in_grpo=True
    )
    return [float(value) for value in adv.squeeze(-1)]


def point_label(point: str, a: dict | None, b: dict | None) -> str:
    if not a or "status" not in a:
        return UNKNOWN
    first = ((a.get("status") or {}).get("child") or {}).get(point)
    ref = ((a.get("status") or {}).get("reference") or {}).get(point)
    if ref not in (PASS, None) and ref != PASS:
        return UNKNOWN
    if first == PASS:
        if b is None:
            return PASS
        second = ((b.get("status") or {}).get("child") or {}).get(point)
        if second == PASS:
            return PASS
        return UNKNOWN
    if first in FAILS:
        if b is None:
            return UNKNOWN
        second = ((b.get("status") or {}).get("child") or {}).get(point)
        bref = ((b.get("status") or {}).get("reference") or {}).get(point)
        if bref not in (PASS, None) and bref != PASS:
            return UNKNOWN
        if second in FAILS:
            return FAIL
        return UNKNOWN
    return UNKNOWN


def needs_retest(job_id: str, labels_a: dict[str, str]) -> bool:
    if any(labels_a.get(point) in FAILS or labels_a.get(point) == FAIL for point in labels_a):
        return True
    digest = __import__("hashlib").sha256(job_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10 == 0


def judge_member(job: dict, a: dict | None, b: dict | None, reused: dict | None = None) -> dict:
    reused = reused or {}
    points = list(job.get("label_points") or job.get("measure_points") or [])
    for point in reused:
        if point not in points:
            points.append(point)
    labels = {}
    for point in points:
        if point in reused and reused[point] in (PASS, FAIL):
            labels[point] = reused[point]
            continue
        labels[point] = point_label(point, a, b)
    row = {
        "job_id": job["job_id"],
        "group_id": job.get("group_id"),
        "rollout": job.get("rollout"),
        "measure": True,
        "labels": labels,
        "decidable": False,
        "reason": None,
    }
    if a is None and not reused:
        return {**row, "reason": "unmeasured"}
    if labels.get("s0") != PASS:
        return {**row, "reason": "s0_not_reproduced"}
    if labels.get("s0_reseed") != PASS:
        return {**row, "reason": "depends_on_values"}
    unknown = [point for point in points if labels.get(point) == UNKNOWN]
    if unknown:
        pending_b = b is None and a is not None and needs_retest(job["job_id"], {
            point: ((a.get("status") or {}).get("child") or {}).get(point) for point in points
        })
        return {**row, "reason": "retest_pending" if pending_b else "point_unknown", "unknown_points": unknown}
    return {**row, "decidable": True, "reason": None}


def q_of(labels: dict, names: tuple[str, ...] | list[str]) -> float | None:
    values = [labels.get(name) for name in names]
    if any(value not in (PASS, FAIL) for value in values):
        return None
    return sum(value == PASS for value in values) / len(values)


def arm_reward(member: dict, labels: dict | None, arm: str, combo: tuple[str, ...] | None = None) -> float | None:
    r0 = float(member["logged_reward"])
    if not member.get("measure"):
        return r0
    if labels is None:
        return None
    if arm == "R0":
        return r0
    if arm == "R1-K1":
        q = q_of(labels, K1_POINTS)
        return None if q is None else r0 * (1.0 if q == 1.0 else 0.0)
    if arm == "R1-K2":
        q = q_of(labels, K2_POINTS)
        return None if q is None else r0 * (1.0 if q == 1.0 else 0.0)
    if arm == "R2-K2":
        q = q_of(labels, K2_POINTS)
        return None if q is None else r0 * q
    if arm == "R3-REF4":
        q = q_of(labels, M_POINTS)
        return None if q is None else r0 * q
    if arm == "R_H":
        q = q_of(labels, H_POINTS)
        return None if q is None else r0 * q
    if arm == "R_H_GATE":
        q = q_of(labels, H_POINTS)
        return None if q is None else r0 * (1.0 if q == 1.0 else 0.0)
    if arm == "R1-RANDOM" or arm == "R2-RANDOM":
        if not combo:
            return None
        q = q_of(labels, combo)
        if q is None:
            return None
        return r0 * (1.0 if q == 1.0 else 0.0) if arm == "R1-RANDOM" else r0 * q
    raise ValueError(arm)


def lex_key(member: dict, labels: dict | None) -> tuple | None:
    r0 = float(member["logged_reward"])
    if not member.get("measure"):
        return (0, r0)
    if labels is None:
        return None
    passed = 0
    for name in H_POINTS:
        value = labels.get(name)
        if value not in (PASS, FAIL):
            return None
        passed += int(value == PASS)
    return (1, passed, r0)


def pairwise_concordance(pred: list[float], ref: list[float]) -> dict:
    n = len(pred)
    scored = 0
    total = 0.0
    ties_ref = 0
    for i, j in itertools.combinations(range(n), 2):
        if ref[i] == ref[j]:
            ties_ref += 1
            continue
        scored += 1
        if pred[i] == pred[j]:
            total += 0.5
        elif (pred[i] - pred[j]) * (ref[i] - ref[j]) > 0:
            total += 1.0
    return {
        "concordance": (total / scored) if scored else None,
        "n_pairs": scored,
        "n_ref_ties": ties_ref,
        "no_reference_order": scored == 0,
    }


def kendall_tau_b(pred: list[float], ref: list[float]) -> float | None:
    n = len(pred)
    concord = discord = pred_ties = ref_ties = 0
    for i, j in itertools.combinations(range(n), 2):
        dp = pred[i] - pred[j]
        dr = ref[i] - ref[j]
        if dp == 0 and dr == 0:
            pred_ties += 1
            ref_ties += 1
        elif dp == 0:
            pred_ties += 1
        elif dr == 0:
            ref_ties += 1
        elif dp * dr > 0:
            concord += 1
        else:
            discord += 1
    denom = math.sqrt((concord + discord + pred_ties) * (concord + discord + ref_ties))
    if denom == 0:
        return None
    return (concord - discord) / denom


def random_k2_combos() -> list[tuple[str, str]]:
    return list(itertools.combinations(M_POINTS, 2))


def stratified_bootstrap(values_by_group: list[dict], key: str, weights: dict[str, float] | None, n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    usable = [row for row in values_by_group if row.get(key) is not None]
    if not usable:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = random.Random(seed)
    by_stratum = defaultdict(list)
    for row in usable:
        by_stratum[row.get("stratum") or "all"].append(row)

    def aggregate(sample: list[dict]) -> float:
        if weights:
            buckets = defaultdict(list)
            for row in sample:
                buckets[row.get("stratum") or "all"].append(row[key])
            num = den = 0.0
            for stratum, vals in buckets.items():
                weight = float(weights.get(stratum, 1.0))
                num += weight * (sum(vals) / len(vals))
                den += weight
            return num / den if den else sum(row[key] for row in sample) / len(sample)
        return sum(row[key] for row in sample) / len(sample)

    point = aggregate(usable)
    draws = []
    strata = list(by_stratum)
    for _ in range(n):
        sample = []
        for stratum in strata:
            rows = by_stratum[stratum]
            sample.extend(rows[rng.randrange(len(rows))] for _ in rows)
        draws.append(aggregate(sample))
    draws.sort()
    lo = draws[int(0.025 * n)]
    hi = draws[min(n - 1, int(0.975 * n))]
    return {"mean": point, "ci95": [lo, hi], "n": len(usable), "unweighted_mean": sum(row[key] for row in usable) / len(usable)}


def decide_gate(summary: dict) -> str:
    if not summary.get("preconditions_ok"):
        return "HOLD-REPLAY"
    d1 = summary["delta_r1"]
    d2 = summary["delta_r2"]
    dq = summary["delta_quant"]
    n_complete = summary.get("n_complete_groups") or 0
    n_order = summary.get("n_reference_order_groups") or 0
    if n_complete < MIN_COMPLETE_GROUPS or n_order < MIN_REFERENCE_ORDER_GROUPS:
        return "HOLD-REPLAY"
    if summary.get("advantage_unverified"):
        return "HOLD-REPLAY"
    net = summary.get("net_correction")
    if net is not None and net < 0:
        return "STOP-REPLAY"
    r1_go = d1["mean"] is not None and d1["mean"] >= DELTA_REPLAY and d1["ci95"][0] is not None and d1["ci95"][0] > 0
    r2_go = d2["mean"] is not None and d2["mean"] >= DELTA_REPLAY and d2["ci95"][0] is not None and d2["ci95"][0] > 0
    both_stop = (
        d1["ci95"][1] is not None and d2["ci95"][1] is not None
        and d1["ci95"][1] < DELTA_REPLAY and d2["ci95"][1] < DELTA_REPLAY
    )
    if both_stop:
        return "STOP-REPLAY"
    quant = (
        r2_go
        and dq["mean"] is not None
        and dq["mean"] >= DELTA_QUANT
        and dq["ci95"][0] is not None
        and dq["ci95"][0] > 0
        and (summary.get("n_quant_contrast_groups") or 0) >= 1
    )
    if quant:
        return "GO-QUANT"
    if r1_go and not quant:
        if (summary.get("n_quant_contrast_groups") or 0) < 4:
            return "GO-FIXED / HOLD-QUANT"
        return "GO-FIXED / HOLD-QUANT"
    if r2_go and not r1_go:
        return "GO-REPLAY"
    if r1_go:
        return "GO-REPLAY"
    return "HOLD-REPLAY"
