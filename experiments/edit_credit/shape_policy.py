"""Budgeted shape-point policies for the v5 P3 analysis.

Policies are frozen from static code features and the four-point pool
(half / plus1 / minus1 / plus17). Measurement labels of confirmation tasks
must not enter ranking. The old 120-task pilot is the development set.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.edit_credit.cudallm_points import SHAPE_POINTS
from experiments.edit_credit.io_util import read_json, sha256_file, sha256_text, utc_now, write_json

SEED = 20261225
BUDGETS = (1, 2, 3)
PRIMARY_K = 2
FIXED_SCALE_ORDER = ("half", "plus1", "minus1", "plus17")
FIXED_BOUNDARY_ORDER = ("plus17", "plus1", "minus1", "half")
POINT_SIZES = {
    "half": lambda size: size // 2,
    "plus1": lambda size: size + 1,
    "minus1": lambda size: size - 1,
    "plus17": lambda size: size + 17,
}
BOOTSTRAP = 5000
BLOCK_NAME_RE = re.compile(r"BLOCK|TILE|BS|NUM_BLOCK", re.I)
MASK_RE = re.compile(r"\bmask\b|offs\s*<|other\s*=")
POW2_RE = re.compile(r"next_power_of_2|tl\.cdiv|\bcdiv\b")
HARDCODE_HINT_RE = re.compile(r"shape\s*\[|\.numel\(|num_inputs|seq_len|input_size")


def _next_pow2(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _const_int(node) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_int(node.operand)
        return None if inner is None else -inner
    return None


def extract_features(code: str, axis_size: int | None = None) -> dict:
    """Static features only. Does not execute the candidate."""
    features = {
        "parse_ok": False,
        "block_consts": [],
        "int_consts": [],
        "has_mask": bool(MASK_RE.search(code or "")),
        "has_pow2": bool(POW2_RE.search(code or "")),
        "has_div": ("%" in (code or "")) or ("//" in (code or "")),
        "has_shape_read": bool(HARDCODE_HINT_RE.search(code or "")),
        "hardcoded_axis": False,
        "unmasked_load": False,
        "fallback": False,
        "reason": None,
    }
    if not (code or "").strip():
        features["fallback"] = True
        features["reason"] = "empty_code"
        return features
    try:
        tree = ast.parse(code)
    except SyntaxError:
        features["fallback"] = True
        features["reason"] = "syntax_error"
        features["has_mask"] = bool(MASK_RE.search(code))
        features["has_pow2"] = bool(POW2_RE.search(code))
        return features
    features["parse_ok"] = True
    ints, blocks = set(), set()
    for node in ast.walk(tree):
        value = _const_int(node)
        if value is not None and 1 < abs(value) <= 1_048_576:
            ints.add(abs(value))
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            assigned = _const_int(node.value)
            if assigned and any(BLOCK_NAME_RE.search(name) for name in names):
                blocks.add(abs(assigned))
        if isinstance(node, ast.keyword) and node.arg and BLOCK_NAME_RE.search(node.arg):
            assigned = _const_int(node.value)
            if assigned:
                blocks.add(abs(assigned))
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in {"load", "store"}:
                keywords = {kw.arg for kw in node.keywords if kw.arg}
                if "mask" not in keywords:
                    features["unmasked_load"] = True
    features["int_consts"] = sorted(ints)
    features["block_consts"] = sorted(blocks or {value for value in ints if value & (value - 1) == 0 and value >= 16})
    if axis_size and axis_size in ints:
        features["hardcoded_axis"] = True
    if not features["block_consts"] and not features["has_mask"] and not features["has_pow2"] and not features["hardcoded_axis"]:
        features["fallback"] = True
        features["reason"] = "no_structure_signal"
    return features


def point_size(name: str, axis_size: int) -> int:
    return POINT_SIZES[name](int(axis_size))


def score_point(name: str, axis_size: int, features: dict) -> tuple:
    """Higher is more informative. Tie-break is frozen and independent of labels."""
    size = int(axis_size)
    moved = point_size(name, size)
    score = 0
    reasons = []
    blocks = list(features.get("block_consts") or [])
    if features.get("has_pow2"):
        if _next_pow2(moved) != _next_pow2(size):
            score += 5
            reasons.append("crosses_pow2")
        elif moved & (moved - 1):
            score += 1
            reasons.append("non_pow2")
    for block in blocks:
        if block <= 1:
            continue
        if (size % block == 0) != (moved % block == 0):
            score += 4
            reasons.append(f"divisibility_{block}")
        if (size % block) != (moved % block):
            score += 2
            reasons.append(f"tail_{block}")
        if size <= block < moved or moved <= block < size:
            score += 3
            reasons.append(f"crosses_block_{block}")
    if features.get("has_mask") and moved % 2 != size % 2:
        score += 1
        reasons.append("parity_mask")
    if features.get("unmasked_load") and any(moved % block for block in blocks or [1]):
        score += 3
        reasons.append("unmasked_tail")
    if features.get("hardcoded_axis") and moved != size:
        score += 3
        reasons.append("hardcoded_axis")
    if features.get("has_div") and any(block and moved % block for block in blocks):
        score += 1
        reasons.append("div_remainder")
    # Prefer larger legal perturbations when scores tie, matching the frozen boundary order.
    tie = FIXED_BOUNDARY_ORDER.index(name) if name in FIXED_BOUNDARY_ORDER else 9
    return (-score, tie, name), {"point": name, "score": score, "reasons": reasons, "size": moved}


def rank_structure(axis_size: int | None, features: dict) -> dict:
    if not axis_size or features.get("fallback"):
        order = list(FIXED_BOUNDARY_ORDER)
        return {
            "order": order,
            "fallback": True,
            "reason": features.get("reason") or "missing_axis",
            "scores": [{"point": name, "score": 0, "reasons": ["fallback_fixed_boundary"]} for name in order],
        }
    ranked = [score_point(name, axis_size, features) for name in SHAPE_POINTS]
    ranked.sort(key=lambda item: item[0])
    return {
        "order": [item[1]["point"] for item in ranked],
        "fallback": False,
        "reason": None,
        "scores": [item[1] for item in ranked],
    }


def select_points(policy: str, k: int, ranking: dict | None = None, rng_key: str = "") -> list[tuple[str, ...]]:
    """Return the point combinations a policy would buy. RANDOM enumerates all."""
    k = int(k)
    pool = list(SHAPE_POINTS)
    if policy == "RANDOM":
        return list(itertools.combinations(pool, k))
    if policy == "FIXED-SCALE":
        return [tuple(FIXED_SCALE_ORDER[:k])]
    if policy == "FIXED-BOUNDARY":
        return [tuple(FIXED_BOUNDARY_ORDER[:k])]
    if policy == "STRUCTURE":
        order = list((ranking or {}).get("order") or FIXED_BOUNDARY_ORDER)
        return [tuple(order[:k])]
    if policy == "ORACLE-4":
        return [tuple(SHAPE_POINTS)]
    raise ValueError(policy)


def detected(failed_points: list[str] | set[str], chosen: tuple[str, ...] | list[str]) -> bool:
    failed = set(failed_points)
    return any(point in failed for point in chosen)


def random_recall(failed_points: list[str], k: int) -> float:
    combos = select_points("RANDOM", k)
    if not combos:
        return 0.0
    return sum(detected(failed_points, combo) for combo in combos) / len(combos)


def task_features(job: dict) -> dict:
    code = Path(job["child_code"]).read_text(encoding="utf-8", errors="replace") if job.get("child_code") else ""
    axis_size = (job.get("axis") or {}).get("size")
    features = extract_features(code, axis_size)
    ranking = rank_structure(axis_size, features)
    return {
        "job_id": job.get("job_id"),
        "anon_id": sha256_text(job.get("job_id") or job.get("op_id") or "")[:12],
        "family": job.get("family"),
        "axis_size_present": axis_size is not None,
        "breaks_equality": (job.get("axis") or {}).get("breaks_equality"),
        "features": {key: features[key] for key in features if key != "int_consts"},
        "feature_coverage": not features.get("fallback"),
        "ranking": ranking,
    }


def freeze_policies(jobs: list[dict], out: Path, extra: dict | None = None) -> dict:
    rows = [task_features(job) for job in jobs if job.get("arm") != "control"]
    payload = {
        "created_utc": utc_now(),
        "seed": SEED,
        "primary_k": PRIMARY_K,
        "budgets": list(BUDGETS),
        "point_pool": list(SHAPE_POINTS),
        "policies": {
            "RANDOM": {"rule": "uniform combinations without replacement; report expectation"},
            "FIXED-SCALE": {"order": list(FIXED_SCALE_ORDER), "note": "size baseline on the four-point pool"},
            "FIXED-BOUNDARY": {
                "order": list(FIXED_BOUNDARY_ORDER),
                "note": "strong fixed baseline frozen from the development-set exploration, not a method claim",
            },
            "STRUCTURE": {
                "rule": "rank by pow2/tile/tail/mask/hardcoded-axis static features; fallback FIXED-BOUNDARY",
                "tie_break": list(FIXED_BOUNDARY_ORDER),
            },
            "ORACLE-4": {"note": "diagnostic only, not equal cost"},
        },
        "n_jobs": len(rows),
        "feature_coverage": sum(row["feature_coverage"] for row in rows) / len(rows) if rows else 0.0,
        "fallback_rate": sum(row["ranking"]["fallback"] for row in rows) / len(rows) if rows else 0.0,
        "script_sha256": sha256_file(Path(__file__)),
        "job_ids_sha256": sha256_text("\n".join(sorted(row["job_id"] or "" for row in rows))),
        "tasks": rows,
        **(extra or {}),
    }
    write_json(out, payload)
    return payload


def _oracle_rows(rows: list[dict]) -> list[dict]:
    usable = []
    for row in rows:
        if not row.get("decidable"):
            continue
        status = row.get("status") or {}
        if any(status.get(point) not in {"pass", "fail", "crash"} for point in SHAPE_POINTS):
            continue
        usable.append(row)
    return usable


def policy_hits(row: dict, policy: str, k: int, ranking: dict | None) -> float:
    failed = row.get("failed_points") or []
    if policy == "RANDOM":
        return random_recall(failed, k)
    chosen = select_points(policy, k, ranking)[0]
    return float(detected(failed, chosen))


def paired_bootstrap(deltas: list[float], seed: int = SEED, draws: int = BOOTSTRAP) -> list[float]:
    if not deltas:
        return [0.0, 0.0]
    rng = random.Random(seed)
    stats = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(draws))
    lo = stats[int(0.025 * (draws - 1))]
    hi = stats[int(0.975 * (draws - 1))]
    return [lo, hi]


def analyze_split(rows: list[dict], rankings: dict[str, dict], label: str) -> dict:
    usable = _oracle_rows(rows)
    broken = [row for row in usable if row.get("breaks")]
    incomplete = [row for row in rows if row.get("decidable") and row not in usable]
    report = {
        "label": label,
        "n_rows": len(rows),
        "n_decidable": sum(1 for row in rows if row.get("decidable")),
        "n_oracle_complete": len(usable),
        "n_oracle_fail": len(broken),
        "n_incomplete_points": len(incomplete),
        "low_power": len(broken) < 20,
        "by_k": {},
    }
    for k in BUDGETS:
        block = {"k": k, "policies": {}, "paired": {}}
        recalls = {}
        per_task = {policy: [] for policy in ("RANDOM", "FIXED-SCALE", "FIXED-BOUNDARY", "STRUCTURE")}
        for policy in per_task:
            hits = []
            for row in broken:
                ranking = rankings.get(row["job_id"])
                hits.append(policy_hits(row, policy, k, ranking))
            recall = sum(hits) / len(hits) if hits else None
            miss = None if recall is None else 1.0 - recall
            recalls[policy] = recall
            per_task[policy] = hits
            family = defaultdict(lambda: [0.0, 0])
            for row, hit in zip(broken, hits):
                family[row["family"]][0] += hit
                family[row["family"]][1] += 1
            block["policies"][policy] = {
                "detected": sum(hits),
                "oracle_fail": len(broken),
                "recall": recall,
                "miss_rate": miss,
                "by_family": {name: {"detected": num, "n": den} for name, (num, den) in sorted(family.items())},
            }
        for baseline in ("RANDOM", "FIXED-SCALE", "FIXED-BOUNDARY"):
            deltas = [s - b for s, b in zip(per_task["STRUCTURE"], per_task[baseline])]
            mean = sum(deltas) / len(deltas) if deltas else None
            block["paired"][f"STRUCTURE_minus_{baseline}"] = {
                "mean": mean,
                "ci95": paired_bootstrap(deltas) if deltas else None,
                "n": len(deltas),
            }
        report["by_k"][str(k)] = block
    return report


def decide_method(confirm: dict, external: dict | None) -> str:
    primary = (confirm.get("by_k") or {}).get(str(PRIMARY_K)) or {}
    n_fail = confirm.get("n_oracle_fail") or 0
    if n_fail < 20 or confirm.get("low_power"):
        return "HOLD-METHOD"
    structure = ((primary.get("policies") or {}).get("STRUCTURE") or {}).get("recall")
    random = ((primary.get("paired") or {}).get("STRUCTURE_minus_RANDOM") or {})
    fixed = ((primary.get("paired") or {}).get("STRUCTURE_minus_FIXED-BOUNDARY") or {})
    scale = ((primary.get("paired") or {}).get("STRUCTURE_minus_FIXED-SCALE") or {})
    strongest_fixed = fixed if (fixed.get("mean") or 0) <= (scale.get("mean") or 0) else scale
    # Strongest fixed is the one STRUCTURE beats least: use the smaller paired gain.
    candidates = [item for item in (fixed, scale) if item.get("mean") is not None]
    if candidates:
        strongest_fixed = min(candidates, key=lambda item: item["mean"])
    random_ok = (random.get("ci95") or [0])[0] > 0
    fixed_ok = (strongest_fixed.get("ci95") or [0])[0] > 0
    if structure is not None and structure >= 0.80 and random_ok and fixed_ok:
        if external and not external.get("low_power"):
            ext = ((external.get("by_k") or {}).get(str(PRIMARY_K)) or {}).get("paired") or {}
            ext_random = (ext.get("STRUCTURE_minus_RANDOM") or {}).get("mean")
            if ext_random is not None and ext_random < 0:
                return "HOLD-METHOD"
        return "GO-METHOD"
    boundary = ((primary.get("policies") or {}).get("FIXED-BOUNDARY") or {}).get("recall")
    random_recall_k = ((primary.get("policies") or {}).get("RANDOM") or {}).get("recall")
    if boundary is not None and random_recall_k is not None and boundary > random_recall_k and not fixed_ok:
        return "GO-BASELINE"
    if structure is not None and random_recall_k is not None and structure <= random_recall_k and (boundary or 0) <= random_recall_k:
        return "STOP-METHOD"
    return "HOLD-METHOD"


def analyze(dev_rows, confirm_rows, external_rows, frozen: dict, out: Path) -> dict:
    rankings = {row["job_id"]: row["ranking"] for row in frozen.get("tasks") or []}
    for row in list(dev_rows or []) + list(confirm_rows or []) + list(external_rows or []):
        job_id = row.get("job_id")
        if not job_id or job_id in rankings:
            continue
        if row.get("ranking"):
            rankings[job_id] = row["ranking"]
        elif row.get("child_code"):
            rankings[job_id] = task_features(row)["ranking"]
    payload = {
        "created_utc": utc_now(),
        "frozen_sha256": sha256_text(json.dumps(frozen.get("policies"), sort_keys=True)),
        "cost": "cost_unavailable" if not any(row.get("point_times") for row in (confirm_rows or [])) else "partial_point_times",
        "development": analyze_split(dev_rows, rankings, "development_old_120"),
        "confirmation": analyze_split(confirm_rows, rankings, "p1_extension"),
        "external": analyze_split(external_rows, rankings, "p2_nonoverlap") if external_rows is not None else None,
        "note": "Development metrics are exploratory. Confirmation excludes the original 120.",
    }
    payload["gate"] = decide_method(payload["confirmation"], payload["external"])
    write_json(out, payload)
    return payload


def main() -> None:
    import argparse
    from experiments.edit_credit.io_util import read_jsonl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--frozen", type=Path, default=Path(__file__).resolve().parent / "pilot/shape_policies_frozen.json")
    parser.add_argument("--dev-rows", type=Path, required=False)
    parser.add_argument("--confirm-rows", type=Path, required=False)
    parser.add_argument("--external-rows", type=Path, required=False)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "pilot/shape_policy_analysis.json")
    args = parser.parse_args()
    if not args.analyze:
        raise SystemExit("specify --analyze")
    frozen = read_json(args.frozen)
    dev = read_json(args.dev_rows)["rows"] if args.dev_rows and args.dev_rows.suffix == ".json" else read_jsonl(args.dev_rows)
    confirm = read_jsonl(args.confirm_rows) if args.confirm_rows else []
    external = read_jsonl(args.external_rows) if args.external_rows else None
    payload = analyze(dev, confirm, external, frozen, args.out)
    print(json.dumps({key: payload[key] for key in payload if key not in {"development", "confirmation", "external"}}, indent=2))
    print("gate", payload["gate"])


if __name__ == "__main__":
    main()
