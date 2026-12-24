"""Score parent/child edits with the v5 section 3.3 formula.

Synthetic and offline only. Does not occupy NPU or execute candidate code.
GO-A sample counts only edits with u^(1) != 0. Miss rate is diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.edit_credit.io_util import write_json

PASS = "pass"
FAIL = "fail"
UNKNOWN = "unknown"
CRASH = "crash"
STRATA = ("small", "medium", "large")


def band_delta(value: float | None, delta: float) -> float:
    if value is None:
        return 0.0
    return value if abs(value) > delta else 0.0


def clip_unit(value: float) -> float:
    return max(-1.0, min(1.0, value))


def sign(value: float | None, band: float = 1e-12) -> int:
    if value is None:
        return 0
    return int(value > band) - int(value < -band)


def _stratum(shape: str) -> str | None:
    head = str(shape).split("-", 1)[0]
    return head if head in STRATA else None


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def score_edit(record: dict, *, delta: float = 0.0) -> dict:
    """Section 3.3 credit for one edit.

    ``fail`` and ``crash`` both mean the candidate reproducibly failed while the
    reference ran. Facility problems must arrive as ``unknown``; they never count
    as a regression, and they leave ``u`` undecided unless a regression is proven.
    """
    parent = record.get("parent") or {}
    child = record.get("child") or {}
    shapes = record.get("shapes") or []
    s0_key = record.get("s0") or "s0"
    decoy = bool(record.get("decoy_kernel") or child.get("decoy_kernel"))
    result = {
        "u": None,
        "u1": None,
        "u1_status": UNKNOWN,
        "status": "ok",
        "rho": None,
        "sigma": None,
        "shape_conditional": False,
        "low_blocks": bool(record.get("low_blocks")),
        "decoy_kernel": decoy,
        "regression": False,
    }
    if not parent:
        return {**result, "status": "empty_parent"}

    d_map = record.get("d") or {}

    def pair(shape: str) -> tuple[str, str]:
        p_status = (parent.get("status") or {}).get(shape, UNKNOWN)
        c_status = (child.get("status") or {}).get(shape, UNKNOWN)
        if shape == s0_key:
            p_status = parent.get("s0_status") or p_status
            c_status = child.get("s0_status") or c_status
        p_status = FAIL if p_status == CRASH else p_status
        c_status = FAIL if decoy or c_status == CRASH else c_status
        return p_status, c_status

    s0_unknown = bool(record.get("s0_unknown")) or s0_key == UNKNOWN
    # A separate s0 that could not be measured only removes u1, not u.
    scored = [shape for shape in shapes if not (s0_unknown and shape == s0_key and _stratum(shape) is None)]
    pairs = {shape: pair(shape) for shape in scored}
    regression = any(p == PASS and c == FAIL for p, c in pairs.values())
    unknown = [shape for shape, statuses in pairs.items() if UNKNOWN in statuses]
    new_pass = sum(1 for p, c in pairs.values() if p == FAIL and c == PASS)
    rho = new_pass / len(pairs) if pairs else 0.0
    result.update(rho=rho, regression=regression)

    perf = [shape for shape in scored if _stratum(shape)]
    if regression:
        result["u"] = -1.0
    elif unknown or not pairs:
        result["status"] = UNKNOWN
    elif perf and all(pairs[shape] == (PASS, PASS) for shape in perf):
        if any(d_map.get(shape) is None for shape in perf):
            result["status"] = "low_blocks" if record.get("low_blocks") else "speed_unknown"
        else:
            by_stratum: dict[str, list[float]] = {}
            for shape in perf:
                by_stratum.setdefault(_stratum(shape), []).append(d_map[shape])
            banded = [band_delta(_median(values), delta) for values in by_stratum.values()]
            sigma = sum(clip_unit(value / math.log(2)) for value in banded) / len(banded)
            signs = {sign(value) for value in banded}
            result.update(sigma=sigma, u=0.5 * rho + 0.5 * sigma, shape_conditional={1, -1} <= signs)
    else:
        result.update(sigma=0.0, u=0.5 * rho)

    if not s0_unknown:
        p0, c0 = pair(s0_key)
        if UNKNOWN in (p0, c0):
            pass
        elif p0 == PASS and c0 == FAIL:
            result.update(u1=-1.0, u1_status="ok")
        elif c0 == PASS and p0 == FAIL:
            result.update(u1=0.5, u1_status="ok")
        elif p0 == FAIL:
            result.update(u1=0.0, u1_status="ok")
        elif d_map.get(s0_key) is None:
            result["u1_status"] = "speed_unknown"
        else:
            result.update(u1=0.5 * clip_unit(band_delta(d_map[s0_key], delta) / math.log(2)), u1_status="ok")

    if record.get("low_blocks") and record.get("complete_blocks", 0) < 2 and not regression:
        result.update(u=None, status="low_blocks")
    return result


def _nonzero(value: float | None) -> bool:
    return value is not None and abs(value) > 1e-12


def summarize_metrics(rows: list[dict]) -> dict:
    """Aggregate C1 metrics with the 2026-12-24 GO-A counting rule."""
    decidable = [row for row in rows if row.get("decidable") and row.get("u_star") is not None]
    u1_nonzero = [row for row in decidable if _nonzero(row.get("u1"))]
    u1_zero = [row for row in decidable if row.get("u1") is not None and not _nonzero(row.get("u1"))]
    overfit_den = [row for row in decidable if (row.get("u1") or 0) > 0 and row.get("has_parent", True)]
    overfit_num = [row for row in overfit_den if row.get("u_star") == -1]
    sign_den = [row for row in u1_nonzero if row.get("u_star_sessions_agree", True)]
    sign_num = [
        row
        for row in sign_den
        if sign(row.get("u1")) != sign(row.get("u_star"))
    ]
    miss_num = [row for row in u1_zero if _nonzero(row.get("u_star"))]
    first_pass = [row for row in rows if row.get("first_pass_decidable")]
    local_num = [row for row in first_pass if row.get("local_correct")]
    ops = {row.get("op_id") for row in u1_nonzero if row.get("op_id")}
    families = {row.get("family") for row in u1_nonzero if row.get("family")}
    family_overfit = {}
    family_local = {}
    for family in {row.get("family") for row in rows if row.get("family")}:
        den = [row for row in overfit_den if row.get("family") == family]
        family_overfit[family] = (sum(1 for row in den if row.get("u_star") == -1) / len(den)) if den else None
        loc = [row for row in first_pass if row.get("family") == family]
        family_local[family] = (sum(1 for row in loc if row.get("local_correct")) / len(loc)) if loc else None
    return {
        "u1_nonzero_decidable": len(u1_nonzero),
        "decidable_edits": len(u1_nonzero),
        "ops": len(ops),
        "families": len(families),
        "overfit_rate": (len(overfit_num) / len(overfit_den)) if overfit_den else None,
        "sign_mismatch_rate": (len(sign_num) / len(sign_den)) if sign_den else None,
        "miss_rate": (len(miss_num) / len(u1_zero)) if u1_zero else None,
        "local_correct_rate": (len(local_num) / len(first_pass)) if first_pass else None,
        "first_pass_decidable": len(first_pass),
        "first_pass_ops": len({row.get("op_id") for row in first_pass if row.get("op_id")}),
        "first_pass_families": len({row.get("family") for row in first_pass if row.get("family")}),
        "family_overfit": family_overfit,
        "family_local": family_local,
        "n_u1_zero_decidable": len(u1_zero),
    }


def decide_gate(metrics: dict) -> str:
    n_edits = int(metrics.get("u1_nonzero_decidable") or metrics.get("decidable_edits") or 0)
    n_ops = int(metrics.get("ops") or 0)
    n_families = int(metrics.get("families") or 0)
    overfit = metrics.get("overfit_rate")
    sign_mismatch = metrics.get("sign_mismatch_rate")
    local = metrics.get("local_correct_rate")
    first_pass = int(metrics.get("first_pass_decidable") or 0)
    family_overfit = metrics.get("family_overfit") or {}
    family_local = metrics.get("family_local") or {}
    families_overfit_ok = sum(1 for value in family_overfit.values() if value is not None and value >= 0.10)
    families_local_ok = sum(1 for value in family_local.values() if value is not None and value >= 0.10)

    go_a_sample = n_edits >= 60 and n_ops >= 18 and n_families >= 3
    go_a_rate = (overfit is not None and overfit >= 0.15) or (sign_mismatch is not None and sign_mismatch >= 0.20)
    if go_a_sample and go_a_rate and families_overfit_ok >= 2:
        return "GO-A"

    # GO-B counts the ops and families that produced first-pass versions.
    go_b_ops = int(metrics.get("first_pass_ops", n_ops))
    go_b_fams = int(metrics.get("first_pass_families", n_families))
    go_b_sample = first_pass >= 60 and go_b_ops >= 18 and go_b_fams >= 3
    if (not go_a_sample or not go_a_rate or families_overfit_ok < 2) and go_b_sample and local is not None and local >= 0.15 and families_local_ok >= 2:
        return "GO-B"

    sample_enough = go_a_sample or go_b_sample
    stop = (
        sample_enough
        and (overfit is not None and overfit < 0.05)
        and (sign_mismatch is not None and sign_mismatch < 0.10)
        and (local is not None and local < 0.05)
    )
    if stop:
        return "STOP"
    return "HOLD"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = {}
    if args.record:
        payload["score"] = score_edit(json.loads(args.record.read_text(encoding="utf-8")), delta=args.delta)
    if args.rows:
        rows = json.loads(args.rows.read_text(encoding="utf-8"))
        payload["metrics"] = summarize_metrics(rows)
        payload["decision"] = decide_gate(payload["metrics"])
    if args.metrics:
        payload["decision"] = decide_gate(json.loads(args.metrics.read_text(encoding="utf-8")))
    if args.out:
        write_json(args.out, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
