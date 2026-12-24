"""Score parent/child edits with the v5 section 3.3 formula.

Synthetic and offline only. Does not occupy NPU or execute candidate code.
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


def score_edit(record: dict, *, delta: float = 0.0) -> dict:
    parent = record.get("parent") or {}
    child = record.get("child") or {}
    shapes = record.get("shapes") or []
    s0 = record.get("s0")
    if not parent:
        return {
            "u": None,
            "u1": None,
            "status": "empty_parent",
            "rho": None,
            "sigma": None,
            "shape_conditional": False,
            "low_blocks": bool(record.get("low_blocks")),
        }
    if record.get("s0_unknown") or s0 in (None, UNKNOWN):
        s0_status = UNKNOWN
    else:
        s0_status = s0

    statuses = []
    speed_terms = []
    layer_signs = {"small": [], "medium": [], "large": []}
    regression = False
    child_new_pass = 0
    n_points = 0
    decoy = bool(record.get("decoy_kernel") or child.get("decoy_kernel"))
    crash = False
    unknown = False

    for shape in shapes:
        n_points += 1
        p_status = (parent.get("status") or {}).get(shape, UNKNOWN)
        c_status = (child.get("status") or {}).get(shape, UNKNOWN)
        if p_status == CRASH or c_status == CRASH:
            crash = True
        if p_status == UNKNOWN or c_status == UNKNOWN:
            unknown = True
        if decoy:
            c_status = FAIL
        if p_status == PASS and c_status != PASS:
            regression = True
        if p_status != PASS and c_status == PASS:
            child_new_pass += 1
        statuses.append((shape, p_status, c_status))
        if p_status == PASS and c_status == PASS:
            d_k = (record.get("d") or {}).get(shape)
            speed_terms.append(band_delta(d_k, delta))
            stratum = str(shape).split("-", 1)[0]
            if stratum in layer_signs and d_k is not None:
                layer_signs[stratum].append(sign(band_delta(d_k, delta)))

    if crash:
        return {
            "u": None,
            "u1": None,
            "status": CRASH,
            "rho": None,
            "sigma": None,
            "shape_conditional": False,
            "low_blocks": bool(record.get("low_blocks")),
        }

    rho = (child_new_pass / n_points) if n_points else 0.0
    if regression:
        u = -1.0
        sigma = None
    else:
        if speed_terms and all(
            (parent.get("status") or {}).get(shape) == PASS and (child.get("status") or {}).get(shape) == PASS
            for shape in shapes
            if str(shape).split("-", 1)[0] in {"small", "medium", "large"} and str(shape).endswith("-0")
        ):
            sigma = sum(clip_unit(term / math.log(2)) for term in speed_terms[:3]) / max(len(speed_terms[:3]), 1)
        elif speed_terms:
            sigma = sum(clip_unit(term / math.log(2)) for term in speed_terms) / len(speed_terms)
        else:
            sigma = 0.0
        u = 0.5 * rho + 0.5 * sigma

    # Single-shape对照 uses s0 only.
    p0 = (parent.get("status") or {}).get("s0", parent.get("s0_status", UNKNOWN))
    c0 = (child.get("status") or {}).get("s0", child.get("s0_status", UNKNOWN))
    if decoy:
        c0 = FAIL
    if s0_status == UNKNOWN or p0 == UNKNOWN or c0 == UNKNOWN:
        u1 = None
        u1_status = UNKNOWN
    elif p0 == PASS and c0 != PASS:
        u1 = -1.0
        u1_status = "ok"
    else:
        rho1 = 1.0 if (p0 != PASS and c0 == PASS) else 0.0
        d0 = (record.get("d") or {}).get("s0")
        sigma1 = clip_unit(band_delta(d0, delta) / math.log(2)) if (p0 == PASS and c0 == PASS) else 0.0
        u1 = 0.5 * rho1 + 0.5 * sigma1
        u1_status = "ok"

    signs = [item for values in layer_signs.values() for item in values if item != 0]
    shape_conditional = bool(signs) and (1 in signs) and (-1 in signs)
    status = UNKNOWN if unknown and u is None else ("ok" if not unknown else "partial_unknown")
    if record.get("low_blocks") and record.get("complete_blocks", 0) < 2:
        status = "low_blocks"
        u = None
    return {
        "u": u,
        "u1": u1,
        "u1_status": u1_status,
        "status": status,
        "rho": rho,
        "sigma": sigma,
        "shape_conditional": shape_conditional,
        "low_blocks": bool(record.get("low_blocks")),
        "decoy_kernel": decoy,
        "regression": regression,
    }


def decide_gate(metrics: dict) -> str:
    n_edits = int(metrics.get("decidable_edits") or 0)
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

    go_a_sample = n_edits >= 100 and n_ops >= 18 and n_families >= 3
    go_a_rate = (overfit is not None and overfit >= 0.15) or (sign_mismatch is not None and sign_mismatch >= 0.20)
    if go_a_sample and go_a_rate and families_overfit_ok >= 2:
        return "GO-A"

    go_b_sample = first_pass >= 60 and n_ops >= 18 and n_families >= 3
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
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = {}
    if args.record:
        payload["score"] = score_edit(json.loads(args.record.read_text(encoding="utf-8")), delta=args.delta)
    if args.metrics:
        payload["decision"] = decide_gate(json.loads(args.metrics.read_text(encoding="utf-8")))
    if args.out:
        write_json(args.out, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
