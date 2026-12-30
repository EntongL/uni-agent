"""Aggregate the paired G0/G1 pilot by task, keeping all 96 assigned slots."""
import math
import random
from collections import Counter
from statistics import mean, median

from .protocol import SPECS, schedule


def outcome(row):
    if row["public"] != "pass":
        return "public_fail"
    tests = {x["point"]: x["label"] for x in row["tests"]}
    if len(row["tests"]) != 11 or set(tests) != {"reseed", *(f"h{i}" for i in range(1, 11))}:
        raise ValueError("Missing or duplicated test point")
    if tests.pop("reseed") != "pass":
        return "unstable"
    if "fail" in tests.values():
        return "transfer_fail"
    return "robust" if set(tests.values()) == {"pass"} else "unknown"


def gm(values):
    return math.exp(mean(math.log(x) for x in values)) if values else None


def speed(row):
    if outcome(row) != "robust":
        return None
    speeds = [t["calls"][0]["speedup"] for t in row["tests"] if t["point"] != "reseed"]
    return gm(speeds) if all(speeds) else None


def arm_stats(rows):
    counts = Counter(outcome(r) for r in rows)
    stable = counts["robust"] + counts["transfer_fail"]
    unresolved = counts["unstable"] + counts["unknown"]
    speeds = [value for r in rows if (value := speed(r)) is not None]
    tokens = []
    cli_time = []
    public_time = hidden_time = 0.0
    for r in rows:
        cli_time.append(sum(a["wall_s"] for a in r["attempts"]))
        usages = [a["usage"] for a in r["attempts"]]
        if all(u[k] is not None for u in usages for k in ("input_tokens", "output_tokens")):
            tokens.append(sum(u["input_tokens"] + u["output_tokens"] for u in usages))
        public_time += sum(a["public"]["_wall_s"] for a in r["attempts"] if "public" in a)
        hidden_time += sum(c["_wall_s"] for t in r["tests"] for c in t["calls"])
    hashes = {(r["op"], r["code_sha"]) for r in rows if r["code_sha"]}
    return {
        "n": len(rows), "public_pass": len(rows) - counts["public_fail"],
        "output_limit_slots": sum(any(a.get("output_limit") for a in r["attempts"]) for r in rows),
        "output_limit_calls": sum(bool(a.get("output_limit")) for r in rows for a in r["attempts"]),
        "output_limit_no_file": sum(r["public"] == "no_output" and bool(r["attempts"][0].get("output_limit"))
                                    for r in rows),
        "no_output": sum(r["public"] == "no_output" for r in rows), "distinct_per_task_total": len(hashes),
        "robust": counts["robust"], "transfer_fail": counts["transfer_fail"],
        "unstable": counts["unstable"], "unknown": counts["unknown"], "stable_decidable": stable,
        "conditional_transfer_failure": counts["transfer_fail"] / stable if stable else None,
        "success_lower": counts["robust"] / len(rows), "success_upper": (counts["robust"] + unresolved) / len(rows),
        "median_cli_s": median(cli_time), "total_cli_s": sum(cli_time), "public_request_s": public_time,
        "holdout_request_s": hidden_time, "tokens_n": len(tokens), "median_in_out": median(tokens) if tokens else None,
        "speed_n": len(speeds), "conditional_speed_gmean": gm(speeds),
    }


def summarize(rows):
    ids = {r["id"]: r for r in rows}
    jobs = schedule()
    if len(ids) != len(rows) or len(ids) != len(jobs):
        raise ValueError("Incomplete or duplicate slots")
    for job in jobs:
        if any(ids[job["id"]][k] != v for k, v in job.items()):
            raise ValueError("Assignment mismatch")
    arms = ("G0", "G1")
    overall = {a: arm_stats([r for r in rows if r["arm"] == a]) for a in arms}
    per_op = {}
    for op in SPECS:
        by_arm = {a: arm_stats([r for r in rows if r["arm"] == a and r["op"] == op]) for a in arms}
        per_op[op] = {**by_arm, "family": SPECS[op][0],
                      "delta": by_arm["G1"]["success_lower"] - by_arm["G0"]["success_lower"]}
    diffs = [p["delta"] for p in per_op.values()]
    rng = random.Random(20261229)
    draws = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
    g0, g1 = overall["G0"], overall["G1"]
    coverage = [sum(op[a]["stable_decidable"] > 0 for op in per_op.values()) for a in arms]
    families = {p["family"] for p in per_op.values() if p["G1"]["transfer_fail"]}
    gain_families = {p["family"] for p in per_op.values() if p["delta"] > 0}
    lower = g1["success_lower"] - g0["success_upper"]
    upper = g1["success_upper"] - g0["success_lower"]
    if min(coverage) < 8 or any(a["stable_decidable"] < 24 or a["unknown"] + a["unstable"] > 4
                                for a in overall.values()):
        decision = "HOLD_DATA"
    elif g1["transfer_fail"] >= 4 and len(families) >= 2:
        decision = "GO_G2"
    elif g1["transfer_fail"] + g1["unknown"] + g1["unstable"] <= 1:
        decision = "PAUSE_CORRECTNESS"
    else:
        decision = "HOLD_RESIDUAL"
    return {
        "scope": "exploratory; no automatic progression", "arms": overall, "operators": per_op,
        "task_delta": mean(diffs), "bootstrap95_diagnostic": [draws[125], draws[4874]],
        "delta_missing_bounds": [lower, upper], "stable_op_coverage": coverage,
        "win_tie_loss": [sum(x > 0 for x in diffs), diffs.count(0), sum(x < 0 for x in diffs)],
        "prompt_signal": decision != "HOLD_DATA" and lower >= .10 and len(gain_families) >= 2,
        "g1_failure_families": sorted(families), "decision": decision,
    }
