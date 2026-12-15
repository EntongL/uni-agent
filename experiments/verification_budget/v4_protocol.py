"""Offline reference for v4's calibrated reward and 24-operator screening gate.

Python 3.10+, standard library only. Never runs candidate code or writes data.
The caller supplies post-mask advantages from the actual trainer, not raw rewards.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

EPS = 1e-6
FAILED = {"invalid": 0.0, "compile_fail": 0.05, "wrong": 0.30}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def sign(x, band):
    return int(x > band) - int(x < -band)


def calibrated_reward(status, log_speed, delta):
    """Return R_cal in candidate order. Only shared, paid performance inputs belong here."""
    if not status or len(status) != len(log_speed) or not finite(delta) or delta < 0:
        raise ValueError("Invalid group size or noise band")
    passed = [i for i, state in enumerate(status) if state == "pass"]
    scores = []
    for i, state in enumerate(status):
        if state in FAILED:
            scores.append(FAILED[state])
        elif state != "pass":
            raise ValueError(f"Resolve infrastructure failures or unknown status first: {state}")
        elif len(passed) == 1:
            scores.append(0.85)
        else:
            if any(not finite(log_speed[j]) for j in passed):
                raise ValueError("Missing shared speed for a passing candidate")
            net = sum(sign(log_speed[i] - log_speed[j], delta) for j in passed if j != i)
            scores.append(0.85 + 0.15 * net / (len(passed) - 1))
    return scores


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def screen(rows):
    """One preselected group per operator. An error must recur on the same member."""
    if not rows:
        raise ValueError("No operator rows")
    counts = Counter()
    errors = {}
    error_families = set()
    families = set()
    seen = {key: set() for key in ("op_id", "semantic_group", "group_id")}
    for row in rows:
        for key, values in seen.items():
            value = row.get(key)
            if not nonempty(value) or value in values:
                raise ValueError(f"Missing or duplicate {key}: {value!r}")
            values.add(value)
        op = row["op_id"]
        family = row.get("family")
        if not nonempty(family):
            raise ValueError(f"{op}: missing family")
        families.add(family)
        if row.get("state") == "unresolved":
            if not nonempty(row.get("reason")):
                raise ValueError(f"{op}: missing exclusion reason")
            counts["unresolved"] += 1
            continue
        if row.get("state") != "ok":
            raise ValueError(f"{op}: expected ok or unresolved")
        members = row.get("members")
        if not isinstance(members, list) or len(members) < 2 or not all(map(nonempty, members)):
            raise ValueError(f"{op}: expected at least two effective trainer rows")
        if len(set(members)) != len(members):
            raise ValueError(f"{op}: duplicate member")
        directions = {}
        for key in ("ref_a", "ref_b", "fixed_a", "fixed_b"):
            values = row.get(key)
            if not isinstance(values, list) or len(values) != len(members) or not all(map(finite, values)):
                raise ValueError(f"{op}: missing or nonfinite advantages in {key}")
            directions[key] = [sign(v, EPS) for v in values]
        if directions["ref_a"] != directions["ref_b"]:
            counts["unstable_reference"] += 1
            continue
        counts["decidable"] += 1
        if not any(directions["ref_a"]):
            counts["zero_reference"] += 1
        bad = [
            member
            for member, truth, a, b in zip(
                members, directions["ref_a"], directions["fixed_a"], directions["fixed_b"], strict=True
            )
            if a == b and a != truth
        ]
        if bad:
            errors[op] = bad
            error_families.add(family)
    if len(rows) != 24 or len(families) < 3:
        decision = "HOLD_COHORT"
    elif counts["decidable"] < 20:
        decision = "HOLD_REFERENCE"
    elif len(errors) >= 4 and len(error_families) >= 2:
        decision = "GO_OFFLINE_ONLY"
    else:
        decision = "STOP_JOINT"
    return {
        "decision": decision,
        "operators": len(rows),
        "families": sorted(families),
        "decidable": counts["decidable"],
        "unstable_reference": counts["unstable_reference"],
        "unresolved": counts["unresolved"],
        "zero_reference": counts["zero_reference"],
        "affected_operators": len(errors),
        "affected_families": sorted(error_families),
        "affected_members": errors,
    }


def selftest():
    def fixture(i):
        return dict(
            op_id=f"op{i}", semantic_group=f"s{i}", group_id=f"g{i}", family=f"f{i % 3}", state="ok",
            members=["0", "1"], ref_a=[1, -1], ref_b=[1, -1], fixed_a=[0, 0], fixed_b=[0, 0],
        )

    assert calibrated_reward(["pass", "pass"], [0.01, 0.02], 0.03) == [0.85, 0.85]
    assert calibrated_reward(["pass", "pass"], [0.2, 0.0], 0.03) == [1.0, 0.7]
    assert calibrated_reward(["wrong", "pass", "invalid"], [None] * 3, 0.03) == [0.30, 0.85, 0.0]
    rows = [fixture(i) for i in range(24)]
    for row in rows[4:]:
        row.update(fixed_a=[1, -1], fixed_b=[1, -1])
    assert screen(rows)["decision"] == "GO_OFFLINE_ONLY"
    assert screen(rows[:-1])["decision"] == "HOLD_COHORT"
    rows[0]["fixed_b"] = [1, -1]
    assert screen(rows)["decision"] == "STOP_JOINT"
    for row in rows[:5]:
        row["ref_b"] = [0, 0]
    assert screen(rows)["decision"] == "HOLD_REFERENCE"
    print("v4 protocol self-test passed (synthetic data only)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--screen", type=Path, metavar="JSONL")
    args = parser.parse_args()
    if args.self_test:
        if not __debug__:
            parser.error("Self-test requires assertions enabled")
        selftest()
    else:
        records = [json.loads(line) for line in args.screen.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(json.dumps(screen(records), indent=2, ensure_ascii=False))
