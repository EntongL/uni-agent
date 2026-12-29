"""Read-only, post-hoc RR1 checks. Run with python -B experiments/audit_rr1_decisions.py."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

PILOT = Path(__file__).resolve().parent / "edit_credit" / "pilot"


def read_rows(name):
    with (PILOT / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def concordance(scores, ref):
    pairs = [(scores[i] - scores[j], ref[i] - ref[j])
             for i, j in combinations(range(len(scores)), 2) if ref[i] != ref[j]]
    return mean(0.5 if a == 0 else float(a * b > 0) for a, b in pairs)


def check_ranks(groups):
    ordered = [g for g in groups if g["n_ref_pairs"]]
    weights = json.loads((PILOT / "rr1_preflight_20261228.json").read_text(encoding="utf-8"))["stratum_weights"]
    summary = json.loads((PILOT / "rr1_summary.json").read_text(encoding="utf-8"))
    counts = Counter(g["stratum"] for g in ordered)
    print("Ordered strata", counts)
    for arm in ["R0", "R1-K2", "R2-K2", "R3-REF4"]:
        scores = [concordance(g["rewards"][arm], g["rewards"]["R_H"]) for g in ordered]
        # Published replay weights each stratum mean. Also weight each group directly.
        per_group = [weights[g["stratum"]] for g in ordered]
        per_bucket = [w / counts[g["stratum"]] for w, g in zip(per_group, ordered)]
        published, sensitivity = [
            sum(x * w for x, w in zip(scores, ws)) / sum(ws) for ws in (per_bucket, per_group)
        ]
        assert abs(published - summary["weighted_concordance"][arm]) < 1e-10
        print(arm, "report / equal / group-weighted", *(f"{v:.4%}" for v in (published, mean(scores), sensitivity)))
    deltas = {g["group_id"]: g["delta_r2"] for g in ordered}
    print("R2 vs R0 nonzero group deltas", {k: v for k, v in deltas.items() if v})
    loo = [mean(v for k, v in deltas.items() if k != omit) for omit in deltas]
    print("Equal-weight leave-one-out delta range", min(loo), max(loo))


def check_selection(groups, members):
    # A usable candidate must have passed production (measure) and all four H checks.
    # A group with no such candidate is a selection failure for every policy.
    by_id = defaultdict(list)
    for row in members:
        by_id[row["group_id"]].append(row)
    gains = {}
    totals = Counter()
    for g in groups:
        gid = g["group_id"]
        group = sorted(by_id[gid], key=lambda x: x["rollout"])
        assert [x["rollout"] for x in group] == list(range(8))
        assert [x["r0"] for x in group] == g["rewards"]["R0"]
        eligible = [x for x in group if x["measure"]]
        assert all(x["decidable"] for x in eligible)
        totals["eligible"] += len(eligible)
        totals["oracle"] += any(x["q_h"] == 1 for x in eligible)
        if not eligible:
            continue
        best = max(x["r0"] for x in eligible)
        tied = [x for x in eligible if x["r0"] == best]
        success = mean(x["q_h"] == 1 for x in tied)
        totals["R0"] += success
        if len(tied) > 1:
            totals["ties"] += 1
            totals["probe_all_tied"] += len(tied)
            passed = [x for x in tied if x["labels"]["plus17"] == "pass"]
            # Uniform permutation, stop at first pass. If none pass, fall back to original tie.
            totals["expected_sequential_probes"] += (len(tied) + 1) / (len(passed) + 1) if passed else len(tied)
            chosen = passed or tied
        else:
            chosen = tied
        post = mean(x["q_h"] == 1 for x in chosen)
        totals["tie_probe"] += post
        if post != success:
            gains[gid] = (success, post)
    print("Selection totals", dict(totals), "denominator", len(groups))
    print("Changed success probabilities", gains)


def main():
    for filename in ("formal_h2_extend300_rows.jsonl", "sow_onpolicy_independent_rows_r2.jsonl"):
        rows = read_rows(filename)
        failures = [x for x in rows if x["decidable"] and x["breaks"]]
        print(filename, len(rows), sum(x["decidable"] for x in rows), len(failures),
              Counter(pt for x in failures for pt in x["failed_points"]))
    groups = [g for g in read_rows("rr1_group_metrics.jsonl") if g["complete"]]
    members = read_rows("rr1_member_rewards.jsonl")
    measured = [x for x in members if x["measure"] and x["decidable"]]
    print("K2 vs H", Counter((x["q_k2"], x["q_h"]) for x in measured))
    print("H failures", Counter(x["group_id"] for x in measured if x["q_h"] < 1))
    check_ranks(groups)
    check_selection(groups, members)


if __name__ == "__main__":
    main()
