"""Exploratory Top-1 selection replay on frozen RR1 data. No NPU or candidate execution."""

import argparse
import hashlib
import json
import math
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import mean


PILOT = Path(__file__).resolve().parent / "edit_credit" / "pilot"
ARCHIVE = PILOT.parents[2] / "qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225.tar.gz"
POINTS = ("half", "minus1", "plus1", "plus17")


def rows(name):
    with (PILOT / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_speeds(archive, members):
    frozen = json.loads((PILOT / "rr1_preflight_20261228.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != frozen["inputs"]["archive_sha256"]:
        raise ValueError("Expected the original RR1 run archive")
    records = defaultdict(list)
    pattern = re.compile(r"/agents/step_([2-7])/session-sample-(\d+)-rollout-(\d+)-[^/]+/trajectory\.json$")
    with tarfile.open(archive, "r|gz") as tar:
        for obj in tar:
            match = pattern.search(obj.name)
            if match and obj.isfile():
                step, sample, rollout = match.groups()
                item = json.load(tar.extractfile(obj))["trajectories"][0]
                key = (f"step{step}-sample{sample}", int(rollout))
                records[key].append((item["reward_score"], item["reward_metrics"].get("speedup")))
    speeds = {}
    for x in members:
        key = x["group_id"], x["rollout"]
        if len(records[key]) != 1 or records[key][0][0] != x["r0"]:
            raise ValueError(f"Unmatched or ambiguous archive row {key}")
        speed = records[key][0][1]
        if x["measure"] and (not speed or not math.isfinite(speed) or speed <= 0):
            raise ValueError(f"Missing speed {key}")
        speeds[key] = speed
    return speeds


def select(pool, point, cap, ties_only=False, scan=False):
    """Indices are rollout IDs. Input rows have no holdout fields. Abstain if no pass."""
    if not pool:
        return None, 0
    if ties_only:
        pool = [x for x in pool if x[1] == pool[0][1]]
        if len(pool) == 1:
            return pool[0][0], 0
    chosen = None
    probes = 0
    for idx, _, labels in pool[:cap]:
        probes += 1
        if chosen is None and labels[point] == "pass":
            chosen = idx
            if not scan:
                break
    return chosen, probes


def replay(groups, members, speeds):
    by_group = defaultdict(list)
    for x in members:
        by_group[x["group_id"]].append(x)
    totals = defaultdict(lambda: [0.0, 0.0, 0.0])
    for g in groups:
        gid = g["group_id"]
        group = sorted(by_group[gid], key=lambda x: x["rollout"])
        assert [x["rollout"] for x in group] == list(range(8))
        assert [x["r0"] for x in group] == g["rewards"]["R0"]
        eligible = [x for x in group if x["measure"]]
        assert all(x["decidable"] for x in eligible)
        ok = {x["rollout"] for x in eligible if x["q_h"] == 1}
        pool = [(x["rollout"], x["r0"], {k: x["labels"][k] for k in POINTS}) for x in eligible]
        assert all(v in {"pass", "fail"} for _, _, labels in pool for v in labels.values())
        pool.sort(key=lambda x: (-x[1], -(speeds[gid, x[0]] if speeds else 0), x[0]))
        tied = [i for i, score, _ in pool if score == pool[0][1]]

        def record(name, idx, probes=0, probability=1.0):
            total = totals[name]
            total[0] += probability * (idx in ok)
            total[1] += probability * probes
            total[2] += probability * (idx is None)

        for idx in tied or [None]:
            record("R0-uniform", idx, probability=1 / max(1, len(tied)))
        record("R0-first", min(tied, default=None))
        if speeds:
            record("R0-speed", next(iter(tied), None))
        record("Oracle-H", min(ok, default=None))
        full = select(pool, "plus17", 8, scan=True)
        record("fixed-all", *full)
        assert full[0] == select(pool, "plus17", 8)[0]
        record("ties-only", *select(pool, "plus17", 8, ties_only=True))
        for cap in (1, 2, 4, 8):
            for point in POINTS:
                idx, probes = select(pool, point, cap)
                record(f"random-point-{cap}", idx, probes, 1 / len(POINTS))
                if point in ("plus17", "plus1"):
                    record(f"{point}-{cap}", idx, probes)
        if ok and set(tied) - ok:
            print(gid, "top tied", tied, "H pass", sorted(ok), "fixed", full[0],
                  "sequential probes", select(pool, "plus17", 8)[1])
    print("policy                  success/groups    rate     probes  no choice  bad pick")
    for name, (n, probes, empty) in totals.items():
        bad = len(groups) - n - empty
        print(f"{name:22} {n:6.3f}/{len(groups)}       {n/len(groups):7.3%} {probes:7.2f}  {empty:6.2f}  {bad:7.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--no-speed", action="store_true", help="Tie-break by rollout ID only")
    args = parser.parse_args()
    members = rows("rr1_member_rewards.jsonl")
    groups = [g for g in rows("rr1_group_metrics.jsonl") if g["complete"]]
    speeds = None if args.no_speed else load_speeds(args.archive, members)
    print("Matched speed records:", len(speeds or {}), "complete groups:", len(groups))
    replay(groups, members, speeds)
