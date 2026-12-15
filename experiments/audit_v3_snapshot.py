"""Read-only checks for the 2026-12-15 v3 snapshot. Run with Python 3.10+ and -B."""

import csv
import json
import math
import os
import statistics as st
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations, pairwise, product
from pathlib import Path

if __package__:
    from .verification_budget import replay_p1 as p1
else:
    from verification_budget import replay_p1 as p1

ROOT = Path(__file__).resolve().parent


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def profiles(directory):
    # Some profiler paths in this snapshot exceed MAX_PATH on Windows.
    if os.name == "nt" and not str(directory).startswith("\\\\"):
        directory = Path("\\\\?\\" + str(directory))
    times = defaultdict(dict)
    for path in directory.glob("work/*/profile/*/*/**/task_time.csv"):
        case, run = path.relative_to(directory).parts[3:5]
        uid, role = case.rsplit("_", 1)
        pid = run.rsplit("_", 4)[1]
        if pid in times[uid, role]:
            raise ValueError(f"Ambiguous profile: {case}, PID {pid}")
        with path.open(encoding="utf-8", newline="") as src:
            # Match named device kernels in these profiles. This excludes copies
            # and profiler markers and is not a full forward latency estimate.
            times[uid, role][pid] = math.fsum(
                float(row["task_time(us)"]) for row in csv.DictReader(src) if row["kernel_name"] != "N/A"
            )
    return times


def smoke():
    with (ROOT / "w0_ledger/pools.csv").open(encoding="utf-8", newline="") as src:
        pools = {r["op"]: r["pool"] for r in csv.DictReader(src)}
    print("Pools:", Counter(pools.values()))
    gaps = []
    for path in sorted((ROOT / "npukb_smoke").glob("*/traces.jsonl")):
        rows = lines(path)
        timings = profiles(path.parent)
        reported, paired, stamps = [], [], []
        for row in rows:
            uid, ev = row["workload"]["uuid"], row["evaluation"]
            if ev["status"] != "PASSED":
                print(uid, ev["status"], ev.get("log"))
                continue
            stamps.append(datetime.fromisoformat(ev["timestamp"]))
            perf = ev["performance"]
            n = len(perf["durations"])
            sols, refs = timings[uid, "sol"], timings[uid, "ref"]
            (pid,) = sols
            assert math.isclose(sols[pid] / n, perf["latency_ms"] * 1000)
            matches = [p for p in refs if math.isclose(refs[p] / n, perf["reference_latency_ms"] * 1000)]
            reported.append(perf["speedup_factor"])
            paired.append(refs[pid] / sols[pid])
            if matches != [pid]:
                print(
                    f"  {uid} ref PID {matches}, candidate PID {pid}, "
                    f"trace {reported[-1]:.4f}x, same PID {paired[-1]:.4f}x"
                )
        if paired:
            print(
                path.parent.name, pools.get(rows[0]["definition"]), f"passed {len(paired)}/{len(rows)}, "
                f"trace GM {st.geometric_mean(reported):.4f}x, paired GM {st.geometric_mean(paired):.4f}x, "
                f"paired range {min(paired):.4f}-{max(paired):.4f}x, wins {sum(x > 1 for x in paired)}"
            )
        if len(stamps) == 5:
            gaps.extend((b - a).total_seconds() for a, b in pairwise(stamps))
    print(f"Median of {len(gaps)} within-run trace gaps: {st.median(gaps):.2f} s")


def replay():
    data = p1.load_data(p1.P1)
    groups, samples, _, _, dimensions = data
    with (ROOT / "verification_budget/p1_replay.csv").open(encoding="utf-8", newline="") as src:
        expected = list(csv.reader(src))[1:]
    actual = []
    for family in groups:
        for source in p1.SESSIONS:
            for stratified in (False, True):
                method = "m_stratified" if stratified else "uniform"
                for row in p1.pooled(data, family, source, stratified):
                    actual.append([method] + [f"{x:.6f}" if isinstance(x, float) else str(x) for x in row])
    assert actual == expected
    print(f"Matched all {len(actual)} saved replay rows.")

    def mean_score(session, shapes, start, blocks):
        return p1.average(
            tuple(samples[session, t, (start + b) % p1.N][label] for label in p1.LABELS)
            for t in shapes for b in range(blocks)
        )

    # Sensitivity only. Keep the two edit alternatives for each parent.
    # Compare strict ordering without a noise band, reward clipping or ties as losses.
    for family, keys in groups.items():
        shapes = sorted(keys, key=lambda t: (dimensions[t], t))
        width = len(shapes) // 3
        assert width * 3 == len(shapes)
        strata = [shapes[i:i + width] for i in range(0, len(shapes), width)]
        for source, ref in (p1.SESSIONS, p1.SESSIONS[::-1]):
            target = mean_score(ref, shapes, 0, p1.N)
            for name, draws in [("uniform", combinations(shapes, 3)), ("stratified", product(*strata))]:
                wrong = []
                for subset in draws:
                    for offset in range(p1.N):
                        estimate = mean_score(source, subset, offset, 2)
                        for i in (0, 2):
                            wrong.append((estimate[i] - estimate[i + 1]) * (target[i] - target[i + 1]) < 0)
                print(f"{family} {source} {name}, same-parent pair order reversed: {st.mean(wrong):.2%}")


def t2a():
    root = ROOT.parent / "transfer-t2a-20261203T092701Z"
    summary = json.loads((root / "paired_table.json").read_text(encoding="utf-8"))
    sessions = [json.loads((root / f"drafts/session{i}.json").read_text(encoding="utf-8"))["tasks"] for i in (1, 2)]
    for task, graph in summary["references"].items():
        margins = []
        for session in sessions:
            samples = session[task]["samples_us"]
            a, b = sorted(k for k in samples if k.startswith("ref:"))
            margins.append(math.log(st.median(samples[b]) / st.median(samples[a])))
        noise = summary["noise_method_e"][task]
        winner = a if min(margins) > noise else b if max(margins) < -noise else None
        print(f"{task}: graph {graph['faster']}, full forward {winner}")


if __name__ == "__main__":
    smoke()
    replay()
    t2a()
