"""Replay fixed verification allocations on P1. Python 3.10+, standard library only.

This uses paired graph timings of four handcrafted, correct implementations.
Each family is one illustrative group, not a training rollout or an independent
sample per shape. No benchmark or training data are read.
"""
import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

P1 = Path(__file__).resolve().parents[2] / "ascend-interaction-p1-20261203T030153Z-xfPWQO" / "p1"
LABELS = ("c0e0", "c0e1", "c1e0", "c1e1")
SESSIONS = ("discovery", "replication")
ARMS = ((1, 6), (2, 3), (3, 1), (3, 2), (3, 4), (3, 12), (6, 1))
N = 12


def load_data(root):
    with (root / "quartets.csv").open(encoding="utf-8", newline="") as f:
        tasks = list(csv.DictReader(f))
    groups = {g: [row["quartet_id"] for row in tasks if row["family"] == g] for g in ("G", "R")}
    assert [len(v) for v in groups.values()] == [9, 12]
    samples = defaultdict(dict)
    for line in (root / "blocks.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["session"] not in SESSIONS or row["control_kind"] != "ab":
            continue
        key = (row["session"], row["quartet_id"], row["block_id"])
        graph = row["graph_id"]
        assert graph not in samples[key] and graph in LABELS
        assert math.isfinite(row["device_us"]) and row["device_us"] > 0
        samples[key][graph] = -math.log(row["device_us"])
    setup, repeat = defaultdict(float), defaultdict(list)
    for line in (root / "costs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["session"] not in SESSIONS or not row["device"]:
            continue
        key = (row["session"], row["quartet_id"])
        if row["phase"] == "replay_block":
            repeat[key].append(row["seconds"])
        else:
            assert row["phase"] in ("compile", "verify", "capture")
            setup[key] += row["seconds"]
    for session in SESSIONS:
        for t in groups["G"] + groups["R"]:
            assert len(repeat[session, t]) == N and setup[session, t] > 0
            assert all(len(samples[session, t, b]) == len(LABELS) for b in range(N))
    dimensions = {row["quartet_id"]: tuple(map(int, row["shape"].split("x"))) for row in tasks}
    return groups, samples, setup, repeat, dimensions


def advantage(scores):
    mu = statistics.fmean(scores)
    sd = statistics.pstdev(scores)
    return tuple((x - mu) / sd if sd else 0.0 for x in scores)


def average(vecs):
    return tuple(map(statistics.fmean, zip(*vecs)))


def loss(pred, target):
    return statistics.fmean((x - y) ** 2 for x, y in zip(pred, target))


def replay(data, family, source, slots=ARMS, offset=0, stratify=False):
    groups, samples, setup, repeat, dimensions = data
    shapes = groups[family]
    ref = next(s for s in SESSIONS if s != source)

    def vector(session, t, start, count):
        return average([tuple(samples[session, t, (start + i) % N][l] for l in LABELS)
                        for i in range(count)])

    target = advantage(average([vector(ref, t, 0, N) for t in shapes]))
    full = advantage(average([vector(source, t, 0, N) for t in shapes]))
    for k, r in slots:
        assert 1 <= k <= len(shapes) and 1 <= r <= N
        vec = {t: vector(source, t, offset, r) for t in shapes}
        time = {t: setup[source, t] + sum(repeat[source, t][(offset + j) % N] for j in range(r))
                for t in shapes}
        rows = []
        if stratify:
            # Equal-size strata keep every shape equally likely to enter the sample.
            assert len(shapes) % k == 0
            m_sorted = sorted(shapes, key=lambda name: (dimensions[name], name))
            width = len(shapes) // k
            subsets = itertools.product(*(m_sorted[i:i + width] for i in range(0, len(shapes), width)))
        else:
            subsets = itertools.combinations(shapes, k)
        for subset in subsets:
            pred = advantage(average([vec[t] for t in subset]))
            cosine = statistics.fmean(x * y for x, y in zip(pred, target))
            err = loss(pred, target)
            assert math.isclose(err, 2 - 2 * cosine, abs_tol=1e-10)
            rows.append((err, cosine, float(cosine < 0), sum(time[t] for t in subset)))
        yield (family, source, k, r, len(rows), *average(rows), loss(full, target))


def pooled(data, family, source, stratify):
    slots = tuple(x for x in ARMS if x[0] == 3) if stratify else ARMS
    # Cyclic windows avoid systematically favoring the earliest or latest blocks.
    draws = [list(replay(data, family, source, slots, i, stratify)) for i in range(N)]
    for arms in zip(*draws):
        yield (*arms[0][:5], *average([row[5:] for row in arms]))


def main():
    data = load_data(P1)
    print("method,family,source,k,r,subsets,adv_mse,cosine,negative_cosine_fraction,logged_device_s,full_vs_full_mse")
    for family in data[0]:
        for source in SESSIONS:
            baseline = {}
            for stratify in (False, True):
                method = "m_stratified" if stratify else "uniform"
                for row in pooled(data, family, source, stratify):
                    if stratify:
                        assert math.isclose(baseline[row[2:4]], row[8], rel_tol=1e-10)
                    else:
                        baseline[row[2:4]] = row[8]
                    print(method + "," + ",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in row))


if __name__ == "__main__":
    main()
