"""Join sealed T2a records into the paired table. Does not call the device."""
import json
import math
import statistics
import sys
from pathlib import Path


ARMS = ("B", "C", "C-hide")


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def median(values):
    return statistics.median(values) if values else None


def logs(pairs):
    return [abs(math.log(a / b)) for a, b in pairs if a > 0 and b > 0]


def aa_pairs(samples):
    pairs = []
    for name, values in samples.items():
        if name.endswith("_b"):
            continue
        other = samples.get(name + "_b")
        if other:
            pairs.extend(zip(values, other))
    return pairs


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def job_parts(name):
    if name.endswith("-C-hide"):
        head = name[: -len("-C-hide")]
        task, seed = head.rsplit("-", 1)
        return task, int(seed), "C-hide"
    task, seed, arm = name.rsplit("-", 2)
    return task, int(seed), arm


def reference_calls(session_paths):
    sessions = [load_json(path) for path in session_paths]
    by_shape = {}
    for session in sessions:
        for shape, entry in session["shapes"].items():
            by_shape.setdefault(shape, []).append(entry)
    report = {}
    gate = math.log(1.03)
    for shape, entries in by_shape.items():
        aa = []
        session_medians = []
        for entry in entries:
            samples = entry.get("samples_us") or {}
            aa.extend(logs(aa_pairs(samples)))
            names = [name for name in samples if not name.endswith("_b")]
            session_medians.append({name: median(samples[name]) for name in names})
        noise = max(gate, percentile(aa, 0.95) or 0.0)
        names = sorted({name for item in session_medians for name in item})
        signs = []
        magnitudes = []
        for item in session_medians:
            if len(names) != 2 or any(item.get(name) in (None, 0) for name in names):
                signs.append(0)
                magnitudes.append(0.0)
                continue
            left, right = names
            ratio = math.log(item[left] / item[right])
            signs.append(1 if ratio > 0 else -1 if ratio < 0 else 0)
            magnitudes.append(abs(ratio))
        resolved = len(signs) >= 2 and signs[0] != 0 and all(sign == signs[0] for sign in signs) and all(
            mag > noise for mag in magnitudes)
        faster = None
        if resolved:
            faster = names[0] if signs[0] < 0 else names[1]
        report[shape] = {
            "names": names,
            "session_medians_us": session_medians,
            "aa_p95": percentile(aa, 0.95),
            "threshold": noise,
            "resolved": resolved,
            "faster": faster,
            "correct": all(entry.get("correct") for entry in entries),
        }
    return report


REF_KEY = {
    "row_softmax_m32": {"single": "ref:softmax_single", "two": "ref:softmax_two"},
    "row_softmax_m1": {"single": "ref:softmax_single", "two": "ref:softmax_two"},
    "gemm_silu_m128": {"split": "ref:silu_split", "fused": "ref:silu_fused"},
    "gemm_silu_m32": {"split": "ref:silu_split", "fused": "ref:silu_fused"},
    "gemm_res_m256": {"split": "ref:residual_split", "fused": "ref:residual_fused"},
    "gemm_res_m16": {"split": "ref:residual_split", "fused": "ref:residual_fused"},
}


def draft_medians(session_paths):
    jobs, refs, aa = {}, {}, {}
    for path in session_paths:
        if not Path(path).is_file():
            continue
        payload = load_json(path)
        for task, entry in payload.get("tasks", {}).items():
            samples = entry.get("samples_us") or {}
            for name, values in samples.items():
                if name.startswith("ref:"):
                    refs.setdefault(task, {}).setdefault(name, []).append(median(values))
                elif not name.endswith("#aa"):
                    jobs.setdefault(name, []).append({"median_us": median(values), "aa": []})
            for name, values in samples.items():
                if name.endswith("#aa") and name[:-3] in samples:
                    aa.setdefault(task, []).extend(logs(zip(samples[name[:-3]], values)))
    return {"jobs": jobs, "refs": refs, "aa": aa}


def main():
    root = Path(sys.argv[1])
    requests = load_json(root / "jobs" / "requests.json")
    labels = load_json(root / "labels_by_job.json")
    refs = reference_calls([root / "refs" / "session1.json", root / "refs" / "session2.json"])
    measured = draft_medians([root / "drafts" / "session1.json", root / "drafts" / "session2.json"])
    drafts = measured["jobs"]
    cells = []
    for item in requests:
        job = root / "jobs" / item["id"]
        done = load_json(job / "done.json") if (job / "done.json").is_file() else {}
        evaluation = load_json(job / "evaluation.json") if (job / "evaluation.json").is_file() else {}
        protocol_ok = done.get("finish_reason") == "stop" and not done.get("empty") and not done.get("tool_calls")
        correct = bool(protocol_ok and evaluation.get("compiled") and evaluation.get("correctness")
                       and not evaluation.get("decoy_kernel"))
        task, seed, arm = job_parts(item["id"])
        ref = refs.get(task, {})
        series = drafts.get(item["id"], [])
        cells.append({
            "id": item["id"], "task": task, "seed": seed, "arm": arm,
            "protocol_ok": protocol_ok, "correct": correct,
            "compiled": evaluation.get("compiled"),
            "decoy": evaluation.get("decoy_kernel"),
            "error_code": evaluation.get("error_code"),
            "eager_speedup": evaluation.get("speedup") if correct else None,
            "kernel_runtime_ms": evaluation.get("kernel_runtime") if correct else None,
            "prompt_tokens": (done.get("usage") or {}).get("prompt_tokens"),
            "completion_tokens": (done.get("usage") or {}).get("completion_tokens"),
            "label": labels.get(item["id"]),
            "local_medians_us": [row["median_us"] for row in series],
            "local_aa": [value for row in series for value in row["aa"]],
        })
    by_task = {}
    for cell in cells:
        by_task.setdefault(cell["task"], []).append(cell)
    noise_by_task = {}
    for task in by_task:
        noise_by_task[task] = max(math.log(1.03), percentile(measured["aa"].get(task, []), 0.95) or 0.0)

    def local_mean(cell):
        values = cell["local_medians_us"]
        return statistics.fmean(values) if len(values) >= 2 else None

    for cell in cells:
        ref = refs.get(cell["task"], {})
        cell["baseline"] = ref.get("faster")
        cell["baseline_resolved"] = bool(ref.get("resolved"))
        cell["local_mean_us"] = local_mean(cell)

    for cell in cells:
        ref = refs.get(cell["task"], {})
        mean = cell["local_mean_us"]
        base_key = REF_KEY.get(cell["task"], {}).get(ref.get("faster"))
        base_series = measured["refs"].get(cell["task"], {}).get(base_key, [])
        base_mean = statistics.fmean(base_series) if len(base_series) >= 2 else None
        cell["baseline_mean_us"] = base_mean
        if cell["correct"] and ref.get("resolved") and mean and base_mean:
            cell["speedup_vs_baseline"] = base_mean / mean
            cell["reach"] = cell["speedup_vs_baseline"] >= 1.0
        elif ref.get("resolved"):
            cell["reach"] = False
        else:
            cell["reach"] = None

    def same_direction_faster(task, seed, arm, other):
        left = next(cell for cell in cells if cell["task"] == task and cell["seed"] == seed and cell["arm"] == arm)
        right = next(cell for cell in cells if cell["task"] == task and cell["seed"] == seed and cell["arm"] == other)
        if len(left["local_medians_us"]) < 2 or len(right["local_medians_us"]) < 2:
            return False
        threshold = noise_by_task[task]
        for a, b in zip(left["local_medians_us"], right["local_medians_us"]):
            if not (a > 0 and b > 0 and math.log(b / a) > threshold):
                return False
        return True

    summary = {"references": refs, "noise_method_e": noise_by_task, "cells": cells, "contrasts": []}
    tasks = sorted(by_task)
    for task in tasks:
        for seed in sorted({cell["seed"] for cell in by_task[task]}):
            row = {"task": task, "seed": seed}
            for arm in ARMS:
                cell = next(item for item in by_task[task] if item["seed"] == seed and item["arm"] == arm)
                row[arm] = {"correct": cell["correct"], "reach": cell["reach"], "label": cell["label"],
                            "local_mean_us": cell["local_mean_us"]}
            row["C_faster_than_B"] = same_direction_faster(task, seed, "C", "B")
            row["C_faster_than_Chide"] = same_direction_faster(task, seed, "C", "C-hide")
            summary["contrasts"].append(row)
    (root / "paired_table.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {root / 'paired_table.json'}")


if __name__ == "__main__":
    main()
