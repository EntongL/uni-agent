"""Measure the frozen-27B history on one card and report the first C1 numbers.

This needs no new generation: the versions, their code and their saved verdicts
already exist from Q1. Historical prompts never stated a dynamic-shape contract,
so the result is a cross-shape transfer diagnosis and does not enter the gate.

    python3 -m experiments.edit_credit.run_q2_history --device npu:3 --limit 10
    python3 -m experiments.edit_credit.run_q2_history --device npu:3 --resume <run_dir>
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from experiments.edit_credit import authorization
from experiments.edit_credit.io_util import read_json, read_jsonl, sha256_file, utc_now, utc_stamp, write_json
from experiments.edit_credit.measure_edits import BENCH, _is_perf, launch_isolated
from experiments.edit_credit.reconstruct_versions import CODE_STORE, USABLE_27
from experiments.edit_credit.score_edits import CRASH, FAIL, PASS, UNKNOWN, score_edit, sign, summarize_metrics

EDIT = Path(__file__).resolve().parent
V4_RUNS = Path("/mnt/model/lientong/v4_runs")
SEGMENT = "B1"
AA_BLOCKS = 40
SESSIONS = ("A", "B")


def _verdict_ok(version: dict) -> bool:
    verdict = version.get("episode_verdict") or {}
    return verdict.get("correctness") is True and verdict.get("decoy_kernel") is not True


def select_jobs(versions: list[dict], edits: list[dict]) -> list[dict]:
    """Edits whose single-shape credit can be nonzero, plus first-pass versions."""
    frozen = [row for row in versions if row["layer"] == "frozen_27b" and row["op_id"] in USABLE_27]
    sessions = defaultdict(list)
    for row in frozen:
        sessions[row["uid"]].append(row)
    jobs = []
    for uid, rows in sessions.items():
        first = next((row for row in rows if _verdict_ok(row)), None)
        if first is not None and first["code_hash"]:
            jobs.append({
                "job_id": f"version-{uid[-12:]}-{first['version_index']}",
                "kind": "version",
                "uid": uid,
                "op_id": first["op_id"],
                "family": first["family"],
                "child_hash": first["code_hash"],
                "first_pass_kind": "first_version" if first["version_index"] == 0 else "later_repair",
            })
    for row in edits:
        if row["uid"] not in sessions or row["same_hash"] or not row["both_compiled"] or not row["recoverable"]:
            continue
        by_index = {version["version_index"]: version for version in sessions[row["uid"]]}
        parent_ok = _verdict_ok(by_index[row["parent_version"]])
        child_ok = _verdict_ok(by_index[row["child_version"]])
        if not parent_ok and not child_ok:
            continue
        jobs.append({
            "job_id": f"edit-{row['uid'][-12:]}-{row['child_version']}",
            "kind": "edit",
            "uid": row["uid"],
            "op_id": row["op_id"],
            "family": row["family"],
            "parent_hash": row["parent_hash"],
            "child_hash": row["child_hash"],
            "saved_s0": {"parent": PASS if parent_ok else FAIL, "child": PASS if child_ok else FAIL},
        })
    return jobs


def smoke_first(jobs: list[dict]) -> list[dict]:
    """Interleave families, GEMM and softmax first, so a short run covers the slow cases."""
    order = {"gemm": 0, "softmax": 1}
    groups = defaultdict(list)
    for job in sorted(jobs, key=lambda row: (row["kind"] != "version", row["job_id"])):
        groups[job["family"]].append(job)
    queues = [groups[family] for family in sorted(groups, key=lambda name: (order.get(name, 2), name))]
    result = []
    while any(queues):
        for queue in queues:
            if queue:
                result.append(queue.pop(0))
    return result


def attach_points(job: dict, device: str) -> dict:
    """V4's 12 development points plus the published get_inputs() shape as s0."""
    from experiments.verification_budget import legal_domain
    from experiments.verification_budget.v4_precheck import published_interface

    source = (BENCH / job["op_id"]).read_text(encoding="utf-8")
    revised = legal_domain.build_revised_inputs(
        job["op_id"], published_interface(source), sorted(USABLE_27).index(job["op_id"])
    )
    points = list(revised["inputs"])
    if revised["anchor"] is not None:
        points.append({**revised["anchor"], "input_id": "s0"})
    record = {
        **job,
        "segment": SEGMENT,
        "device": device,
        "init_args": points[0].get("init_args") or [],
        "points": points,
        "shapes": [point["input_id"] for point in points],
        "s0": "s0",
    }
    if job["kind"] == "aa":
        record["points"] = [point for point in points if point["input_id"].endswith("-0")]
        record["shapes"] = [point["input_id"] for point in record["points"]]
        record["blocks"] = AA_BLOCKS
        record["parent_code"] = record["child_code"] = str(BENCH / job["op_id"])
        return record
    for role in ("parent", "child"):
        digest = job.get(f"{role}_hash")
        if digest:
            path = CODE_STORE / f"{digest}.py"
            if sha256_file(path) != digest:
                raise SystemExit(f"{path} no longer matches its recorded hash")
            record[f"{role}_code"] = str(path)
    return record


def family_deltas(results: list[dict]) -> dict[str, float]:
    """95th percentile of |A/A block log-ratio|, per family."""
    deltas = {}
    for row in results:
        gaps = sorted(abs(value) for values in (row.get("block_d") or {}).values() for value in values)
        if gaps:
            deltas[row["family"]] = gaps[min(len(gaps) - 1, int(0.95 * len(gaps)))]
    return deltas


def _agreed(a: str | None, b: str | None) -> str:
    a, b = (FAIL if value == CRASH else value for value in (a, b))
    return a if a == b and a in (PASS, FAIL) else UNKNOWN


def classify_version(job: dict, a: dict, b: dict) -> dict:
    """C1b: passed on s0 in production, reproducibly fails on another legal shape."""
    shapes = [shape for shape in a["status"]["child"] if _is_perf(shape)]
    merged = {shape: _agreed(a["status"]["child"][shape], b["status"]["child"].get(shape)) for shape in shapes}
    s0 = _agreed(a["status"]["child"].get("s0"), b["status"]["child"].get("s0"))
    failed = [shape for shape, value in merged.items() if value == FAIL]
    # If our checker already rejects s0, the failure is about the verifier, not the shape.
    decidable = s0 != FAIL and (bool(failed) or UNKNOWN not in merged.values())
    return {
        "job_id": job["job_id"],
        "op_id": job["op_id"],
        "family": job["family"],
        "first_pass_kind": job["first_pass_kind"],
        "first_pass_decidable": decidable,
        "local_correct": bool(failed) if decidable else None,
        "failed_shapes": failed,
        "s0_rechecked": s0,
        "detail": {shape: a["detail"]["child"].get(shape) for shape in failed[:3]},
        "child_hash": job["child_hash"],
    }


def classify_edit(job: dict, a: dict, b: dict, delta: float) -> dict:
    scores = []
    for result in (a, b):
        record = json.loads(json.dumps(result["record"]))
        # The saved production verdict decides s0 correctness; we only add speed.
        for role in ("parent", "child"):
            record[role]["s0_status"] = job["saved_s0"][role]
        record["s0_unknown"] = False
        scores.append(score_edit(record, delta=delta))
    u_a, u_b = scores[0]["u"], scores[1]["u"]
    agree = u_a is not None and u_b is not None and sign(u_a) == sign(u_b)
    return {
        "job_id": job["job_id"],
        "op_id": job["op_id"],
        "family": job["family"],
        "has_parent": True,
        "u1": scores[0]["u1"],
        "u1_status": scores[0]["u1_status"],
        "u_star": (-1.0 if u_a == u_b == -1.0 else 0.5 * (u_a + u_b)) if agree else None,
        "u_star_sessions": [u_a, u_b],
        "decidable": agree and scores[0]["u1"] is not None,
        "u_star_sessions_agree": agree,
        "shape_conditional": all(score["shape_conditional"] for score in scores),
        "parent_hash": job["parent_hash"],
        "child_hash": job["child_hash"],
    }


def summarize(run_dir: Path, jobs: list[dict]) -> dict:
    done = {path.stem: read_json(path) for path in (run_dir / "results").glob("*.json")}
    aa = [{**done[name], "family": name.split(".")[0][3:]} for name in done if name.startswith("aa-") and "status" in done[name]]
    deltas = family_deltas(aa)
    fallback = max(deltas.values(), default=0.0)
    rows, broken = [], []
    for job in jobs:
        pair = [done.get(f"{job['job_id']}.{session}") for session in SESSIONS]
        if any(result is None for result in pair):
            continue
        if any("status" not in result for result in pair):
            broken.append({"job_id": job["job_id"], "op_id": job["op_id"], "errors": [r.get("error") for r in pair]})
            continue
        if job["kind"] == "version":
            rows.append(classify_version(job, *pair))
        else:
            rows.append(classify_edit(job, *pair, deltas.get(job["family"], fallback)))
    metrics = summarize_metrics(rows)
    by_op = defaultdict(list)
    for row in rows:
        if row.get("first_pass_decidable"):
            by_op[row["op_id"]].append(bool(row["local_correct"]))
    metrics["local_correct_rate_op_equal"] = (
        sum(sum(values) / len(values) for values in by_op.values()) / len(by_op) if by_op else None
    )
    return {
        "created_utc": utc_now(),
        "run_dir": str(run_dir),
        "scope": "historical frozen 27B; diagnosis only, not part of the GO gate",
        "delta_by_family": deltas,
        "metrics": metrics,
        "verifier_disagrees_on_s0": sum(1 for row in rows if row.get("s0_rechecked") == FAIL),
        "rows": rows,
        "broken": broken,
        "card_hours": sum(float(result.get("wall_s") or 0) for result in done.values()) / 3600,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="for example npu:3")
    parser.add_argument("--limit", type=int, help="number of versions and edits; 10 for the smoke run")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    grant = authorization.require(SEGMENT, args.device)

    jobs = smoke_first(select_jobs(read_jsonl(EDIT / "q1/versions.jsonl"), read_jsonl(EDIT / "q1/edits.jsonl")))
    selected = jobs[: args.limit] if args.limit else jobs
    aa_ops = {}
    for job in jobs:
        aa_ops.setdefault(job["family"], job["op_id"])
    aa_jobs = [{"job_id": f"aa-{family}", "kind": "aa", "op_id": op, "family": family} for family, op in aa_ops.items()]

    run_dir = args.resume or V4_RUNS / f"q2_history_{utc_stamp()}"
    results = run_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    # Correctness verdicts come first: C1b is readable before any timing finishes.
    queue = [(job, session) for job in selected if job["kind"] == "version" for session in SESSIONS]
    queue += [(job, "A") for job in aa_jobs]
    queue += [(job, session) for job in selected if job["kind"] == "edit" for session in SESSIONS]
    spent = sum(float(read_json(path).get("wall_s") or 0) for path in results.glob("*.json"))
    print(f"{len(selected)} jobs, {len(queue)} processes, output {run_dir}", flush=True)
    for index, (job, session) in enumerate(queue, start=1):
        path = results / f"{job['job_id']}.{session}.json"
        if path.is_file():
            continue
        if spent / 3600 >= grant["max_card_hours"]:
            print(f"card-hour cap {grant['max_card_hours']} reached; stopping", flush=True)
            break
        started = time.perf_counter()
        result = launch_isolated(
            attach_points(job, args.device), backend_name="npu", work=run_dir / "work" / path.stem
        )
        result["wall_s"] = time.perf_counter() - started
        spent += result["wall_s"]
        write_json(path, result)
        child = (result.get("status") or {}).get("child") or {}
        failed = [shape for shape, value in child.items() if value in (FAIL, CRASH)]
        print(f"[{index}/{len(queue)}] {job['job_id']}.{session} {job['op_id']} {result['wall_s']:.0f}s "
              f"{result.get('error') or ('child fails: ' + ','.join(failed) if failed else 'child passes')}", flush=True)
    summary = summarize(run_dir, selected)
    write_json(run_dir / "summary.json", summary)
    write_json(EDIT / "q2/history_summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("metrics", "delta_by_family", "verifier_disagrees_on_s0", "card_hours")},
                     indent=2, ensure_ascii=False))
    print(f"broken jobs: {len(summary['broken'])}")


if __name__ == "__main__":
    main()
