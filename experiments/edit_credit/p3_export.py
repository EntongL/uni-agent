"""Export replayable, desensitized P3 tables from frozen pilots.

Does not retune STRUCTURE, does not change the historical P3 gate, and does not
write candidate source or hidden shape sizes into the repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.edit_credit.cudallm_followup import (
    OLD_PILOT,
    P1_EXTEND_PILOT,
    judge_jobs,
    load_results,
    stable_task_id,
)
from experiments.edit_credit.cudallm_pilot import judge
from experiments.edit_credit.io_util import read_json, read_jsonl, sha256_file, utc_now, write_json, write_jsonl
from experiments.edit_credit.shape_policy import analyze, task_features

EDIT = Path(__file__).resolve().parent
POINTS = ("s0", "s0_reseed", "half", "plus1", "minus1", "plus17")


def _point_status(result: dict | None) -> dict:
    child = ((result or {}).get("status") or {}).get("child") or {}
    return {point: child.get(point) for point in POINTS}


def export_rows(jobs: list[dict], results: dict[str, dict], rankings: dict[str, dict], cohort: str) -> list[dict]:
    rows = []
    for job in jobs:
        if job.get("arm") in {"control"} or str(job.get("arm", "")).endswith("seed2"):
            continue
        first = results.get(f"{job['job_id']}.A")
        second = results.get(f"{job['job_id']}.B")
        if first is None:
            judged = {"decidable": False, "breaks": None, "failed_points": [], "reason": "unmeasured", "status": {}}
        else:
            judged = judge(job, first, second)
        ranking = rankings.get(job["job_id"])
        if ranking is None and job.get("child_code"):
            ranking = task_features(job)["ranking"]
        rows.append({
            "job_id": job["job_id"],
            "anon_id": job["job_id"][-12:],
            "task_id": job.get("task_id") or stable_task_id(job.get("op_id") or ""),
            "cohort": cohort,
            "family": job.get("family"),
            "child_hash": job.get("child_hash"),
            "decidable": judged.get("decidable"),
            "breaks": judged.get("breaks"),
            "failed_points": judged.get("failed_points"),
            "reason": judged.get("reason"),
            "status": judged.get("status") or _point_status(first),
            "status_b": _point_status(second) if second else None,
            "point_times": (first or {}).get("point_times"),
            "ranking": ranking,
            "fallback": None if ranking is None else ranking.get("fallback"),
        })
    return rows


def load_rankings(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    payload = read_json(path)
    return {row["job_id"]: row["ranking"] for row in payload.get("tasks") or []}


def run(p2_pilot: Path | None, out_dir: Path) -> dict:
    old_jobs = read_jsonl(OLD_PILOT / "jobs.jsonl")
    old_summary = read_json(OLD_PILOT / "summary.json")
    old_rank = load_rankings(EDIT / "pilot" / "shape_policies_frozen.json")
    old_results = load_results(OLD_PILOT / "results")
    if old_results:
        dev_rows = export_rows(old_jobs, old_results, old_rank, "old120")
    else:
        dev_rows = []
        for row in old_summary.get("rows") or []:
            if row.get("arm") != "main":
                continue
            ranking = old_rank.get(row["job_id"])
            dev_rows.append({**{k: row.get(k) for k in ("job_id", "family", "decidable", "breaks", "failed_points", "reason", "status", "child_hash")}, "cohort": "old120", "ranking": ranking, "point_times": row.get("point_times")})

    extend_jobs = read_jsonl(P1_EXTEND_PILOT / "extension_jobs.jsonl")
    extend_results = load_results(P1_EXTEND_PILOT / "results")
    confirm_rankings = {}
    confirm_rows = export_rows(extend_jobs, extend_results, confirm_rankings, "p1_extend")
    # Rankings for confirmation were computed from static code at analysis time.
    for row, job in zip(confirm_rows, [job for job in extend_jobs if job.get("arm") == "extend"]):
        if row.get("ranking") is None and job.get("child_code"):
            row["ranking"] = task_features(job)["ranking"]
            row["fallback"] = row["ranking"].get("fallback")

    external_rows = []
    p2_rank = {}
    if p2_pilot and (p2_pilot / "jobs.jsonl").is_file():
        p2_jobs = read_jsonl(p2_pilot / "jobs.jsonl")
        p2_results = load_results(p2_pilot / "results")
        rank_path = p2_pilot / "p2_rankings_frozen.json"
        p2_rank = load_rankings(rank_path)
        external_rows = export_rows(p2_jobs, p2_results, p2_rank, "p2")
        summary = read_json(p2_pilot / "summary.json") if (p2_pilot / "summary.json").is_file() else {}
        strict_ids = {row["job_id"] for row in summary.get("rows") or [] if row.get("strict_nonoverlap")}
        if strict_ids:
            external_rows = [row for row in external_rows if row["job_id"] in strict_ids]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "p3_dev_replay_rows.jsonl", dev_rows)
    write_jsonl(out_dir / "p3_confirm_replay_rows.jsonl", confirm_rows)
    write_jsonl(out_dir / "p3_external_replay_rows.jsonl", external_rows)

    frozen = read_json(EDIT / "pilot" / "shape_policies_frozen.json")
    # Confirmation rankings are static and label-free, but were not stored in the
    # original frozen file. Mark STRUCTURE replay as not fully independently frozen.
    rankings_frozen = {
        "created_utc": utc_now(),
        "historical_frozen_sha256": sha256_file(EDIT / "pilot" / "shape_policies_frozen.json"),
        "historical_script_sha256_at_freeze": frozen.get("script_sha256"),
        "current_script_sha256": sha256_file(EDIT / "shape_policy.py"),
        "dev_rankings_in_original_freeze": True,
        "confirm_rankings_precomputed_before_p2": False,
        "p2_rankings_frozen_before_labels": bool(p2_rank),
        "structure_replay_note": "P1 confirmation STRUCTURE rankings were not stored in the original freeze; they are recomputed from static code only. Fixed-boundary and RANDOM can be recomputed from failed_points.",
    }
    analysis = analyze(dev_rows, confirm_rows, external_rows or None, frozen, out_dir / "shape_policy_replay_analysis.json")
    # Keep historical gate; do not rewrite original analysis file.
    external = {
        "created_utc": utc_now(),
        "historical_gate": "GO-BASELINE / HOLD-METHOD",
        "historical_gate_unchanged": True,
        "p2_external": analysis.get("external"),
        "confirmation_replay": analysis.get("confirmation"),
        "low_power_external": None if not analysis.get("external") else analysis["external"].get("low_power"),
        "structure_independent_replay": False,
        "note": rankings_frozen["structure_replay_note"],
    }
    write_json(EDIT / "pilot" / "shape_policy_external_r2.json", external)
    write_json(EDIT / "pilot" / "shape_policy_replay_audit_r2.json", {
        **rankings_frozen,
        "dev_rows": len(dev_rows),
        "confirm_rows": len(confirm_rows),
        "external_rows": len(external_rows),
        "sources": {
            "old_pilot": str(OLD_PILOT),
            "old_jobs_sha256": sha256_file(OLD_PILOT / "jobs.jsonl"),
            "extend_pilot": str(P1_EXTEND_PILOT),
            "extend_jobs_sha256": sha256_file(P1_EXTEND_PILOT / "extension_jobs.jsonl"),
            "p2_pilot": None if p2_pilot is None else str(p2_pilot),
        },
        "shared_tables": {
            "dev": str(out_dir / "p3_dev_replay_rows.jsonl"),
            "confirm": str(out_dir / "p3_confirm_replay_rows.jsonl"),
            "external": str(out_dir / "p3_external_replay_rows.jsonl"),
            "dev_sha256": sha256_file(out_dir / "p3_dev_replay_rows.jsonl"),
            "confirm_sha256": sha256_file(out_dir / "p3_confirm_replay_rows.jsonl"),
            "external_sha256": sha256_file(out_dir / "p3_external_replay_rows.jsonl"),
        },
        "historical_analysis_sha256": sha256_file(EDIT / "pilot" / "shape_policy_analysis.json"),
    })
    return {"external": external, "audit": rankings_frozen, "n_confirm": len(confirm_rows), "n_external": len(external_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p2-pilot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = run(args.p2_pilot, args.out)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
