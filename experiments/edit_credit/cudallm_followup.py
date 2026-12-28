"""P1 extension, P2 independent review, and shared follow-up measurement.

The original 120-task pilot stays frozen and read-only. New work writes a
separate directory under ``/mnt/model/lientong/v4_runs/``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from experiments.edit_credit import cudallm_pilot as pilot
from experiments.edit_credit.classify_cudallm_steps import TASK_OP_RE, TRAIN_PARQUET, VAL_PARQUET, load_ids
from experiments.edit_credit.cudallm_points import POINTS, SHAPE_POINTS
from experiments.edit_credit.io_util import read_json, read_jsonl, sha256_file, sha256_text, utc_now, utc_stamp, write_json, write_jsonl
from experiments.edit_credit.q3_source_check import wilson_interval
from experiments.edit_credit.reconstruct_versions import TOKENIZER_DIR, TokenizerHolder
from experiments.edit_credit.shape_policy import freeze_policies

EDIT = Path(__file__).resolve().parent
V4_RUNS = Path("/mnt/model/lientong/v4_runs")
OLD_PILOT = V4_RUNS / "cudallm_pilot_qwen38-27b-cudallm-formal-h2_step10"
P1_EXTEND_PILOT = V4_RUNS / "cudallm_pilot_formal_h2_extend300_20261225T095224Z_079f1d82"
SOW_RUN = Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225")
SOW_RUN_NAME = "qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225"
OLD_JOBS_SHA256 = "039353bcafa6fa0df34138d05294753b37d7bb53b38cfe823bef7ebca01baefd"
EXTEND_JOBS_SHA256 = "5d2225f5dc66247bd3aadf0cfb0897acdc8a32e48825e97943cc3d97f536d037"
HISTORICAL_P2_SUMMARY = EDIT / "pilot" / "sow_onpolicy_independent_summary.json"
QUOTA_300 = {"elementwise": 113, "softmax": 40, "norm": 40, "reduce": 40, "gemm": 40, "loss": 27}
SUPPLEMENT_STEPS = (9, 11, 8, 12, 7, 13, 6, 14, 5, 15, 4, 3, 2, 1)
OLD_CARD_HOURS = 1.0091245157588855
TOTAL_CARD_HOURS = 8.0
P1_NEW_HOURS = 4.0
P2_NEW_HOURS = 2.0
SEED_OFFSET = 100003
PASS10_MOD = 10
GATE = {"go": 0.10, "hold": 0.05, "min_decidable": 225, "target": 300}


def tokenizer_holder():
    return lru_cache(lambda: TokenizerHolder(TOKENIZER_DIR))


def stable_task_id(op_id: str) -> str:
    """Keep unknown_* distinct; collapse dataset row-id aliases otherwise."""
    text = op_id or ""
    name = text.split("/")[-1]
    bare = pilot.bare_name(text)
    if not bare or bare.lower().startswith("unknown"):
        return text
    prefix = text[: -len(name)] if name and text.endswith(name) else ""
    return f"{prefix}{bare}"


def load_split_sets() -> tuple[set[str], set[str]]:
    return load_ids(TRAIN_PARQUET), load_ids(VAL_PARQUET)


def session_op_id(run_dir: Path, session_name: str | None, step: int | None) -> str | None:
    if not session_name or step is None:
        return None
    session = run_dir / "agents" / f"step_{step}" / session_name
    logs = ""
    for name in ("task.log", "framework.log"):
        path = session / name
        if path.is_file():
            logs += path.read_text(encoding="utf-8", errors="replace") + "\n"
    match = TASK_OP_RE.search(logs)
    return match.group(1) if match else None


def classify_source(op_id: str | None, train_ids: set[str], val_ids: set[str]) -> dict:
    if not op_id:
        return {"source": "unknown", "basis": "no_session_op_id", "confidence": "low"}
    key = op_id.removeprefix("cudallm/").removeprefix("cudallm-sow/")
    if op_id in val_ids or key in val_ids:
        return {"source": "validation", "basis": "validation_parquet", "confidence": "high"}
    if op_id in train_ids or key in train_ids:
        return {"source": "train", "basis": "train_parquet", "confidence": "high"}
    return {"source": "unknown", "basis": "not_in_train_or_val_parquet", "confidence": "medium"}


def attach_source(row: dict, run_dir: Path, train_ids: set[str], val_ids: set[str]) -> dict:
    logged = session_op_id(run_dir, row.get("session"), row.get("step"))
    label = classify_source(logged or row.get("op_id"), train_ids, val_ids)
    if not logged:
        label = {**label, "basis": label["basis"] + "+op_id_fallback", "confidence": "low"}
    return {**row, "logged_op_id": logged, **label}


def verify_old_pilot(old: Path, expect_main: int | None = 120) -> dict:
    frozen = read_json(old / "frozen.json")
    jobs_hash = sha256_file(old / "jobs.jsonl")
    if jobs_hash != frozen["jobs_sha256"]:
        raise SystemExit("old jobs.jsonl no longer matches frozen hash")
    jobs = read_jsonl(old / "jobs.jsonl")
    main = [job for job in jobs if job["arm"] == "main"]
    controls = [job for job in jobs if job["arm"] == "control"]
    if expect_main is not None and len(main) != expect_main:
        raise SystemExit(f"old pilot expected {expect_main} main jobs, got {len(main)}")
    if expect_main == 120 and len(controls) != 5:
        raise SystemExit(f"old pilot expected 5 controls, got {len(controls)}")
    summary_path = old / "summary.json"
    repo_summary = EDIT / "pilot" / "summary.json"
    if expect_main == 120 and repo_summary.is_file() and sha256_file(summary_path) != sha256_file(repo_summary):
        raise SystemExit("repo pilot/summary.json differs from the frozen run summary")
    summary = read_json(summary_path)
    if expect_main == 120 and (summary.get("measured") != 120 or summary.get("decidable") != 114 or summary.get("breaks") != 10):
        raise SystemExit("old summary counts drifted")
    for job in main:
        if sha256_file(Path(job["child_code"])) != job["child_hash"]:
            raise SystemExit(f"candidate hash mismatch: {job['job_id']}")
        if not Path(job["reference_path"]).is_file():
            raise SystemExit(f"missing reference: {job['job_id']}")
    return {"frozen": frozen, "jobs": jobs, "summary": summary, "main": main}


def original_ids(main_jobs: list[dict]) -> tuple[set[str], set[str]]:
    ops = {job["op_id"] for job in main_jobs}
    stable = {stable_task_id(job["op_id"]) for job in main_jobs}
    return ops, stable


def exclude_selected(order: dict[str, list[dict]], blocked_ops: set[str], blocked_stable: set[str]) -> dict[str, list[dict]]:
    kept = {}
    for family, rows in order.items():
        kept[family] = [
            row for row in rows
            if row["op_id"] not in blocked_ops and stable_task_id(row["op_id"]) not in blocked_stable
        ]
    return kept


def dedup_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Collapse dataset-id aliases only when the reference hash also matches.

    Sessions of the same op_id are kept so ``sampling_order`` can still draw one
    random final submission. ``unknown_*`` names stay distinct.
    """
    groups: dict[tuple[str, str | None], list[dict]] = defaultdict(list)
    kept, dropped = [], []
    for row in rows:
        alias = stable_task_id(row["op_id"])
        if alias == row["op_id"]:
            kept.append(row)
        else:
            groups[(alias, row.get("reference_hash"))].append(row)
    for group in groups.values():
        chosen = sorted({row["op_id"] for row in group})[0]
        for row in group:
            (kept if row["op_id"] == chosen else dropped).append(row)
    return kept, dropped


def remaining_quota(accepted: list[dict], target: dict[str, int]) -> dict[str, int]:
    have = Counter(row["family"] for row in accepted)
    return {family: max(0, target[family] - have[family]) for family in target}


def family_weights(order: dict[str, list[dict]], examined: list[dict]) -> dict[str, float]:
    checked = Counter(row["family"] for row in examined)
    usable = Counter(row["family"] for row in examined if row["ok"])
    weights = {}
    for family, rows in order.items():
        if checked[family]:
            weights[family] = len(rows) * usable[family] / checked[family]
    return weights


def copy_contract(old: Path, new: Path, reference_hash: str) -> dict | None:
    source = old / "contracts" / f"{reference_hash}.json"
    target = new / "contracts" / f"{reference_hash}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file() and not target.is_file():
        shutil.copyfile(source, target)
    return read_json(target) if target.is_file() else None


def prepare_extension(old: Path, pilot_dir: Path, target_total: int = 300, run_dir: Path | None = None) -> dict:
    if (pilot_dir / "extension_manifest.json").exists():
        manifest = read_json(pilot_dir / "extension_manifest.json")
        if sha256_file(pilot_dir / "extension_jobs.jsonl") != manifest["jobs_sha256"]:
            raise SystemExit("extension_jobs.jsonl changed after freeze")
        return manifest
    if (pilot_dir / "frozen.json").exists():
        raise SystemExit(f"{pilot_dir} already frozen")
    planned = read_json(old / "summary.json").get("planned") if (old / "summary.json").exists() else None
    verified = verify_old_pilot(old, expect_main=120 if planned == 120 else None)
    run_dir = Path(run_dir or verified["frozen"]["run_dir"])
    train_ids, val_ids = load_split_sets()
    tokenizer = tokenizer_holder()
    rows, dropped = pilot.collect(run_dir, {10}, tokenizer)
    kept, overlap = pilot.drop_eval_overlap(rows)
    kept, alias_dropped = dedup_rows(kept)
    labeled = [attach_source(row, run_dir, train_ids, val_ids) for row in kept]
    order = pilot.sampling_order(labeled)
    blocked_ops, blocked_stable = original_ids(verified["main"])
    remaining_order = exclude_selected(order, blocked_ops, blocked_stable)
    original_family = Counter(job["family"] for job in verified["main"])
    need = remaining_quota([{"family": job["family"]} for job in verified["main"]], QUOTA_300)

    def contract_of(row: dict) -> dict:
        cached = copy_contract(old, pilot_dir, row["reference_hash"])
        if cached is not None:
            return cached
        return pilot.make_contract(Path(row["reference"]), pilot_dir / "contracts" / f"{row['reference_hash']}.json")

    accepted, examined = pilot.fill_quota(remaining_order, need, contract_of)
    shortage = target_total - (len(verified["main"]) + len(accepted))
    supplements = []
    supplement_log = []
    if shortage > 0:
        selected_ops = blocked_ops | {row["op_id"] for row in accepted}
        selected_stable = blocked_stable | {stable_task_id(row["op_id"]) for row in accepted}
        for step in SUPPLEMENT_STEPS:
            if shortage <= 0:
                break
            extra_rows, extra_dropped = pilot.collect(run_dir, {step}, tokenizer)
            extra_kept, extra_overlap = pilot.drop_eval_overlap(extra_rows)
            extra_kept, extra_alias = dedup_rows(extra_kept)
            extra_labeled = [attach_source(row, run_dir, train_ids, val_ids) for row in extra_kept]
            extra_order = exclude_selected(pilot.sampling_order(extra_labeled), selected_ops, selected_stable)
            extra_need = remaining_quota(
                [{"family": job["family"]} for job in verified["main"]] + accepted + supplements,
                QUOTA_300,
            )
            extra_accepted, extra_examined = pilot.fill_quota(extra_order, extra_need, contract_of)
            for row in extra_accepted:
                row["source_step"] = step
                row["arm"] = "supplement"
            supplements.extend(extra_accepted)
            selected_ops.update(row["op_id"] for row in extra_accepted)
            selected_stable.update(stable_task_id(row["op_id"]) for row in extra_accepted)
            shortage = target_total - (len(verified["main"]) + len(accepted) + len(supplements))
            supplement_log.append({
                "step": step,
                "dropped_sessions": dict(extra_dropped),
                "eval_overlap_removed": extra_overlap,
                "alias_dropped": [row["op_id"] for row in extra_alias],
                "accepted": len(extra_accepted),
                "examined": extra_examined,
            })

    jobs = []
    for row in accepted:
        job = pilot.make_job(row, row["contract"], pilot_dir, "extend")
        job.update({key: row.get(key) for key in ("source", "basis", "confidence", "logged_op_id", "session")})
        job["task_id"] = stable_task_id(row["op_id"])
        jobs.append(job)
    for row in supplements:
        job = pilot.make_job(row, row["contract"], pilot_dir, "supplement")
        job.update({key: row.get(key) for key in ("source", "basis", "confidence", "logged_op_id", "session")})
        job["task_id"] = stable_task_id(row["op_id"])
        jobs.append(job)
    jobs = pilot.control_jobs(pilot_dir) + jobs
    write_jsonl(pilot_dir / "extension_jobs.jsonl", jobs)
    write_jsonl(pilot_dir / "jobs.jsonl", jobs)
    original_labels = []
    jobs_by_op = {job["op_id"]: job for job in verified["main"]}
    collected = {row["op_id"]: row for row in labeled}
    for job in verified["main"]:
        meta = collected.get(job["op_id"]) or {}
        original_labels.append({
            "job_id": job["job_id"],
            "op_id": job["op_id"],
            "source": meta.get("source", "unknown"),
            "basis": meta.get("basis", "not_recollected"),
            "confidence": meta.get("confidence", "low"),
        })
    combined_examined = list(verified["frozen"].get("examined") or []) + list(examined)
    weights = family_weights(order, combined_examined)
    # Keep original family weights as a sensitivity column; freeze new-frame weights before measurement.
    manifest = {
        "created_utc": utc_now(),
        "kind": "formal_h2_extend300",
        "old_pilot": str(old),
        "old_jobs_sha256": verified["frozen"]["jobs_sha256"],
        "old_summary_sha256": sha256_file(old / "summary.json"),
        "run_dir": str(run_dir),
        "seed": pilot.SEED,
        "target_total": target_total,
        "quota_300": QUOTA_300,
        "original_n": len(verified["main"]),
        "original_family": dict(original_family),
        "need": need,
        "extend_n": len(accepted),
        "supplement_n": len(supplements),
        "step10_total": len(verified["main"]) + len(accepted),
        "shortage_after_step10": max(0, target_total - (len(verified["main"]) + len(accepted))),
        "dropped_sessions": dict(dropped),
        "eval_overlap_removed": overlap,
        "alias_dropped": [row["op_id"] for row in alias_dropped],
        "frame_ops": {family: len(rows) for family, rows in order.items()},
        "remaining_frame_ops": {family: len(rows) for family, rows in remaining_order.items()},
        "examined": examined,
        "rejected": dict(Counter(row["reason"] for row in examined if not row["ok"])),
        "weights_original": verified["frozen"]["weights"],
        "weights_step10": weights,
        "source_counts_extend": dict(Counter(job.get("source", "unknown") for job in jobs if job["arm"] == "extend")),
        "source_counts_original": dict(Counter(row["source"] for row in original_labels)),
        "original_labels": original_labels,
        "supplement_log": supplement_log,
        "thresholds": GATE,
        "old_card_hours": OLD_CARD_HOURS,
        "budget_hours_total": TOTAL_CARD_HOURS,
        "budget_hours_p1_new": P1_NEW_HOURS,
        "jobs_sha256": sha256_file(pilot_dir / "extension_jobs.jsonl"),
        "sampling_code_sha256": sha256_file(Path(__file__)),
        "pilot_code_sha256": sha256_file(Path(pilot.__file__)),
        "arms": dict(Counter(job["arm"] for job in jobs)),
        "jobs_by_op_original": sorted(jobs_by_op),
    }
    write_json(pilot_dir / "extension_manifest.json", manifest)
    write_json(pilot_dir / "frozen.json", {
        "created_utc": manifest["created_utc"],
        "run_dir": str(run_dir),
        "steps": [10],
        "compare_steps": [],
        "seed": pilot.SEED,
        "quota": QUOTA_300,
        "thresholds": {"option_b": 0.10, "option_c": 0.05},
        "min_decidable": GATE["min_decidable"],
        "weights": weights or verified["frozen"]["weights"],
        "jobs_sha256": manifest["jobs_sha256"],
        "arms": manifest["arms"],
        "extension": True,
    })
    return manifest


def validate_explicit_run(run_dir: Path, expected_name: str | None = SOW_RUN_NAME, steps: set[int] | None = None) -> Path:
    """Accept only an explicit, complete run directory. Never fall back to another run."""
    path = Path(run_dir)
    if not path.is_dir():
        raise SystemExit(f"explicit run directory is missing: {path}")
    if expected_name and path.name != expected_name:
        raise SystemExit(f"explicit run name {path.name} does not match {expected_name}")
    if not (path / "agents").is_dir() or not (path / "episodes").is_dir():
        raise SystemExit(f"explicit run is missing agents/ or episodes/: {path}")
    needed = steps or {2, 3, 4, 5, 6, 7}
    missing = [step for step in sorted(needed) if not (path / "agents" / f"step_{step}").is_dir()]
    if missing:
        raise SystemExit(f"explicit run is missing steps {missing}: {path}")
    return path


def load_p1_exclusion() -> dict:
    old_hash = sha256_file(OLD_PILOT / "jobs.jsonl")
    extend_hash = sha256_file(P1_EXTEND_PILOT / "extension_jobs.jsonl")
    if old_hash != OLD_JOBS_SHA256:
        raise SystemExit("old 120 jobs.jsonl hash drifted")
    if extend_hash != EXTEND_JOBS_SHA256:
        raise SystemExit("P1 extension jobs hash drifted")
    old_jobs = [job for job in read_jsonl(OLD_PILOT / "jobs.jsonl") if job.get("arm") == "main"]
    extend_jobs = [job for job in read_jsonl(P1_EXTEND_PILOT / "extension_jobs.jsonl") if job.get("arm") == "extend"]
    if len(old_jobs) != 120 or len(extend_jobs) != 180:
        raise SystemExit(f"P1 exclusion expected 120+180 main jobs, got {len(old_jobs)}+{len(extend_jobs)}")
    return {
        "old_jobs": old_jobs,
        "extend_jobs": extend_jobs,
        "old_jobs_sha256": old_hash,
        "extend_jobs_sha256": extend_hash,
        "old_stable": {stable_task_id(job["op_id"]) for job in old_jobs},
        "extend_stable": {stable_task_id(job["op_id"]) for job in extend_jobs},
        "old_refs": {job.get("reference_hash") or sha256_file(Path(job["reference_path"])) for job in old_jobs if job.get("reference_path") or job.get("reference_hash")},
        "extend_refs": {job.get("reference_hash") or sha256_file(Path(job["reference_path"])) for job in extend_jobs if job.get("reference_path") or job.get("reference_hash")},
        "old_ops": {job["op_id"] for job in old_jobs},
        "extend_ops": {job["op_id"] for job in extend_jobs},
    }


def job_reference_hash(job: dict) -> str | None:
    if job.get("reference_hash"):
        return job["reference_hash"]
    path = job.get("reference_path")
    return sha256_file(Path(path)) if path and Path(path).is_file() else None


def classify_p1_overlap(job: dict, exclusion: dict) -> dict:
    stable = job.get("task_id") or stable_task_id(job.get("op_id") or "")
    ref = job_reference_hash(job)
    old_hit = stable in exclusion["old_stable"] or job.get("op_id") in exclusion["old_ops"] or (ref in exclusion["old_refs"] if ref else False)
    extend_hit = stable in exclusion["extend_stable"] or job.get("op_id") in exclusion["extend_ops"] or (ref in exclusion["extend_refs"] if ref else False)
    return {
        "task_id": stable,
        "reference_hash": ref,
        "overlap_old120": bool(old_hit),
        "overlap_extend180": bool(extend_hit),
        "overlap_any300": bool(old_hit or extend_hit),
        "strict_nonoverlap": not (old_hit or extend_hit),
    }


def subset_weights(rows: list[dict]) -> dict[str, float]:
    counts = Counter(row["family"] for row in rows)
    return {family: float(count) for family, count in counts.items()}


def prepare_all_eligible(run_dir: Path, steps: set[int], pilot_dir: Path) -> dict:
    if (pilot_dir / "frozen.json").exists():
        frozen = read_json(pilot_dir / "frozen.json")
        if sha256_file(pilot_dir / "jobs.jsonl") != frozen["jobs_sha256"]:
            raise SystemExit("jobs.jsonl changed after freeze")
        if frozen.get("run_dir") and Path(frozen["run_dir"]).resolve() != Path(run_dir).resolve():
            raise SystemExit("frozen run_dir does not match the explicit restore path")
        freeze_p2_rankings(read_jsonl(pilot_dir / "jobs.jsonl"), pilot_dir)
        return frozen
    train_ids, val_ids = load_split_sets()
    tokenizer = tokenizer_holder()
    rows, dropped = pilot.collect(run_dir, steps, tokenizer)
    kept, overlap = pilot.drop_eval_overlap(rows)
    kept, alias_dropped = dedup_rows(kept)
    labeled = [attach_source(row, run_dir, train_ids, val_ids) for row in kept]
    order = pilot.sampling_order(labeled)
    examined, accepted = [], []

    def contract_of(row: dict) -> dict:
        return pilot.make_contract(Path(row["reference"]), pilot_dir / "contracts" / f"{row['reference_hash']}.json")

    flat = [row for family in sorted(order) for row in order[family]]
    for row in flat:
        contract = contract_of(row)
        examined.append({"op_id": row["op_id"], "family": row["family"], "ok": contract["ok"], "reason": contract.get("reason")})
        if contract["ok"]:
            accepted.append({**row, "contract": contract})
    jobs = []
    for row in accepted:
        job = pilot.make_job(row, row["contract"], pilot_dir, "main")
        job.update({key: row.get(key) for key in ("source", "basis", "confidence", "logged_op_id", "session")})
        job["task_id"] = stable_task_id(row["op_id"])
        jobs.append(job)
    jobs = pilot.control_jobs(pilot_dir) + jobs
    write_jsonl(pilot_dir / "jobs.jsonl", jobs)
    frozen = {
        "created_utc": utc_now(),
        "kind": "all_eligible",
        "run_dir": str(run_dir),
        "steps": sorted(steps),
        "seed": pilot.SEED,
        "dropped_sessions": dict(dropped),
        "eval_overlap_removed": overlap,
        "alias_dropped": [row["op_id"] for row in alias_dropped],
        "frame_ops": {family: len(items) for family, items in order.items()},
        "examined": examined,
        "rejected": dict(Counter(row["reason"] for row in examined if not row["ok"])),
        "weights": family_weights(order, examined),
        "source_counts": dict(Counter(row.get("source", "unknown") for row in accepted)),
        "jobs_sha256": sha256_file(pilot_dir / "jobs.jsonl"),
        "arms": dict(Counter(job["arm"] for job in jobs)),
        "min_decidable": 90,
        "n_eligible": len(accepted),
        "planned_main": len(accepted),
    }
    write_json(pilot_dir / "frozen.json", frozen)
    freeze_p2_rankings(jobs, pilot_dir)
    return frozen


def freeze_p2_rankings(jobs: list[dict], pilot_dir: Path) -> dict:
    out = pilot_dir / "p2_rankings_frozen.json"
    if out.is_file():
        return read_json(out)
    payload = freeze_policies(jobs, out, extra={
        "note": "P2 static rankings frozen after jobs freeze and before any P2 labels.",
        "labels_used": False,
    })
    repo_out = EDIT / "pilot" / "p2_rankings_frozen_20261228.json"
    light = {key: payload[key] for key in payload if key != "tasks"}
    light["n_tasks"] = len(payload.get("tasks") or [])
    light["pilot_rankings"] = str(out)
    light["pilot_rankings_sha256"] = sha256_file(out)
    write_json(repo_out, light)
    return payload


def spent_hours(results: dict[str, dict]) -> float:
    return sum(float(row.get("wall_s") or 0) for row in results.values()) / 3600


def budget_allows(results: dict[str, dict], max_hours: float) -> bool:
    spent = spent_hours(results)
    if spent >= max_hours:
        return False
    walls = [float(row.get("wall_s") or 0) for row in results.values() if row.get("wall_s")]
    if not walls:
        return True
    remaining_s = (max_hours - spent) * 3600
    return remaining_s >= max(walls[-1], 1.0)


def load_results(directory: Path) -> dict[str, dict]:
    if not directory.is_dir():
        return {}
    return {path.name[: -len(".json")]: read_json(path) for path in directory.glob("*.json")}


def reseed_job(job: dict, pilot_dir: Path) -> dict:
    points = []
    for point in job["points"]:
        cloned = dict(point)
        cloned["seed"] = int(point["seed"]) + SEED_OFFSET
        points.append(cloned)
    return {**job, "job_id": f"{job['job_id']}-seed2", "points": points, "arm": f"{job['arm']}-seed2"}


def extra_seed_needed(job: dict, judged: dict) -> bool:
    if judged.get("breaks"):
        return True
    if judged.get("decidable") and not judged.get("breaks"):
        return int(sha256_text(job["job_id"])[:8], 16) % PASS10_MOD == 0
    return False


def measure_jobs(
    jobs: list[dict],
    pilot_dir: Path,
    device: str,
    max_hours: float,
    backend: str = "npu",
    arms: tuple[str, ...] = ("extend", "supplement", "main"),
) -> dict[str, dict]:
    results_dir = pilot_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)

    def once(job: dict, session: str, mode: str | None = None, enforce_cap: bool = True) -> dict | None:
        key = f"{job['job_id']}.{session}"
        if key not in results:
            if enforce_cap and not budget_allows(results, max_hours):
                return None
            if sha256_file(Path(job["child_code"])) != job["child_hash"]:
                raise SystemExit(f"{job['child_code']} no longer matches its recorded hash")
            results[key] = pilot.measure(job, session, device, pilot_dir, backend=backend, mode=mode)
            write_json(results_dir / f"{key}.json", results[key])
            child = (results[key].get("status") or {}).get("child") or {}
            bad = [point for point in POINTS if child.get(point) in pilot.FAILS]
            print(
                f"{key} {job['op_id']} {results[key]['wall_s']:.0f}s "
                f"{results[key].get('error') or ('fails: ' + ','.join(bad) if bad else 'passes')}",
                flush=True,
            )
        return results[key]

    for job in [job for job in jobs if job["arm"] == "control"]:
        result = once(job, "A", enforce_cap=False)
        if result is None or not pilot.control_ok(job, result):
            raise SystemExit(f"{job['job_id']} did not behave as known ({job['expected']}); fix the harness first")
    for arm in arms:
        for job in [job for job in jobs if job["arm"] == arm]:
            first = once(job, "A")
            if first is None or (
                pilot.needs_retest(job, first) and "status" in first and once(job, "B", first["module_mode"]) is None
            ):
                print(f"card-hour cap {max_hours} reached; stopping", flush=True)
                return results
    return results


def judge_jobs(jobs: list[dict], results: dict[str, dict], arms: tuple[str, ...], include_unmeasured: bool = False) -> list[dict]:
    rows = []
    for job in jobs:
        if job["arm"] not in arms:
            continue
        if f"{job['job_id']}.A" not in results:
            if include_unmeasured:
                rows.append({
                    "job_id": job["job_id"],
                    "arm": job["arm"],
                    "step": job.get("step"),
                    "op_id": job.get("op_id"),
                    "family": job.get("family"),
                    "child_hash": job.get("child_hash"),
                    "source": job.get("source"),
                    "task_id": job.get("task_id") or stable_task_id(job.get("op_id") or ""),
                    "session": job.get("session"),
                    "decidable": False,
                    "breaks": None,
                    "failed_points": [],
                    "reason": "unmeasured",
                    "measured": False,
                })
            continue
        row = pilot.judge(job, results[f"{job['job_id']}.A"], results.get(f"{job['job_id']}.B"))
        row.update({key: job.get(key) for key in ("source", "basis", "confidence", "task_id", "session")})
        row["measured"] = True
        row["task_id"] = row.get("task_id") or stable_task_id(job.get("op_id") or "")
        times = (results[f"{job['job_id']}.A"] or {}).get("point_times")
        if times:
            row["point_times"] = times
        rows.append(row)
    return rows


def rate_block(rows: list[dict], weights: dict[str, float], seed: int = pilot.SEED, planned: int | None = None) -> dict:
    measured_rows = [row for row in rows if row.get("reason") != "unmeasured" and row.get("measured", True)]
    decided = [row for row in measured_rows if row.get("decidable")]
    broken = [row for row in decided if row.get("breaks")]
    pending = [row for row in measured_rows if row.get("reason") == "retest_pending"]
    groups = defaultdict(list)
    for row in decided:
        groups[row["family"]].append(int(row["breaks"]))
    planned_n = planned if planned is not None else len(rows)
    payload = {
        "planned": planned_n,
        "measured": len(measured_rows),
        "unmeasured": max(planned_n - len(measured_rows), 0),
        "decidable": len(decided),
        "breaks": len(broken),
        "undecidable": len(measured_rows) - len(decided),
        "retest_pending": len(pending),
        "undecidable_reasons": dict(Counter(row.get("reason") for row in measured_rows if not row.get("decidable"))),
        "unweighted_fail_over_measured": (len(broken) / len(measured_rows)) if measured_rows else None,
        "unweighted_fail_plus_undecidable_over_measured": ((len(broken) + len(measured_rows) - len(decided)) / len(measured_rows)) if measured_rows else None,
    }
    if not decided:
        return payload
    usable_weights = {family: weights[family] for family in groups if family in weights} or {family: 1.0 for family in groups}
    rate = pilot.weighted_rate(groups, usable_weights)
    rng = random.Random(seed)
    draws = sorted(
        pilot.weighted_rate({family: rng.choices(values, k=len(values)) for family, values in groups.items()}, usable_weights)
        for _ in range(5000)
    )
    payload.update(
        weighted_rate=rate,
        weighted_ci95=[draws[125], draws[4874]],
        raw_rate=len(broken) / len(decided),
        raw_ci95=list(wilson_interval(len(broken), len(decided))),
        by_family={family: {"n": len(values), "breaks": sum(values)} for family, values in sorted(groups.items())},
        by_source={
            source: {
                "n": sum(1 for row in decided if row.get("source") == source),
                "breaks": sum(1 for row in broken if row.get("source") == source),
            }
            for source in ("train", "validation", "unknown")
        },
        caught_by_single_point={point: sum(point in (row.get("failed_points") or []) for row in broken) for point in SHAPE_POINTS},
    )
    return payload


def decide_shape(block: dict, complete: bool) -> str:
    if not complete or block.get("decidable", 0) < GATE["min_decidable"] or block.get("planned", 0) < GATE["target"]:
        return "HOLD-DATA"
    rate = block.get("weighted_rate")
    if rate is None:
        return "HOLD-DATA"
    if rate >= GATE["go"]:
        return "GO-SHAPE"
    if rate >= GATE["hold"]:
        return "HOLD-SHAPE"
    return "STOP-SHAPE"


def summarize_extension(pilot_dir: Path, old: Path) -> dict:
    manifest = read_json(pilot_dir / "extension_manifest.json")
    jobs = read_jsonl(pilot_dir / "extension_jobs.jsonl")
    new_results = load_results(pilot_dir / "results")
    planned = read_json(old / "summary.json").get("planned") if (old / "summary.json").exists() else None
    old_verified = verify_old_pilot(old, expect_main=120 if planned == 120 else None)
    old_rows = [row for row in old_verified["summary"]["rows"] if row.get("arm") == "main"]
    labels = {row["job_id"]: row for row in manifest.get("original_labels") or []}
    for row in old_rows:
        meta = labels.get(row["job_id"]) or {}
        row["source"] = meta.get("source", "unknown")
        row["cohort"] = "old120"
    extend_rows = judge_jobs(jobs, new_results, ("extend",))
    for row in extend_rows:
        row["cohort"] = "step10_extend"
    supplement_rows = judge_jobs(jobs, new_results, ("supplement",))
    for row in supplement_rows:
        row["cohort"] = "cross_step"
    step10 = old_rows + extend_rows
    planned_step10 = 120 + manifest["extend_n"]
    complete = len(extend_rows) == manifest["extend_n"] and not any(row.get("reason") == "retest_pending" for row in extend_rows)
    weights = manifest.get("weights_step10") or manifest["weights_original"]
    summary = {
        "created_utc": utc_now(),
        "scope": "cross-shape transfer diagnosis; prompts did not ask for dynamic shapes",
        "old_pilot": str(old),
        "new_pilot": str(pilot_dir),
        "hashes": {
            "old_jobs": manifest["old_jobs_sha256"],
            "old_summary": manifest["old_summary_sha256"],
            "extension_jobs": manifest["jobs_sha256"],
        },
        "card_hours_old": OLD_CARD_HOURS,
        "card_hours_new": spent_hours(new_results),
        "card_hours_total": OLD_CARD_HOURS + spent_hours(new_results),
        "old120": rate_block(old_rows, manifest["weights_original"]),
        "extend": rate_block(extend_rows, weights),
        "step10": rate_block(step10, weights),
        "supplement": rate_block(supplement_rows, weights) if supplement_rows else None,
        "source_counts": {
            "old120": manifest.get("source_counts_original"),
            "extend": manifest.get("source_counts_extend"),
        },
        "complete_step10": complete and len(step10) == planned_step10,
        "manifest": {key: manifest[key] for key in manifest if key not in {"examined", "original_labels", "jobs_by_op_original", "supplement_log"}},
    }
    summary["step10"]["planned"] = planned_step10
    summary["gate"] = decide_shape(summary["step10"], summary["complete_step10"])
    summary["rows"] = [{k: row.get(k) for k in (
        "job_id", "arm", "cohort", "step", "family", "source", "decidable", "breaks", "failed_points", "reason", "child_hash"
    )} for row in step10 + supplement_rows]
    write_json(pilot_dir / "summary.json", summary)
    light = {key: value for key, value in summary.items() if key != "rows"}
    write_json(EDIT / "pilot" / "formal_h2_extend300_summary.json", light)
    write_jsonl(EDIT / "pilot" / "formal_h2_extend300_rows.jsonl", summary["rows"])
    return summary


def overlap_against(jobs: list[dict], others: list[dict]) -> dict:
    left = {stable_task_id(job["op_id"]) for job in jobs if job.get("arm") != "control"}
    right = {stable_task_id(job["op_id"]) for job in others if job.get("arm") != "control"}
    return {"n_left": len(left), "n_right": len(right), "n_overlap": len(left & right), "overlap_ids": sorted(left & right)}


def interpret_p2(all_block: dict, strict_block: dict, complete: bool) -> str:
    if not complete:
        return "P2-PARTIAL"
    decidable = all_block.get("decidable") or 0
    rate = all_block.get("weighted_rate")
    ci = all_block.get("weighted_ci95") or [None, None]
    strict_breaks = strict_block.get("breaks") or 0
    if rate is None:
        return "P2-BLOCKED"
    if decidable >= 90 and ci[1] is not None and ci[1] < 0.05:
        return "P2-WEAKENED"
    if rate >= 0.05 and strict_breaks > 0:
        return "P2-SUPPORTIVE"
    if rate < 0.05:
        return "P2-INCONCLUSIVE"
    return "P2-INCONCLUSIVE"


def summarize_independent(pilot_dir: Path, formal_jobs: list[dict] | None = None) -> dict:
    frozen = read_json(pilot_dir / "frozen.json")
    jobs = read_jsonl(pilot_dir / "jobs.jsonl")
    results = load_results(pilot_dir / "results")
    planned_jobs = [job for job in jobs if job.get("arm") == "main"]
    rows = judge_jobs(jobs, results, ("main",), include_unmeasured=True)
    exclusion = None
    try:
        exclusion = load_p1_exclusion()
    except SystemExit:
        exclusion = None
    if exclusion is None and formal_jobs:
        exclusion = {
            "old_jobs": formal_jobs,
            "extend_jobs": [],
            "old_stable": {stable_task_id(job["op_id"]) for job in formal_jobs},
            "extend_stable": set(),
            "old_refs": {job_reference_hash(job) for job in formal_jobs if job_reference_hash(job)},
            "extend_refs": set(),
            "old_ops": {job["op_id"] for job in formal_jobs},
            "extend_ops": set(),
            "old_jobs_sha256": None,
            "extend_jobs_sha256": None,
        }
    job_by_id = {job["job_id"]: job for job in planned_jobs}
    for row in rows:
        job = job_by_id.get(row["job_id"]) or {}
        if exclusion:
            row.update(classify_p1_overlap({**job, **row}, exclusion))
        else:
            row.update({"overlap_old120": False, "overlap_extend180": False, "overlap_any300": False, "strict_nonoverlap": True})
    measured = [row for row in rows if row.get("reason") != "unmeasured"]
    complete = len(measured) == len(planned_jobs) and not any(row.get("reason") == "retest_pending" for row in measured)
    all_weights = frozen.get("weights") or subset_weights(planned_jobs)
    subsets = {
        "all": rows,
        "overlap_old120": [row for row in rows if row.get("overlap_old120")],
        "overlap_extend180": [row for row in rows if row.get("overlap_extend180")],
        "overlap_any300": [row for row in rows if row.get("overlap_any300")],
        "strict_nonoverlap": [row for row in rows if row.get("strict_nonoverlap")],
    }
    blocks = {}
    for name, subset in subsets.items():
        weights = all_weights if name == "all" else subset_weights(subset)
        blocks[name] = rate_block(subset, weights, planned=len(subset))
        blocks[name]["weights"] = weights
        blocks[name]["weight_basis"] = "frozen_all_eligible_frame" if name == "all" else "subset_family_counts"
    extra = read_json(pilot_dir / "extra_seed.json") if (pilot_dir / "extra_seed.json").is_file() else None
    summary = {
        "created_utc": utc_now(),
        "run_dir": frozen["run_dir"],
        "steps": frozen["steps"],
        "n_eligible": frozen.get("n_eligible"),
        "planned": len(planned_jobs),
        "card_hours": spent_hours(results),
        "complete": complete,
        "all": blocks["all"],
        "overlap_old120": blocks["overlap_old120"],
        "overlap_extend180": blocks["overlap_extend180"],
        "overlap_any300": blocks["overlap_any300"],
        "strict_nonoverlap": blocks["strict_nonoverlap"],
        "nonoverlap": blocks["strict_nonoverlap"],
        "overlap": {
            "old120": {"n": len(subsets["overlap_old120"]), "ids": sorted({row.get("task_id") for row in subsets["overlap_old120"]})},
            "extend180": {"n": len(subsets["overlap_extend180"]), "ids": sorted({row.get("task_id") for row in subsets["overlap_extend180"]})},
            "any300": {"n": len(subsets["overlap_any300"]), "ids": sorted({row.get("task_id") for row in subsets["overlap_any300"]})},
        },
        "p1_hashes": {
            "old_jobs": None if exclusion is None else exclusion.get("old_jobs_sha256"),
            "extend_jobs": None if exclusion is None else exclusion.get("extend_jobs_sha256"),
        },
        "source_counts": frozen.get("source_counts"),
        "rejected": frozen.get("rejected"),
        "dropped_sessions": frozen.get("dropped_sessions"),
        "power_limited": (blocks["all"].get("decidable") or 0) < 90,
        "strict_power_limited": (blocks["strict_nonoverlap"].get("decidable") or 0) < 90,
        "p1_gate_unchanged": True,
        "interpretation": interpret_p2(blocks["all"], blocks["strict_nonoverlap"], complete),
        "extra_seed": None if extra is None else {key: extra[key] for key in extra if key != "rows"},
        "rows": [{k: row.get(k) for k in (
            "job_id", "family", "source", "decidable", "breaks", "failed_points", "reason", "child_hash",
            "task_id", "overlap_old120", "overlap_extend180", "overlap_any300", "strict_nonoverlap", "measured"
        )} for row in rows],
    }
    write_json(pilot_dir / "summary.json", summary)
    light = {key: value for key, value in summary.items() if key != "rows"}
    write_json(EDIT / "pilot" / "sow_onpolicy_independent_summary_r2.json", light)
    write_jsonl(EDIT / "pilot" / "sow_onpolicy_independent_rows_r2.jsonl", summary["rows"])
    if extra is not None:
        write_json(EDIT / "pilot" / "p2_extra_seed_r2.json", extra)
    if HISTORICAL_P2_SUMMARY.is_file():
        historical = read_json(HISTORICAL_P2_SUMMARY)
        if historical.get("status") != "blocked" or historical.get("run_found") is not False:
            raise SystemExit("historical P2 blocked summary was altered")
    return summary


def run_extra_seed(
    jobs: list[dict],
    judged: list[dict],
    pilot_dir: Path,
    device: str,
    max_hours: float,
    backend: str,
    out_name: str = "extra_seed.json",
) -> dict:
    by_id = {row["job_id"]: row for row in judged}
    chosen = [job for job in jobs if job["arm"] in {"extend", "supplement", "main"} and extra_seed_needed(job, by_id.get(job["job_id"]) or {})]
    results = load_results(pilot_dir / "results")
    done = []
    for job in chosen:
        if not budget_allows(results, max_hours):
            break
        variant = reseed_job(job, pilot_dir)
        mode = (by_id.get(job["job_id"]) or {}).get("module_mode")
        key_a = f"{variant['job_id']}.A"
        if key_a not in results:
            results[key_a] = pilot.measure(variant, "A", device, pilot_dir, backend=backend, mode=mode)
            write_json(pilot_dir / "results" / f"{key_a}.json", results[key_a])
        key_b = f"{variant['job_id']}.B"
        second = results.get(key_b)
        if second is None and pilot.needs_retest(variant, results[key_a]):
            if not budget_allows(results, max_hours):
                judged_seed = pilot.judge(variant, results[key_a], None)
                done.append({
                    "job_id": job["job_id"],
                    "seed_job": variant["job_id"],
                    "s0": ((results[key_a].get("status") or {}).get("child") or {}).get("s0"),
                    "breaks": judged_seed.get("breaks"),
                    "reason": judged_seed.get("reason") or "budget_stop",
                    "failed_points": judged_seed.get("failed_points"),
                })
                break
            results[key_b] = pilot.measure(variant, "B", device, pilot_dir, backend=backend, mode=results[key_a].get("module_mode") or mode)
            write_json(pilot_dir / "results" / f"{key_b}.json", results[key_b])
            second = results[key_b]
        judged_seed = pilot.judge(variant, results[key_a], second)
        done.append({
            "job_id": job["job_id"],
            "seed_job": variant["job_id"],
            "s0": ((results[key_a].get("status") or {}).get("child") or {}).get("s0"),
            "s0_reseed": ((results[key_a].get("status") or {}).get("child") or {}).get("s0_reseed"),
            "breaks": judged_seed.get("breaks"),
            "reason": judged_seed.get("reason"),
            "failed_points": judged_seed.get("failed_points"),
            "decidable": judged_seed.get("decidable"),
        })
    payload = {
        "created_utc": utc_now(),
        "n_selected": len(chosen),
        "n_done": len(done),
        "n_decidable": sum(1 for row in done if row.get("decidable")),
        "n_breaks": sum(1 for row in done if row.get("breaks")),
        "n_pending": sum(1 for row in done if row.get("reason") == "retest_pending"),
        "rows": done,
    }
    write_json(pilot_dir / out_name, payload)
    return payload


def find_sow_run(explicit: Path | None = None) -> Path | None:
    """Resolve the independent run. An explicit path never falls back to another run."""
    if explicit is not None:
        try:
            return validate_explicit_run(explicit)
        except SystemExit:
            return None
    if SOW_RUN.is_dir() and (SOW_RUN / "agents").exists():
        return SOW_RUN
    return None


def write_state(update: dict) -> dict:
    path = EDIT / "pilot" / "v5_shape_state.json"
    current = read_json(path) if path.is_file() else {"created_utc": utc_now()}
    followup = dict(current.get("followup_20261228") or {})
    if "followup_20261228" in update:
        followup.update(update.pop("followup_20261228") or {})
        current["followup_20261228"] = followup
    historical_p2 = current.get("p2")
    current.update(update)
    if historical_p2 is not None:
        current["p2"] = historical_p2
    current["updated_utc"] = utc_now()
    write_json(path, current)
    return current


def dry_run_extension(old: Path, pilot_dir: Path) -> dict:
    manifest = prepare_extension(old, pilot_dir)
    jobs = read_jsonl(pilot_dir / "extension_jobs.jsonl")
    old_jobs = [job for job in verify_old_pilot(old)["main"]]
    overlap = [job["op_id"] for job in jobs if job["arm"] != "control" and job["op_id"] in {item["op_id"] for item in old_jobs}]
    return {
        "extend_n": manifest["extend_n"],
        "supplement_n": manifest["supplement_n"],
        "step10_total": manifest["step10_total"],
        "overlap_with_old": overlap,
        "controls": sum(job["arm"] == "control" for job in jobs),
        "jobs_sha256": manifest["jobs_sha256"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend-from", type=Path)
    parser.add_argument("--target-total", type=int, default=300)
    parser.add_argument("--all-eligible", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--backend", default="npu")
    parser.add_argument("--freeze-policies", action="store_true")
    parser.add_argument("--extra-seed", action="store_true")
    args = parser.parse_args(argv)

    if args.freeze_policies:
        old = verify_old_pilot(args.extend_from or OLD_PILOT)
        out = EDIT / "pilot" / "shape_policies_frozen.json"
        payload = freeze_policies(old["jobs"], out, extra={
            "development_jobs_sha256": old["frozen"]["jobs_sha256"],
            "note": "Frozen before any P1/P2 confirmation measurement.",
        })
        print(json.dumps({key: payload[key] for key in payload if key != "tasks"}, indent=2))
        return

    if args.extend_from:
        stamp = utc_stamp()
        commit = "unknown"
        try:
            import subprocess
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=EDIT.parents[1], text=True).strip()
        except Exception:
            pass
        pilot_dir = args.pilot or V4_RUNS / f"cudallm_pilot_formal_h2_extend300_{stamp}_{commit}"
        print(f"extension directory: {pilot_dir}", flush=True)
        manifest = prepare_extension(args.extend_from, pilot_dir, args.target_total, args.run_dir)
        print(json.dumps({key: manifest[key] for key in manifest if key not in {"examined", "original_labels", "jobs_by_op_original", "supplement_log"}}, indent=2, ensure_ascii=False))
        if args.dry_run:
            print(json.dumps(dry_run_extension(args.extend_from, pilot_dir), indent=2))
            return
        max_hours = args.max_hours if args.max_hours is not None else P1_NEW_HOURS
        jobs = read_jsonl(pilot_dir / "extension_jobs.jsonl")
        measure_jobs(jobs, pilot_dir, args.device, max_hours, backend=args.backend)
        summary = summarize_extension(pilot_dir, args.extend_from)
        if args.extra_seed:
            judged = [row for row in summary["rows"] if row.get("cohort") != "old120"]
            run_extra_seed(jobs, judged, pilot_dir, args.device, max_hours, args.backend)
        print(json.dumps({key: summary[key] for key in summary if key != "rows"}, indent=2, ensure_ascii=False))
        return

    if args.all_eligible:
        if args.run_dir is None:
            raise SystemExit("independent review requires an explicit --run-dir; refusing automatic fallback")
        run_dir = validate_explicit_run(args.run_dir, steps=set(args.steps or [2, 3, 4, 5, 6, 7]))
        steps = set(args.steps or [2, 3, 4, 5, 6, 7])
        stamp = utc_stamp()
        commit = "unknown"
        try:
            import subprocess
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=EDIT.parents[1], text=True).strip()
        except Exception:
            pass
        pilot_dir = args.pilot or V4_RUNS / f"cudallm_pilot_sow_onpolicy_p2_{stamp}_{commit}"
        print(f"independent directory: {pilot_dir}", flush=True)
        frozen = prepare_all_eligible(run_dir, steps, pilot_dir)
        print(json.dumps({key: frozen[key] for key in frozen if key != "examined"}, indent=2, ensure_ascii=False))
        if args.dry_run:
            return
        max_hours = args.max_hours if args.max_hours is not None else P2_NEW_HOURS
        jobs = read_jsonl(pilot_dir / "jobs.jsonl")
        measure_jobs(jobs, pilot_dir, args.device, max_hours, backend=args.backend, arms=("main",))
        summary = summarize_independent(pilot_dir)
        if args.extra_seed:
            judged = [row for row in summary["rows"] if row.get("reason") != "unmeasured"]
            extra = run_extra_seed(jobs, judged, pilot_dir, args.device, max_hours, args.backend)
            write_json(EDIT / "pilot" / "p2_extra_seed_r2.json", extra)
            summary = summarize_independent(pilot_dir)
        print(json.dumps({key: summary[key] for key in summary if key != "rows"}, indent=2, ensure_ascii=False))
        return

    raise SystemExit("specify --extend-from or --all-eligible or --freeze-policies")


if __name__ == "__main__":
    main()
