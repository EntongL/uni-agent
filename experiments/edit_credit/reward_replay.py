"""RR0 offline reconstruction of production GRPO groups and replay readiness.

Reads the restored sow-onpolicy run. Does not execute candidate kernels, load
model weights, or start RR1 measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.edit_credit.cudallm_followup import (
    SOW_RUN_NAME,
    classify_p1_overlap,
    load_p1_exclusion,
    stable_task_id,
    validate_explicit_run,
)
from experiments.edit_credit.cudallm_pilot import drop_eval_overlap, family_of, find_episode, session_episode
from experiments.edit_credit.io_util import read_json, sha256_file, sha256_text, utc_now, write_json, write_jsonl
from experiments.edit_credit.reconstruct_versions import TOKENIZER_DIR, TokenizerHolder, iter_sessions, load_attempt, op_from_episode

EDIT = Path(__file__).resolve().parent
SEED = 20261228
GROUP_SIZE = 8
TARGET_GROUPS = 24
GRPO_EPS = 1e-6
REWARD_TOL = 1e-6
SESSION_RE = re.compile(r"sample-(\d+)-rollout-(\d+)")
SAMPLE_UID_RE = re.compile(r"_(\d+)_(\d+)$")


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def reconstruct_reward(acc, speedup, decoy: bool, correctness, compiled=None, error_code=None, eval_completed=None) -> float | None:
    if decoy:
        return 0.0
    # Production logged 0.0 when the verifier protocol failed, even if the
    # correctness flag stayed true and speedup was missing.
    if error_code == "VERIFIER_PROTOCOL" or eval_completed is False:
        if acc == 0.0 or not _finite(speedup):
            return 0.0
    if correctness is True:
        if not _finite(speedup):
            return 0.6 if acc == 1.0 else 0.0
        clipped = min(max(math.log(max(float(speedup), 1e-12)) / math.log(3.0), 0.0), 1.0)
        return 0.6 + 0.4 * clipped
    if compiled is True and correctness is False:
        return 0.05
    if correctness is False:
        return 0.0
    return None


def parse_diag(metrics: dict) -> dict:
    diag = metrics.get("kernelgym_diagnostics")
    if isinstance(diag, str):
        try:
            diag = json.loads(diag)
        except json.JSONDecodeError:
            diag = {}
    return diag if isinstance(diag, dict) else {}


def grpo_advantages(rewards: list[float], eps: float = GRPO_EPS) -> list[float]:
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((value - mean) ** 2 for value in rewards) / len(rewards)
    std = math.sqrt(var)
    if std == 0:
        return [0.0 for _ in rewards]
    return [(value - mean) / (std + eps) for value in rewards]


def session_identity(name: str) -> tuple[int | None, int | None]:
    match = SESSION_RE.search(name)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def load_member(run_dir: Path, step: int, session_dir: Path, tokenizer) -> dict:
    sample, rollout = session_identity(session_dir.name)
    traj_path = session_dir / "trajectory.json"
    traj = read_json(traj_path) if traj_path.is_file() else {}
    item = ((traj.get("trajectories") or [{}])[0]) if traj else {}
    metrics = item.get("reward_metrics") or {}
    diag = parse_diag(metrics)
    episode_id = session_episode(session_dir, tokenizer)
    episode = find_episode(run_dir, episode_id)
    verdict = load_attempt(episode / "final-eval/result.json") if episode is not None else None
    kernel = episode / "output/kernel_code.py" if episode is not None else None
    reference = episode / "reference.py" if episode is not None else None
    logged = item.get("reward_score")
    speedup = metrics.get("speedup", diag.get("speedup"))
    acc = metrics.get("acc")
    decoy = bool((verdict or {}).get("decoy_kernel") or diag.get("decoy_kernel"))
    correctness = (verdict or {}).get("correctness")
    if correctness is None and acc is not None:
        correctness = acc == 1.0
    compiled = (verdict or {}).get("compiled")
    error_code = (verdict or {}).get("error_code") or diag.get("error_code")
    eval_completed = diag.get("eval_completed")
    recon = reconstruct_reward(acc, speedup, decoy, correctness, compiled, error_code, eval_completed)
    op_id = op_from_episode(episode_id) if episode_id else None
    return {
        "step": step,
        "sample": sample,
        "rollout": rollout,
        "session": session_dir.name,
        "episode_id": episode_id,
        "op_id": op_id,
        "task_id": stable_task_id(op_id or ""),
        "family": family_of(op_id or ""),
        "logged_reward": logged,
        "reconstructed_reward": recon,
        "reward_match": logged is not None and recon is not None and abs(float(logged) - float(recon)) <= REWARD_TOL,
        "acc": acc,
        "speedup": speedup,
        "correctness": correctness,
        "decoy": decoy,
        "compiled": (verdict or {}).get("compiled"),
        "child_hash": sha256_file(kernel) if kernel is not None and kernel.is_file() else None,
        "reference_hash": sha256_file(reference) if reference is not None and reference.is_file() else None,
        "has_final": bool(verdict and kernel is not None and kernel.is_file() and reference is not None and reference.is_file()),
        "reward_mode": diag.get("reward_mode") or metrics.get("reward_mode"),
        "source": "unknown",
    }


def collect_groups(run_dir: Path, steps: set[int]) -> tuple[list[dict], dict]:
    tokenizer = (lambda: TokenizerHolder(TOKENIZER_DIR))
    members = []
    dropped = Counter()
    for step, session_dir in iter_sessions(run_dir):
        if step not in steps:
            continue
        row = load_member(run_dir, step, session_dir, tokenizer)
        if row["sample"] is None:
            dropped["unparsed_session"] += 1
            continue
        members.append(row)
    grouped = defaultdict(list)
    for row in members:
        grouped[(row["step"], row["sample"])].append(row)
    groups = []
    incomplete = []
    for (step, sample), rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda item: (item["rollout"] is None, item["rollout"], item["session"]))
        ops = {row["op_id"] for row in rows if row.get("op_id")}
        rollouts = [row["rollout"] for row in rows]
        complete = (
            len(rows) == GROUP_SIZE
            and sorted(rollouts) == list(range(GROUP_SIZE))
            and all(row.get("logged_reward") is not None for row in rows)
            and all(row.get("has_final") for row in rows)
            and len(ops) == 1
        )
        rewards = [float(row["logged_reward"]) for row in rows if row.get("logged_reward") is not None]
        payload = {
            "group_id": f"step{step}-sample{sample}",
            "step": step,
            "sample": sample,
            "n_members": len(rows),
            "complete": complete,
            "op_id": next(iter(ops)) if len(ops) == 1 else None,
            "task_id": stable_task_id(next(iter(ops))) if len(ops) == 1 else None,
            "family": family_of(next(iter(ops))) if len(ops) == 1 else None,
            "same_reward": len(set(round(value, 12) for value in rewards)) == 1 if rewards else False,
            "n_correct": sum(1 for row in rows if row.get("correctness") is True and not row.get("decoy")),
            "n_fail": sum(1 for row in rows if row.get("correctness") is not True),
            "n_decoy": sum(1 for row in rows if row.get("decoy")),
            "n_reward_mismatch": sum(1 for row in rows if row.get("logged_reward") is not None and not row.get("reward_match")),
            "rewards": rewards,
            "advantages": grpo_advantages(rewards) if len(rewards) == len(rows) else None,
            "members": rows,
        }
        if complete:
            groups.append(payload)
        else:
            reason = []
            if len(rows) != GROUP_SIZE:
                reason.append("size")
            if any(row.get("logged_reward") is None for row in rows):
                reason.append("missing_reward")
            if any(not row.get("has_final") for row in rows):
                reason.append("missing_final")
            if len(ops) != 1:
                reason.append("mixed_or_missing_op")
            incomplete.append({**{k: payload[k] for k in payload if k != "members"}, "reason": reason})
    audit = {
        "n_sessions": len(members),
        "n_groups_seen": len(grouped),
        "n_complete": len(groups),
        "n_incomplete": len(incomplete),
        "dropped": dict(dropped),
        "incomplete": incomplete,
        "reward_mismatch_members": sum(group["n_reward_mismatch"] for group in groups),
        "same_reward_groups": sum(1 for group in groups if group["same_reward"]),
        "zero_advantage_groups": sum(1 for group in groups if group["same_reward"]),
    }
    return groups, audit


def attach_overlap(groups: list[dict]) -> list[dict]:
    try:
        exclusion = load_p1_exclusion()
    except SystemExit:
        exclusion = None
    labeled = []
    for group in groups:
        fake = {"op_id": group.get("op_id"), "task_id": group.get("task_id"), "reference_hash": (group["members"][0].get("reference_hash") if group.get("members") else None)}
        overlap = classify_p1_overlap(fake, exclusion) if exclusion else {"overlap_any300": False, "strict_nonoverlap": True}
        labeled.append({**group, **overlap})
    return labeled


def stratified_sample(groups: list[dict], n: int = TARGET_GROUPS, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for group in groups:
        key = (
            "tie" if group.get("same_reward") else "spread",
            group.get("family") or "unknown",
            "overlap" if group.get("overlap_any300") else "nonoverlap",
        )
        buckets[key].append(group)
    for key in buckets:
        rng.shuffle(buckets[key])
    selected = []
    # Enrich ties, but keep both overlap classes and families represented.
    order = sorted(buckets, key=lambda key: (key[0] != "tie", key[2] != "nonoverlap", key[1]))
    while len(selected) < min(n, len(groups)):
        progressed = False
        for key in order:
            if buckets[key] and len(selected) < min(n, len(groups)):
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break
    selected_ids = {group["group_id"] for group in selected}
    strata_counts = Counter(
        ("tie" if group.get("same_reward") else "spread", group.get("family") or "unknown", "overlap" if group.get("overlap_any300") else "nonoverlap")
        for group in groups
    )
    selected_counts = Counter(
        ("tie" if group.get("same_reward") else "spread", group.get("family") or "unknown", "overlap" if group.get("overlap_any300") else "nonoverlap")
        for group in selected
    )
    weights = {}
    for key, count in strata_counts.items():
        taken = selected_counts.get(key) or 0
        weights["|".join(key)] = (count / taken) if taken else None
    return {
        "seed": seed,
        "target": n,
        "n_available": len(groups),
        "n_selected": len(selected),
        "selected_ids": [group["group_id"] for group in selected],
        "selected": selected,
        "strata_available": {"|".join(key): value for key, value in strata_counts.items()},
        "strata_selected": {"|".join(key): value for key, value in selected_counts.items()},
        "stratum_weights": weights,
        "enriched_ties": True,
    }


def coverage_against_p2(groups: list[dict], p2_rows: list[dict] | None) -> dict:
    measured = {}
    for row in p2_rows or []:
        measured[row.get("child_hash")] = row
    reusable = 0
    missing = 0
    members = 0
    for group in groups:
        for member in group.get("members") or []:
            members += 1
            hit = measured.get(member.get("child_hash"))
            if hit and hit.get("decidable"):
                reusable += 1
            else:
                missing += 1
    return {
        "members": members,
        "reusable_p2_same_candidate": reusable,
        "must_measure_or_uncovered": missing,
        "note": "P2 measured one production-correct final per task; other group members are uncovered unless the candidate hash matches.",
    }


def estimate_cost(n_groups: int, group_size: int, uncovered_pass_members: int) -> dict:
    # Four extra correctness points, A/B isolation, plus s0/reseed, two processes typical.
    workers_main = uncovered_pass_members * 2
    holdout_points = 4
    workers_holdout = uncovered_pass_members * 2
    controls = 5
    # P1 extend average ~26s per job including A/B; use 40s conservative including retries.
    seconds = (workers_main + workers_holdout + controls) * 40
    return {
        "assumed_seconds_per_worker": 40,
        "controls": controls,
        "main_workers": workers_main,
        "holdout_workers": workers_holdout,
        "holdout_points_per_member": holdout_points,
        "estimated_card_hours": seconds / 3600,
        "n_groups": n_groups,
        "group_size": group_size,
        "note": "Estimate only. Shared init and retries are included coarsely; RR1 still needs owner-approved hours.",
    }


def freeze_formulas() -> dict:
    return {
        "R0": "logged production reward",
        "R1_FIXED": "r0 * I(q_K == 1); K=1 plus17; K=2 plus17+plus1",
        "R2": "r0 * q_K; K=2 primary; random K ablation enumerated",
        "R3_REF4": "r0 * q_4 diagnostic, not equal cost",
        "fail_or_decoy": "keep logged production score; do not revive",
        "verifier_protocol": "VERIFIER_PROTOCOL or eval_completed=false with acc=0 or missing speedup keeps logged 0.0",
        "holdout": "independent legal shapes frozen before labels; required for generalization claims",
        "primary_k": 2,
        "gates": ["GO-REPLAY", "GO-FIXED / HOLD-QUANT", "GO-QUANT", "HOLD-REPLAY", "STOP-REPLAY"],
    }


def dry_run(run_dir: Path, p2_summary: Path | None, out_dir: Path) -> dict:
    run_dir = validate_explicit_run(run_dir)
    groups, audit = collect_groups(run_dir, {2, 3, 4, 5, 6, 7})
    groups = attach_overlap(groups)
    sample = stratified_sample(groups)
    p2_rows = []
    if p2_summary and p2_summary.is_file():
        payload = read_json(p2_summary)
        p2_rows = payload.get("rows") or []
        if not p2_rows and p2_summary.with_suffix(".json"):
            rows_path = EDIT / "pilot" / "sow_onpolicy_independent_rows_r2.jsonl"
            if rows_path.is_file():
                p2_rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    coverage = coverage_against_p2(sample["selected"], p2_rows)
    uncovered_pass = 0
    reusable_pass = 0
    measured = {row.get("child_hash"): row for row in p2_rows}
    for group in sample["selected"]:
        for member in group["members"]:
            if member.get("correctness") is True and not member.get("decoy"):
                hit = measured.get(member.get("child_hash"))
                if hit and hit.get("decidable"):
                    reusable_pass += 1
                else:
                    uncovered_pass += 1
    coverage["reusable_pass_members"] = reusable_pass
    coverage["uncovered_pass_members"] = uncovered_pass
    cost = estimate_cost(sample["n_selected"], GROUP_SIZE, uncovered_pass)
    mismatch = audit["reward_mismatch_members"]
    status = "READY-FOR-OWNER" if audit["n_complete"] >= 20 and mismatch == 0 else "HOLD-REPLAY-DATA"
    if audit["n_complete"] < 20:
        status = "HOLD-REPLAY-DATA"
    plan = {
        "created_utc": utc_now(),
        "status": status,
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "steps": [2, 3, 4, 5, 6, 7],
        "group_size": GROUP_SIZE,
        "trainer": {
            "adv_estimator": "grpo",
            "norm_adv_by_std_in_grpo": True,
            "epsilon": GRPO_EPS,
            "rollout_n": GROUP_SIZE,
            "reward_mode": "correctness_speedup",
        },
        "audit": {key: audit[key] for key in audit if key != "incomplete"},
        "incomplete_n": audit["n_incomplete"],
        "incomplete_reasons": dict(Counter("+".join(row.get("reason") or ["unknown"]) for row in audit["incomplete"])),
        "sample": {key: sample[key] for key in sample if key != "selected"},
        "formulas": freeze_formulas(),
        "coverage": coverage,
        "cost": cost,
        "rr1": "NOT_AUTHORIZED",
        "candidate_code_executed": False,
        "weights_loaded": False,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "reward_replay_plan.json", plan)
    write_json(EDIT / "pilot" / "reward_replay_plan.json", plan)
    anon_groups = []
    for group in sample["selected"]:
        anon_groups.append({
            "group_id": group["group_id"],
            "step": group["step"],
            "family": group["family"],
            "task_id": group["task_id"],
            "same_reward": group["same_reward"],
            "n_correct": group["n_correct"],
            "n_fail": group["n_fail"],
            "n_decoy": group["n_decoy"],
            "overlap_any300": group.get("overlap_any300"),
            "strict_nonoverlap": group.get("strict_nonoverlap"),
            "rewards": group["rewards"],
            "advantages": group["advantages"],
            "members": [
                {
                    "rollout": member["rollout"],
                    "logged_reward": member["logged_reward"],
                    "reconstructed_reward": member["reconstructed_reward"],
                    "reward_match": member["reward_match"],
                    "correctness": member["correctness"],
                    "decoy": member["decoy"],
                    "child_hash": member["child_hash"],
                    "reference_hash": member["reference_hash"],
                }
                for member in group["members"]
            ],
        })
    write_jsonl(EDIT / "pilot" / "reward_replay_groups.jsonl", anon_groups)
    write_jsonl(out_dir / "reward_replay_groups.jsonl", anon_groups)
    dry = {
        "created_utc": utc_now(),
        "status": status,
        "n_complete_groups": audit["n_complete"],
        "n_selected": sample["n_selected"],
        "reward_mismatch_members": mismatch,
        "same_reward_groups": audit["same_reward_groups"],
        "coverage": coverage,
        "cost": cost,
        "formula_tolerance": REWARD_TOL,
        "tests": "tests/experiments/test_reward_replay.py",
        "rr1": "NOT_AUTHORIZED",
    }
    write_json(EDIT / "pilot" / "reward_replay_dry_run.json", dry)
    write_json(out_dir / "reward_replay_dry_run.json", dry)
    write_json(out_dir / "reward_replay_audit.json", audit)
    return dry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--p2-summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = dry_run(args.run_dir, args.p2_summary, args.out)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
