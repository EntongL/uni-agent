"""RR1 group-level reward replay: prepare, measure, and score.

Does not generate candidates, load model weights, or start RL. Historical
P1/P2/P3/RR0 files stay read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from experiments.edit_credit.cudallm_followup import (
    classify_p1_overlap,
    load_p1_exclusion,
    validate_explicit_run,
)
from experiments.edit_credit.cudallm_pilot import (
    POINTS as P2_POINTS,
    control_jobs,
    control_ok,
    drop_eval_overlap,
    family_of,
    find_episode,
    make_contract,
)
from experiments.edit_credit.cudallm_points import POINTS
from experiments.edit_credit.io_util import read_json, read_jsonl, sha256_file, sha256_text, utc_now, utc_stamp, write_json, write_jsonl
from experiments.edit_credit.measure_edits import launch_isolated
from experiments.edit_credit.reward_replay import (
    GROUP_SIZE,
    REWARD_TOL,
    attach_overlap,
    collect_groups,
    reconstruct_reward,
    stratified_sample,
)
from experiments.edit_credit.rr1_contract import (
    ALL_MEASURE_POINTS,
    ANCHORS,
    H_POINTS,
    K2_POINTS,
    M_POINTS,
    build_rr1_contract,
    contract_public_view,
    shape_signature,
    tensor_shape_key,
)
from experiments.edit_credit.rr1_score import (
    FAILS,
    HIGH_REWARD,
    arm_reward,
    decide_gate,
    judge_member,
    kendall_tau_b,
    lex_key,
    needs_retest,
    pairwise_concordance,
    q_of,
    random_k2_combos,
    stratified_bootstrap,
    trainer_advantages,
)
from experiments.edit_credit.score_edits import FAIL, PASS, UNKNOWN

EDIT = Path(__file__).resolve().parent
REPO = EDIT.parents[1]
V4_RUNS = Path("/mnt/model/lientong/v4_runs")
DEFAULT_RUN = V4_RUNS / "p2_restore_20261228T061143Z/qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225"
DEFAULT_P2 = V4_RUNS / "cudallm_pilot_sow_onpolicy_p2_20261228T062751Z_62fd06a4"
DEFAULT_RR0 = V4_RUNS / "rr0_20261228T071200Z"
ARCHIVE = V4_RUNS / "qwen38-27b-cudallm-sow-onpolicy-grpo-20261221_035225.tar.gz"
ARCHIVE_SHA = "1ca7a0f5e532b0e843e2f1f25d81985c1196171da52b8343c8deecadf617962d"
P2_JOBS_SHA = "189381bdba72927eab2bc839cf2b9fc8e7923da67edfb06f0461e3e92c92e9da"
RR0_PLAN_SHA = "ac6ee7aec5ce2f6344b3995e182239c4374632a8d70526c5cf030deefa45dd45"
RR0_GROUPS_SHA = "b668bdd4dcfe3e53ad352fd3b2f17f91e8accfdd116659998c1808742ebeece9"
SEED = 20261228
SMOKE_N_TIE = 2
SMOKE_N_SPREAD = 2
CONTRACT_TIMEOUT_S = 240
WORKER_TIMEOUT_S = 600
HISTORICAL = [
    EDIT / "pilot" / "reward_replay_plan.json",
    EDIT / "pilot" / "reward_replay_groups.jsonl",
    EDIT / "pilot" / "sow_onpolicy_independent_summary.json",
    EDIT / "pilot" / "shape_policy_analysis.json",
]


def _historical_hashes() -> dict[str, str]:
    return {str(path.relative_to(EDIT)): sha256_file(path) for path in HISTORICAL if path.is_file()}


def verify_inputs(run_dir: Path, p2_pilot: Path, rr0_dir: Path) -> dict:
    run_dir = validate_explicit_run(run_dir)
    if not ARCHIVE.is_file():
        raise SystemExit(f"archive missing: {ARCHIVE}")
    archive_sha = sha256_file(ARCHIVE)
    if archive_sha != ARCHIVE_SHA:
        raise SystemExit(f"archive sha mismatch: {archive_sha}")
    if sha256_file(p2_pilot / "jobs.jsonl") != P2_JOBS_SHA:
        raise SystemExit("P2 jobs.jsonl hash drifted")
    plan_path = EDIT / "pilot" / "reward_replay_plan.json"
    groups_path = EDIT / "pilot" / "reward_replay_groups.jsonl"
    if sha256_file(plan_path) != RR0_PLAN_SHA or sha256_file(groups_path) != RR0_GROUPS_SHA:
        raise SystemExit("RR0 frozen hashes drifted")
    if not (rr0_dir / "reward_replay_plan.json").is_file():
        raise SystemExit(f"RR0 dir missing plan: {rr0_dir}")
    exclusion = load_p1_exclusion()
    return {
        "run_dir": str(run_dir),
        "p2_pilot": str(p2_pilot),
        "rr0_dir": str(rr0_dir),
        "archive_sha256": archive_sha,
        "p2_jobs_sha256": P2_JOBS_SHA,
        "rr0_plan_sha256": RR0_PLAN_SHA,
        "rr0_groups_sha256": RR0_GROUPS_SHA,
        "p1_exclusion_ok": True,
        "p1_old_jobs": exclusion["old_jobs_sha256"],
        "historical": _historical_hashes(),
    }


def member_paths(run_dir: Path, member: dict) -> dict:
    episode = find_episode(run_dir, member.get("episode_id"))
    if episode is None:
        return {}
    kernel = episode / "output/kernel_code.py"
    reference = episode / "reference.py"
    return {
        "kernel": str(kernel) if kernel.is_file() else None,
        "reference": str(reference) if reference.is_file() else None,
        "episode": str(episode),
    }


def eligible_measure(member: dict) -> bool:
    if member.get("correctness") is not True or member.get("decoy"):
        return False
    logged = member.get("logged_reward")
    recon = member.get("reconstructed_reward")
    if logged is None or recon is None:
        return False
    if abs(float(logged) - float(recon)) > REWARD_TOL:
        return False
    # Fake passes and missing speed stay on the logged production score.
    if float(logged) == 0.0:
        return False
    return True


def audit_trainer(groups: list[dict]) -> dict:
    samples = []
    max_abs = 0.0
    unverified = False
    chosen = []
    ties = [group for group in groups if group.get("same_reward")]
    spreads = [group for group in groups if not group.get("same_reward")]
    chosen.extend(ties[:2])
    chosen.extend(spreads[:3])
    if len(chosen) < 5:
        chosen = groups[:5]
    core = REPO / "verl" / "verl" / "trainer" / "ppo" / "core_algos.py"
    yaml_eps = 1e-6
    for group in chosen:
        rewards = [float(value) for value in group["rewards"]]
        try:
            f32 = trainer_advantages(rewards, "float32", yaml_eps)
            f64 = trainer_advantages(rewards, "float64", yaml_eps)
        except Exception as exc:  # noqa: BLE001
            unverified = True
            samples.append({"group_id": group["group_id"], "error": str(exc)[:300]})
            continue
        rr0 = group.get("advantages") or []
        diff = max((abs(a - b) for a, b in zip(f32, rr0)), default=None)
        if diff is not None:
            max_abs = max(max_abs, diff)
        samples.append({
            "group_id": group["group_id"],
            "same_reward": group.get("same_reward"),
            "trainer_float32": f32,
            "trainer_float64": f64,
            "rr0_population": rr0,
            "max_abs_vs_rr0": diff,
        })
    return {
        "source": "verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage",
        "core_algos_sha256": sha256_file(core) if core.is_file() else None,
        "verl_commit": "7de6697d139aac7c6c626fb3d94ddd4433fca985",
        "norm_adv_by_std_in_grpo": True,
        "std": "torch.std unbiased sample std (n-1)",
        "epsilon": yaml_eps,
        "rr0_used_population_std": True,
        "advantage_unverified": unverified,
        "samples": samples,
        "max_abs_vs_rr0": max_abs,
        "note": "float32 identical rewards can yield tiny non-zero advantages because torch.std underflows; scoring uses the trainer function.",
    }


def isolated_contract(reference: Path, out: Path, frozen_m: dict | None) -> dict:
    if out.is_file():
        return read_json(out)
    work = out.with_suffix(".m.json")
    if frozen_m:
        write_json(work, frozen_m)
    command = [
        sys.executable, "-B", "-m", "experiments.edit_credit.reward_replay_rr1",
        "contract-worker", "--reference", str(reference), "--out", str(out),
    ]
    if frozen_m:
        command += ["--frozen-m", str(work)]
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "OMP_NUM_THREADS": "4"}
    try:
        proc = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=CONTRACT_TIMEOUT_S)
        if not out.is_file():
            write_json(out, {"ok": False, "holdout_ok": False, "reason": "contract_crashed", "error": (proc.stderr or "")[-500:]})
    except subprocess.TimeoutExpired:
        write_json(out, {"ok": False, "holdout_ok": False, "reason": "contract_timeout"})
    return read_json(out)


def p2_index(p2_pilot: Path) -> dict:
    jobs = read_jsonl(p2_pilot / "jobs.jsonl")
    results = {}
    for path in (p2_pilot / "results").glob("*.json"):
        results[path.name[: -len(".json")]] = read_json(path)
    by_child = {}
    for job in jobs:
        if job.get("arm") != "main":
            continue
        by_child[job["child_hash"]] = job
    return {"jobs": jobs, "results": results, "by_child": by_child}


def reuse_point(p2: dict, member: dict, point: dict, mode: str, reference_hash: str) -> dict:
    job = p2["by_child"].get(member.get("child_hash"))
    if not job:
        return {"reusable": False, "reason": "no_p2_child"}
    if sha256_file(Path(job["child_code"])) != member.get("child_hash"):
        return {"reusable": False, "reason": "child_hash_mismatch"}
    p2_ref = sha256_file(Path(job["reference_path"]))
    if p2_ref != reference_hash:
        return {"reusable": False, "reason": "reference_hash_mismatch"}
    p2_point = next((item for item in job["points"] if item["input_id"] == point["input_id"]), None)
    if p2_point is None:
        return {"reusable": False, "reason": "point_missing"}
    for key in ("seed", "resample", "move", "size"):
        if p2_point.get(key) != point.get(key):
            return {"reusable": False, "reason": f"point_{key}_mismatch"}
    if tensor_shape_key(p2_point) != tensor_shape_key(point):
        return {"reusable": False, "reason": "shape_mismatch"}
    a = p2["results"].get(f"{job['job_id']}.A")
    b = p2["results"].get(f"{job['job_id']}.B")
    if not a or "status" not in a:
        return {"reusable": False, "reason": "p2_a_missing"}
    if a.get("module_mode") != mode:
        return {"reusable": False, "reason": "mode_mismatch"}
    label = None
    from experiments.edit_credit.rr1_score import point_label

    raw_a = ((a.get("status") or {}).get("child") or {}).get(point["input_id"])
    if raw_a == PASS and b is None:
        label = PASS
    else:
        label = point_label(point["input_id"], a, b)
    if label not in (PASS, FAIL):
        return {"reusable": False, "reason": "p2_point_undecided", "label": label}
    return {
        "reusable": True,
        "label": label,
        "source_job": job["job_id"],
        "source_a": f"{job['job_id']}.A",
        "source_b": f"{job['job_id']}.B" if b else None,
        "source_hash": sha256_file(Path(job["child_code"])),
        "module_mode": mode,
    }


def select_smoke(groups: list[dict], seed: int = SEED) -> list[str]:
    rng = random.Random(seed)
    ties = [group for group in groups if group.get("same_reward")]
    spreads = [group for group in groups if not group.get("same_reward")]
    rng.shuffle(ties)
    rng.shuffle(spreads)

    def take(pool: list[dict], n: int, used_families: set[str]) -> list[dict]:
        picked = []
        for prefer_new in (True, False):
            for group in pool:
                if group in picked:
                    continue
                if prefer_new and group.get("family") in used_families:
                    continue
                picked.append(group)
                used_families.add(group.get("family"))
                if len(picked) >= n:
                    return picked
        return picked

    families: set[str] = set()
    chosen = take(ties, SMOKE_N_TIE, families) + take(spreads, SMOKE_N_SPREAD, families)
    return [group["group_id"] for group in chosen]


def backup_order(all_groups: list[dict], selected_ids: list[str], seed: int = SEED) -> list[str]:
    sample = stratified_sample(all_groups, n=len(all_groups), seed=seed)
    ordered = [group["group_id"] for group in sample["selected"]]
    selected = set(selected_ids)
    return [group_id for group_id in ordered if group_id not in selected]


def stratum_of(group: dict) -> str:
    return "|".join((
        "tie" if group.get("same_reward") else "spread",
        group.get("family") or "unknown",
        "overlap" if group.get("overlap_any300") else "nonoverlap",
    ))


def prepare(run_dir: Path, p2_pilot: Path, rr0_dir: Path, out: Path, seed: int = SEED) -> dict:
    if (out / "rr1_frozen.json").exists():
        frozen = read_json(out / "rr1_frozen.json")
        if frozen.get("jobs_sha256") != sha256_file(out / "rr1_jobs.jsonl"):
            raise SystemExit("frozen RR1 jobs hash mismatch")
        return frozen
    out.mkdir(parents=True, exist_ok=True)
    inputs = verify_inputs(run_dir, p2_pilot, rr0_dir)
    groups, audit = collect_groups(run_dir, {2, 3, 4, 5, 6, 7})
    try:
        exclusion = load_p1_exclusion()
    except SystemExit as exc:
        raise SystemExit(f"HOLD-REPLAY-DATA: P1 exclusion unavailable: {exc}") from exc
    groups = attach_overlap(groups)
    # Fail closed: attach_overlap must not invent strict_nonoverlap.
    for group in groups:
        fake = {
            "op_id": group.get("op_id"),
            "task_id": group.get("task_id"),
            "reference_hash": group["members"][0].get("reference_hash"),
        }
        overlap = classify_p1_overlap(fake, exclusion)
        group.update(overlap)
        kept, removed = drop_eval_overlap([{"op_id": group.get("op_id") or ""}])
        group["eval_overlap"] = bool(removed)
    rr0_groups = read_jsonl(EDIT / "pilot" / "reward_replay_groups.jsonl")
    rr0_ids = [row["group_id"] for row in rr0_groups]
    by_id = {group["group_id"]: group for group in groups}
    identity = []
    for frozen_group in rr0_groups:
        live = by_id.get(frozen_group["group_id"])
        ok = live is not None and live.get("complete")
        mismatches = []
        if ok:
            if [member["child_hash"] for member in live["members"]] != [member["child_hash"] for member in frozen_group["members"]]:
                mismatches.append("child_hash")
            if [member["logged_reward"] for member in live["members"]] != [member["logged_reward"] for member in frozen_group["members"]]:
                mismatches.append("reward")
            refs = {member.get("reference_hash") for member in live["members"]}
            if len(refs) != 1:
                mismatches.append("reference_hash")
        identity.append({"group_id": frozen_group["group_id"], "ok": ok and not mismatches, "mismatches": mismatches})
    trainer = audit_trainer([by_id[group_id] for group_id in rr0_ids if group_id in by_id])
    p2 = p2_index(p2_pilot)
    eligibility = []
    contracts = {}
    for group in groups:
        member0 = group["members"][0]
        paths = member_paths(run_dir, member0)
        reason = None
        contract = None
        if group.get("eval_overlap"):
            reason = "eval_or_observation_overlap"
        elif not paths.get("reference"):
            reason = "missing_reference"
        else:
            reference = Path(paths["reference"])
            ref_hash = sha256_file(reference)
            frozen_m = None
            p2_job = next((job for job in p2["jobs"] if job.get("arm") == "main" and sha256_file(Path(job["reference_path"])) == ref_hash), None)
            if p2_job:
                frozen_m = {
                    "ok": True,
                    "modes": p2_job["modes"],
                    **p2_job["axis"],
                    "points": p2_job["points"],
                }
            contract = isolated_contract(reference, out / "rr1_contracts" / f"{ref_hash}.json", frozen_m)
            if not contract.get("ok") or not contract.get("holdout_ok"):
                reason = contract.get("holdout_reason") or contract.get("reason") or "contract_failed"
            else:
                contracts[group["group_id"]] = contract
        n_measure = sum(1 for member in group["members"] if eligible_measure(member))
        eligibility.append({
            "group_id": group["group_id"],
            "ok": reason is None,
            "reason": reason,
            "n_measure": n_measure,
            "no_eligible_member": n_measure == 0,
            "stratum": stratum_of(group),
            "family": group.get("family"),
            "same_reward": group.get("same_reward"),
        })
    eligible_ids = {row["group_id"] for row in eligibility if row["ok"]}
    selected = []
    replacements = []
    backups = backup_order(groups, rr0_ids, seed)
    unused = [group_id for group_id in rr0_ids if group_id in eligible_ids]
    for group_id in rr0_ids:
        if group_id in eligible_ids:
            selected.append(group_id)
            continue
        stratum = next(row["stratum"] for row in eligibility if row["group_id"] == group_id)
        replacement = next((item for item in backups if item in eligible_ids and item not in selected and stratum_of(by_id[item]) == stratum), None)
        if replacement is None:
            replacement = next((item for item in backups if item in eligible_ids and item not in selected), None)
        replacements.append({"dropped": group_id, "replacement": replacement, "reason": next(row["reason"] for row in eligibility if row["group_id"] == group_id)})
        if replacement:
            selected.append(replacement)
            backups = [item for item in backups if item != replacement]
    selected_groups = [by_id[group_id] for group_id in selected]
    n_main = sum(1 for group in selected_groups if sum(1 for member in group["members"] if eligible_measure(member)) > 0)
    smoke_ids = select_smoke(selected_groups, seed)
    jobs = []
    reuse_rows = []
    code_dir, ref_dir = out / "code", out / "refs"
    for group in selected_groups:
        contract = contracts[group["group_id"]]
        paths0 = member_paths(run_dir, group["members"][0])
        reference = Path(paths0["reference"])
        ref_hash = sha256_file(reference)
        dest_ref = ref_dir / f"{ref_hash}.py"
        dest_ref.parent.mkdir(parents=True, exist_ok=True)
        if not dest_ref.is_file():
            shutil.copyfile(reference, dest_ref)
        mode = (contract.get("modes") or ["eval"])[0]
        init = []
        for member in group["members"]:
            paths = member_paths(run_dir, member)
            measure = eligible_measure(member)
            job_id = f"{group['group_id']}-r{member['rollout']}-{member['child_hash'][:8]}"
            reused = {}
            if measure:
                kernel = Path(paths["kernel"])
                dest = code_dir / f"{member['child_hash']}.py"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.is_file():
                    shutil.copyfile(kernel, dest)
                for point in contract["points"]:
                    if point["input_id"] in H_POINTS:
                        reuse_rows.append({
                            "job_id": job_id, "point": point["input_id"], "reusable": False, "reason": "holdout_never_reused",
                        })
                        continue
                    verdict = reuse_point(p2, member, point, mode, ref_hash)
                    reuse_rows.append({"job_id": job_id, "group_id": group["group_id"], "point": point["input_id"], **verdict})
                    if verdict.get("reusable"):
                        reused[point["input_id"]] = verdict["label"]
            jobs.append({
                "job_id": job_id,
                "arm": "smoke" if group["group_id"] in smoke_ids else "main",
                "group_id": group["group_id"],
                "step": group["step"],
                "rollout": member["rollout"],
                "op_id": group.get("op_id"),
                "family": group.get("family"),
                "task_id": group.get("task_id"),
                "child_hash": member.get("child_hash"),
                "reference_hash": ref_hash,
                "child_code": str(code_dir / f"{member['child_hash']}.py") if measure else None,
                "reference_path": str(dest_ref),
                "modes": contract.get("modes"),
                "module_mode": mode,
                "points": contract["points"],
                "measure": measure,
                "logged_reward": member.get("logged_reward"),
                "correctness": member.get("correctness"),
                "decoy": member.get("decoy"),
                "reused": reused,
                "label_points": [point["input_id"] for point in contract["points"]],
                "measure_points": [point["input_id"] for point in contract["points"] if point["input_id"] not in reused],
                "contract_sha256": sha256_file(out / "rr1_contracts" / f"{ref_hash}.json"),
            })
    controls = control_jobs(out)
    for job in controls:
        job["arm"] = "control"
        job["measure"] = True
        job["measure_points"] = [point["input_id"] for point in job["points"]]
        job["reused"] = {}
    all_jobs = controls + jobs
    write_jsonl(out / "rr1_jobs.jsonl", all_jobs)
    write_jsonl(out / "rr1_reuse_ledger.jsonl", reuse_rows)
    anon_groups = []
    for group in selected_groups:
        anon_groups.append({
            "group_id": group["group_id"],
            "step": group["step"],
            "family": group["family"],
            "task_id": group["task_id"],
            "same_reward": group["same_reward"],
            "stratum": stratum_of(group),
            "n_measure": sum(1 for member in group["members"] if eligible_measure(member)),
            "rewards": group["rewards"],
            "smoke": group["group_id"] in smoke_ids,
        })
    write_jsonl(out / "rr1_groups.jsonl", anon_groups)
    weights = {}
    counts = Counter(stratum_of(group) for group in selected_groups)
    avail = Counter(row["stratum"] for row in eligibility if row["ok"])
    for key, taken in counts.items():
        weights[key] = (avail[key] / taken) if taken else None
    status = "RR1-A-READY" if n_main >= 20 and not trainer["advantage_unverified"] else "HOLD-REPLAY-DATA"
    if n_main < 20:
        status = "HOLD-REPLAY-DATA"
    frozen = {
        "created_utc": utc_now(),
        "status": status,
        "seed": seed,
        "inputs": inputs,
        "n_complete_groups_run": audit["n_complete"],
        "n_selected": len(selected_groups),
        "n_main_groups": n_main,
        "selected_ids": selected,
        "original_rr0_ids": rr0_ids,
        "replacements": replacements,
        "backup_order": backups,
        "smoke_ids": smoke_ids,
        "eligibility": eligibility,
        "identity_audit": identity,
        "trainer": trainer,
        "stratum_weights": weights,
        "n_jobs": len(all_jobs),
        "n_measure_jobs": sum(1 for job in jobs if job["measure"]),
        "n_reused_points": sum(1 for row in reuse_rows if row.get("reusable")),
        "n_reuse_rows": len(reuse_rows),
        "jobs_sha256": sha256_file(out / "rr1_jobs.jsonl"),
        "groups_sha256": sha256_file(out / "rr1_groups.jsonl"),
        "reuse_sha256": sha256_file(out / "rr1_reuse_ledger.jsonl"),
        "formulas_frozen": True,
        "holdout_rule": "v5-15.3-A3",
        "primary_k": 2,
        "k2_points": list(K2_POINTS),
        "gates": ["GO-REPLAY", "GO-QUANT", "GO-FIXED / HOLD-QUANT", "HOLD-REPLAY", "STOP-REPLAY"],
        "budget": {"device": "npu:0", "smoke_cap_hours": 1.5, "total_cap_hours": 5.18},
        "historical_readonly": True,
        "candidate_code_executed": False,
    }
    write_json(out / "rr1_frozen.json", frozen)
    public = {
        **{key: frozen[key] for key in frozen if key not in ("eligibility", "trainer", "identity_audit")},
        "eligibility_counts": dict(Counter(row["reason"] or "ok" for row in eligibility)),
        "trainer_unverified": trainer["advantage_unverified"],
        "trainer_std": trainer["std"],
        "identity_ok": all(row["ok"] for row in identity),
        "contracts_public": {
            group_id: contract_public_view(contracts[group_id]) for group_id in selected if group_id in contracts
        },
    }
    write_json(out / "rr1_preflight.json", public)
    return frozen


def card_hours(results: dict) -> float:
    return sum(float(row.get("wall_s") or 0) for row in results.values()) / 3600


def load_results(out: Path) -> dict:
    """Load the full worker records. Split M/H files are archives, not the judge source."""
    results = {}
    path = out / "results"
    if path.is_dir():
        for item in path.glob("*.json"):
            results[item.name[: -len(".json")]] = read_json(item)
    return results


def measure_job(job: dict, session: str, device: str, out: Path, backend: str, mode: str | None, timeout_s: float) -> dict:
    started = time.perf_counter()
    points = job["measure_points"] or [point["input_id"] for point in job["points"]]
    record = {
        **job,
        "kind": "version",
        "backend_class": "pilot",
        "device": device,
        "module_mode": mode or job.get("module_mode") or (job.get("modes") or ["eval"])[0],
        "shapes": points,
        "s0": "s0",
        "points": job["points"],
    }
    work = out / "work" / f"{job['job_id']}.{session}"
    shutil.rmtree(work, ignore_errors=True)
    result = launch_isolated(record, backend_name=backend, timeout_s=timeout_s, work=work)
    result["module_mode"] = record["module_mode"]
    result["wall_s"] = time.perf_counter() - started
    result["session"] = session
    return result


def split_result(result: dict) -> tuple[dict, dict]:
    def take(names):
        payload = json.loads(json.dumps(result))
        status = payload.get("status") or {}
        detail = payload.get("detail") or {}
        payload["status"] = {role: {key: val for key, val in (status.get(role) or {}).items() if key in names} for role in status}
        payload["detail"] = {role: {key: val for key, val in (detail.get(role) or {}).items() if key in names} for role in detail}
        return payload

    m_names = set(ANCHORS) | set(M_POINTS) | set(P2_POINTS)
    h_names = set(H_POINTS)
    return take(m_names), take(h_names)


def measure(out: Path, phase: str, device: str, max_hours: float, total_cap: float, backend: str = "npu") -> dict:
    frozen = read_json(out / "rr1_frozen.json")
    if sha256_file(out / "rr1_jobs.jsonl") != frozen["jobs_sha256"]:
        raise SystemExit("jobs changed after freeze")
    if frozen.get("status") not in ("RR1-A-READY", "RR1-B-SMOKE", "GO-RR1-C", "RR1-C-MEASURE") and phase != "smoke":
        if frozen.get("status") != "RR1-A-READY":
            pass
    jobs = read_jsonl(out / "rr1_jobs.jsonl")
    results = load_results(out)
    smoke_ids = set(frozen["smoke_ids"])
    ledger_path = out / "rr1_budget.json"
    ledger = read_json(ledger_path) if ledger_path.is_file() else {"card_hours": 0.0, "events": []}

    def remaining_ok(cap: float) -> bool:
        return card_hours(results) < cap

    def once(job: dict, session: str, mode: str | None, cap: float) -> dict | None:
        key = f"{job['job_id']}.{session}"
        if key in results:
            return results[key]
        if not remaining_ok(cap) or not remaining_ok(total_cap):
            return None
        if job.get("child_code") and sha256_file(Path(job["child_code"])) != job["child_hash"]:
            raise SystemExit(f"candidate hash mismatch: {job['job_id']}")
        timeout = min(WORKER_TIMEOUT_S, max(30.0, (min(cap, total_cap) - card_hours(results)) * 3600))
        result = measure_job(job, session, device, out, backend, mode, timeout)
        m_part, h_part = split_result(result)
        write_json(out / "results" / f"{key}.json", result)
        write_json(out / "results_m" / f"{key}.json", m_part)
        if job.get("arm") != "control":
            write_json(out / "results_h" / f"{key}.json", h_part)
        results[key] = result
        ledger["card_hours"] = card_hours(results)
        ledger["events"].append({"key": key, "wall_s": result.get("wall_s"), "utc": utc_now()})
        write_json(ledger_path, ledger)
        child = (result.get("status") or {}).get("child") or {}
        print(f"{key} {job.get('op_id')} {result['wall_s']:.0f}s {result.get('error') or child}", flush=True)
        return result

    controls = [job for job in jobs if job["arm"] == "control"]
    for job in controls:
        result = once(job, "A", None, total_cap)
        if backend != "fake" and (result is None or not control_ok(job, result)):
            frozen["status"] = "STOP-REPLAY-HARNESS"
            write_json(out / "rr1_frozen.json", frozen)
            raise SystemExit(f"{job['job_id']} control mismatch")

    if phase == "smoke":
        target = [job for job in jobs if job.get("group_id") in smoke_ids and job.get("measure")]
        cap = min(max_hours, total_cap)
    elif phase == "remaining":
        target = [job for job in jobs if job.get("group_id") not in smoke_ids and job.get("measure")]
        cap = total_cap
    else:
        raise SystemExit(f"unknown phase {phase}")

    for job in target:
        first = once(job, "A", job.get("module_mode"), cap)
        if first is None:
            break
        raw = {(point): ((first.get("status") or {}).get("child") or {}).get(point) for point in job["measure_points"]}
        need_b = any(raw.get(point) in FAILS for point in job["measure_points"]) or needs_retest(job["job_id"], raw)
        if need_b and "status" in first:
            second = once(job, "B", first.get("module_mode"), cap)
            if second is None:
                break

    hours = card_hours(results)
    payload = {
        "created_utc": utc_now(),
        "phase": phase,
        "card_hours": hours,
        "n_results": len(results),
        "device": device,
        "backend": backend,
    }
    write_json(out / f"rr1_measure_{phase}.json", payload)
    return payload


def _merge_labels(job: dict, results: dict) -> dict:
    a = results.get(f"{job['job_id']}.A")
    b = results.get(f"{job['job_id']}.B")
    judged = judge_member(job, a, b, job.get("reused") or {})
    return judged


def score(out: Path) -> dict:
    frozen = read_json(out / "rr1_frozen.json")
    jobs = read_jsonl(out / "rr1_jobs.jsonl")
    groups_meta = {row["group_id"]: row for row in read_jsonl(out / "rr1_groups.jsonl")}
    results = load_results(out)
    members = []
    for job in jobs:
        if job["arm"] == "control":
            continue
        judged = _merge_labels(job, results) if job.get("measure") else {
            "job_id": job["job_id"], "decidable": True, "labels": {}, "reason": "kept_production", "measure": False,
        }
        members.append({**job, **judged})
    by_group = defaultdict(list)
    for row in members:
        by_group[row["group_id"]].append(row)
    group_rows = []
    member_rows = []
    for group_id, rows in by_group.items():
        rows = sorted(rows, key=lambda item: item["rollout"])
        meta = groups_meta[group_id]
        complete = all((not row.get("measure")) or row.get("decidable") for row in rows) and len(rows) == GROUP_SIZE
        labels = [row.get("labels") or {} for row in rows]
        arms = {}
        if complete:
            for arm in ("R0", "R1-K1", "R1-K2", "R2-K2", "R3-REF4", "R_H", "R_H_GATE"):
                values = [arm_reward(row, row.get("labels"), arm) for row in rows]
                if any(value is None for value in values):
                    complete = False
                    break
                arms[arm] = values
        concordance = {}
        tau = {}
        if complete:
            for arm in ("R0", "R1-K1", "R1-K2", "R2-K2", "R3-REF4"):
                concordance[arm] = pairwise_concordance(arms[arm], arms["R_H"])
                tau[arm] = kendall_tau_b(arms[arm], arms["R_H"])
            advantages = {arm: trainer_advantages(arms[arm], "float32") for arm in arms}
        else:
            advantages = {}
        contrast = False
        if complete:
            contrast = any(abs(a - b) > 1e-12 for a, b in zip(arms["R1-K2"], arms["R2-K2"]))
        group_rows.append({
            "group_id": group_id,
            "stratum": meta.get("stratum"),
            "family": meta.get("family"),
            "same_reward": meta.get("same_reward"),
            "smoke": meta.get("smoke"),
            "complete": complete,
            "n_measure": meta.get("n_measure"),
            "concordance": {arm: (concordance.get(arm) or {}).get("concordance") for arm in concordance},
            "n_ref_pairs": (concordance.get("R0") or {}).get("n_pairs"),
            "no_reference_order": (concordance.get("R0") or {}).get("no_reference_order"),
            "tau": tau,
            "zero_advantage": {arm: all(abs(value) < 1e-12 for value in advantages.get(arm) or [1]) for arm in advantages},
            "quant_contrast": contrast,
            "rewards": arms,
            "advantages": advantages,
        })
        for row, lab in zip(rows, labels):
            member_rows.append({
                "group_id": group_id,
                "rollout": row["rollout"],
                "measure": row.get("measure"),
                "decidable": row.get("decidable"),
                "reason": row.get("reason"),
                "r0": row.get("logged_reward"),
                "q_k2": q_of(lab, K2_POINTS) if row.get("measure") else None,
                "q_h": q_of(lab, H_POINTS) if row.get("measure") else None,
                "labels": lab if row.get("measure") else None,
            })
    complete_groups = [row for row in group_rows if row["complete"] and not row.get("no_reference_order")]
    order_groups = [row for row in group_rows if row["complete"] and not row.get("no_reference_order") and row.get("n_ref_pairs")]
    weights = frozen.get("stratum_weights") or {}
    for row in group_rows:
        if row["complete"] and row.get("concordance"):
            row["delta_r1"] = None if row["concordance"].get("R1-K2") is None or row["concordance"].get("R0") is None else row["concordance"]["R1-K2"] - row["concordance"]["R0"]
            row["delta_r2"] = None if row["concordance"].get("R2-K2") is None or row["concordance"].get("R0") is None else row["concordance"]["R2-K2"] - row["concordance"]["R0"]
            row["delta_quant"] = None if row["concordance"].get("R2-K2") is None or row["concordance"].get("R1-K2") is None else row["concordance"]["R2-K2"] - row["concordance"]["R1-K2"]
    boot_src = [row for row in group_rows if row.get("delta_r1") is not None and not row.get("no_reference_order")]
    delta_r1 = stratified_bootstrap(boot_src, "delta_r1", weights)
    delta_r2 = stratified_bootstrap(boot_src, "delta_r2", weights)
    delta_q = stratified_bootstrap(boot_src, "delta_quant", weights)
    # net correction: high original reward, H not full pass, arm lowers reward
    tp = fp = 0
    for row in members:
        if not row.get("measure") or not row.get("decidable"):
            continue
        qh = q_of(row.get("labels") or {}, H_POINTS)
        if qh is None:
            continue
        r1 = arm_reward(row, row.get("labels"), "R1-K2")
        high = float(row["logged_reward"]) >= HIGH_REWARD
        failed_h = qh < 1.0
        lowered = r1 is not None and r1 < float(row["logged_reward"]) - 1e-12
        if high and failed_h and lowered:
            tp += 1
        if (not failed_h) and lowered:
            fp += 1
    n_complete = sum(1 for row in group_rows if row["complete"])
    n_order = len(order_groups)
    hours = card_hours(results)
    pre = (
        n_complete >= 20
        and n_order >= 12
        and not frozen.get("trainer", {}).get("advantage_unverified")
        and hours > 0
    )
    summary = {
        "created_utc": utc_now(),
        "n_planned_groups": len(group_rows),
        "n_complete_groups": n_complete,
        "n_reference_order_groups": n_order,
        "delta_r1": delta_r1,
        "delta_r2": delta_r2,
        "delta_quant": delta_q,
        "n_quant_contrast_groups": sum(1 for row in group_rows if row.get("quant_contrast")),
        "net_correction": tp - fp,
        "tp": tp,
        "fp": fp,
        "card_hours": hours,
        "preconditions_ok": pre,
        "advantage_unverified": frozen.get("trainer", {}).get("advantage_unverified"),
        "unweighted_concordance": {
            arm: (
                sum(row["concordance"][arm] for row in order_groups if row["concordance"].get(arm) is not None)
                / max(1, sum(1 for row in order_groups if row["concordance"].get(arm) is not None))
            )
            for arm in ("R0", "R1-K2", "R2-K2", "R3-REF4")
        },
    }
    summary["gate"] = decide_gate(summary)
    write_json(out / "rr1_summary.json", summary)
    write_jsonl(out / "rr1_group_metrics.jsonl", group_rows)
    write_jsonl(out / "rr1_member_rewards.jsonl", member_rows)
    return summary


def smoke_cost(out: Path) -> dict:
    frozen = read_json(out / "rr1_frozen.json")
    jobs = read_jsonl(out / "rr1_jobs.jsonl")
    results = load_results(out)
    smoke_ids = set(frozen["smoke_ids"])
    smoke_jobs = [job for job in jobs if job.get("group_id") in smoke_ids and job.get("measure")]
    judged = [_merge_labels(job, results) for job in smoke_jobs]
    complete_groups = 0
    for group_id in smoke_ids:
        rows = [row for row, job in zip(judged, smoke_jobs) if job["group_id"] == group_id]
        group_jobs = [job for job in jobs if job.get("group_id") == group_id]
        measured_ok = all(row.get("decidable") for row in rows) if rows else True
        if measured_ok:
            complete_groups += 1
    hours = card_hours(results)
    walls = [float(row.get("wall_s") or 0) for key, row in results.items() if not key.startswith("control-")]
    conservative = (sorted(walls)[int(0.8 * (len(walls) - 1))] if walls else 40.0)
    remaining_jobs = [job for job in jobs if job.get("measure") and job.get("group_id") not in smoke_ids]
    # A for each remaining measure job, plus ~20% B.
    predicted_workers = int(round(len(remaining_jobs) * 1.2))
    predicted_hours = predicted_workers * conservative / 3600
    projected = hours + 1.10 * predicted_hours
    controls_ok = all(
        control_ok(job, results.get(f"{job['job_id']}.A") or {})
        for job in jobs if job["arm"] == "control"
    )
    go = controls_ok and complete_groups >= 3 and projected <= frozen["budget"]["total_cap_hours"] and hours <= frozen["budget"]["smoke_cap_hours"]
    payload = {
        "created_utc": utc_now(),
        "controls_ok": controls_ok,
        "smoke_groups": list(smoke_ids),
        "complete_smoke_groups": complete_groups,
        "n_smoke_measure_jobs": len(smoke_jobs),
        "n_decidable_smoke_jobs": sum(1 for row in judged if row.get("decidable")),
        "card_hours": hours,
        "smoke_cap_hours": frozen["budget"]["smoke_cap_hours"],
        "conservative_worker_s": conservative,
        "remaining_measure_jobs": len(remaining_jobs),
        "predicted_remaining_hours": predicted_hours,
        "projected_total_with_margin": projected,
        "total_cap_hours": frozen["budget"]["total_cap_hours"],
        "decision": "GO-RR1-C" if go else ("HOLD-REPLAY-BUDGET" if projected > frozen["budget"]["total_cap_hours"] else "HOLD-REPLAY"),
        "needed_card_hours_if_hold": projected,
        "note": "Smoke scoring of reward arms is intentionally omitted.",
    }
    write_json(out / "rr1_smoke_cost.json", payload)
    return payload


def contract_worker(reference: Path, out: Path, frozen_m: Path | None) -> None:
    frozen = read_json(frozen_m) if frozen_m and frozen_m.is_file() else None
    try:
        contract = build_rr1_contract(reference, frozen)
    except Exception as exc:  # noqa: BLE001
        contract = {"ok": False, "holdout_ok": False, "reason": "reference_error", "error": f"{type(exc).__name__}: {exc}"[:500]}
    write_json(out, contract)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    prep.add_argument("--p2-pilot", type=Path, default=DEFAULT_P2)
    prep.add_argument("--rr0-dir", type=Path, default=DEFAULT_RR0)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=SEED)
    prep.add_argument("--device", default="cpu")
    meas = sub.add_parser("measure")
    meas.add_argument("--out", type=Path, required=True)
    meas.add_argument("--phase", choices=["smoke", "remaining"], required=True)
    meas.add_argument("--device", default="npu:0")
    meas.add_argument("--max-hours", type=float, default=1.5)
    meas.add_argument("--total-cap", type=float, default=5.18)
    meas.add_argument("--backend", default="npu")
    sc = sub.add_parser("score")
    sc.add_argument("--out", type=Path, required=True)
    sm = sub.add_parser("smoke-cost")
    sm.add_argument("--out", type=Path, required=True)
    worker = sub.add_parser("contract-worker")
    worker.add_argument("--reference", type=Path, required=True)
    worker.add_argument("--out", type=Path, required=True)
    worker.add_argument("--frozen-m", type=Path)
    args = parser.parse_args()
    if args.cmd == "prepare":
        payload = prepare(args.run_dir, args.p2_pilot, args.rr0_dir, args.out, args.seed)
        print(json.dumps({key: payload[key] for key in payload if key not in ("eligibility", "trainer", "identity_audit")}, indent=2, ensure_ascii=False))
    elif args.cmd == "measure":
        payload = measure(args.out, args.phase, args.device, args.max_hours, args.total_cap, args.backend)
        print(json.dumps(payload, indent=2))
        if args.phase == "smoke":
            print(json.dumps(smoke_cost(args.out), indent=2))
    elif args.cmd == "score":
        print(json.dumps(score(args.out), indent=2, ensure_ascii=False))
    elif args.cmd == "smoke-cost":
        print(json.dumps(smoke_cost(args.out), indent=2))
    elif args.cmd == "contract-worker":
        contract_worker(args.reference, args.out, args.frozen_m)


if __name__ == "__main__":
    main()
