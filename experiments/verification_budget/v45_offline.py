"""Offline Z0–Z2 attribution for V4.5.

Reads the frozen V4 source run and the P2 audit. Does not execute candidate
kernels, launch NPU measurement, generate a new cohort, or start RL.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import struct
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.verification_budget.v4_protocol import calibrated_reward, screen as screen_gate

SCHEMA_VERSION = "v45.z.1"
ZERO = 1e-6
REPLAY_ATOL = 1e-5
TAU = math.log(1.03)
LN_101 = math.log(1.01)
LN_105 = math.log(1.05)
LN_110 = math.log(1.10)
FALLBACK_DELTA = 0.18438441588973586
IDS = tuple(f"{stratum}-{offset}" for stratum in ("small", "medium", "large") for offset in range(4))
COMMON = ("small-0", "medium-0", "large-0")
ALIGNED = COMMON
STRATA = ("small", "medium", "large")
EPS = 1e-6
CONFIG_HASH = "0b588af650fec2cd8fcaed4c0d3c4983d6d1beef53cd4c4b71cb1b92c3b8f539"
PRIMARY_GEMV = "5a8204a0"
SWEEP_BANDS = (
    ("0", 0.0),
    ("ln1.01", LN_101),
    ("ln1.03", TAU),
    ("ln1.05", LN_105),
    ("ln1.10", LN_110),
    ("family_delta", None),
    ("matched_aa", None),
)

ZERO_FOCUS = (
    "level1/5_Tanh.py",
    "level1/1_Matrix_scalar_multiplication.py",
    "level1/11_L1Norm_.py",
    "level1/8_Softmax.py",
    "level1/4_Sigmoid.py",
    "level1/2_ReLU.py",
    "level1/12_L2Norm_.py",
    "level2/1_Square_matrix_multiplication_.py",
    "level1/29_HuberLoss.py",
    "level3/3_Gemm_BatchNorm_GELU_ReLU.py",
    "level2/7_BatchNorm.py",
)
DUAL_PASS_FOCUS = ZERO_FOCUS[:8]
NONZERO_FOCUS = (
    "level1/28_MSELoss.py",
    "level1/9_LogSoftmax.py",
    "level1/23_Argmin_over_a_dimension.py",
    "level1/22_Argmax_over_a_dimension.py",
    "level2/4_Matrix_vector_multiplication_.py",
    "level2/10_CrossEntropyLoss.py",
)
UNRESOLVED_FOCUS = (
    "level3/6_Matmul_Dropout_Softmax.py",
    "level2/9_RMSNorm_.py",
    "level1/20_Mean_reduction_over_a_dimension.py",
    "level1/24_Min_reduction_over_a_dimension.py",
    "level2/3_Batched_matrix_multiplication.py",
    "level1/26_cumprod.py",
    "level1/30_HingeLoss.py",
)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload) -> None:
    atomic_write(path, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    os.replace(temporary, path)


def sign_adv(value: float | None) -> int | None:
    if value is None or not math.isfinite(value):
        return None
    if value > ZERO:
        return 1
    if value < -ZERO:
        return -1
    return 0


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def grpo_pair(score_0: float, score_1: float, eps: float = EPS) -> list[float]:
    """Two-member GRPO with sample std, matching the frozen FP32 dump."""
    left, right = f32(score_0), f32(score_1)
    mean = f32((left + right) / 2.0)
    delta_0, delta_1 = f32(left - mean), f32(right - mean)
    std = f32(math.sqrt(f32(delta_0 * delta_0 + delta_1 * delta_1)))
    if std == 0.0:
        return [0.0, 0.0]
    denom = f32(std + eps)
    return [f32(delta_0 / denom), f32(delta_1 / denom)]


def member_status(statuses: dict[str, str], input_ids: tuple[str, ...] = IDS) -> str:
    seen = []
    for input_id in input_ids:
        status = statuses.get(input_id)
        if status is None:
            return "unknown"
        seen.append(status)
    if any(status == "unknown" for status in seen):
        return "unknown"
    if any(status == "invalid" for status in seen):
        return "invalid"
    if any(status == "compile_fail" for status in seen):
        return "compile_fail"
    if any(status == "wrong" for status in seen):
        return "wrong"
    if seen and all(status == "pass" for status in seen):
        return "pass"
    return "unknown"


def point_median(blocks: dict[str, list[float]], input_id: str, n_blocks: int) -> float | None:
    samples = list(blocks.get(input_id) or [])[:n_blocks]
    if len(samples) < n_blocks:
        return None
    return median(samples)


def aggregate_log_speed(point_speed: dict[str, float | None], input_ids: tuple[str, ...]) -> float | None:
    by_stratum: dict[str, list[float]] = defaultdict(list)
    for input_id in input_ids:
        value = point_speed.get(input_id)
        if value is None:
            return None
        by_stratum[input_id.split("-", 1)[0]].append(value)
    needed = {item.split("-", 1)[0] for item in input_ids}
    if set(by_stratum) != needed:
        return None
    # V4 dense path: mean within stratum, then equal stratum weights.
    return sum(sum(values) / len(values) for values in by_stratum.values()) / len(by_stratum)


def weighted_gap(point_d: dict[str, float], input_ids: tuple[str, ...]) -> tuple[float | None, float | None]:
    values = []
    abs_values = []
    by_stratum: dict[str, list[float]] = defaultdict(list)
    by_stratum_abs: dict[str, list[float]] = defaultdict(list)
    for input_id in input_ids:
        if input_id not in point_d:
            return None, None
        gap = point_d[input_id]
        by_stratum[input_id.split("-", 1)[0]].append(gap)
        by_stratum_abs[input_id.split("-", 1)[0]].append(abs(gap))
        values.append(gap)
        abs_values.append(abs(gap))
    if not values:
        return None, None
    d_h = sum(sum(items) / len(items) for items in by_stratum.values()) / len(by_stratum)
    m_h = sum(sum(items) / len(items) for items in by_stratum_abs.values()) / len(by_stratum_abs)
    return d_h, m_h


def score_rcal(statuses: list[str], speeds: list[float | None], delta: float) -> dict:
    if any(status == "unknown" for status in statuses):
        return {"ok": False, "reason": "unknown_member_status"}
    try:
        rewards = calibrated_reward(statuses, speeds, delta)
    except ValueError as exc:
        return {"ok": False, "reason": str(exc)}
    advantages = grpo_pair(rewards[0], rewards[1]) if len(rewards) == 2 else None
    return {"ok": True, "status": statuses, "log_speed": speeds, "reward": rewards, "advantage": advantages}


def session_point_speeds(member: dict, n_blocks: int) -> dict[str, float | None]:
    return {input_id: point_median(member.get("blocks") or {}, input_id, n_blocks) for input_id in IDS}


def paired_point_gaps(left: dict, right: dict, n_blocks: int) -> dict[str, float]:
    gaps = {}
    left_s = session_point_speeds(left, n_blocks)
    right_s = session_point_speeds(right, n_blocks)
    for input_id in IDS:
        if left_s[input_id] is None or right_s[input_id] is None:
            continue
        gaps[input_id] = left_s[input_id] - right_s[input_id]
    return gaps


def block_pair_gaps(left: dict, right: dict) -> dict[str, list[float]]:
    out = {}
    for input_id in IDS:
        a = list((left.get("blocks") or {}).get(input_id) or [])
        b = list((right.get("blocks") or {}).get(input_id) or [])
        n = min(len(a), len(b))
        if n:
            out[input_id] = [a[i] - b[i] for i in range(n)]
    return out


def first_fail(member: dict) -> str:
    for input_id in IDS:
        status = (member.get("status") or {}).get(input_id)
        if status and status != "pass":
            return f"{input_id}:{status}"
    return ""


def load_session(audit: Path, op_id: str, session: str) -> dict | None:
    path = audit / "p2/sessions" / op_id.replace("/", "_") / f"{session}.json"
    if not path.is_file():
        return None
    payload = read_json(path)
    if not payload.get("complete"):
        return None
    return payload


def file_record(path: Path, role: str) -> dict:
    record = {"role": role, "path": str(path), "exists": path.exists()}
    if path.is_file():
        record["sha256"] = sha256_file(path)
        record["bytes"] = path.stat().st_size
        if path.suffix == ".jsonl":
            record["rows"] = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        elif path.suffix == ".csv":
            record["rows"] = max(0, sum(1 for _ in path.open(encoding="utf-8")) - 1)
    elif path.is_dir():
        record["entries"] = len(list(path.iterdir()))
    return record


def inventory(src: Path, audit: Path, out: Path) -> dict:
    expected = {
        "src_trainer": src / "p2/trainer_advantages.json",
        "src_screen": src / "p2/screen.jsonl",
        "src_gate": src / "p2/gate.json",
        "src_task_config": src / "p2/task_config.yaml",
        "audit_contracts": audit / "p0/contracts.jsonl",
        "audit_recipe": audit / "p2/fixed_recipe.json",
        "audit_screen": audit / "p2/screen.jsonl",
        "audit_profile": audit / "p2/group_profile.csv",
        "audit_reuse": audit / "p2/reuse.csv",
        "audit_groups": audit / "p2/groups.jsonl",
        "audit_candidates": audit / "p2/candidates.jsonl",
        "audit_causes": audit / "p2/causes.csv",
        "audit_ablations": audit / "p2/ablations.csv",
        "audit_action_value": audit / "p2/action_value.csv",
        "audit_gate": audit / "p2/gate.json",
        "audit_reference_cases": audit / "p2/reference_cases.jsonl",
        "audit_sessions": audit / "p2/sessions",
        "audit_manifest": audit / "manifest.json",
        "missing_cases": audit / "p2/cases.jsonl",
        "missing_blocks": audit / "p2/blocks.jsonl",
        "missing_costs": audit / "p2/costs.jsonl",
    }
    files = {name: file_record(path, name) for name, path in expected.items()}
    recipe = read_json(audit / "p2/fixed_recipe.json") if (audit / "p2/fixed_recipe.json").is_file() else {}
    manifest = read_json(audit / "manifest.json") if (audit / "manifest.json").is_file() else {}
    sessions = {}
    session_root = audit / "p2/sessions"
    if session_root.is_dir():
        for directory in sorted(session_root.iterdir()):
            sessions[directory.name] = sorted(item.name for item in directory.iterdir())
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now(),
        "src": str(src),
        "audit": str(audit),
        "out": str(out),
        "expected_config_hash": CONFIG_HASH,
        "observed_config_hash": manifest.get("config_hash"),
        "config_hash_match": manifest.get("config_hash") == CONFIG_HASH,
        "files": files,
        "missing_tables": [name for name, row in files.items() if name.startswith("missing_") and not row["exists"]],
        "sessions": sessions,
        "deltas": recipe.get("deltas"),
        "aa_ops": sorted((recipe.get("aa") or {}).keys()),
        "notes": [
            "p2/cases.jsonl, blocks.jsonl and costs.jsonl were not written; session JSON holds per-input status and paired log-speed blocks.",
            "A/A exists only for the four pilot operators.",
            "Original response_mask tensors were not dumped.",
            "V4 gate.json is read-only and is not rewritten.",
        ],
        "code": {
            "v45_offline.py": sha256_file(Path(__file__)),
            "v4_protocol.py": sha256_file(REPO / "experiments/verification_budget/v4_protocol.py"),
            "p2_score.py": sha256_file(REPO / "experiments/verification_budget/p2_score.py"),
        },
    }
    write_json(out / "z/inventory.json", payload)
    return payload


def _csv_map(rows: list[dict], key: str = "op_id") -> dict[str, dict]:
    return {row[key]: row for row in rows}


def _float(value):
    if value in (None, ""):
        return None
    return float(value)


def production_eval(candidate: dict) -> dict:
    artifact = Path(candidate.get("artifact_path") or "")
    result_path = artifact / "final-eval/result.json"
    payload = read_json(result_path) if result_path.is_file() else {}
    metadata = payload.get("metadata") or {}
    return {
        "path": str(result_path) if result_path.is_file() else "",
        "correctness": payload.get("correctness"),
        "decoy_kernel": payload.get("decoy_kernel"),
        "compiled": payload.get("compiled"),
        "speedup": payload.get("speedup"),
        "decoy_violations": metadata.get("decoy_violations") or [],
        "correctness_trials": metadata.get("correctness_trials"),
    }


def prompt_record(candidate: dict) -> dict:
    artifact = Path(candidate.get("artifact_path") or "")
    instructions = artifact / "INSTRUCTIONS.md"
    text = instructions.read_text(encoding="utf-8", errors="replace") if instructions.is_file() else ""
    lowered = text.lower()
    markers = [marker for marker in ("any shape", "arbitrary shape", "dynamic shape", "multiple shape") if marker in lowered]
    reference = artifact / "reference.py"
    ref_text = reference.read_text(encoding="utf-8", errors="replace") if reference.is_file() else ""
    ref_markers = [marker for marker in ("any shape", "arbitrary shape") if marker in ref_text.lower()]
    return {
        "instructions_path": str(instructions) if instructions.is_file() else "",
        "user_prompt_dynamic_markers": markers,
        "reference_dynamic_markers": ref_markers,
        "reference_sha256": sha256_file(reference) if reference.is_file() else "",
    }


def classify_zero(
    *,
    unresolved: bool,
    statuses_a: list[str],
    statuses_b: list[str],
    d_a: float | None,
    d_b: float | None,
    m_a: float | None,
    m_b: float | None,
    point_a: dict[str, float],
    point_b: dict[str, float],
    delta: float,
    tau: float,
    matched_aa: bool,
) -> dict:
    labels = []
    if unresolved or any(status == "unknown" for status in statuses_a + statuses_b):
        return {"primary": "UNKNOWN", "aux": ["missing_or_unknown_status"], "recoverable": "no"}
    if statuses_a == statuses_b and statuses_a[0] == statuses_a[1] and statuses_a[0] != "pass":
        return {"primary": "SAME_FAILURE", "aux": labels, "recoverable": "no_should_not_force_rank"}
    both_pass = statuses_a == ["pass", "pass"] and statuses_b == ["pass", "pass"]
    if not both_pass:
        if statuses_a != statuses_b:
            return {"primary": "UNSTABLE", "aux": ["status_differs_across_sessions"], "recoverable": "unknown"}
        return {"primary": "REWARD_TIE", "aux": ["status_or_mapping_collapsed"], "recoverable": "depends_on_gate"}
    if d_a is None or d_b is None:
        return {"primary": "UNKNOWN", "aux": ["missing_speed"], "recoverable": "unknown"}
    sign_a, sign_b = sign_adv(d_a), sign_adv(d_b)
    if sign_a != sign_b:
        labels.append("session_sign_flip")
        primary = "UNSTABLE"
    else:
        primary = None
    opposite_a = _stable_opposite(point_a, tau)
    opposite_b = _stable_opposite(point_b, tau)
    if opposite_a and opposite_b:
        labels.append("shape_cross_both_sessions")
        if primary is None and abs(d_a) <= delta and abs(d_b) <= delta:
            primary = "SHAPE_CROSS"
    elif opposite_a or opposite_b:
        labels.append("shape_cross_one_session")
    same_dir = sign_a == sign_b and sign_a != 0
    exceeds_tau = abs(d_a) > tau and abs(d_b) > tau
    inside_delta = abs(d_a) <= delta and abs(d_b) <= delta
    if primary is None and same_dir and exceeds_tau and inside_delta:
        if matched_aa:
            primary = "BAND_SUPPRESSED"
        else:
            primary = "BAND_SUPPRESSED"
            labels.append("suspected_no_matched_aa")
    if primary is None:
        local_sep = any(abs(gap) > tau for gap in list(point_a.values()) + list(point_b.values()))
        if abs(d_a) <= tau and abs(d_b) <= tau and not local_sep:
            primary = "NEAR_TIE"
        elif abs(d_a) <= tau and abs(d_b) <= tau:
            primary = "NEAR_TIE"
            labels.append("local_point_exceeds_tau")
        elif not same_dir:
            primary = "UNSTABLE"
        else:
            primary = "NEAR_TIE"
            labels.append("aggregate_below_family_delta")
    recoverable = "no"
    if primary == "BAND_SUPPRESSED" and "suspected_no_matched_aa" not in labels:
        recoverable = "yes_if_threshold_lowered"
    elif primary == "BAND_SUPPRESSED":
        recoverable = "pending_matched_aa"
    elif primary == "SHAPE_CROSS":
        recoverable = "deployment_tie_may_be_reasonable"
    return {"primary": primary, "aux": labels, "recoverable": recoverable, "M_A": m_a, "M_B": m_b}


def _stable_opposite(point_d: dict[str, float], tau: float) -> bool:
    pos = [key for key, gap in point_d.items() if gap > tau]
    neg = [key for key, gap in point_d.items() if gap < -tau]
    return bool(pos) and bool(neg)


def shape_effect(statuses: list[dict], members: list[dict], n_blocks: int) -> dict:
    aligned_status = [member_status(member["status"], ALIGNED) for member in members]
    full_status = [member_status(member["status"], IDS) for member in members]
    first = [first_fail(member) for member in members]
    winner_change = False
    aligned_d = None
    full_d = None
    if aligned_status == ["pass", "pass"]:
        gaps = paired_point_gaps(members[0], members[1], n_blocks)
        aligned_d, _ = weighted_gap({key: gaps[key] for key in ALIGNED if key in gaps}, ALIGNED)
    if full_status == ["pass", "pass"]:
        gaps = paired_point_gaps(members[0], members[1], n_blocks)
        full_d, _ = weighted_gap(gaps, IDS)
        if aligned_d is not None and full_d is not None and sign_adv(aligned_d) != sign_adv(full_d) and sign_adv(aligned_d) and sign_adv(full_d):
            winner_change = True
    both_fail_full = full_status[0] != "pass" and full_status[1] != "pass"
    anchor_pass_then_fail = aligned_status == ["pass", "pass"] and full_status != ["pass", "pass"]
    return {
        "aligned_status": aligned_status,
        "full_status": full_status,
        "first_fail": first,
        "aligned_D": aligned_d,
        "full_D": full_d,
        "winner_change": winner_change,
        "anchor_proxy_pass_then_fail": anchor_pass_then_fail,
        "both_fail_full": both_fail_full,
        "seed_vs_shape": "confounded_one_seed_per_shape",
    }


def replay_session(payload: dict, spec_inputs: tuple[str, ...], check_inputs: tuple[str, ...], n_blocks: int, delta: float) -> dict:
    members = sorted(payload["members"], key=lambda row: int(row["session_index"]))
    statuses = [member_status(member["status"], check_inputs) for member in members]
    speeds = []
    for member, status in zip(members, statuses):
        if status != "pass":
            speeds.append(None)
            continue
        point = {input_id: point_median(member.get("blocks") or {}, input_id, n_blocks) for input_id in spec_inputs}
        speeds.append(aggregate_log_speed(point, spec_inputs))
        if speeds[-1] is None:
            return {"ok": False, "reason": "missing_speed_block", "status": statuses}
    scored = score_rcal(statuses, speeds, delta)
    scored["members"] = [member["candidate_id"] for member in members]
    return scored


def f3_check_inputs(op: dict, budget: float) -> tuple[str, ...] | None:
    chosen = list(COMMON)
    spec_cost = _prefix_cost(op, tuple(chosen))
    if spec_cost > budget + 1e-9:
        return None
    boundary = tuple(f"{stratum}-{offset}" for stratum in ("large", "medium", "small") for offset in (1, 2, 3))
    for input_id in boundary:
        trial = tuple(chosen + [input_id])
        if _prefix_cost(op, trial) > budget + 1e-9:
            break
        chosen.append(input_id)
    return tuple(chosen)


def _prefix_cost(op: dict, check_inputs: tuple[str, ...]) -> float:
    cost = float(op.get("compile_s") or 0.0)
    for input_id in check_inputs:
        cost += float((op.get("check_s") or {}).get(input_id, 0.0))
    for input_id in COMMON:
        blocks = (op.get("block_s") or {}).get(input_id) or []
        cost += sum(float(value) for value in blocks[:1])
    return cost


def assemble_costs(payloads: dict[str, dict]) -> dict:
    check_s: dict[str, float] = {}
    block_s: dict[str, list] = {}
    compile_s = 0.0
    for payload in payloads.values():
        compile_s = max(compile_s, float(payload.get("compile_s") or 0.0))
        for key, value in (payload.get("check_s") or {}).items():
            check_s[key] = max(check_s.get(key, 0.0), float(value))
        for key, values in (payload.get("block_s") or {}).items():
            current = block_s.get(key)
            if current is None or sum(values) > sum(current):
                block_s[key] = list(values)
    return {"compile_s": compile_s, "check_s": check_s, "block_s": block_s}


def attribute(src: Path, audit: Path, out: Path) -> dict:
    recipe = read_json(audit / "p2/fixed_recipe.json")
    deltas = recipe["deltas"]
    budgets = recipe["budgets"]
    screen = {row["op_id"]: row for row in read_jsonl(audit / "p2/screen.jsonl")}
    profile = _csv_map(read_csv(audit / "p2/group_profile.csv"))
    reuse = _csv_map(read_csv(audit / "p2/reuse.csv"))
    groups = read_jsonl(audit / "p2/groups.jsonl")
    candidates = read_jsonl(audit / "p2/candidates.jsonl")
    contracts = {row["op_id"]: row for row in read_jsonl(audit / "p0/contracts.jsonl")}
    refs = read_jsonl(audit / "p2/reference_cases.jsonl")
    trainer = read_json(src / "p2/trainer_advantages.json")
    pad_rows = [row for row in trainer["rows"] if str(row.get("uid", "")).startswith("pad") or row.get("advantage") is None]
    screen_ops = [row["op_id"] for row in read_csv(audit / "p2/reuse.csv") if row["role"] == "screen"]
    if len(screen_ops) != 24:
        raise SystemExit(f"expected 24 screen ops, found {len(screen_ops)}")

    attribution_rows = []
    per_shape_rows = []
    unresolved_rows = []
    evidence = {"ops": {}, "pad_rows": pad_rows, "secondary_groups": []}
    replay_mismatches = []

    groups_by_op = defaultdict(list)
    for row in groups:
        if row.get("op_id") in set(screen_ops):
            groups_by_op[row["op_id"]].append(row)

    for op_id in screen_ops:
        family = reuse[op_id]["family"]
        delta = float(deltas[family])
        delta_source = "pilot_family_max" if family in {"elementwise", "reduce", "norm", "gemm"} else "fallback_max_pilot_delta"
        if family in {"elementwise", "reduce", "norm", "gemm"}:
            # elementwise/norm/reduce/gemm deltas were frozen from the matching pilot family.
            delta_source = {
                "elementwise": "pilot_Swish_max_aa",
                "reduce": "pilot_Max_max_aa",
                "norm": "pilot_Frobenius_max_aa",
                "gemm": "pilot_GemmAddReLU_max_aa",
            }[family]
        contract = contracts[op_id]
        gp = profile.get(op_id) or {}
        sc = screen[op_id]
        group_rows = groups_by_op.get(op_id) or []
        primary_group = reuse[op_id].get("source_group_id") or sc.get("group_id")
        if op_id.endswith("Matrix_vector_multiplication_.py"):
            primary = [row for row in group_rows if PRIMARY_GEMV in row.get("uid", "") or PRIMARY_GEMV in row.get("group_id", "")]
            secondary = [row for row in group_rows if row not in primary]
            evidence["secondary_groups"].extend(secondary)
            if primary:
                primary_group = primary[0]["group_id"]
        cand_rows = [row for row in candidates if row.get("group_id") == primary_group]
        cand_rows.sort(key=lambda row: int(row["session_index"]))
        published = contract.get("published_anchor") or {}
        ref_anchor = next((row for row in refs if row["op_id"] == op_id and row.get("role") != "performance"), None)
        payloads = {session: load_session(audit, op_id, session) for session in ("A", "B")}
        prompt = prompt_record(cand_rows[0]) if cand_rows else {"user_prompt_dynamic_markers": [], "reference_dynamic_markers": []}
        prod_evals = [production_eval(row) for row in cand_rows]
        prod_scores = [_float(gp.get("score_0")), _float(gp.get("score_1"))]
        prod_adv = [_float(gp.get("advantage_0")), _float(gp.get("advantage_1"))]
        if (prod_scores[0] is None or prod_adv[0] is None) and len(cand_rows) >= 2:
            prod_scores = [_float(cand_rows[0].get("actual_reward")), _float(cand_rows[1].get("actual_reward"))]
            prod_adv = [_float(cand_rows[0].get("advantage")), _float(cand_rows[1].get("advantage"))]
        production_zero = None if prod_adv[0] is None else abs(prod_adv[0]) <= ZERO and abs(prod_adv[1]) <= ZERO

        dense = {}
        fixed = {}
        session_detail = {}
        unresolved = sc.get("state") != "ok"
        unresolved_reason = sc.get("reason") or ""
        if payloads["A"] and payloads["B"]:
            costs = assemble_costs(payloads)
            f3_checks = f3_check_inputs(costs, float(budgets[family]))
            for session in ("A", "B"):
                dense[session] = replay_session(payloads[session], IDS, IDS, 8, delta)
                if f3_checks is None:
                    fixed[session] = {"ok": False, "reason": "f3_prefix_exceeds_frozen_budget"}
                else:
                    fixed[session] = replay_session(payloads[session], COMMON, f3_checks, 1, delta)
                members = sorted(payloads[session]["members"], key=lambda row: int(row["session_index"]))
                session_detail[session] = {
                    "device": payloads[session].get("device"),
                    "group_id": payloads[session].get("group_id"),
                    "statuses": [member_status(member["status"]) for member in members],
                    "point_status": [{input_id: member["status"].get(input_id) for input_id in IDS} for member in members],
                    "first_fail": [first_fail(member) for member in members],
                    "shape": shape_effect(members, members, 8),
                }
                if dense[session].get("ok") and all(status == "pass" for status in dense[session]["status"]):
                    gaps = paired_point_gaps(members[0], members[1], 8)
                    d_h, m_h = weighted_gap(gaps, IDS)
                    session_detail[session]["D"] = d_h
                    session_detail[session]["M"] = m_h
                    session_detail[session]["point_d"] = gaps
                    session_detail[session]["block_pair_std"] = {
                        input_id: (statistics.pstdev(values) if len(values) > 1 else 0.0)
                        for input_id, values in block_pair_gaps(members[0], members[1]).items()
                    }
                for member_index, member in enumerate(members):
                    point_speed = session_point_speeds(member, 8)
                    for input_id in IDS:
                        contract_input = next(item for item in contract["inputs"] if item["input_id"] == input_id)
                        other = members[1 - member_index]
                        gap = None
                        if point_speed[input_id] is not None:
                            other_speed = point_median(other.get("blocks") or {}, input_id, 8)
                            if other_speed is not None and member_index == 0:
                                gap = point_speed[input_id] - other_speed
                        per_shape_rows.append(
                            {
                                "op_id": op_id,
                                "family": family,
                                "session": session,
                                "member_index": member_index,
                                "candidate_id": member["candidate_id"],
                                "input_id": input_id,
                                "shape": json.dumps(contract_input.get("shape"), ensure_ascii=False),
                                "seed": contract_input.get("seed"),
                                "dtype": contract_input.get("dtype"),
                                "variant": (contract_input.get("constraints") or {}).get("variant"),
                                "status": member["status"].get(input_id),
                                "max_error": (member.get("max_error") or {}).get(input_id),
                                "detail": ((member.get("detail") or {}).get(input_id) or "")[:200],
                                "log_speed_median8": point_speed[input_id],
                                "d_cand0_minus_cand1": gap if member_index == 0 else "",
                                "n_blocks": len((member.get("blocks") or {}).get(input_id) or []),
                                "weight": contract_input.get("weight"),
                            }
                        )
            if sc.get("state") == "ok":
                for key, replay in (("ref_a", dense["A"]), ("ref_b", dense["B"]), ("fixed_a", fixed["A"]), ("fixed_b", fixed["B"])):
                    recorded = sc.get(key)
                    got = replay.get("advantage")
                    if not replay.get("ok") or recorded is None or got is None:
                        replay_mismatches.append({"op_id": op_id, "key": key, "reason": replay.get("reason") or "missing"})
                    else:
                        err = max(abs(a - b) for a, b in zip(recorded, got))
                        if err > REPLAY_ATOL:
                            replay_mismatches.append({"op_id": op_id, "key": key, "max_abs_error": err, "recorded": recorded, "replay": got})
        else:
            if not unresolved:
                unresolved = True
                unresolved_reason = unresolved_reason or "session_json_missing"

        dense_adv_a = (dense.get("A") or {}).get("advantage")
        dense_adv_b = (dense.get("B") or {}).get("advantage")
        fixed_adv_a = (fixed.get("A") or {}).get("advantage")
        fixed_adv_b = (fixed.get("B") or {}).get("advantage")
        dense_zero_a = None if not dense_adv_a else all(abs(value) <= ZERO for value in dense_adv_a)
        dense_zero_b = None if not dense_adv_b else all(abs(value) <= ZERO for value in dense_adv_b)
        fixed_zero_a = None if not fixed_adv_a else all(abs(value) <= ZERO for value in fixed_adv_a)
        fixed_zero_b = None if not fixed_adv_b else all(abs(value) <= ZERO for value in fixed_adv_b)

        statuses_a = (session_detail.get("A") or {}).get("statuses") or ["unknown", "unknown"]
        statuses_b = (session_detail.get("B") or {}).get("statuses") or ["unknown", "unknown"]
        point_a = (session_detail.get("A") or {}).get("point_d") or {}
        point_b = (session_detail.get("B") or {}).get("point_d") or {}
        d_a = (session_detail.get("A") or {}).get("D")
        d_b = (session_detail.get("B") or {}).get("D")
        classified = classify_zero(
            unresolved=unresolved and not (payloads["A"] and payloads["B"] and dense.get("A", {}).get("ok")),
            statuses_a=statuses_a,
            statuses_b=statuses_b,
            d_a=d_a,
            d_b=d_b,
            m_a=(session_detail.get("A") or {}).get("M"),
            m_b=(session_detail.get("B") or {}).get("M"),
            point_a=point_a,
            point_b=point_b,
            delta=delta,
            tau=TAU,
            matched_aa=False,
        )
        if sc.get("state") != "ok":
            classified = {
                "primary": "UNKNOWN",
                "aux": [unresolved_reason or "v4_unresolved"],
                "recoverable": "not_this_round",
            }
        elif dense_zero_a is False:
            classified = {
                "primary": "NONZERO",
                "aux": list(classified.get("aux") or []),
                "recoverable": "already_nonzero",
            }

        aux = list(classified.get("aux") or [])
        if production_zero is False and dense_zero_a:
            aux.append("production_nonzero_to_dense_zero")
        if production_zero and dense_zero_a is False:
            aux.append("production_zero_to_dense_nonzero")
        if gp.get("both_saturated") in {True, "True", "true"}:
            aux.append("production_both_saturated")
        if any(item.get("decoy_kernel") for item in prod_evals):
            aux.append("production_decoy_flag")
        shape_a = (session_detail.get("A") or {}).get("shape") or {}
        if shape_a.get("anchor_proxy_pass_then_fail"):
            aux.append("aligned_pass_full_fail")
        prod_correct = [row.get("correctness") for row in cand_rows]
        dense_pass = statuses_a == ["pass", "pass"]
        if prod_correct == [True, True] and not dense_pass and statuses_a[0] != "unknown":
            aux.append("production_pass_dense_fail")
        if prod_correct == [False, False] and "pass" in statuses_a:
            aux.append("production_fail_dense_partial_or_full_pass")
        if not prompt.get("user_prompt_dynamic_markers"):
            aux.append("user_prompt_no_dynamic_marker")
        if (ref_anchor or {}).get("status") == "skipped_memory_guard":
            aux.append("published_anchor_skipped_memory")
        if str(delta_source).startswith("fallback"):
            aux.append("family_delta_is_fallback_0.184")

        evidence_level = "summary_only"
        if payloads["A"] and payloads["B"]:
            evidence_level = "per_candidate_status"
            if d_a is not None:
                evidence_level = "paired_timing_and_weights"
        if evidence_level == "paired_timing_and_weights":
            # matched A/A is absent, so noise-confirmed band suppression is unavailable
            pass

        anchor_status = "published_anchor_unmeasured_on_candidates"
        if (ref_anchor or {}).get("status") == "ok":
            anchor_status = "reference_published_anchor_ok_candidates_not_remeasured"
        elif (ref_anchor or {}).get("status") == "skipped_memory_guard":
            anchor_status = "published_anchor_skipped_memory_guard"
        if contract.get("anchor") == "medium-0":
            anchor_status += ";contract_anchor_medium-0_in_performance_table"

        prod_sign = None if prod_adv[0] is None else sign_adv(prod_adv[0])
        dense_sign = None if not dense_adv_a else sign_adv(dense_adv_a[0])
        cross = "unresolved"
        if prod_sign is not None and dense_sign is not None:
            if prod_sign == 0 and dense_sign == 0:
                cross = "both_zero"
            elif prod_sign == 0 and dense_sign != 0:
                cross = "production_zero_to_dense_nonzero"
            elif prod_sign != 0 and dense_sign == 0:
                cross = "production_nonzero_to_dense_zero"
            elif prod_sign == dense_sign:
                cross = "same_sign"
            else:
                cross = "opposite_sign"

        recoverable = classified.get("recoverable")
        row = {
            "op_id": op_id,
            "family": family,
            "group_id": primary_group,
            "member_0": (cand_rows[0]["candidate_id"] if cand_rows else ""),
            "member_1": (cand_rows[1]["candidate_id"] if len(cand_rows) > 1 else ""),
            "code_hash_0": (cand_rows[0].get("code_hash") if cand_rows else ""),
            "code_hash_1": (cand_rows[1].get("code_hash") if len(cand_rows) > 1 else ""),
            "v4_state": sc.get("state"),
            "v4_reason": sc.get("reason") or "",
            "production_class": _production_class(gp, cand_rows, prod_scores, production_zero),
            "prod_score_0": prod_scores[0],
            "prod_score_1": prod_scores[1],
            "prod_adv_0": prod_adv[0],
            "prod_adv_1": prod_adv[1],
            "prod_correct_0": cand_rows[0].get("correctness") if cand_rows else "",
            "prod_correct_1": cand_rows[1].get("correctness") if len(cand_rows) > 1 else "",
            "prod_decoy_0": prod_evals[0].get("decoy_kernel") if prod_evals else "",
            "prod_decoy_1": prod_evals[1].get("decoy_kernel") if len(prod_evals) > 1 else "",
            "dense_status_a_0": statuses_a[0],
            "dense_status_a_1": statuses_a[1],
            "dense_status_b_0": statuses_b[0],
            "dense_status_b_1": statuses_b[1],
            "fixed_adv_a": json.dumps(fixed_adv_a) if fixed_adv_a else "",
            "fixed_adv_b": json.dumps(fixed_adv_b) if fixed_adv_b else "",
            "dense_adv_a": json.dumps(dense_adv_a) if dense_adv_a else "",
            "dense_adv_b": json.dumps(dense_adv_b) if dense_adv_b else "",
            "production_zero": production_zero,
            "fixed_zero_A": fixed_zero_a,
            "fixed_zero_B": fixed_zero_b,
            "dense_zero_A": dense_zero_a,
            "dense_zero_B": dense_zero_b,
            "cross_prod_dense": cross,
            "D_A": d_a,
            "D_B": d_b,
            "M_A": (session_detail.get("A") or {}).get("M"),
            "M_B": (session_detail.get("B") or {}).get("M"),
            "delta": delta,
            "delta_source": delta_source,
            "eta_source": "no_matched_screen_aa",
            "tau": TAU,
            "primary_cause": classified.get("primary"),
            "aux_labels": "|".join(aux),
            "recoverable": recoverable,
            "evidence_level": evidence_level,
            "anchor_status": anchor_status,
            "prompt_dynamic_user": bool(prompt.get("user_prompt_dynamic_markers")),
            "reference_dynamic_markers": "|".join(prompt.get("reference_dynamic_markers") or []),
            "first_fail_a": "|".join((session_detail.get("A") or {}).get("first_fail") or []),
            "first_fail_b": "|".join((session_detail.get("B") or {}).get("first_fail") or []),
            "aligned_status_a": json.dumps(shape_a.get("aligned_status")),
            "observed_or_replayed": "offline_replay_of_v4_tables",
            "contract_evidence": contract.get("contract_id"),
        }
        attribution_rows.append(row)
        op_evidence = {
            "op_id": op_id,
            "row": row,
            "production_eval": prod_evals,
            "prompt": prompt,
            "sessions": session_detail,
            "dense_replay": dense,
            "fixed_replay": fixed,
            "published_anchor": published,
            "reference_anchor": ref_anchor,
            "secondary_groups": [item for item in evidence["secondary_groups"] if item.get("op_id") == op_id],
        }
        evidence["ops"][op_id] = op_evidence
        write_json(out / "z/ops" / (op_id.replace("/", "_") + ".json"), op_evidence)
        if sc.get("state") != "ok":
            unresolved_rows.append(
                {
                    "op_id": op_id,
                    "family": family,
                    "reason": unresolved_reason,
                    "session_json": bool(payloads["A"] and payloads["B"]),
                    "min_missing": _missing_for_unresolved(op_id, unresolved_reason, payloads),
                    "offline_recoverable": _offline_recoverable(op_id, unresolved_reason, payloads),
                    "affects": _affects_route(op_id),
                    "do_not_rerun_this_round": True,
                }
            )

    counts = _count_summary(attribution_rows, screen)
    gate = screen_gate(list(screen.values()))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": now(),
        "n_ops": len(attribution_rows),
        "counts": counts,
        "replay_mismatches": replay_mismatches,
        "v4_gate_decision": gate["decision"],
        "v4_gate_unchanged_expected": "HOLD_REFERENCE",
        "pad_rows": len(pad_rows),
        "primary_causes_zero_dense": dict(
            Counter(row["primary_cause"] for row in attribution_rows if row["v4_state"] == "ok" and row["dense_zero_A"] is True)
        ),
        "primary_causes_dual_pass_subset": dict(
            Counter(row["primary_cause"] for row in attribution_rows if row["op_id"] in DUAL_PASS_FOCUS)
        ),
    }
    write_csv(out / "z/operator_attribution.csv", attribution_rows, list(attribution_rows[0].keys()))
    if per_shape_rows:
        write_csv(out / "z/per_shape.csv", per_shape_rows, list(per_shape_rows[0].keys()))
    write_csv(
        out / "z/unresolved.csv",
        unresolved_rows,
        ["op_id", "family", "reason", "session_json", "min_missing", "offline_recoverable", "affects", "do_not_rerun_this_round"],
    )
    write_json(out / "z/evidence_index.json", {"ops": {op: f"z/ops/{op.replace('/', '_')}.json" for op in screen_ops}, "summary": summary})
    write_json(out / "z/attribute_summary.json", summary)
    return summary


def _missing_for_unresolved(op_id: str, reason: str, payloads: dict) -> str:
    if op_id.endswith("cumprod.py"):
        return "trainer_row_and_trajectory"
    if "Hinge" in op_id:
        return "unchanged_task_semantics_or_new_contract"
    if "Min_reduction" in op_id:
        return "frozen_reduce_budget_or_pre_registered_relax; dense tables exist but F3 over budget"
    if "Batched_matrix" in op_id:
        return "reproducible_large-1_correctness"
    if payloads["A"] is None:
        return "complete_A_B_session_tables_after_device_fault"
    return reason or "unknown"


def _offline_recoverable(op_id: str, reason: str, payloads: dict) -> str:
    if "Min_reduction" in op_id and payloads["A"] and payloads["B"]:
        return "status_tables_already_show_both_wrong; F3 still unresolved under frozen budget"
    if "Batched_matrix" in op_id:
        return "no_without_resolving_unknown_large-1"
    return "no"


def _affects_route(op_id: str) -> str:
    if "Batched_matrix" in op_id or "LogSoftmax" in op_id:
        return "S_and_C"
    if "Min_reduction" in op_id:
        return "coverage_of_reduce_family"
    return "denominator_only_until_remeasured"


def _production_class(profile: dict, cand_rows: list[dict], scores: list, production_zero) -> str:
    recorded = profile.get("production_class") or ""
    if recorded and recorded != "unresolved":
        return recorded
    correct = [row.get("correctness") for row in cand_rows]
    if correct == [True, True]:
        if production_zero and scores == [1.0, 1.0]:
            return "both_pass_saturated"
        return "both_pass_different"
    if correct.count(True) == 1:
        return "one_pass"
    if correct == [False, False]:
        return "both_fail"
    return recorded or "unresolved"


def _count_summary(rows: list[dict], screen: dict) -> dict:
    decidable = [row for row in rows if row["v4_state"] == "ok"]
    dense_zero = [row for row in decidable if row["dense_zero_A"] is True]
    dense_nonzero = [row for row in decidable if row["dense_zero_A"] is False]
    unresolved = [row for row in rows if row["v4_state"] != "ok"]
    dual = [row for row in rows if row["production_class"] == "both_pass_different"]
    dual_decidable = [row for row in dual if row["v4_state"] == "ok"]
    return {
        "n": len(rows),
        "decidable": len(decidable),
        "dense_zero": len(dense_zero),
        "dense_nonzero": len(dense_nonzero),
        "unresolved": len(unresolved),
        "production_both_pass_different": len(dual),
        "production_both_pass_decidable": len(dual_decidable),
        "production_both_pass_dense_zero": sum(1 for row in dual_decidable if row["dense_zero_A"] is True),
        "cross": dict(Counter(row["cross_prod_dense"] for row in rows)),
        "primary_cause": dict(Counter(row["primary_cause"] for row in rows)),
        "expected": {"decidable": 17, "dense_zero": 11, "dense_nonzero": 6, "unresolved": 7, "dual_dense_zero": 8},
    }


def sensitivity(src: Path, audit: Path, out: Path) -> dict:
    recipe = read_json(audit / "p2/fixed_recipe.json")
    deltas = recipe["deltas"]
    attribution = read_csv(out / "z/operator_attribution.csv")
    sweep_rows = []
    shape_rows = []
    for row in attribution:
        op_id = row["op_id"]
        family = row["family"]
        payload_a = load_session(audit, op_id, "A")
        payload_b = load_session(audit, op_id, "B")
        if not payload_a or not payload_b:
            continue
        family_delta = float(deltas[family])
        bands = []
        for name, value in SWEEP_BANDS:
            if name == "family_delta":
                bands.append((name, family_delta))
            elif name == "matched_aa":
                bands.append((name, None))
            else:
                bands.append((name, value))
        for session, payload, other in (("A", payload_a, payload_b), ("B", payload_b, payload_a)):
            base = replay_session(payload, IDS, IDS, 8, family_delta)
            truth = replay_session(other, IDS, IDS, 8, family_delta)
            for name, band in bands:
                if band is None:
                    sweep_rows.append(
                        {
                            "op_id": op_id,
                            "family": family,
                            "session_observed": session,
                            "band_name": name,
                            "band": "",
                            "status": "unavailable_no_matched_aa",
                            "adv_0": "",
                            "zero": "",
                            "vs_family_delta": "",
                            "wrong_positive": "",
                        }
                    )
                    continue
                scored = replay_session(payload, IDS, IDS, 8, band)
                if not scored.get("ok"):
                    sweep_rows.append(
                        {
                            "op_id": op_id,
                            "family": family,
                            "session_observed": session,
                            "band_name": name,
                            "band": band,
                            "status": scored.get("reason"),
                            "adv_0": "",
                            "zero": "",
                            "vs_family_delta": "",
                            "wrong_positive": "",
                        }
                    )
                    continue
                adv = scored["advantage"]
                zero = all(abs(value) <= ZERO for value in adv)
                base_zero = bool(base.get("ok") and all(abs(value) <= ZERO for value in base["advantage"]))
                change = "same"
                if base.get("ok"):
                    if base_zero and not zero:
                        change = "restored_nonzero"
                    elif (not base_zero) and zero:
                        change = "lost_nonzero"
                    elif sign_adv(base["advantage"][0]) != sign_adv(adv[0]):
                        change = "flipped"
                wrong_positive = 0
                if truth.get("ok"):
                    for index, status in enumerate(truth["status"]):
                        if status in {"wrong", "invalid", "compile_fail"} and sign_adv(adv[index]) == 1:
                            wrong_positive += 1
                sweep_rows.append(
                    {
                        "op_id": op_id,
                        "family": family,
                        "session_observed": session,
                        "band_name": name,
                        "band": band,
                        "status": "ok",
                        "dense_status": json.dumps(scored["status"]),
                        "reward": json.dumps(scored["reward"]),
                        "adv_0": adv[0],
                        "adv_1": adv[1],
                        "zero": zero,
                        "vs_family_delta": change,
                        "wrong_positive": wrong_positive,
                    }
                )
        members_a = sorted(payload_a["members"], key=lambda item: int(item["session_index"]))
        for label, inputs, n_blocks in (
            ("proxy_medium0_only", ("medium-0",), 8),
            ("aligned_three", ALIGNED, 8),
            ("full_twelve", IDS, 8),
            ("f3_speed_prefix", COMMON, 1),
        ):
            status = [member_status(member["status"], inputs if label != "f3_speed_prefix" else IDS) for member in members_a]
            d_h = None
            if status == ["pass", "pass"]:
                gaps = paired_point_gaps(members_a[0], members_a[1], n_blocks)
                use = tuple(item for item in inputs if item in gaps)
                if label == "proxy_medium0_only":
                    d_h = gaps.get("medium-0")
                elif use:
                    d_h, _ = weighted_gap({key: gaps[key] for key in use}, use if label != "full_twelve" else IDS)
            shape_rows.append(
                {
                    "op_id": op_id,
                    "family": family,
                    "session": "A",
                    "coverage": label,
                    "status": json.dumps(status),
                    "D": d_h,
                    "note": "medium-0 is a proxy, not the production published input" if "proxy" in label else "",
                }
            )
    write_csv(
        out / "z/threshold_sweep.csv",
        sweep_rows,
        [
            "op_id",
            "family",
            "session_observed",
            "band_name",
            "band",
            "status",
            "dense_status",
            "reward",
            "adv_0",
            "adv_1",
            "zero",
            "vs_family_delta",
            "wrong_positive",
        ],
    )
    write_csv(out / "z/shape_coverage.csv", shape_rows, ["op_id", "family", "session", "coverage", "status", "D", "note"])
    summary = _sweep_summary(sweep_rows, attribution)
    write_json(out / "z/sensitivity_summary.json", summary)
    return summary


def _sweep_summary(sweep_rows: list[dict], attribution: list[dict]) -> dict:
    by_band = defaultdict(lambda: Counter())
    for row in sweep_rows:
        if row["session_observed"] != "A":
            continue
        by_band[row["band_name"]][row.get("vs_family_delta") or row.get("status")] += 1
        if row.get("wrong_positive") not in ("", None) and int(row["wrong_positive"] or 0) > 0:
            by_band[row["band_name"]]["wrong_positive_ops"] += 1
    tau_restore = [
        row["op_id"]
        for row in sweep_rows
        if row["session_observed"] == "A" and row["band_name"] == "ln1.03" and row.get("vs_family_delta") == "restored_nonzero"
    ]
    return {
        "bands_session_A": {key: dict(value) for key, value in by_band.items()},
        "tau_restored_ops": tau_restore,
        "matched_aa": "unavailable_for_screen_ops",
        "aa_false_nonzero": "not_estimable_without_matched_aa",
        "n_attribution": len(attribution),
    }


def _md_escape(value) -> str:
    return "" if value is None else str(value)


def report(src: Path, audit: Path, out: Path) -> Path:
    attribution = read_csv(out / "z/operator_attribution.csv")
    unresolved = read_csv(out / "z/unresolved.csv")
    summary = read_json(out / "z/attribute_summary.json")
    sensitivity_summary = read_json(out / "z/sensitivity_summary.json") if (out / "z/sensitivity_summary.json").is_file() else {}
    inventory_doc = read_json(out / "z/inventory.json")
    counts = summary["counts"]
    expected = counts["expected"]
    count_ok = (
        counts["decidable"] == expected["decidable"]
        and counts["dense_zero"] == expected["dense_zero"]
        and counts["dense_nonzero"] == expected["dense_nonzero"]
        and counts["unresolved"] == expected["unresolved"]
        and counts["production_both_pass_dense_zero"] == expected["dual_dense_zero"]
        and not summary["replay_mismatches"]
    )
    zero_rows = [row for row in attribution if row["v4_state"] == "ok" and row["dense_zero_A"] in {True, "True", "true"}]
    dual_rows = [row for row in attribution if row["op_id"] in DUAL_PASS_FOCUS]
    nonzero_rows = [row for row in attribution if row["op_id"] in NONZERO_FOCUS]
    cause_11 = Counter(row["primary_cause"] for row in zero_rows)
    cause_8 = Counter(row["primary_cause"] for row in dual_rows)

    leak_ops = [
        row
        for row in attribution
        if "production_pass_dense_fail" in (row.get("aux_labels") or "")
        or "aligned_pass_full_fail" in (row.get("aux_labels") or "")
    ]
    prompt_confirmed = [row for row in leak_ops if row.get("prompt_dynamic_user") in {True, "True", "true"}]
    proxy_only = [row for row in leak_ops if row.get("prompt_dynamic_user") not in {True, "True", "true"}]

    tau_restore = sensitivity_summary.get("tau_restored_ops") or []
    suspected = [row["op_id"] for row in zero_rows if row["primary_cause"] == "BAND_SUPPRESSED"]

    s_ops = []
    for row in attribution:
        labels = row.get("aux_labels") or ""
        if row["v4_state"] != "ok" and row["op_id"] not in {"level2/3_Batched_matrix_multiplication.py"}:
            continue
        if any(tag in labels for tag in ("production_pass_dense_fail", "aligned_pass_full_fail", "shape_cross")):
            s_ops.append(row)
        elif row["primary_cause"] == "SHAPE_CROSS":
            s_ops.append(row)
    s_families = sorted({row["family"] for row in s_ops})
    s_decision = "HOLD"
    s_reason = "dynamic prompt was not shown; published anchors mostly unmeasured on candidates"
    if len(s_ops) >= 3 and len(s_families) >= 2:
        s_decision = "HOLD"
        s_reason = (
            f"{len(s_ops)} ops across {len(s_families)} families show production-pass/dense-fail or aligned-only pass, "
            "but the user prompt did not state a dynamic requirement and most published anchors were skipped. "
            "Proxy replay is allowed; a formal S conclusion stays HOLD until the original contract is confirmed."
        )

    c_decision = "HOLD"
    c_reason = (
        "screen operators have no matched A/A; only a suspected band-suppressed case exists and |D| on most dual-pass zeros is below tau. "
        "Do not treat single-block dispersion as a confidence bound."
    )
    if len(suspected) >= 3:
        c_decision = "HOLD"

    lines = []
    lines.append("# V4.5 Z｜零优势归因")
    lines.append("")
    lines.append(f"判定前提：V4 仍为 `HOLD_REFERENCE`。本文件只解释历史表，不改 `gate.json`。计数核对 {'通过' if count_ok else '未通过'}。")
    lines.append("")
    lines.append("## 首页四问")
    lines.append("")
    lines.append(
        f"1. 11 个 Dense 零优势的主因计数：{dict(cause_11)}。"
        f" 其中 8 个生产双通过组：{dict(cause_8)}。"
        " 同错不应强行排出胜负。跨形状抵消与阈值抑制分开计。"
        " 六个非零对照里，CrossEntropy 的 Dense 正优势给了生产判定为 decoy、但 12 个合法点数值通过的成员；"
        "LogSoftmax 则是生产通过、Dense 全点失败后由正确性门控给出方向。"
    )
    lines.append(
        f"2. 生产通过而 Dense 合法点失败、或对齐点通过而完整域失败的题：{len(leak_ops)}。"
        f" 其中用户提示能证实动态要求的题：{len(prompt_confirmed)}。"
        f" 仅有代理证据的题：{len(proxy_only)}。用户提示动态标记仍为 0。"
        " 无锚点复测时不把 medium-0 写成原生产输入。"
    )
    lines.append(
        f"3. 独立噪声核验后可确认恢复的题：0。筛查题没有匹配 A/A。"
        f" 在 tau=ln(1.03) 下由阈值扫描恢复非零的题：{tau_restore or '无'}。"
        f" 疑似被原 delta 压平的题：{suspected or '无'}。"
        " 可恢复例子见 Sigmoid（两会话 |D|>tau 且同向，但仍缺匹配 A/A）。"
        " 不可恢复例子见 ReLU（两会话 |D| 远小于 tau，逐点几乎无分离）和 Square matmul（完整域同错）。"
        " 假胜负次数：匹配 A/A 缺失，不能估计。"
    )
    lines.append(
        f"4. S：{s_decision}。C：{c_decision}。S 理由：{s_reason} C 理由：{c_reason} "
        "最便宜的下一步是离线确认原题合同与 decoy 门控，并登记筛查族 A/A，而不是重采 27B。"
        " 仍缺：cases/blocks/costs 独立表、原始 response_mask、筛查题 A/A、多数题的生产锚点候选复测。"
        " 本轮新增卡时 0。"
    )
    lines.append("")
    lines.append("本轮到此停止，等待负责人确认归因。不进入 S/C 实验，不启动 RL。")
    lines.append("")
    lines.append("## 计数与复算")
    lines.append("")
    lines.append(
        f"- 24 题分母保持不变。可判 {counts['decidable']}，Dense 零 {counts['dense_zero']}，"
        f"Dense 非零 {counts['dense_nonzero']}，未决 {counts['unresolved']}。"
    )
    lines.append(
        f"- 生产双通过且实现不同 {counts['production_both_pass_different']}，其中可判 "
        f"{counts['production_both_pass_decidable']}，Dense 零 {counts['production_both_pass_dense_zero']}。"
    )
    lines.append(f"- 生产对 Dense 交叉：{counts['cross']}。")
    lines.append(f"- 复算偏差条数：{len(summary['replay_mismatches'])}。填充行 {summary['pad_rows']}。")
    lines.append(f"- 配置哈希匹配：{inventory_doc.get('config_hash_match')}。缺表：{inventory_doc.get('missing_tables')}。")
    lines.append("- 11/17 只是密集参考零优势比例，不是训练浪费率。")
    lines.append("")
    lines.append("## 24 题总表")
    lines.append("")
    lines.append("| 题 | 族 | 生产类 | 生产优势0 | Dense零 | 主因 | 交叉 | D_A | D_B | delta | 证据级 |")
    lines.append("|---|---|---|---:|---|---|---|---:|---:|---:|---|")
    for row in attribution:
        lines.append(
            "| {op} | {family} | {pc} | {pa} | {dz} | {cause} | {cross} | {da} | {db} | {delta} | {ev} |".format(
                op=row["op_id"].split("/")[-1].replace(".py", ""),
                family=row["family"],
                pc=row["production_class"],
                pa=_fmt(row["prod_adv_0"]),
                dz=row["dense_zero_A"],
                cause=row["primary_cause"],
                cross=row["cross_prod_dense"],
                da=_fmt(row["D_A"]),
                db=_fmt(row["D_B"]),
                delta=_fmt(row["delta"]),
                ev=row["evidence_level"],
            )
        )
    lines.append("")
    lines.append("## 8 个生产双通过且 Dense 为零")
    lines.append("")
    lines.append("| 题 | 生产分 | Dense 状态 A | 主因 | 辅助 | D_A | M_A | 可恢复 |")
    lines.append("|---|---|---|---|---|---:|---:|---|")
    for row in dual_rows:
        lines.append(
            f"| {row['op_id']} | {row['prod_score_0']}/{row['prod_score_1']} | "
            f"{row['dense_status_a_0']}/{row['dense_status_a_1']} | {row['primary_cause']} | "
            f"{row['aux_labels']} | {_fmt(row['D_A'])} | {_fmt(row['M_A'])} | {row['recoverable']} |"
        )
    lines.append("")
    lines.append("## 六个非零对照")
    lines.append("")
    lines.append("| 题 | 生产类 | 交叉 | Dense 状态 | 说明 |")
    lines.append("|---|---|---|---|---|")
    notes = {
        "level1/28_MSELoss.py": "生产双饱和为零；Dense 两份都通过且差距远大于任何扫描阈值。",
        "level1/9_LogSoftmax.py": "生产双通过；Dense 成员0 十二点全错。原发布锚点未复测。",
        "level1/23_Argmin_over_a_dimension.py": "一过一败，方向与生产一致。",
        "level1/22_Argmax_over_a_dimension.py": "一过一败，方向与生产一致。",
        "level2/4_Matrix_vector_multiplication_.py": "主组 5a8204a0。成员1 仅 large-0/1/2 通过。",
        "level2/10_CrossEntropyLoss.py": "生产双失败：成员0 数值通过但 decoy 得 0，成员1 数值失败得 0.30。Dense 未做 decoy 门控，成员0 获正优势。",
    }
    for row in nonzero_rows:
        lines.append(
            f"| {row['op_id']} | {row['production_class']} | {row['cross_prod_dense']} | "
            f"{row['dense_status_a_0']}/{row['dense_status_a_1']} | {notes.get(row['op_id'], '')} |"
        )
    lines.append("")
    lines.append("## 七个未决")
    lines.append("")
    lines.append("| 题 | 原因 | 最小缺失 | 离线能否恢复 |")
    lines.append("|---|---|---|---|")
    for row in unresolved:
        lines.append(f"| {row['op_id']} | {row['reason']} | {row['min_missing']} | {row['offline_recoverable']} |")
    lines.append("")
    lines.append("Min 的 Dense 表已显示两份全错，但 F3 超冻结预算，V4 仍保持未决，不换组。")
    lines.append("")
    lines.append("## 阈值与形状")
    lines.append("")
    lines.append(f"- 扫描摘要：{json.dumps(sensitivity_summary, ensure_ascii=False)}")
    lines.append("- 新阈值不回写 V4。匹配 A/A 线本轮不可用。")
    lines.append("- 形状比较使用对齐三点代理与完整 12 点；种子与形状混杂。")
    lines.append("")
    lines.append("## 命令与测试")
    lines.append("")
    lines.append("```bash")
    lines.append(f"python3 -B experiments/verification_budget/v45_offline.py inventory --src {src} --audit {audit} --out {out}")
    lines.append(f"python3 -B experiments/verification_budget/v45_offline.py attribute --src {src} --audit {audit} --out {out}")
    lines.append(f"python3 -B experiments/verification_budget/v45_offline.py sensitivity --src {src} --audit {audit} --out {out}")
    lines.append(f"python3 -B experiments/verification_budget/v45_offline.py report --src {src} --audit {audit} --out {out}")
    lines.append("python3 -m pytest -q tests/experiments/test_v45_offline.py")
    lines.append("```")
    lines.append("")
    lines.append("下一条实际可执行命令：等待确认。确认前不要跑 S/C，不要测量，不要训练。")
    lines.append("")
    tables = out / "reports/V45_Z_tables.md"
    atomic_write(tables, "\n".join(lines) + "\n")
    write_op_notes(out, attribution)
    narrative = out / "reports/V45_Z.md"
    return narrative if narrative.is_file() else tables


def write_op_notes(out: Path, attribution: list[dict]) -> None:
    notes_dir = out / "z/ops"
    notes_dir.mkdir(parents=True, exist_ok=True)
    per_shape = read_csv(out / "z/per_shape.csv")
    by_op: dict[str, list[dict]] = defaultdict(list)
    for row in per_shape:
        by_op[row["op_id"]].append(row)
    for row in attribution:
        op_id = row["op_id"]
        evidence_path = notes_dir / (op_id.replace("/", "_") + ".json")
        evidence = read_json(evidence_path) if evidence_path.is_file() else {}
        lines = [
            f"# {op_id}",
            "",
            f"- 主组 `{row.get('group_id')}`",
            f"- 成员 `{row.get('member_0')}` / `{row.get('member_1')}`",
            f"- V4 状态 `{row.get('v4_state')}` {row.get('v4_reason')}",
            f"- 生产类 `{row.get('production_class')}` 分数 {row.get('prod_score_0')}/{row.get('prod_score_1')} 优势 {row.get('prod_adv_0')}/{row.get('prod_adv_1')}",
            f"- Dense 状态 A {row.get('dense_status_a_0')}/{row.get('dense_status_a_1')} B {row.get('dense_status_b_0')}/{row.get('dense_status_b_1')}",
            f"- Dense 优势 A {row.get('dense_adv_a')} B {row.get('dense_adv_b')}",
            f"- F3 优势 A {row.get('fixed_adv_a')} B {row.get('fixed_adv_b')}",
            f"- D_A={row.get('D_A')} D_B={row.get('D_B')} M_A={row.get('M_A')} M_B={row.get('M_B')} delta={row.get('delta')} ({row.get('delta_source')})",
            f"- 主因 `{row.get('primary_cause')}` 辅助 `{row.get('aux_labels')}` 可恢复 `{row.get('recoverable')}`",
            f"- 证据级 `{row.get('evidence_level')}` 锚点 `{row.get('anchor_status')}`",
            f"- 用户提示动态标记 `{row.get('prompt_dynamic_user')}` 参考标记 `{row.get('reference_dynamic_markers')}`",
            "",
        ]
        prod = evidence.get("production_eval") or []
        if prod:
            lines.append("## 生产评估")
            lines.append("")
            for index, item in enumerate(prod):
                lines.append(
                    f"- 成员{index}: correctness={item.get('correctness')} decoy={item.get('decoy_kernel')} "
                    f"speedup={item.get('speedup')} violations={item.get('decoy_violations')} trials={item.get('correctness_trials')}"
                )
            lines.append("")
        shape_rows = by_op.get(op_id) or []
        if shape_rows:
            lines.append("## 候选 × shape（会话 A）")
            lines.append("")
            lines.append("| 成员 | 输入 | shape | seed | 状态 | max_error | log_speed | d_0_minus_1 |")
            lines.append("|---:|---|---|---:|---|---:|---:|---:|")
            for item in shape_rows:
                if item.get("session") != "A":
                    continue
                lines.append(
                    f"| {item.get('member_index')} | {item.get('input_id')} | `{item.get('shape')}` | {item.get('seed')} | "
                    f"{item.get('status')} | {item.get('max_error')} | {item.get('log_speed_median8')} | {item.get('d_cand0_minus_cand1')} |"
                )
            lines.append("")
            lines.append("会话 B 的逐点表见同目录 JSON 与 `per_shape.csv`。种子与形状一一对应，二者混杂。")
            lines.append("")
        sessions = evidence.get("sessions") or {}
        for session in ("A", "B"):
            detail = sessions.get(session) or {}
            if detail.get("point_d"):
                lines.append(f"## 会话 {session} 逐点配对差 d = s0 - s1")
                lines.append("")
                for input_id, gap in detail["point_d"].items():
                    lines.append(f"- {input_id}: {gap}")
                lines.append("")
        atomic_write(notes_dir / (op_id.replace("/", "_") + ".md"), "\n".join(lines) + "\n")


def _fmt(value) -> str:
    if value in (None, ""):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.4g}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "attribute", "sensitivity", "report", "all"))
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    src, audit, out = args.src, args.audit, args.out
    if not src.is_dir() or not audit.is_dir():
        raise SystemExit("src and audit must be existing directories")
    out.mkdir(parents=True, exist_ok=True)
    (out / "z").mkdir(exist_ok=True)
    (out / "reports").mkdir(exist_ok=True)
    commands = ("inventory", "attribute", "sensitivity", "report") if args.command == "all" else (args.command,)
    for command in commands:
        if command == "inventory":
            inventory(src, audit, out)
        elif command == "attribute":
            if not (out / "z/inventory.json").is_file():
                inventory(src, audit, out)
            attribute(src, audit, out)
        elif command == "sensitivity":
            if not (out / "z/operator_attribution.csv").is_file():
                attribute(src, audit, out)
            sensitivity(src, audit, out)
        elif command == "report":
            if not (out / "z/sensitivity_summary.json").is_file():
                sensitivity(src, audit, out)
            report(src, audit, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
