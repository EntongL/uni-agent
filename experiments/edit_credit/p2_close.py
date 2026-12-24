"""Q0 A-segment close: zero-NPU production vs dense comparison and two reuse gates.

Reads the frozen v4 audit tables. Does not occupy NPU, execute candidate code,
or overwrite the original gate.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.edit_credit.io_util import (  # noqa: E402
    ZERO,
    read_csv,
    read_json,
    read_jsonl,
    sha256_file,
    sign,
    utc_now,
    utc_stamp,
    write_csv,
    write_json,
    write_jsonl,
)
from experiments.verification_budget.p2_score import (  # noqa: E402
    dense_inputs,
    member_log_speed,
    member_status,
)
from experiments.verification_budget.v4_protocol import calibrated_reward, screen  # noqa: E402

AUDIT = Path("/mnt/model/lientong/v4_runs/v4_p2audit_20261218T090130Z_0a33571")
AUDIT_STRICT = Path("/mnt/model/lientong/v4_runs/v4_p2audit_20261218T074734Z_0a33571")
SRC = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec")
ATTR = REPO / "experiments/verification_budget/reports/v45_z/operator_attribution.csv"
GATE_SHA = "b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300"
CHECK_NUMERIC = {
    "sign_mismatch": 14,
    "prod_nonzero_dense_zero": 10,
    "prod_zero_dense_nonzero": 2,
    "opposite_sign": 2,
    "wrong_positive": 5,
    "noise_amp": 3,
    "noise_amp_ops": [
        "level1/9_LogSoftmax.py",
        "level1/1_Matrix_scalar_multiplication.py",
        "level1/2_ReLU.py",
    ],
    "wrong_positive_ops": [
        "level1/9_LogSoftmax.py",
        "level2/1_Square_matrix_multiplication_.py",
        "level3/3_Gemm_BatchNorm_GELU_ReLU.py",
        "level2/10_CrossEntropyLoss.py",
        "level2/7_BatchNorm.py",
    ],
}
SHAPE_WRONG = {
    "level1/9_LogSoftmax.py",
    "level2/1_Square_matrix_multiplication_.py",
}
DECOY_OR_PARTIAL = {
    "level3/3_Gemm_BatchNorm_GELU_ReLU.py",
    "level2/10_CrossEntropyLoss.py",
    "level2/7_BatchNorm.py",
}


def parse_adv(text: str) -> list[float] | None:
    if text is None or text == "":
        return None
    value = json.loads(text) if isinstance(text, str) else text
    if not isinstance(value, list) or len(value) != 2:
        return None
    return [float(value[0]), float(value[1])]


def as_bool(value) -> bool | None:
    if value in (True, False):
        return value
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    return None


def local_pair_advantages(scores: list[float]) -> list[float]:
    if len(scores) != 2:
        raise ValueError("pair GRPO needs two scores")
    mean = (scores[0] + scores[1]) / 2.0
    var = ((scores[0] - mean) ** 2 + (scores[1] - mean) ** 2) / 1.0
    std = math.sqrt(var)
    return [(score - mean) / (std + ZERO) for score in scores]


def member_wrong(row: dict, index: int, *, dense: bool, decoy_gate: bool) -> bool:
    if dense:
        status = row.get(f"dense_status_a_{index}")
        numeric_fail = status not in {"pass", "", None}
        if decoy_gate and as_bool(row.get(f"prod_decoy_{index}")):
            return True
        return bool(numeric_fail and status not in {"unknown"})
    correct = as_bool(row.get(f"prod_correct_{index}"))
    decoy = as_bool(row.get(f"prod_decoy_{index}"))
    if decoy_gate and decoy:
        return True
    return correct is False


def classify_row(row: dict, *, decoy_gate: bool) -> dict:
    prod = [float(row["prod_adv_0"]), float(row["prod_adv_1"])]
    dense = parse_adv(row.get("dense_adv_a"))
    prod_score_gap = abs(float(row["prod_score_0"]) - float(row["prod_score_1"]))
    prod_sign = [sign(prod[0]), sign(prod[1])]
    dense_sign = [sign(dense[0]), sign(dense[1])] if dense else None
    mismatch = False
    mismatch_kind = None
    if dense_sign is not None:
        if prod_sign != dense_sign:
            mismatch = True
            prod_nz = any(prod_sign)
            dense_nz = any(dense_sign)
            if prod_nz and not dense_nz:
                mismatch_kind = "prod_nonzero_dense_zero"
            elif (not prod_nz) and dense_nz:
                mismatch_kind = "prod_zero_dense_nonzero"
            else:
                mismatch_kind = "opposite_sign"
    wrong_pos = []
    for index in (0, 1):
        if prod[index] > ZERO and member_wrong(row, index, dense=True, decoy_gate=decoy_gate):
            wrong_pos.append(index)
        elif prod[index] > ZERO and member_wrong(row, index, dense=False, decoy_gate=decoy_gate):
            # Production-wrong also counts when dense status is unknown.
            if index not in wrong_pos:
                wrong_pos.append(index)
    noise = prod_score_gap < 0.01 and max(abs(prod[0]), abs(prod[1])) > 0.5
    return {
        "op_id": row["op_id"],
        "family": row["family"],
        "v4_state": row["v4_state"],
        "prod_adv": prod,
        "dense_adv_a": dense,
        "prod_score_gap": prod_score_gap,
        "sign_mismatch": mismatch,
        "mismatch_kind": mismatch_kind,
        "wrong_positive_members": wrong_pos,
        "wrong_positive": bool(wrong_pos),
        "noise_amp": noise,
        "prod_decoy": [as_bool(row.get("prod_decoy_0")), as_bool(row.get("prod_decoy_1"))],
        "dense_status_a": [row.get("dense_status_a_0"), row.get("dense_status_a_1")],
        "shape_related_wrong_positive": row["op_id"] in SHAPE_WRONG,
        "decoy_or_partial_wrong_positive": row["op_id"] in DECOY_OR_PARTIAL,
    }


def apply_decoy_to_member(member: dict, decoy: bool) -> dict:
    copied = {
        "status": dict(member.get("status") or {}),
        "blocks": member.get("blocks") or {},
    }
    if decoy:
        copied["status"] = {key: "invalid" for key in copied["status"]}
    return copied


def score_members_local(members: list[dict], spec: dict, delta: float) -> dict:
    statuses = []
    speeds = []
    for member in members:
        status = member_status(member["status"], spec["check_inputs"])
        statuses.append(status)
        if status == "pass":
            speed = member_log_speed(member["blocks"], spec["speed_inputs"], spec["blocks"])
            if speed is None:
                return {"ok": False, "reason": "missing_speed_block"}
            speeds.append(speed)
        else:
            speeds.append(None)
    if any(status == "unknown" for status in statuses):
        return {"ok": False, "reason": "unknown_member_status"}
    rewards = calibrated_reward(statuses, speeds, delta)
    advantages = local_pair_advantages(rewards)
    return {
        "ok": True,
        "status": statuses,
        "log_speed": speeds,
        "reward": rewards,
        "advantage": advantages,
    }


def rescore_decoy(op_id: str, family: str, deltas: dict, decoys: list[bool]) -> dict:
    session_dir = AUDIT / "p2/sessions" / op_id.replace("/", "_")
    out = {"op_id": op_id, "ok": False}
    spec = dense_inputs([f"{s}-{i}" for s in ("small", "medium", "large") for i in range(4)])
    delta = float(deltas.get(family, 0.18438441588973586))
    for session in ("A", "B"):
        path = session_dir / f"{session}.json"
        if not path.exists():
            out[session] = {"ok": False, "reason": "missing_session"}
            continue
        payload = read_json(path)
        members = []
        for index, member in enumerate(payload.get("members") or []):
            members.append(apply_decoy_to_member(member, bool(decoys[index]) if index < len(decoys) else False))
        out[session] = score_members_local(members, spec, delta)
    a_ok = isinstance(out.get("A"), dict) and out["A"].get("ok")
    b_ok = isinstance(out.get("B"), dict) and out["B"].get("ok")
    out["ok"] = bool(a_ok and b_ok)
    if a_ok:
        out["dense_adv_a_decoy"] = out["A"]["advantage"]
    return out


def summarize(rows: list[dict]) -> dict:
    decidable = [row for row in rows if row["v4_state"] == "ok"]
    kinds = {"prod_nonzero_dense_zero": 0, "prod_zero_dense_nonzero": 0, "opposite_sign": 0}
    mismatch_ops = []
    wrong_ops = []
    noise_ops = []
    for row in decidable:
        if row["sign_mismatch"]:
            kinds[row["mismatch_kind"]] += 1
            mismatch_ops.append(row["op_id"])
        if row["wrong_positive"]:
            wrong_ops.append(row["op_id"])
        if row["noise_amp"]:
            noise_ops.append(row["op_id"])
    return {
        "n_decidable": len(decidable),
        "sign_mismatch": len(mismatch_ops),
        "mismatch_kinds": kinds,
        "mismatch_ops": mismatch_ops,
        "wrong_positive": len(wrong_ops),
        "wrong_positive_ops": wrong_ops,
        "noise_amp": len(noise_ops),
        "noise_amp_ops": noise_ops,
    }


def strict_screen(loose_rows: list[dict], reuse_strict: list[dict]) -> list[dict]:
    by_op = {row["op_id"]: row for row in reuse_strict}
    out = []
    for row in loose_rows:
        item = dict(row)
        decision = (by_op.get(row["op_id"]) or {}).get("decision")
        if decision == "diagnostic_only":
            item = {
                "op_id": row["op_id"],
                "family": row["family"],
                "semantic_group": row["semantic_group"],
                "group_id": row["group_id"],
                "state": "unresolved",
                "reason": "strict_4_0_diagnostic_only_dynamic_requirement_unproven",
            }
        elif decision == "unresolved" and row.get("state") == "ok":
            item = {
                "op_id": row["op_id"],
                "family": row["family"],
                "semantic_group": row["semantic_group"],
                "group_id": row["group_id"],
                "state": "unresolved",
                "reason": (by_op.get(row["op_id"]) or {}).get("reason") or "strict_unresolved",
            }
        out.append(item)
    return out


def explain_check(summary: dict) -> list[str]:
    notes = []
    mapping = [
        ("sign_mismatch", CHECK_NUMERIC["sign_mismatch"]),
        ("wrong_positive", CHECK_NUMERIC["wrong_positive"]),
        ("noise_amp", CHECK_NUMERIC["noise_amp"]),
    ]
    for key, expected in mapping:
        got = summary[key]
        if got != expected:
            notes.append(f"{key}: recomputed {got}, check value {expected}")
    if summary["mismatch_kinds"]["prod_nonzero_dense_zero"] != CHECK_NUMERIC["prod_nonzero_dense_zero"]:
        notes.append(
            "prod_nonzero_dense_zero: "
            f"{summary['mismatch_kinds']['prod_nonzero_dense_zero']} vs {CHECK_NUMERIC['prod_nonzero_dense_zero']}"
        )
    if summary["mismatch_kinds"]["prod_zero_dense_nonzero"] != CHECK_NUMERIC["prod_zero_dense_nonzero"]:
        notes.append(
            "prod_zero_dense_nonzero: "
            f"{summary['mismatch_kinds']['prod_zero_dense_nonzero']} vs {CHECK_NUMERIC['prod_zero_dense_nonzero']}"
        )
    if summary["mismatch_kinds"]["opposite_sign"] != CHECK_NUMERIC["opposite_sign"]:
        notes.append(
            f"opposite_sign: {summary['mismatch_kinds']['opposite_sign']} vs {CHECK_NUMERIC['opposite_sign']}"
        )
    if sorted(summary["noise_amp_ops"]) != sorted(CHECK_NUMERIC["noise_amp_ops"]):
        notes.append(f"noise_amp_ops: {summary['noise_amp_ops']} vs {CHECK_NUMERIC['noise_amp_ops']}")
    if sorted(summary["wrong_positive_ops"]) != sorted(CHECK_NUMERIC["wrong_positive_ops"]):
        notes.append(
            f"wrong_positive_ops: {summary['wrong_positive_ops']} vs {CHECK_NUMERIC['wrong_positive_ops']}"
        )
    return notes


def render_report(payload: dict) -> str:
    numeric = payload["numeric_only"]
    decoy = payload["with_decoy"]
    lines = [
        "HOLD_REFERENCE（A 段）",
        "",
        "# P2 close｜Q0 A 段离线统计",
        "",
        f"补验目录 `{payload['close_dir']}`。原 gate SHA-256 `{payload['original_gate_sha256']}`，未改写。",
        "B 段崩溃归因与 Batched matmul 复测未跑。正式判定按 v4 第 4.3 节从数据计算，不照抄预期。",
        "",
        "## 第 1 项｜零卡对照（17 道可判题）",
        "",
        "比较生产优势 `p2/trainer_advantages.json` 与密集 R_cal 参考（会话 A，零优势阈值 1e-6）。",
        "",
        "| 口径 | 符号不一致 | 生产非零且密集零 | 生产零且密集非零 | 反号 | 错误实现正优势 | 噪声放大 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| 仅数值 | {numeric['sign_mismatch']} | {numeric['mismatch_kinds']['prod_nonzero_dense_zero']} | "
            f"{numeric['mismatch_kinds']['prod_zero_dense_nonzero']} | {numeric['mismatch_kinds']['opposite_sign']} | "
            f"{numeric['wrong_positive']} | {numeric['noise_amp']} |"
        ),
        (
            f"| 含 decoy | {decoy['sign_mismatch']} | {decoy['mismatch_kinds']['prod_nonzero_dense_zero']} | "
            f"{decoy['mismatch_kinds']['prod_zero_dense_nonzero']} | {decoy['mismatch_kinds']['opposite_sign']} | "
            f"{decoy['wrong_positive']} | {decoy['noise_amp']} |"
        ),
        "",
        "仅数值核对值：符号不一致 14（10/2/2），错误正优势 5，噪声放大 3（LogSoftmax、Matrix scalar、ReLU）。",
        "",
        "### 与核对值的差异",
        "",
    ]
    notes = payload["check_notes"]
    if notes:
        lines.extend(f"- {note}" for note in notes)
        lines.append("")
        lines.append("逐题解释见 `q0/numeric_rows.jsonl`。")
    else:
        lines.append("脚本重算与核对值一致。")
    lines.extend(
        [
            "",
            "### 错误正优势分列",
            "",
            f"- 与跨 shape 有关：{', '.join(payload['wrong_positive_shape']) or '无'}",
            f"- 双失败部分分或 decoy：{', '.join(payload['wrong_positive_decoy']) or '无'}",
            "",
            "含 decoy 口径把生产 decoy 成员在密集表上改记为失败后再算优势。CrossEntropy 与 HuberLoss 的门控差异单列，不算作 shape 效应。",
            "",
            "## 第 4 项｜两种复用口径",
            "",
            "| 口径 | 来源 | 可判 | 未决 | 判定 |",
            "|---|---|---:|---:|---|",
            (
                f"| 严格（v4 第 4.0 节） | 第一次补验 reuse.csv，26 题 diagnostic_only | "
                f"{payload['gate_strict']['decidable']} | {payload['gate_strict']['unresolved']} | "
                f"{payload['gate_strict']['decision']} |"
            ),
            (
                f"| 宽松 | 第二次补验 screen.jsonl | "
                f"{payload['gate_loose']['decidable']} | {payload['gate_loose']['unresolved']} | "
                f"{payload['gate_loose']['decision']} |"
            ),
            "",
            "Min reduction 记为 F3 在冻结预算下不可行（`f3_prefix_exceeds_frozen_budget`）。",
            "用户提示中的动态证据仍是 0 题。严格口径下这 17 题只能算描述性结果。",
            "",
            "## 未跑的 B 段项",
            "",
            "- 第 2 项崩溃归因：未跑。",
            "- 第 3 项 Batched matmul large-1 复测：未跑。",
            "",
            f"原 gate 仍为 `{payload['original_gate']['decision']}`。本报告首行在 B 段完成前保持 `HOLD_REFERENCE（A 段）`。",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def run(out_root: Path, repo_reports: Path) -> dict:
    gate_path = AUDIT / "p2/gate.json"
    gate_sha = sha256_file(gate_path)
    if gate_sha != GATE_SHA:
        raise SystemExit(f"original gate hash changed: {gate_sha}")
    stamp = utc_stamp()
    sha = "09a1a77"
    close_dir = out_root / f"v4_p2close_{stamp}_{sha}"
    if close_dir.exists():
        raise SystemExit(f"close dir already exists: {close_dir}")
    close_dir.mkdir(parents=True)
    (close_dir / "p2").mkdir()
    (close_dir / "reports").mkdir()
    (close_dir / "q0").mkdir()

    attr_rows = read_csv(ATTR)
    recipe = read_json(AUDIT / "p2/fixed_recipe.json")
    deltas = recipe["deltas"]
    numeric_rows = []
    decoy_rows = []
    decoy_rescored = []
    for raw in attr_rows:
        if raw["v4_state"] != "ok":
            continue
        numeric_rows.append(classify_row(raw, decoy_gate=False))
        decoy_item = classify_row(raw, decoy_gate=True)
        rescored = rescore_decoy(
            raw["op_id"],
            raw["family"],
            deltas,
            [as_bool(raw.get("prod_decoy_0")), as_bool(raw.get("prod_decoy_1"))],
        )
        decoy_rescored.append(rescored)
        if rescored.get("dense_adv_a_decoy"):
            dense = [float(x) for x in rescored["dense_adv_a_decoy"]]
            prod = [float(raw["prod_adv_0"]), float(raw["prod_adv_1"])]
            prod_sign = [sign(prod[0]), sign(prod[1])]
            dense_sign = [sign(dense[0]), sign(dense[1])]
            decoy_item["dense_adv_a"] = dense
            decoy_item["sign_mismatch"] = prod_sign != dense_sign
            if decoy_item["sign_mismatch"]:
                prod_nz = any(prod_sign)
                dense_nz = any(dense_sign)
                if prod_nz and not dense_nz:
                    decoy_item["mismatch_kind"] = "prod_nonzero_dense_zero"
                elif (not prod_nz) and dense_nz:
                    decoy_item["mismatch_kind"] = "prod_zero_dense_nonzero"
                else:
                    decoy_item["mismatch_kind"] = "opposite_sign"
            else:
                decoy_item["mismatch_kind"] = None
            # Wrong-positive under decoy gate uses production advantage and decoy-aware dense/prod fail.
            wrong_pos = []
            statuses = rescored["A"].get("status") or [None, None]
            for index in (0, 1):
                failed = statuses[index] != "pass" or as_bool(raw.get(f"prod_decoy_{index}"))
                if prod[index] > ZERO and failed:
                    wrong_pos.append(index)
            decoy_item["wrong_positive_members"] = wrong_pos
            decoy_item["wrong_positive"] = bool(wrong_pos)
        decoy_rows.append(decoy_item)

    numeric = summarize(numeric_rows)
    decoy = summarize(decoy_rows)
    notes = explain_check(numeric)

    loose_screen = read_jsonl(AUDIT / "p2/screen.jsonl")
    strict_reuse = read_csv(AUDIT_STRICT / "p2/reuse.csv")
    loose_reuse = read_csv(AUDIT / "p2/reuse.csv")
    strict_rows = strict_screen(loose_screen, strict_reuse)
    gate_loose = screen(loose_screen)
    gate_strict = screen(strict_rows)
    write_json(close_dir / "p2/gate_loose.json", gate_loose)
    write_json(close_dir / "p2/gate_strict.json", gate_strict)
    write_jsonl(close_dir / "p2/screen_loose.jsonl", loose_screen)
    write_jsonl(close_dir / "p2/screen_strict.jsonl", strict_rows)
    write_jsonl(close_dir / "q0/numeric_rows.jsonl", numeric_rows)
    write_jsonl(close_dir / "q0/decoy_rows.jsonl", decoy_rows)
    write_json(close_dir / "q0/decoy_rescore.json", decoy_rescored)
    write_csv(
        close_dir / "q0/reuse_strict.csv",
        strict_reuse,
    )
    write_csv(
        close_dir / "q0/reuse_loose.csv",
        loose_reuse,
    )

    original_gate = read_json(gate_path)
    payload = {
        "created_utc": utc_now(),
        "close_dir": str(close_dir),
        "original_gate": original_gate,
        "original_gate_sha256": gate_sha,
        "numeric_only": numeric,
        "with_decoy": decoy,
        "check_values": CHECK_NUMERIC,
        "check_notes": notes,
        "wrong_positive_shape": [op for op in numeric["wrong_positive_ops"] if op in SHAPE_WRONG],
        "wrong_positive_decoy": [op for op in numeric["wrong_positive_ops"] if op in DECOY_OR_PARTIAL],
        "gate_loose": gate_loose,
        "gate_strict": gate_strict,
        "min_reduction": "f3_prefix_exceeds_frozen_budget",
        "npu_used": False,
        "candidate_code_executed": False,
        "b_segment_items_2_3": "not_run",
        "decision_first_line": "HOLD_REFERENCE（A 段）",
    }
    write_json(close_dir / "q0/summary.json", payload)
    report = render_report(payload)
    (close_dir / "reports/P2_close.md").write_text(report, encoding="utf-8")
    repo_reports.mkdir(parents=True, exist_ok=True)
    (repo_reports / "P2_close.md").write_text(report, encoding="utf-8")
    # Original gate must remain untouched.
    if sha256_file(gate_path) != GATE_SHA:
        raise SystemExit("original gate.json was modified")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("/mnt/model/lientong/v4_runs"))
    parser.add_argument(
        "--repo-reports",
        type=Path,
        default=REPO / "experiments/edit_credit/reports",
    )
    args = parser.parse_args()
    payload = run(args.out_root, args.repo_reports)
    print(json.dumps({
        "close_dir": payload["close_dir"],
        "numeric_only": payload["numeric_only"],
        "with_decoy": payload["with_decoy"],
        "check_notes": payload["check_notes"],
        "gate_loose": payload["gate_loose"]["decision"],
        "gate_strict": payload["gate_strict"]["decision"],
        "original_gate_sha256": payload["original_gate_sha256"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
