"""Classify cudaLLM training steps as normal, policy collapse, facility failure, or unknown.

Read-only. Does not load weights or modify run directories.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.edit_credit.io_util import utc_now, write_json
from experiments.edit_credit.reconstruct_versions import TokenizerHolder, parse_tool_calls

EDIT = Path(__file__).resolve().parent
PROD_ROOT = Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs")
TOKENIZER_DIR = Path("/mnt/model/models/Qwen3.8-27B")
TRAIN_PARQUET = Path(
    "/mnt/model/linkst/ascend-rl/uni-agent/var/datasets/"
    "benchmark-cudaLLM-full-split-20261124/train.parquet"
)
VAL_PARQUET = Path(
    "/mnt/model/linkst/ascend-rl/uni-agent/var/datasets/"
    "benchmark-cudaLLM-full-split-20261124/validation-sampled160.parquet"
)
RUNS = {
    "formal-h2": PROD_ROOT / "qwen38-27b-cudallm-formal-h2",
    "klfix-h2": PROD_ROOT / "qwen38-27b-cudallm-klfix-h2",
    "knee05": PROD_ROOT / "qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800",
}
FACILITY_PATTERNS = {
    "gateway": re.compile(
        r"502 Bad Gateway|503 Service Unavailable|connection refused|APITimeoutError|RateLimitError|gateway timeout",
        re.I,
    ),
    "sandbox": re.compile(
        r"sandbox (failed|error|timeout)|failed to (start|create|connect).*sandbox|docker.*(error|fail)|container.*(error|fail)",
        re.I,
    ),
    "kernelgym": re.compile(
        r"error_code=FACILITY|FACILITY_ERROR|KernelGYM (unavailable|timeout|crashed)|kernelgym.*(connection refused|unavailable|failed to start)",
        re.I,
    ),
    "timeout": re.compile(r"error_code=TIMEOUT|SESSION_TIMEOUT|TimeoutError|timed out", re.I),
    "context": re.compile(
        r"context length|maximum context|prompt too long|context_length_exceeded|too many tokens",
        re.I,
    ),
}
TASK_OP_RE = re.compile(r"Triton operator task (\S+) produced")
SEED = 20261224


def load_ids(path: Path) -> set[str]:
    import pyarrow.parquet as pq

    ids = set()
    if not path.exists():
        return ids
    for row in pq.read_table(path).to_pylist():
        extra = row.get("extra_info") or {}
        instance = extra.get("instance_id") or ""
        if instance:
            ids.add(str(instance).removeprefix("cudallm/"))
            ids.add(str(instance))
    return ids


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return float(ordered[index])


def classify_step(stats: dict) -> str:
    n = stats["n_sessions"]
    if n <= 0:
        return "无法判断"
    facility_rate = stats["facility_session_rate"]
    unfinished_rate = stats["unfinished_rate"]
    zero_write = stats["zero_write_rate"]
    mean_writes = stats["mean_writes"]
    readable = stats["readable_rate"]
    if facility_rate >= 0.30:
        return "设施故障"
    if readable < 0.5:
        return "无法判断"
    healthy = facility_rate < 0.15 and readable >= 0.80
    if healthy and (zero_write >= 0.50 or mean_writes < 0.50):
        return "策略崩塌"
    if healthy and mean_writes >= 1.0 and zero_write < 0.40:
        return "正常"
    return "无法判断"


def session_record(session_dir: Path, train_ids: set[str], val_ids: set[str]) -> dict:
    traj_path = session_dir / "trajectory.json"
    task_log = session_dir / "task.log"
    framework_log = session_dir / "framework.log"
    readable = traj_path.exists()
    reward = None
    turns = None
    finished = None
    response_len = None
    prompt_len = None
    if readable:
        try:
            payload = json.loads(traj_path.read_text(encoding="utf-8"))
            traj = (payload.get("trajectories") or [{}])[0]
            reward = traj.get("reward_score")
            turns = traj.get("num_turns")
            finished = traj.get("finished")
            response_len = traj.get("response_len")
            prompt_len = traj.get("prompt_len")
        except (OSError, json.JSONDecodeError):
            readable = False
    logs = ""
    for path in (task_log, framework_log):
        if path.exists():
            logs += path.read_text(encoding="utf-8", errors="replace") + "\n"
    facility = {name: bool(pattern.search(logs)) for name, pattern in FACILITY_PATTERNS.items()}
    op_id = None
    match = TASK_OP_RE.search(logs)
    if match:
        op_id = match.group(1)
    split = "unknown"
    key = (op_id or "").removeprefix("cudallm/")
    if op_id and (op_id in val_ids or key in val_ids):
        split = "val"
    elif op_id and (op_id in train_ids or key in train_ids):
        split = "train"
    return {
        "session_id": session_dir.name,
        "readable": readable,
        "reward": reward,
        "turns": turns,
        "finished": finished,
        "response_len": response_len,
        "prompt_len": prompt_len,
        "facility": facility,
        "any_facility": any(facility.values()),
        "op_id": op_id,
        "split": split,
        "has_npz": (session_dir / "trajectory.npz").exists(),
        "session_dir": str(session_dir),
    }


def count_writes_from_versions() -> dict[tuple[str, str], int]:
    path = EDIT / "q1/versions.jsonl"
    counts: dict[tuple[str, str], int] = defaultdict(int)
    seen_write: dict[tuple[str, str], set] = defaultdict(set)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("source") != "write":
                continue
            key = (row.get("run_id"), row.get("uid"))
            digest = row.get("code_hash")
            if digest in seen_write[key]:
                continue
            seen_write[key].add(digest)
            counts[key] += 1
    return counts


def run() -> dict:
    train_ids = load_ids(TRAIN_PARQUET)
    val_ids = load_ids(VAL_PARQUET)
    write_counts = count_writes_from_versions()
    run_id_map = {
        "formal-h2": "qwen38-27b-cudallm-formal-h2",
        "klfix-h2": "qwen38-27b-cudallm-klfix-h2",
        "knee05": "qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800",
    }
    report_runs = {}
    zero_write_pool = []
    for short, run_dir in RUNS.items():
        agents = run_dir / "agents"
        steps = {}
        if not agents.exists():
            report_runs[short] = {"missing": True}
            continue
        for step_dir in sorted(agents.glob("step_*"), key=lambda p: int(p.name.split("_")[1])):
            step = int(step_dir.name.split("_")[1])
            rows = []
            for session_dir in sorted(p for p in step_dir.iterdir() if p.is_dir()):
                rec = session_record(session_dir, train_ids, val_ids)
                rec["n_writes"] = write_counts.get((run_id_map[short], session_dir.name), 0)
                rec["zero_write"] = rec["n_writes"] == 0
                rows.append(rec)
                if rec["zero_write"] and rec["has_npz"]:
                    zero_write_pool.append({**rec, "run": short, "step": step})
            n = len(rows)
            rewards = [row["reward"] for row in rows if isinstance(row["reward"], (int, float))]
            writes = [row["n_writes"] for row in rows]
            turns = [row["turns"] for row in rows if isinstance(row["turns"], (int, float))]
            lengths = [row["response_len"] for row in rows if isinstance(row["response_len"], (int, float))]
            facility_counts = Counter()
            for row in rows:
                for name, flag in row["facility"].items():
                    if flag:
                        facility_counts[name] += 1
            split_counts = Counter(row["split"] for row in rows)
            stats = {
                "step": step,
                "n_sessions": n,
                "readable_rate": (sum(1 for row in rows if row["readable"]) / n) if n else 0.0,
                "mean_reward": (sum(rewards) / len(rewards)) if rewards else None,
                "zero_write_rate": (sum(1 for row in rows if row["zero_write"]) / n) if n else 0.0,
                "mean_writes": (sum(writes) / n) if n else 0.0,
                "mean_turns": (sum(turns) / len(turns)) if turns else None,
                "response_len_p50": percentile(lengths, 0.5),
                "response_len_p90": percentile(lengths, 0.9),
                "turns_p50": percentile([float(x) for x in turns], 0.5),
                "unfinished_rate": (sum(1 for row in rows if row["finished"] is False) / n) if n else 0.0,
                "facility_counts": dict(facility_counts),
                "facility_session_rate": (sum(1 for row in rows if row["any_facility"]) / n) if n else 0.0,
                "split_counts": dict(split_counts),
                "unmatched_sessions": split_counts.get("unknown", 0),
            }
            stats["label"] = classify_step(stats)
            steps[str(step)] = stats
        report_runs[short] = {"n_steps": len(steps), "steps": steps}

    rng = random.Random(SEED)
    samples = []
    if zero_write_pool:
        picks = zero_write_pool[:]
        rng.shuffle(picks)
        tokenizer = TokenizerHolder(TOKENIZER_DIR)
        for item in picks[:5]:
            text = ""
            try:
                text = tokenizer.decode_npz(Path(item["session_dir"]) / "trajectory.npz")
            except Exception as exc:  # noqa: BLE001
                text = f"decode_failed:{exc}"
            calls = parse_tool_calls(text) if not text.startswith("decode_failed") else []
            samples.append(
                {
                    "run": item["run"],
                    "step": item["step"],
                    "session_id": item["session_id"],
                    "n_tool_calls": len(calls),
                    "tools": [call.get("name") for call in calls[:12]],
                    "reward": item["reward"],
                    "finished": item["finished"],
                    "facility": item["facility"],
                    "decoded_excerpt": text[:600],
                }
            )

    payload = {
        "created_utc": utc_now(),
        "npu_used": False,
        "weights_loaded": False,
        "runs": report_runs,
        "zero_write_samples": samples,
        "rules": {
            "设施故障": "facility_session_rate>=0.30; KernelGYM candidate RUNTIME_ERROR and eval_completed=false from a missing kernel are not facility faults",
            "策略崩塌": "facility healthy and (zero_write_rate>=0.50 or mean_writes<0.50)",
            "正常": "facility healthy, mean_writes>=1.0, zero_write_rate<0.40",
            "无法判断": "otherwise, including readable_rate<0.5",
        },
    }
    write_json(EDIT / "q1/cudallm_step_status.json", payload)
    write_report(payload)
    return payload


def write_report(payload: dict) -> None:
    lines = [
        "# cudaLLM 逐步状态分类",
        "",
        "只读 `trajectory.json`、`task.log`、`framework.log`，Write 次数来自 Q1 已重建台账。不读权重，不改 run 目录。",
        "后期趋势只应在标为「正常」的步上计算。",
        "",
        "分类规则：",
        f"- 设施故障：{payload['rules']['设施故障']}",
        f"- 策略崩塌：{payload['rules']['策略崩塌']}",
        f"- 正常：{payload['rules']['正常']}",
        f"- 无法判断：{payload['rules']['无法判断']}",
        "",
    ]
    for short, block in payload["runs"].items():
        lines.append(f"## {short}")
        lines.append("")
        if block.get("missing"):
            lines.append("运行目录缺失。")
            lines.append("")
            continue
        counts = Counter(step["label"] for step in block["steps"].values())
        lines.append(
            "步数 {n}：正常 {a}，策略崩塌 {b}，设施故障 {c}，无法判断 {d}。".format(
                n=block["n_steps"],
                a=counts.get("正常", 0),
                b=counts.get("策略崩塌", 0),
                c=counts.get("设施故障", 0),
                d=counts.get("无法判断", 0),
            )
        )
        lines.append("")
        lines.append("| step | n | 奖励均值 | 零Write占比 | 平均Write | 未完成占比 | 设施会话占比 | 对不上题单 | 标签 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for step, stats in block["steps"].items():
            reward = "NA" if stats["mean_reward"] is None else f"{stats['mean_reward']:.3f}"
            lines.append(
                f"| {step} | {stats['n_sessions']} | {reward} | {stats['zero_write_rate']:.3f} | "
                f"{stats['mean_writes']:.2f} | {stats['unfinished_rate']:.3f} | {stats['facility_session_rate']:.3f} | "
                f"{stats['unmatched_sessions']} | {stats['label']} |"
            )
        lines.append("")
    lines.append("## 零 Write 会话抽查")
    lines.append("")
    for sample in payload.get("zero_write_samples") or []:
        lines.append(
            f"- {sample['run']} step {sample['step']} `{sample['session_id']}`："
            f"工具 {sample['tools']}，reward={sample['reward']}，finished={sample['finished']}。"
        )
        excerpt = (sample.get("decoded_excerpt") or "").replace("\n", " ")[:240]
        lines.append(f"  解码摘录：{excerpt}")
    lines.append("")
    path = EDIT / "reports/Q1_cudallm_steps.md"
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    payload = run()
    summary = {
        short: Counter(step["label"] for step in (block.get("steps") or {}).values())
        for short, block in payload["runs"].items()
    }
    print(json.dumps({"labels": {k: dict(v) for k, v in summary.items()}, "n_samples": len(payload["zero_write_samples"])}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
