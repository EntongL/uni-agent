"""Entry point for the v4 verification-budget runs.

    python3 -B experiments/verification_budget/run_v4.py inventory --run "$RUN"
    python3 -B experiments/verification_budget/run_v4.py p1 --run "$RUN"

inventory and p1 support --dry-run and --resume. Later stages exist so the
command surface is stable; they refuse to invent hardware groups.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
VERL_ROOT = REPO / "verl"
if str(VERL_ROOT) not in sys.path:
    sys.path.insert(0, str(VERL_ROOT))

from experiments.verification_budget.v4_precheck import (  # noqa: E402
    SCHEMA_VERSION,
    build_cohort,
    contracts_from_cohort,
    pool_counts,
    revise_pools,
    sha256_text,
)

BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
POOLS = REPO / "experiments/w0_ledger/pools.csv"
LEDGER = REPO / "experiments/w0_ledger/ledger.csv"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def load_state(run: Path) -> dict:
    path = run / "state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(run: Path, state: dict) -> None:
    atomic_write(run / "state.json", json.dumps(state, indent=2, sort_keys=True) + "\n")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_version(name: str) -> str | None:
    try:
        module = __import__(name)
    except Exception as exc:  # noqa: BLE001 - inventory must record the failure
        return f"unavailable:{type(exc).__name__}"
    return getattr(module, "__version__", "present")


def runtime_document() -> dict:
    verl_commit = git("-C", str(VERL_ROOT), "rev-parse", "HEAD") if (VERL_ROOT / ".git").exists() else git("rev-parse", "HEAD:verl")
    diff = git("diff", "--binary")
    return {
        "schema_version": SCHEMA_VERSION,
        "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "repo": {
            "path": str(REPO),
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "status_short": git("status", "--short"),
            "uncommitted_patch_sha256": sha256_text(diff),
            "verl_path": str(VERL_ROOT / "verl"),
            "verl_commit": verl_commit,
        },
        "packages": {
            name: package_version(name)
            for name in ("torch", "torch_npu", "triton", "pyarrow", "ray")
        },
        "trainer": {
            "advantage": "verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage",
            "estimator": "grpo",
            "norm_adv_by_std_in_grpo_default": True,
            "std": "torch.std unbiased correction=1",
            "epsilon": 1e-6,
            "single_member_group": "mean 0 and std 1, so the advantage is the reward rather than zero",
            "reward_adapter": "uni_agent.framework.task_runner.score_from_runner_result",
            "reward_manager_in_smoke_script": "dapo",
            "smoke_script_note": (
                "examples/ascend_triton/train_megatron_4b_multistep_rollout_n.sh slices a parquet "
                "and is not a production recipe. No 27B two-node launch was found or started."
            ),
            "task_reward": "kernel_bench with target_speedup 1.2 in examples/ascend_triton/task_config_claude_code.yaml",
            "kl_in_reward_smoke_default": False,
            "group_size_smoke_default": 2,
            "context_smoke": {"prompt": 22016, "response": 2048},
            "parallel_smoke": "TP=2 PP=4 CP=1 on 16 NPUs; this host currently exposes 4 NPUs",
        },
        "weights": {
            "loaded": False,
            "reason": "no authorized policy endpoint and no recovered training checkpoint",
            "candidate_path_not_verified": "/mnt/model/models/Qwen3.8-27B",
        },
        "policy_endpoint": {
            "V4_BASE_URL": os.environ.get("V4_BASE_URL"),
            "MODEL_API_KEY": "set" if os.environ.get("MODEL_API_KEY") else "unset",
        },
    }


def write_inventory(run: Path) -> dict:
    cohort = build_cohort(BENCH)
    contracts = contracts_from_cohort(cohort)
    pools = revise_pools(POOLS)
    config = {
        "seed": cohort["seed"],
        "bench": str(BENCH),
        "bench_manifest_sha256": file_sha(BENCH / "manifest.json"),
        "pools_v3_sha256": file_sha(POOLS),
        "ledger_sha256": file_sha(LEDGER),
        "schema_version": SCHEMA_VERSION,
    }
    config_hash = sha256_text(json.dumps(config, sort_keys=True))
    for row in contracts:
        row["run_id"] = run.name
        row["stage"] = "p0"
        row["config_hash"] = config_hash
    p0 = run / "p0"
    p0.mkdir(parents=True, exist_ok=True)
    pool_fields = [
        "pool_v3", "pool_v4", "level", "op", "family_v3", "family_v4",
        "n_workloads", "n_varying_axes", "dtypes", "review",
    ]
    with (p0 / "pools.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=pool_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pools)
    contract_text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in contracts)
    atomic_write(p0 / "contracts.jsonl", contract_text)
    atomic_write(
        p0 / "exclusions.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in cohort["exclusions"])
        + "".join(json.dumps(row, sort_keys=True) + "\n" for row in cohort["false_positive_overlaps"]),
    )
    runtime = runtime_document()
    runtime["config_hash"] = config_hash
    runtime["pool_counts_v3"] = pool_counts(pools, "pool_v3")
    runtime["pool_counts_v4"] = pool_counts(pools, "pool_v4")
    runtime["cohort"] = {
        "training_ops": cohort["training_ops"],
        "eligible_groups": cohort["eligible_groups"],
        "pilot": [row["op_id"] for row in contracts if row["role"] == "pilot"],
        "screen": [row["op_id"] for row in contracts if row["role"] == "screen"],
        "observation": [row["op_id"] for row in contracts if row["role"] == "observation"],
        "substitutions": cohort["substitutions"],
        "pilot_families": sorted({row["family"] for row in contracts if row["role"] == "pilot"}),
        "screen_families": sorted({row["family"] for row in contracts if row["role"] == "screen"}),
    }
    atomic_write(p0 / "runtime.json", json.dumps(runtime, indent=2, sort_keys=True) + "\n")
    outputs = {
        "pools.csv": file_sha(p0 / "pools.csv"),
        "contracts.jsonl": file_sha(p0 / "contracts.jsonl"),
        "exclusions.jsonl": file_sha(p0 / "exclusions.jsonl"),
        "runtime.json": file_sha(p0 / "runtime.json"),
    }
    decision = "GO" if len(runtime["cohort"]["pilot"]) == 4 else "HOLD"
    report = render_p0(run, runtime, decision, outputs, config_hash)
    atomic_write(run / "reports" / "P0.md", report)
    repo_report = REPO / "experiments/verification_budget/reports/P0.md"
    atomic_write(repo_report, report)
    return {"decision": decision, "outputs": outputs, "config_hash": config_hash, "cohort": runtime["cohort"]}


def render_p0(run: Path, runtime: dict, decision: str, outputs: dict, config_hash: str) -> str:
    cohort = runtime["cohort"]
    lines = [
        f"{decision}",
        "",
        "# P0 离线预检",
        "",
        f"运行目录 `{run}`。配置哈希 `{config_hash}`。",
        f"主仓 `{runtime['repo']['commit']}`，verl `{runtime['repo']['verl_commit']}`。",
        f"未提交补丁哈希 `{runtime['repo']['uncommitted_patch_sha256']}`。",
        "",
        "## 判据",
        "",
        f"- 联调题 {len(cohort['pilot'])}/4，族 {', '.join(cohort['pilot_families']) or '无'}。",
        f"- 筛查题 {len(cohort['screen'])}/24，族 {', '.join(cohort['screen_families']) or '无'}。",
        f"- 短训观察题 {len(cohort['observation'])}（预注册目标 8；不足部分没有另找来源）。",
        f"- 训练侧算子 {cohort['training_ops']}，去重后合法语义组 {cohort['eligible_groups']}。",
        f"- 分池 v3 {runtime['pool_counts_v3']}。",
        f"- 分池 v4 {runtime['pool_counts_v4']}。原 `experiments/w0_ledger/pools.*` 未改。",
        "",
        "## 联调题",
        "",
        *[f"- `{op}`" for op in cohort["pilot"]],
        "",
        "## 筛查题",
        "",
        *[f"- `{op}`" for op in cohort["screen"]],
        "",
        "## 口径",
        "",
        "- 开发题来自 AscendKernelBench 的 50 道训练侧源码。盲测同名算子、pooling、conv、attention，以及与已封存 cumsum 同组的 masked cumsum，已排除。",
        "- 题面原文件只有固定 shape。合同改写成 small/medium/large 各 4 个输入，float32、contiguous、层等权。单张量超过 67108864 个元素时，原始 shape 只保留为正确性锚点，性能层仍按可测尺寸分开。没有旧候选，因此不会用新合同回罚旧代码。",
        "- 容差沿用 KernelGYM sandbox_v3 的 float32：rtol=2^-13，atol=1e-5。",
        "- 训练器优势函数是 verl GRPO，`torch.std` 为无偏样本标准差，epsilon=1e-6。单成员组不会变成零优势。",
        "- 成功轨迹默认仍会被任务清理。只有设置 `artifact_export_dir` 时，清理前会把参考、候选和最终评估拷走；导出失败则保留原目录。",
        "- 权重没有加载。`/mnt/model/models/Qwen3.8-27B` 只是磁盘上的候选路径，不是这次核对过的训练检查点。",
        "",
        "## 证据",
        "",
        *[f"- `{name}` `{digest}`" for name, digest in outputs.items()],
        "",
        "下一条命令：`python3 -B experiments/verification_budget/run_v4.py p1 --run " + str(run) + "`",
        "",
    ]
    return "\n".join(lines)


def npu_probe() -> dict:
    try:
        import torch
        import torch_npu
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    if not torch_npu.npu.is_available():
        return {"available": False, "count": 0}
    count = torch_npu.npu.device_count()
    device = "npu:0"
    left = torch.randn(256, 256, device=device)
    right = torch.randn(256, 256, device=device)

    def forward():
        return left @ right

    for _ in range(5):
        forward()
    torch.npu.synchronize()
    samples = []
    for block in range(4):
        order = ("copy_a", "copy_b") if block % 2 == 0 else ("copy_b", "copy_a")
        for name in order:
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            forward()
            torch.npu.synchronize()
            samples.append({"block": block, "copy": name, "host_ns": time.perf_counter_ns() - start})
    return {
        "available": True,
        "count": count,
        "device": device,
        "label": "eager_identical_pair_harness_not_a_frozen_delta",
        "samples": samples,
    }


def kernelgym_probe() -> dict:
    import urllib.request

    try:
        with urllib.request.urlopen("http://10.1.30.41:19001/health", timeout=4) as response:
            body = response.read(400).decode("utf-8", errors="replace")
            return {"http_status": response.status, "body_prefix": body}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def write_p1(run: Path) -> dict:
    endpoint = bool(os.environ.get("V4_BASE_URL") and os.environ.get("MODEL_API_KEY"))
    groups = run / "p1" / "groups.jsonl"
    have_groups = groups.exists() and any(groups.read_text(encoding="utf-8").splitlines())
    probe = {
        "policy_endpoint_configured": endpoint,
        "recovered_groups": have_groups,
        "npu": npu_probe(),
        "kernelgym": kernelgym_probe(),
    }
    samples = probe["npu"].get("samples") or []
    spent = sum(row["host_ns"] for row in samples) / 1e9
    probe["occupied_forward_s"] = spent
    atomic_write(run / "p1" / "harness_smoke.json", json.dumps(probe, indent=2, sort_keys=True) + "\n")
    if endpoint and have_groups:
        decision = "HOLD"
        reason = "endpoint and a group file exist, but this runner does not yet replay trainer tensors"
    else:
        decision = "HOLD"
        reason = "没有可复原的 GRPO 组，也没有已授权的策略端点；任务 API 与计时夹具不能代替联调"
    report = "\n".join(
        [
            decision,
            "",
            "# P1 四题联调",
            "",
            reason + "。",
            "",
            f"- 策略端点已配置：{endpoint}。",
            f"- 已恢复组文件：{have_groups}。",
            f"- 本机 NPU 可见数：{probe['npu'].get('count', 0)}。eager 同函数配对只验证主机时钟和同步，不冻结噪声带。",
            "- KernelGYM `http://10.1.30.41:19001/health` 已探测，响应前缀写入 `p1/harness_smoke.json`。",
            "- 未启动 Ray，未加载 27B，未改任何训练进程。",
            "",
            "证据：`p1/harness_smoke.json`。",
            "",
            "在 `V4_BASE_URL` 与 `MODEL_API_KEY` 就绪、并且同一 uid 下至少两个会话的代码、mask 和优势被保存之前，不进入 P2，也不启动 RL。",
            "",
        ]
    )
    atomic_write(run / "reports" / "P1.md", report)
    atomic_write(REPO / "experiments/verification_budget/reports/P1.md", report)
    return {"decision": decision, "reason": reason, "spent_card_s": spent}


def refuse_later(stage: str, run: Path) -> dict:
    p1_path = run / "reports" / "P1.md"
    p1 = p1_path.read_text(encoding="utf-8").splitlines()[0] if p1_path.exists() else "MISSING"
    if p1 != "GO":
        decision = "STOP"
        reason = f"P1 is {p1}; {stage} was not started and no screen.jsonl was written"
        title = {"screen": "P2", "replay": "P3", "gradient": "P4", "train": "P5"}.get(stage, stage)
        text = "\n".join(
            [
                decision,
                "",
                f"# {title} 未启动",
                "",
                f"P1 结论是 {p1}。这不是 24 题筛查脚本给出的 STOP_JOINT。预注册规则要求 P1 通过后才做筛查、遮挡回放或训练。没有生成 `screen.jsonl`，也没有用模拟优势调用判定脚本。",
                "",
                "下一条命令仍是补齐真实 GRPO 组，而不是进入 P3。",
                "",
            ]
        )
        atomic_write(run / "reports" / f"{title}.md", text)
        atomic_write(REPO / "experiments/verification_budget/reports" / f"{title}.md", text)
        return {"decision": decision, "reason": reason}
    raise SystemExit(f"{stage} is not implemented because P1 has not produced a real group table")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "p1", "screen", "replay", "gradient", "train"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.dry_run:
        if args.stage == "inventory":
            cohort = build_cohort(BENCH)
            print(json.dumps(
                {
                    "pilot": len(cohort["pilot"]),
                    "screen": len(cohort["screen"]),
                    "observation": len(cohort["observation"]),
                    "eligible_groups": cohort["eligible_groups"],
                },
                sort_keys=True,
            ))
        else:
            print(json.dumps({"stage": args.stage, "dry_run": True}, sort_keys=True))
        return
    if not run.exists():
        raise SystemExit(f"run directory does not exist: {run}")
    state = load_state(run)
    if args.resume and args.stage in state.get("completed_keys", []) and args.stage != "p1":
        print(json.dumps({"resumed": True, "stage": args.stage, "decision": state.get("status")}, sort_keys=True))
        return
    if args.stage == "inventory":
        result = write_inventory(run)
    elif args.stage == "p1":
        result = write_p1(run)
    else:
        result = refuse_later(args.stage, run)
    completed = list(state.get("completed_keys", []))
    if args.stage not in completed:
        completed.append(args.stage)
    state.update(
        {
            "run_id": run.name,
            "stage": args.stage,
            "status": result["decision"],
            "completed_keys": completed,
            "evidence": result.get("outputs", state.get("evidence", {})),
            "spent_card_s": state.get("spent_card_s", 0) + float(result.get("spent_card_s") or 0),
            "next_command": (
                f"python3 -B experiments/verification_budget/run_v4.py p1 --run {run}"
                if result["decision"] == "GO"
                else "blocked: set V4_BASE_URL and MODEL_API_KEY, then collect one real GRPO group before screen"
            ),
            "blocker": result.get("reason", state.get("blocker")),
            "config_hash": result.get("config_hash", state.get("config_hash")),
        }
    )
    save_state(run, state)
    print(json.dumps({"stage": args.stage, "decision": result["decision"], "run": str(run)}, sort_keys=True))


if __name__ == "__main__":
    main()
