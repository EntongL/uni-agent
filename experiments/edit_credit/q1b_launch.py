"""Build Q1b parquet files and parse launch configs. A-segment stops before model load."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import yaml

from experiments.edit_credit.io_util import utc_now, utc_stamp, write_json
from experiments.edit_credit.q1b_prepare import (
    EDIT,
    HIDDEN_SEED,
    P2_TASK,
    REPO,
    USABLE_27,
    load_source_rows,
    original_parquet_row,
    prepare,
)
from experiments.edit_credit.reconstruct_versions import USABLE_27 as USABLE

V4_RUNS = Path("/mnt/model/lientong/v4_runs")
MODEL_PATH = Path("/mnt/model/models/Qwen3.8-27B")
PLAN = REPO / "ascend_dsl_evolution_exp_plan_v5.md"
TASK_PY = REPO / "uni_agent/tasks/triton_op_generator/task.py"
TRAINER_PY = REPO / "verl/verl/trainer/ppo/v1/trainer_base.py"


def committed_text(relpath: str, *, cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", "show", f"HEAD:{relpath}"],
        cwd=str(cwd or REPO),
        text=True,
        capture_output=True,
    )
    return proc.stdout if proc.returncode == 0 else ""


def authorization_filled() -> bool:
    text = PLAN.read_text(encoding="utf-8")
    # The B-segment table rows stay empty until the owner fills device ids.
    for line in text.splitlines():
        if line.startswith(">    | B1 |") or line.startswith(">    | B2"):
            cells = [cell.strip() for cell in line.strip("> ").split("|")]
            if len(cells) >= 3 and cells[1] and cells[2]:
                return True
    return False


def patches_in_committed_tree() -> dict:
    task = committed_text("uni_agent/tasks/triton_op_generator/task.py")
    trainer = committed_text("verl/trainer/ppo/v1/trainer_base.py", cwd=REPO / "verl")
    return {
        "artifact_export_dir": "artifact_export_dir" in task,
        "V4_EXPORT_PER_EPISODE": "V4_EXPORT_PER_EPISODE" in task,
        "V4_STOP_BEFORE_UPDATE": "V4_STOP_BEFORE_UPDATE" in trainer,
        "V4_ADVANTAGE_DUMP": "V4_ADVANTAGE_DUMP" in trainer,
    }


def hidden_dir_outside_repo(sealed_dir: Path) -> bool:
    resolved = sealed_dir.resolve()
    repo = REPO.resolve()
    return repo not in resolved.parents and resolved != repo


def write_parquet(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def build_parquets(run_dir: Path) -> dict:
    source_rows = load_source_rows()
    visible = EDIT / "q1b/agent_visible"
    contracts = {}
    for line in (EDIT / "q1b/contracts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            contracts[row["op_id"]] = row
    sample = json.loads((EDIT / "q1b/original_prompt_sample.json").read_text(encoding="utf-8"))
    dynamic_rows = []
    for index, op_id in enumerate(sorted(USABLE)):
        agent_dir = visible / op_id.replace("/", "_")
        prompt = (agent_dir / "prompt.txt").read_text(encoding="utf-8")
        rewritten = (agent_dir / "reference.py").read_text(encoding="utf-8")
        from experiments.edit_credit.q1b_prepare import dynamic_parquet_row

        dynamic_rows.append(dynamic_parquet_row(op_id, rewritten, prompt, source_rows, index))
    original_rows = [
        original_parquet_row(op_id, source_rows, index) for index, op_id in enumerate(sample["ops"])
    ]
    batch1 = run_dir / "data/batch1_dynamic.parquet"
    batch2 = run_dir / "data/batch2_dynamic.parquet"
    control = run_dir / "data/batch2_original.parquet"
    write_parquet(batch1, dynamic_rows)
    write_parquet(batch2, dynamic_rows)
    write_parquet(control, original_rows)
    return {
        "batch1_dynamic": {"path": str(batch1), "rows": len(dynamic_rows), "n_resp": 2, "sessions": len(dynamic_rows) * 2},
        "batch2_dynamic": {"path": str(batch2), "rows": len(dynamic_rows), "n_resp": 4, "sessions": len(dynamic_rows) * 4},
        "batch2_original": {"path": str(control), "rows": len(original_rows), "n_resp": 2, "sessions": len(original_rows) * 2},
        "dynamic_ops": sorted(USABLE),
        "original_ops": sample["ops"],
        "n_contracts": len(contracts),
    }


def parse_configs(run_dir: Path) -> dict:
    text = P2_TASK.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    if isinstance(cfg, list):
        cfg = cfg[0]
    assert int(cfg["agent"]["max_turns"]) == 12
    export_dir = str(run_dir / "artifacts")
    log_dir = str(run_dir / "logs")
    cfg["cleanup_episode"] = True
    cfg["artifact_export_dir"] = export_dir
    cfg["retain_failed_episode"] = True
    launch_dir = run_dir / "launch"
    launch_dir.mkdir(parents=True, exist_ok=True)
    (launch_dir / "task_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    runtime = {
        "env_vars": {
            "V4_STOP_BEFORE_UPDATE": "1",
            "V4_ADVANTAGE_DUMP": str(run_dir / "trainer_advantages.json"),
            "V4_EXPORT_PER_EPISODE": "1",
            "RAY_AUTH_MODE": "disabled",
        }
    }
    (launch_dir / "runtime_env.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    return {
        "max_turns": 12,
        "artifact_export_dir": export_dir,
        "log_dir": log_dir,
        "model_path": str(MODEL_PATH),
        "train_script": "examples/ascend_triton/train_megatron_4b_multistep.sh",
        "stop_before_update": True,
        "group_size_batch1": 2,
        "group_size_batch2": 4,
        "seed": HIDDEN_SEED,
    }


def preflight(run_dir: Path, sealed_dir: Path) -> dict:
    patches = patches_in_committed_tree()
    auth = authorization_filled()
    hidden_ok = hidden_dir_outside_repo(sealed_dir)
    export_ok = hidden_dir_outside_repo(run_dir / "artifacts")
    log_ok = hidden_dir_outside_repo(run_dir / "logs")
    expected_fail = {
        "authorization_table_filled": auth,
        "patches_in_committed_tree": all(patches.values()),
    }
    required_pass = {
        "hidden_dir_outside_repo": hidden_ok,
        "export_dir_outside_repo": export_ok,
        "log_dir_outside_repo": log_ok,
        "model_path_exists": MODEL_PATH.exists(),
    }
    return {
        "expected_fail_until_owner_acts": expected_fail,
        "required": required_pass,
        "patches": patches,
        "all_required_passed": all(required_pass.values()),
        "ready_to_start_b2": all(required_pass.values()) and auth and all(patches.values()),
    }


def run(batch: str = "a_segment") -> dict:
    stamp = utc_stamp()
    run_dir = V4_RUNS / f"q1b_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "artifacts").mkdir()
    (run_dir / "logs").mkdir()
    manifest = json.loads((EDIT / "q1b/hidden_manifest.json").read_text(encoding="utf-8"))
    sealed_dir = Path(manifest["sealed_dir"])
    parquets = build_parquets(run_dir)
    configs = parse_configs(run_dir)
    checks = preflight(run_dir, sealed_dir)
    payload = {
        "created_utc": utc_now(),
        "stage": "A",
        "round": 3,
        "batch": batch,
        "run_dir": str(run_dir),
        "sealed_dir": str(sealed_dir),
        "parquets": parquets,
        "configs": configs,
        "preflight": checks,
        "npu_used": False,
        "model_loaded": False,
        "candidate_code_executed": False,
        "dry_run": True,
    }
    write_json(run_dir / "state.json", payload)
    write_json(EDIT / "q1b/launch_state.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default="a_segment")
    parser.add_argument("--prepare-hidden", action="store_true")
    args = parser.parse_args()
    if args.prepare_hidden:
        prepare(EDIT / "q1b")
    payload = run(args.batch)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not payload["preflight"]["all_required_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
