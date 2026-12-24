"""Build the Q1b parquet files and configs, and run the pre-start checks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import yaml

from experiments.edit_credit import authorization
from experiments.edit_credit.io_util import utc_now, utc_stamp, write_json
from experiments.edit_credit.q1b_prepare import (
    EDIT,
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
RUNTIME_BASE = REPO / "examples/quickstart/training/runtime_env_npu_smoke.yaml"
# The smoke group is part of batch 1, so the rest of batch 1 leaves that op out.
BATCHES = {
    "smoke": {"segment": "B2 第一批", "n_resp": 2},
    "batch1": {"segment": "B2 第一批", "n_resp": 2},
    "batch2_dynamic": {"segment": "B2 第二批", "n_resp": 4},
    "batch2_original": {"segment": "B2 第二批", "n_resp": 2},
}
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


def build_parquets(run_dir: Path, batch: str) -> dict:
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
    rows = {
        "smoke": dynamic_rows[:1],
        "batch1": dynamic_rows[1:],
        "batch2_dynamic": dynamic_rows,
        "batch2_original": original_rows,
    }[batch]
    path = run_dir / f"data/{batch}.parquet"
    write_parquet(path, rows)
    n_resp = BATCHES[batch]["n_resp"]
    return {
        "path": str(path),
        "rows": len(rows),
        "n_resp": n_resp,
        "sessions": len(rows) * n_resp,
        "ops": [row["extra_info"]["instance_id"] for row in rows],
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
    # Keep the base env: without its Huawei and Ray settings the job asks for GPUs.
    runtime = yaml.safe_load(RUNTIME_BASE.read_text(encoding="utf-8"))
    runtime["env_vars"].update(
        {
            "V4_STOP_BEFORE_UPDATE": "1",
            "V4_ADVANTAGE_DUMP": str(run_dir / "trainer_advantages.json"),
            "V4_EXPORT_PER_EPISODE": "1",
            "RAY_AUTH_MODE": "disabled",
        }
    )
    (launch_dir / "runtime_env.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    return {
        "max_turns": 12,
        "artifact_export_dir": export_dir,
        "log_dir": log_dir,
        "model_path": str(MODEL_PATH),
        "train_script": "examples/ascend_triton/train_megatron_4b_multistep.sh",
        "stop_before_update": True,
        "task_config": str(launch_dir / "task_config.yaml"),
        "runtime_env": str(launch_dir / "runtime_env.yaml"),
    }


def preflight(run_dir: Path, sealed_dir: Path, segment: str) -> dict:
    patches = patches_in_committed_tree()
    auth = authorization.is_authorized(segment)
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
        "hidden_shapes_private": json.loads(
            (EDIT / "q1b/hidden_manifest.json").read_text(encoding="utf-8")
        ).get("shapes_depend_on_seed") is True,
    }
    return {
        "expected_fail_until_owner_acts": expected_fail,
        "required": required_pass,
        "patches": patches,
        "all_required_passed": all(required_pass.values()),
        "segment": segment,
        "ready_to_start_b2": all(required_pass.values()) and auth and all(patches.values()),
    }


def run(batch: str) -> dict:
    stamp = utc_stamp()
    run_dir = V4_RUNS / f"q1b_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "artifacts").mkdir()
    (run_dir / "logs").mkdir()
    manifest = json.loads((EDIT / "q1b/hidden_manifest.json").read_text(encoding="utf-8"))
    sealed_dir = Path(manifest["sealed_dir"])
    parquet = build_parquets(run_dir, batch)
    configs = parse_configs(run_dir)
    checks = preflight(run_dir, sealed_dir, BATCHES[batch]["segment"])
    payload = {
        "created_utc": utc_now(),
        "batch": batch,
        "run_dir": str(run_dir),
        "sealed_dir": str(sealed_dir),
        "parquet": parquet,
        "configs": configs,
        "preflight": checks,
    }
    write_json(run_dir / "state.json", payload)
    write_json(EDIT / "q1b/launch_state.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default="smoke", choices=sorted(BATCHES))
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
