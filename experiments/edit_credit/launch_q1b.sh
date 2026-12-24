#!/usr/bin/env bash
# Q1b launch helper. A-segment default is dry-run: parse configs, do not load a model,
# do not occupy NPU, and do not start Ray.
set -euo pipefail

REPO=/mnt/model/lientong/uni-agent-dsl-demo
EDIT="${REPO}/experiments/edit_credit"
OUT="${OUT:-${EDIT}/q1b/launch}"
DRY_RUN="${DRY_RUN:-1}"
P2_TASK=/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p2/task_config.yaml

source /mnt/model/lientong/venv/bin/activate
cd "${REPO}"
mkdir -p "${OUT}"

python3 - <<'PY'
import os
from pathlib import Path
import yaml

repo = Path("/mnt/model/lientong/uni-agent-dsl-demo")
out = Path(os.environ.get("OUT", str(repo / "experiments/edit_credit/q1b/launch")))
p2_task = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p2/task_config.yaml")
text = p2_task.read_text(encoding="utf-8")
cfg = yaml.safe_load(text)
if isinstance(cfg, list):
    cfg = cfg[0]
assert int(cfg["agent"]["max_turns"]) == 12, cfg["agent"]["max_turns"]
assert int(cfg["agent_verification_attempts"]) == 3
assert int(cfg["evaluation_retries"]) == 1
export_dir = str(repo / "experiments/edit_credit/q1b/artifacts")
cfg["cleanup_episode"] = True
cfg["artifact_export_dir"] = export_dir
cfg["retain_failed_episode"] = True
out.mkdir(parents=True, exist_ok=True)
(out / "task_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
runtime = {
    "env_vars": {
        "V4_STOP_BEFORE_UPDATE": "1",
        "V4_ADVANTAGE_DUMP": str(repo / "experiments/edit_credit/q1b/trainer_advantages.json"),
        "V4_EXPORT_PER_EPISODE": "1",
        "RAY_AUTH_MODE": "disabled",
    }
}
(out / "runtime_env.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
print("parsed p2 task config; max_turns=12; wrote dry-run launch files")
print("depends_on_uncommitted_patches: artifact_export_dir and V4_* switches")
PY

python3 - <<'PY'
from pathlib import Path
import ast
import os

repo = Path("/mnt/model/lientong/uni-agent-dsl-demo")
task = (repo / "uni_agent/tasks/triton_op_generator/task.py").read_text(encoding="utf-8")
trainer = (repo / "verl/verl/trainer/ppo/v1/trainer_base.py").read_text(encoding="utf-8")
assert "artifact_export_dir" in task
assert "V4_EXPORT_PER_EPISODE" in task
assert "V4_STOP_BEFORE_UPDATE" in trainer
assert "V4_ADVANTAGE_DUMP" in trainer
# Config class must accept artifact_export_dir on the current worktree.
print("worktree contains artifact_export_dir and V4_* switches")
print("Q1b start still requires these patches to enter the committed tree")
PY

if [[ "${DRY_RUN}" != "1" ]]; then
    echo "B-segment authorization table is empty. Refusing to start Q1b." >&2
    exit 1
fi

echo "DRY_RUN=1: skipped model load, Ray start, and NPU occupancy"
echo "DRY_RUN_OK"
