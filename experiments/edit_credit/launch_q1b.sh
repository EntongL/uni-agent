#!/usr/bin/env bash
# Q1b launch helper.
# A-segment: rebuild hidden points if needed, build three parquet files, parse configs,
# run preflight, and stop before model load / Ray / NPU.
set -euo pipefail

REPO=/mnt/model/lientong/uni-agent-dsl-demo
EDIT="${REPO}/experiments/edit_credit"
DRY_RUN="${DRY_RUN:-1}"
BATCH="${BATCH:-a_segment}"

source /mnt/model/lientong/venv/bin/activate
cd "${REPO}"

if [[ ! -f "${EDIT}/q1b/hidden_manifest.json" ]]; then
    echo "hidden_manifest.json missing; regenerating hidden points outside the repo"
    python3 -m experiments.edit_credit.q1b_prepare
fi

python3 -m experiments.edit_credit.q1b_launch --batch "${BATCH}"

if [[ "${DRY_RUN}" != "1" ]]; then
    echo "B-segment authorization table is empty or patches are uncommitted. Refusing to start Q1b." >&2
    python3 - <<'PY'
import json
from pathlib import Path
state = json.loads(Path("experiments/edit_credit/q1b/launch_state.json").read_text())
pre = state["preflight"]
print(json.dumps(pre, indent=2, ensure_ascii=False))
if not pre.get("ready_to_start_b2"):
    raise SystemExit(1)
PY
    echo "Preflight passed, but this script still refuses to occupy NPU until the owner fills the B-segment table." >&2
    exit 1
fi

echo "DRY_RUN=1: parquet built, configs parsed, model/Ray/NPU skipped"
echo "DRY_RUN_OK"
