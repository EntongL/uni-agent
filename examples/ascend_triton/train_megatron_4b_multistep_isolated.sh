#!/usr/bin/env bash
set -euo pipefail

repo=/home/naie/work/lib/py/uni-agent
cd "$repo"

# Keep the original training defaults. This wrapper only isolates submission
# resources and gives each run its own data-copy directory.
export TMPDIR="${TMPDIR:-/home/naie/work/tmp_no_sync/ray_submit_tmp}"
mkdir -p "$TMPDIR"
runtime_env=$(mktemp --suffix=.yaml "$TMPDIR/uniagent_isolated.XXXXXX")

python3 - "${RUNTIME_ENV:-examples/quickstart/training/runtime_env_npu_smoke.yaml}" "$runtime_env" <<'PY'
from pathlib import Path
import sys
import uuid
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
config.setdefault("excludes", []).append("/runtime/ascend-docker-bundle/")
config["env_vars"].update(
    TQ_RAY_NAMESPACE="uniagent_" + uuid.uuid4().hex,
    TQ_CONTROLLER_RPC_TIMEOUT_S="60",
)
Path(sys.argv[2]).write_text(yaml.safe_dump(config, sort_keys=False))
PY

export RUNTIME_ENV="$runtime_env"
export START_RAY=False
export SMOKE_DIR="${SMOKE_DIR:-/home/naie/work/input/data/uni_agent/ascend_triton_megatron_4b_run_$(date +%Y%m%d_%H%M%S)}"

RAY_ADDRESS="${RAY_GCS_ADDRESS:-127.0.0.1:6379}" \
    ray status --address="${RAY_GCS_ADDRESS:-127.0.0.1:6379}"
exec bash examples/ascend_triton/train_megatron_4b_multistep_rollout_n.sh "$@"
