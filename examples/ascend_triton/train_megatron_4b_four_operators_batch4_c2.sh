#!/usr/bin/env bash
set -euo pipefail

repo=/home/naie/work/lib/py/uni-agent
cd "$repo"
dataset=/home/naie/work/input/data/uni_agent/ascend_triton_four_operators_batch4_c2_20261109
export ASCEND_KERNELBENCH_DATA="$dataset/train_four.parquet"
export TASK_CONFIG="$dataset/task_config_four_operators.yaml"
export TRAIN_PROMPT_BSZ=4
export N_RESP_PER_PROMPT=2
export CONCURRENCY=2
export PPO_MINI_BATCH_SIZE=1
export TOTAL_TRAINING_STEPS=30
# Preserve the same cross-step prefetch setting as C1, C2 and C4.
export NUM_WARMUP_BATCHES=1
export EXP_NAME="$(date +%Y%m%d%H%M%S)_batch4_c2_$$"
export SMOKE_DIR="/home/naie/work/input/data/uni_agent/$EXP_NAME"
export CKPTS_DIR="/SharePath/ascend_triton/ckpts/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/$EXP_NAME"
export AGENT_LOG_DIR="/home/naie/work/input/logs/Uni-Agent-Qwen3.5-4B-megatron-npu-triton/$EXP_NAME"

python3 - "$ASCEND_KERNELBENCH_DATA" "$TASK_CONFIG" <<'PY'
import ast
import sys
from pathlib import Path
import pyarrow.parquet as pq
import yaml
rows = pq.read_table(sys.argv[1]).to_pylist()
expected = {'level1/1_Matrix_scalar_multiplication', 'level1/2_ReLU', 'level1/3_LeakyReLU', 'level1/4_Sigmoid'}
assert len(rows) == 4
assert {r['extra_info']['instance_id'] for r in rows} == expected
for row in rows:
    meta = row['extra_info']['tools_kwargs']['task']['metadata']
    assert meta['instance_id'] == row['extra_info']['instance_id']
    assert meta['operator_src'] == row['reward_model']['ground_truth']
    ast.parse(meta['operator_src'])
config = yaml.safe_load(Path(sys.argv[2]).read_text())
prompt = config[0]['prompt_template'][0]['content']
assert 'REFERENCE_PATH' in prompt and 'def forward(self, A, s)' not in prompt
print('Validated four distinct operators:', sorted(expected))
PY
printf 'batch=4 rollout_n=2 concurrency=2 ppo_mini=1 warmup=%s steps=30\n' "$NUM_WARMUP_BATCHES"
printf 'Experiment: %s\nTraining logs: %s\nCheckpoints: %s\n' "$EXP_NAME" "$AGENT_LOG_DIR" "$CKPTS_DIR"
if [[ "${1:-}" == '--check-only' ]]; then exit 0; fi
if (( $# )); then echo 'Usage: script [--check-only]' >&2; exit 2; fi
# Keep dataset/model caches and temporary files off the container overlay.
export UNIAGENT_CACHE_ROOT=/home/naie/work/tmp_no_sync/uniagent_batch2_cache
export HF_HOME="$UNIAGENT_CACHE_ROOT/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE="$HF_HOME/hub"
export TMPDIR="$UNIAGENT_CACHE_ROOT/tmp"
mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" "$TMPDIR"
runtime_cache_env=$(mktemp "$TMPDIR/runtime_cache.XXXXXX.yaml")
python3 - "${RUNTIME_ENV:-examples/quickstart/training/runtime_env_npu_smoke.yaml}" "$runtime_cache_env" <<'CACHE_PY'
import os, sys
from pathlib import Path
import yaml
config = yaml.safe_load(Path(sys.argv[1]).read_text())
env = config.setdefault("env_vars", {})
for key in ["HF_HOME", "HF_DATASETS_CACHE", "HF_HUB_CACHE", "TMPDIR"]:
    env[key] = os.environ[key]
Path(sys.argv[2]).write_text(yaml.safe_dump(config, sort_keys=False))
CACHE_PY
export RUNTIME_ENV="$runtime_cache_env"
exec bash examples/ascend_triton/train_megatron_4b_multistep_isolated.sh
