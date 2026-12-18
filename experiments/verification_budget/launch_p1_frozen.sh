#!/usr/bin/env bash
# Frozen-policy P1 batch for the locked four pilot operators.
# Uses the Megatron GRPO recipe that already completed a step on this node,
# with Qwen3.8-27B weights. The trainer switch stops before the actor update,
# so this run does not change the loaded weights.
set -euo pipefail

RUN=${RUN:-/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec}
REPO=/mnt/model/lientong/uni-agent-dsl-demo
export RUN REPO

source /mnt/model/lientong/venv/bin/activate
cd "${REPO}"

export DEVICE=npu
export VERL_PLATFORM=huawei
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=disabled
unset LOCAL_RANK

if npu-smi info | grep -E 'python|VLLM|ray::|pt_main_thread|torchrun' >/dev/null; then
    echo "NPU already has compute processes. Refusing to start." >&2
    exit 1
fi

export MODEL_PATH=/mnt/model/models/Qwen3.8-27B
export SERVED_MODEL_NAME=Qwen3.8-27B
export ASCEND_KERNELBENCH_DATA="${RUN}/p1/data/pilot.parquet"
export SMOKE_DIR="${RUN}/p1/data/sliced"
export RAY_DATA_HOME="${RUN}/p1/ray_home"
export PROJECT_NAME=v4-qwen38-27b-frozen
export EXP_NAME=p1_pilot
export TOTAL_TRAINING_STEPS=1
export TRAIN_PROMPT_BSZ=4
export N_RESP_PER_PROMPT=2
export PPO_MINI_BATCH_SIZE=1
export START_RAY=True
export NGPUS_PER_NODE=16
export GEN_TP=4
export ROLLOUT_GPU_MEM_UTIL=0.60
export TASK_CONFIG="${RUN}/p1/task_config.yaml"
export RUNTIME_ENV="${RUN}/p1/runtime_env.yaml"
unset ASCEND_RT_VISIBLE_DEVICES

mkdir -p "${RUN}/p1/artifacts" "${RUN}/p1/episodes" "${RAY_DATA_HOME}" "${SMOKE_DIR}"
export V4_ADVANTAGE_DUMP="${RUN}/p1/trainer_advantages.json"

python3 - <<'PY'
import os
import shutil
from pathlib import Path

run = Path(os.environ["RUN"])
repo = Path(os.environ["REPO"])
task_src = (repo / "examples/ascend_triton/task_config_claude_code_local_smoke.yaml").read_text()
needle = "  cleanup_episode: true\n"
export_dir = str(run / "p1/artifacts")
if needle not in task_src:
    raise SystemExit("task config no longer has the expected cleanup line")
task_src = task_src.replace(needle, needle + f"  artifact_export_dir: {export_dir}\n", 1)
(run / "p1/task_config.yaml").write_text(task_src)

runtime_src = (repo / "examples/quickstart/training/runtime_env_npu_smoke.yaml").read_text()
extra = (
    f'  V4_STOP_BEFORE_UPDATE: "1"\n'
    f'  V4_ADVANTAGE_DUMP: "{run / "p1/trainer_advantages.json"}"\n'
    '  RAY_AUTH_MODE: "disabled"\n'
)
if "V4_STOP_BEFORE_UPDATE" not in runtime_src:
    if not runtime_src.endswith("\n"):
        runtime_src += "\n"
    runtime_src += extra
(run / "p1/runtime_env.yaml").write_text(runtime_src)
print("wrote task config and runtime env")
PY

python3 - <<'PY'
import pyarrow.parquet as pq
import os
from pathlib import Path
path = Path(os.environ["ASCEND_KERNELBENCH_DATA"])
table = pq.read_table(path)
ids = [row["extra_info"]["instance_id"] for row in table.to_pylist()]
expected = [
    "level1/6_Swish",
    "level1/21_Max_reduction_over_a_dimension",
    "level1/10_FrobeniusNorm_",
    "level3/4_Gemm_Add_ReLU",
]
if ids != expected:
    raise SystemExit(f"pilot parquet order changed: {ids}")
print("pilot parquet locked", ids)
PY

echo "Launching frozen Qwen3.8-27B P1 batch"
echo "  model: ${MODEL_PATH}"
echo "  served: ${SERVED_MODEL_NAME}"
echo "  gen_tp: ${GEN_TP} util: ${ROLLOUT_GPU_MEM_UTIL}"
echo "  dump: ${V4_ADVANTAGE_DUMP}"

log="${RUN}/p1/launch.log"
set -o pipefail
bash examples/ascend_triton/train_megatron_4b_multistep.sh trainer.save_freq=-1 2>&1 | tee "${log}"

job_id="$(grep -oE 'raysubmit_[A-Za-z0-9]+' "${log}" | tail -1)"
if [[ -z "${job_id}" ]]; then
    echo "Ray did not return a job id. See ${log}" >&2
    exit 1
fi
echo "${job_id}" > "${RUN}/p1/ray_job_id.txt"
echo "Waiting for ${job_id}"

while true; do
    status="$(ray job status "${job_id}" 2>&1 || true)"
    echo "${status}"
    if grep -Eqi 'SUCCEEDED|FAILED|STOPPED' <<<"${status}"; then
        printf '%s\n' "${status}" > "${RUN}/p1/ray_job_status.txt"
        if grep -Eqi 'SUCCEEDED' <<<"${status}"; then
            exit 0
        fi
        exit 1
    fi
    sleep 30
done
