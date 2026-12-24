#!/usr/bin/env bash
# Q1b collection with the frozen 27B. Same recipe as launch_p2_frozen.sh, no actor update.
#   BATCH=smoke|batch1|batch2_dynamic|batch2_original   DRY_RUN=1 (default) stops before Ray.
set -euo pipefail

REPO=${REPO:-/mnt/model/lientong/uni-agent-dsl-demo}
DRY_RUN="${DRY_RUN:-1}"
BATCH="${BATCH:-smoke}"

source /mnt/model/lientong/venv/bin/activate
cd "${REPO}"

python3 -m experiments.edit_credit.q1b_launch --batch "${BATCH}"

# Read the run directory, configs and the verdict of the pre-start checks.
eval "$(python3 - <<'PY'
import json, shlex
from pathlib import Path
state = json.loads(Path("experiments/edit_credit/q1b/launch_state.json").read_text())
values = {
    "RUN": state["run_dir"],
    "ASCEND_KERNELBENCH_DATA": state["parquet"]["path"],
    "TRAIN_PROMPT_BSZ": state["parquet"]["rows"],
    "N_RESP_PER_PROMPT": state["parquet"]["n_resp"],
    "MODEL_PATH": state["configs"]["model_path"],
    "TASK_CONFIG": state["configs"]["task_config"],
    "RUNTIME_ENV": state["configs"]["runtime_env"],
    "READY": int(state["preflight"]["ready_to_start_b2"]),
}
for key, value in values.items():
    print(f"export {key}={shlex.quote(str(value))}")
PY
)"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN_OK: ${BATCH} built in ${RUN}, ready=${READY}"
    exit 0
fi
if [[ "${READY}" != "1" ]]; then
    echo "Pre-start checks failed; see preflight in experiments/edit_credit/q1b/launch_state.json" >&2
    exit 1
fi
if npu-smi info | grep -E 'python|VLLM|ray::|pt_main_thread|torchrun' >/dev/null; then
    echo "NPU already has compute processes. Refusing to start." >&2
    exit 1
fi

export DEVICE=npu
export VERL_PLATFORM=huawei
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_AUTH_MODE=disabled
unset LOCAL_RANK ASCEND_RT_VISIBLE_DEVICES

export SERVED_MODEL_NAME=Qwen3.8-27B
export SMOKE_DIR="${RUN}/data/sliced"
export RAY_DATA_HOME="${RUN}/logs/ray_home"
export PROJECT_NAME=v5-qwen38-27b-frozen
export EXP_NAME="q1b_${BATCH}"
export TOTAL_TRAINING_STEPS=1
export PPO_MINI_BATCH_SIZE=1
export START_RAY=True
export NGPUS_PER_NODE=16
export GEN_TP=4
export ROLLOUT_GPU_MEM_UTIL=0.60
export V4_ADVANTAGE_DUMP="${RUN}/trainer_advantages.json"
mkdir -p "${SMOKE_DIR}" "${RAY_DATA_HOME}"

log="${RUN}/logs/launch.log"
bash examples/ascend_triton/train_megatron_4b_multistep.sh trainer.save_freq=-1 2>&1 | tee "${log}"

job_id="$(grep -oE 'raysubmit_[A-Za-z0-9]+' "${log}" | tail -1 || true)"
if [[ -z "${job_id}" ]]; then
    echo "Ray did not return a job id. See ${log}" >&2
    exit 1
fi
echo "${job_id}" > "${RUN}/ray_job_id.txt"
while true; do
    status="$(ray job status "${job_id}" 2>&1 || true)"
    if grep -Eqi 'succeeded|failed|stopped' <<<"${status}"; then
        printf '%s\n' "${status}" | tee "${RUN}/ray_job_status.txt"
        grep -qi 'succeeded' <<<"${status}" && exit 0
        exit 1
    fi
    sleep 30
done
