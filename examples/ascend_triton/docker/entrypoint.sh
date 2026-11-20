#!/usr/bin/env bash
set -euo pipefail
for setup in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -f "$setup" ]]; then
        set +u
        source "$setup"
        set -u
    fi
done
unset LOCAL_RANK
export PYTHONNOUSERSITE=1
export ASCEND_KERNELBENCH_DATA=${ASCEND_KERNELBENCH_DATA:-/opt/ascend-triton/train.parquet}
export TASK_CONFIG=${TASK_CONFIG:-/tmp/ascend-triton-task.yaml}
export SMOKE_DIR=${SMOKE_DIR:-${RAY_DATA_HOME}/input/data/uni_agent/docker_smoke}
export CONCURRENCY=1
python3 - <<'PY'
import os
import yaml
from pathlib import Path
source = Path('examples/ascend_triton/task_config_claude_code.yaml')
config = yaml.safe_load(source.read_text())
task = config[0]
kwargs = task['sandbox']['sandbox_kwargs']
kwargs['docker_binary'] = '/usr/bin/docker'
kwargs['container_ref'] = os.environ.get('RESIDENT_CONTAINER', 'uni-agent-resident')
kwargs.pop('ssh_reverse_tunnel', None)
url = os.environ.get('KERNELGYM_URL', 'http://127.0.0.1:19001')
task['kernelgym_url'] = url
task['agent']['extra_env']['KERNELGYM_SERVER_URL'] = url
Path(os.environ['TASK_CONFIG']).write_text(yaml.safe_dump(config, sort_keys=False))
PY
mode=${1:-check}
shift || true
case "$mode" in
check)
    python3 - <<'PY'
import importlib
import torch, torch_npu
for module in ['ray', 'vllm', 'vllm_ascend', 'megatron.core', 'megatron.bridge', 'mindspeed', 'mindspeed_bridge', 'uni_agent', 'verl']:
    loaded = importlib.import_module(module)
    print(module, getattr(loaded, '__file__', 'namespace'))
assert torch.npu.is_available(), 'NPU unavailable'
print('NPU count:', torch.npu.device_count())
from verl.plugin.platform import get_platform
assert get_platform().ray_resource_name() == 'NPU'
PY
    test -f "$ASCEND_KERNELBENCH_DATA"
    docker exec "${RESIDENT_CONTAINER:-uni-agent-resident}" bash -lc 'command -v claude && test -d /mnt/model/lientong/AscendKernelBench/agent'
    curl --fail --max-time 15 "${KERNELGYM_URL:-http://127.0.0.1:19001}/"
    ;;
smoke|multistep)
    if [[ "$mode" == smoke ]]; then
        script=train_megatron_smoke.sh
    else
        script=train_megatron_4b_multistep.sh
    fi
    # The recipe submits Ray with --no-wait. Keep the container alive so its
    # Ray head and workers survive submission; propagate the actual job status.
    mkdir -p "${RAY_DATA_HOME}/input/logs"
    submit_log=$(mktemp)
    bash "examples/ascend_triton/$script" "$@" 2>&1 | tee "$submit_log"
    job_id=$(sed -nE "s/.*Job '([^']+)' submitted successfully.*/\1/p" "$submit_log" | tail -n 1)
    test -n "$job_id" || { echo 'Cannot determine submitted Ray job ID' >&2; exit 1; }
    ray job logs --address "${RAY_ADDRESS:-http://127.0.0.1:8265}" --follow "$job_id"
    python3 - "$job_id" <<'PY'
import os
import sys
from ray.job_submission import JobSubmissionClient, JobStatus
client = JobSubmissionClient(os.environ.get('RAY_ADDRESS', 'http://127.0.0.1:8265'))
status = client.get_job_status(sys.argv[1])
print('Final Ray job status:', status)
sys.exit(0 if status == JobStatus.SUCCEEDED else 1)
PY
    ;;
*) exec "$mode" "$@" ;;
esac
