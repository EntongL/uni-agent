#!/usr/bin/env bash
set -euo pipefail
set +u
source /usr/local/Ascend/cann/set_env.sh
set -u
export LD_LIBRARY_PATH="/SharePath/lientong/venv/lib/python3.12/site-packages/torch/lib:/SharePath/lientong/venv/lib/python3.12/site-packages/torch_npu/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
cd /SharePath/lientong/codes/uni_agent_br_dsl_demo
exec /SharePath/lientong/venv/bin/python experiments/pipelink_ascend/link_probe/run_link_probe.py
