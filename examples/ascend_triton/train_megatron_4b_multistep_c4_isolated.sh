#!/usr/bin/env bash
set -euo pipefail
export CONCURRENCY="${CONCURRENCY:-4}"
exec bash /home/naie/work/lib/py/uni-agent/examples/ascend_triton/train_megatron_4b_multistep_isolated.sh "$@"
