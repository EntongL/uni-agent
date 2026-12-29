#!/usr/bin/env bash
# Optional dedicated inference job. Use only on four already allocated, idle logical NPUs.
set -euo pipefail
: "${V6_DEVICES:?Need four explicitly allocated logical NPU IDs}"
python3 - <<'PY'
import os
ids = os.environ["V6_DEVICES"].split(",")
if len(ids) != 4 or not all(x.isdigit() for x in ids) or len(set(map(int, ids))) != 4:
    raise SystemExit("Expected four distinct comma-separated IDs")
PY
export ASCEND_RT_VISIBLE_DEVICES="$V6_DEVICES"
model=/mnt/model/models/Qwen3.8-27B
test -f "$model/config.json"
exec vllm serve "$model" --served-model-name Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --max-model-len 26624 \
  --gpu-memory-utilization 0.60 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --language-model-only --generation-config vllm --seed 20261229
