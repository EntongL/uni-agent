#!/bin/bash
# Smoke commands for NPUKernelBench on NPU device 7.
# torch / torch_npu / triton_ascend are left at the preinstalled versions.
set -u
export PYTHONUNBUFFERED=1

REPO=/home/ma-user/work/lientong/codes/ascendc-kernelgen-data/npu-kernelbench
SMOKE=/home/ma-user/work/lientong/codes/uni-agent-dsl-demo/experiments/npukb_smoke
NPU=7

mkdir -p \
  "${SMOKE}/sample_matmul_triton" \
  "${SMOKE}/gelu_torch_npu" \
  "${SMOKE}/abs" \
  "${SMOKE}/gelu" \
  "${SMOKE}/tanh_gated_residual_add_backward" \
  "${SMOKE}/fused_add_rmsnorm"

python - << 'PY'
import json
from pathlib import Path
from npu_kernelbench.data.solution import Solution
smoke = Path("/home/ma-user/work/lientong/codes/uni-agent-dsl-demo/experiments/npukb_smoke")
for p in sorted(smoke.glob("*/solution.json")):
    Solution(**json.loads(p.read_text()))
    print("solution ok", p.parent.name)
PY

run() {
  local name="$1"
  shift
  echo "===== BEGIN ${name} $(date -Is) ====="
  "$@"
  echo "===== END ${name} rc=$? $(date -Is) ====="
}

run sample_matmul_triton \
  npu-kernelbench eval "${REPO}/tests/samples/matmul_triton" \
    --solution "${REPO}/tests/samples/matmul_triton/solution.json" \
    --npu-ids "${NPU}" --limit 1 \
    --work-dir "${SMOKE}/sample_matmul_triton/work" \
    -o "${SMOKE}/sample_matmul_triton/traces.jsonl" \
    --log-file "${SMOKE}/sample_matmul_triton/eval.log" -v

run gelu_torch_npu \
  npu-kernelbench eval "${REPO}/data/kernel_generator/level1/GELU" \
    --solution "${SMOKE}/gelu_torch_npu/solution.json" \
    --npu-ids "${NPU}" --limit 2 \
    --work-dir "${SMOKE}/gelu_torch_npu/work" \
    -o "${SMOKE}/gelu_torch_npu/traces.jsonl" \
    --log-file "${SMOKE}/gelu_torch_npu/eval.log" -v

run abs_triton \
  npu-kernelbench eval "${REPO}/data/kernel_generator/level1/Abs" \
    --solution "${SMOKE}/abs/solution.json" \
    --npu-ids "${NPU}" --limit 5 \
    --work-dir "${SMOKE}/abs/work" \
    -o "${SMOKE}/abs/traces.jsonl" \
    --log-file "${SMOKE}/abs/eval.log" -v

run gelu_triton \
  npu-kernelbench eval "${REPO}/data/kernel_generator/level1/GELU" \
    --solution "${SMOKE}/gelu/solution.json" \
    --npu-ids "${NPU}" --limit 5 \
    --work-dir "${SMOKE}/gelu/work" \
    -o "${SMOKE}/gelu/traces.jsonl" \
    --log-file "${SMOKE}/gelu/eval.log" -v

run tanh_triton \
  npu-kernelbench eval "${REPO}/data/kernel_generator/level2/TanhGatedResidualAddBackward" \
    --solution "${SMOKE}/tanh_gated_residual_add_backward/solution.json" \
    --npu-ids "${NPU}" --limit 5 \
    --work-dir "${SMOKE}/tanh_gated_residual_add_backward/work" \
    -o "${SMOKE}/tanh_gated_residual_add_backward/traces.jsonl" \
    --log-file "${SMOKE}/tanh_gated_residual_add_backward/eval.log" -v

run rms_triton \
  npu-kernelbench eval "${REPO}/data/kernel_generator/level2/FusedAddRmsnorm" \
    --solution "${SMOKE}/fused_add_rmsnorm/solution.json" \
    --npu-ids "${NPU}" --limit 5 \
    --work-dir "${SMOKE}/fused_add_rmsnorm/work" \
    -o "${SMOKE}/fused_add_rmsnorm/traces.jsonl" \
    --log-file "${SMOKE}/fused_add_rmsnorm/eval.log" -v

python - << 'PY'
import json
from pathlib import Path
smoke = Path("/home/ma-user/work/lientong/codes/uni-agent-dsl-demo/experiments/npukb_smoke")
for p in sorted(smoke.glob("*/traces.jsonl")):
    print("FILE", p.parent.name)
    if not p.read_text().strip():
        print("  empty")
        continue
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        ev = t.get("evaluation") or {}
        perf = ev.get("performance") or {}
        cor = ev.get("correctness") or {}
        durs = perf.get("durations") or []
        log = (ev.get("log") or "").replace("\n", " | ")[:240]
        print(
            " ",
            t.get("workload", {}).get("uuid"),
            ev.get("status"),
            "lat", perf.get("latency_ms"),
            "ref", perf.get("reference_latency_ms"),
            "speedup", perf.get("speedup_factor"),
            "ndur", len(durs),
            "max_abs", cor.get("max_absolute_error"),
            "max_rel", cor.get("max_relative_error"),
            "log", log,
        )
PY
