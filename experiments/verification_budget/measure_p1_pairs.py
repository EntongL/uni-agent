"""Time the P1 candidates that KernelGYM already marked correct.

Uses the locked contract's medium performance input. Does not read hidden
tests. A/A collects 40 interleaved block differences on one NPU and records
delta = max(ln 1.03, P95 |log ratio|). Candidate blocks use the same clock.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

RUN = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec")
DEVICE = "npu:0"
RTOL = 2 ** -13
ATOL = 1e-5
WARMUP = 5
REPS = 5
AA_BLOCKS = 40
PAIR_BLOCKS = 8
SEED = 20261215


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sync():
    torch.npu.synchronize()


def call_ns(fn) -> int:
    sync()
    start = time.perf_counter_ns()
    fn()
    sync()
    return time.perf_counter_ns() - start


def median(values: list[int]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def block(fn_a, fn_b, rng: random.Random) -> dict:
    order = ["a"] * REPS + ["b"] * REPS
    rng.shuffle(order)
    samples = []
    for name in order:
        elapsed = call_ns(fn_a if name == "a" else fn_b)
        samples.append({"name": name, "host_ns": elapsed})
    return {
        "order": order,
        "samples": samples,
        "median_a_ns": median([row["host_ns"] for row in samples if row["name"] == "a"]),
        "median_b_ns": median([row["host_ns"] for row in samples if row["name"] == "b"]),
    }


def max_error(left, right) -> float:
    return float((left - right).abs().max().item())


def correct(left, right) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        return False
    return bool(torch.allclose(left, right, rtol=RTOL, atol=ATOL))


def swish_input():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    return torch.randn(512, 49152, generator=generator, dtype=torch.float32)


def gemm_input():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED + 1)
    return torch.randn(1024, 8192, generator=generator, dtype=torch.float32)


def write_report(report: dict) -> None:
    destination = RUN / "p1/timing.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    torch.npu.set_device(DEVICE)
    rng = random.Random(SEED)
    report = {"device": DEVICE, "rtol": RTOL, "atol": ATOL, "seed": SEED, "ops": {}}

    reference = load_module(
        RUN / "p1/artifacts/level1_6_Swish/reference.py", "swish_ref"
    )
    first = load_module(
        RUN / "p1/artifacts/level1_6_Swish/output/kernel_code.py", "swish_a"
    )
    second = load_module(
        RUN / "p1/episodes_retained/level1_6_Swish-79bfab0b70504268abba971ce3c21ec5/output/kernel_code.py",
        "swish_b",
    )
    data = swish_input().to(DEVICE)
    ref_model = reference.Model().to(DEVICE).eval()
    model_a = first.ModelNew().to(DEVICE).eval()
    model_b = second.ModelNew().to(DEVICE).eval()
    with torch.no_grad():
        ref_out = ref_model(data)
        out_a = model_a(data)
        out_b = model_b(data)
    swish = {
        "input_id": "medium-0",
        "shape": [512, 49152],
        "correct_a": correct(out_a, ref_out),
        "correct_b": correct(out_b, ref_out),
        "max_error_a": max_error(out_a, ref_out),
        "max_error_b": max_error(out_b, ref_out),
    }
    for _ in range(WARMUP):
        ref_model(data)
        model_a(data)
    sync()
    aa = [block(lambda: ref_model(data), lambda: ref_model(data), rng) for _ in range(AA_BLOCKS)]
    paired = [block(lambda: model_a(data), lambda: model_b(data), rng) for _ in range(PAIR_BLOCKS)]
    logs = [math.log(row["median_a_ns"] / row["median_b_ns"]) for row in aa]
    abs_logs = sorted(abs(value) for value in logs)
    p95 = abs_logs[math.ceil(0.95 * len(abs_logs)) - 1]
    swish["aa_blocks"] = AA_BLOCKS
    swish["aa_p95_abs_log"] = p95
    swish["delta"] = max(math.log(1.03), p95)
    swish["pair_log_speed_a_over_b"] = [
        math.log(row["median_a_ns"] / row["median_b_ns"]) for row in paired
    ]
    swish["aa_raw"] = aa
    swish["pair_raw"] = paired
    report["ops"]["level1/6_Swish.py"] = swish
    write_report(report)
    print("swish", {key: swish[key] for key in ("correct_a", "correct_b", "max_error_a", "max_error_b", "delta")})

    print("wrote", RUN / "p1/timing.json")


if __name__ == "__main__":
    main()
