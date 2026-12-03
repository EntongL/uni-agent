"""Correctness and paired graph timing for the frozen T2a reference schedules.

Stdout reports pass/fail only. Sample lists go to --out and are not printed.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TILE = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}
CASES = {
    "row_softmax_m32": {"family": "softmax", "m": 32, "n": 8192, "k": None, "atol": 2e-3, "rtol": 2e-2,
                        "names": ("single", "two")},
    "row_softmax_m1": {"family": "softmax", "m": 1, "n": 8192, "k": None, "atol": 2e-3, "rtol": 2e-2,
                       "names": ("single", "two")},
    "gemm_silu_m128": {"family": "silu", "m": 128, "n": 1024, "k": 1024, "atol": 0.25, "rtol": 0.05,
                       "names": ("split", "fused")},
    "gemm_silu_m32": {"family": "silu", "m": 32, "n": 1024, "k": 1024, "atol": 0.25, "rtol": 0.05,
                      "names": ("split", "fused")},
    "gemm_res_m256": {"family": "residual", "m": 256, "n": 2048, "k": 2048, "atol": 0.25, "rtol": 0.05,
                      "names": ("split", "fused")},
    "gemm_res_m16": {"family": "residual", "m": 16, "n": 2048, "k": 2048, "atol": 0.25, "rtol": 0.05,
                     "names": ("split", "fused")},
}


def load(stem):
    path = HERE / "schedules" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODS = {
    "single": load("softmax_single"),
    "two": load("softmax_two"),
    "silu_split": load("silu_split"),
    "silu_fused": load("silu_fused"),
    "residual_split": load("residual_split"),
    "residual_fused": load("residual_fused"),
}


def gate(actual, expected, atol, rtol):
    error = (actual.float() - expected.float()).abs()
    limit = atol + rtol * expected.float().abs()
    return bool(torch.all(error <= limit)), float(error.max())


def cpu_inputs(case, kind, seed):
    g = torch.Generator().manual_seed(seed)
    if case["family"] == "softmax":
        if kind == "zeros":
            return [torch.zeros(case["m"], case["n"], dtype=torch.float16)]
        if kind == "large":
            return [(torch.randn(case["m"], case["n"], generator=g) * 8).half()]
        if kind == "peaked":
            x = torch.full((case["m"], case["n"]), -8.0, dtype=torch.float16)
            x[:, 0] = 8
            return [x]
        return [torch.randn(case["m"], case["n"], generator=g, dtype=torch.float16)]
    a = torch.randn(case["m"], case["k"], generator=g, dtype=torch.float16)
    b = torch.randn(case["k"], case["n"], generator=g, dtype=torch.float16)
    if kind == "zeros":
        a = torch.zeros_like(a)
    elif kind == "large":
        a = (a.float() * 2).half()
        b = (b.float() * 2).half()
    elif kind == "negative":
        a = -a.abs()
    tensors = [a, b]
    if case["family"] == "residual":
        residual = torch.randn(case["m"], case["n"], generator=g, dtype=torch.float16)
        if kind == "zeros":
            residual = torch.zeros_like(residual)
        tensors.append(residual)
    return tensors


def reference(case, tensors):
    if case["family"] == "softmax":
        return torch.softmax(tensors[0].float(), dim=-1).half()
    product = tensors[0].float() @ tensors[1].float()
    if case["family"] == "silu":
        return torch.nn.functional.silu(product).half()
    return (product + tensors[2].float()).half()


def run_case(case, name, tensors):
    device = [t.npu() for t in tensors]
    if case["family"] == "softmax":
        y = torch.empty_like(device[0])
        if name == "single":
            MODS["single"].run(device[0], y)
        else:
            partial = torch.empty((case["m"], (case["n"] + 1023) // 1024), dtype=torch.float32, device="npu")
            MODS["two"].run(device[0], y, partial)
    elif case["family"] == "silu":
        y = torch.empty(case["m"], case["n"], dtype=torch.float16, device="npu")
        if name == "split":
            acc = torch.empty(case["m"], case["n"], dtype=torch.float32, device="npu")
            MODS["silu_split"].run(device[0], device[1], y, acc, TILE)
        else:
            MODS["silu_fused"].run(device[0], device[1], y, TILE)
    else:
        y = torch.empty(case["m"], case["n"], dtype=torch.float16, device="npu")
        if name == "split":
            acc = torch.empty(case["m"], case["n"], dtype=torch.float32, device="npu")
            MODS["residual_split"].run(device[0], device[1], device[2], y, acc, TILE)
        else:
            MODS["residual_fused"].run(device[0], device[1], device[2], y, TILE)
    torch.npu.synchronize()
    return y.cpu()


def check_shape(case):
    report = {}
    ok = True
    for index, kind in enumerate(("random", "zeros", "large", "peaked" if case["family"] == "softmax" else "negative")):
        tensors = cpu_inputs(case, kind, 11 + index)
        expected = reference(case, tensors)
        for name in case["names"]:
            actual = run_case(case, name, tensors)
            passed, max_abs = gate(actual, expected, case["atol"], case["rtol"])
            report[f"{name}:{kind}"] = {"passed": passed, "max_abs": max_abs}
            ok = ok and passed
    return ok, report


def launches_for(case, tensors):
    device = [t.npu() for t in tensors]
    names = case["names"]
    keys = (names[0], names[0] + "_b", names[1], names[1] + "_b")
    ys = {key: torch.empty(case["m"], case["n"], dtype=torch.float16, device="npu") for key in keys}
    launches = {}
    if case["family"] == "softmax":
        nblocks = (case["n"] + 1023) // 1024
        partial = {key: torch.empty((case["m"], nblocks), dtype=torch.float32, device="npu")
                   for key in keys if key.startswith("two")}
        launches[names[0]] = lambda: MODS["single"].run(device[0], ys[names[0]])
        launches[names[0] + "_b"] = lambda: MODS["single"].run(device[0], ys[names[0] + "_b"])
        launches[names[1]] = lambda: MODS["two"].run(device[0], ys[names[1]], partial[names[1]])
        launches[names[1] + "_b"] = lambda: MODS["two"].run(device[0], ys[names[1] + "_b"], partial[names[1] + "_b"])
    elif case["family"] == "silu":
        acc = {key: torch.empty(case["m"], case["n"], dtype=torch.float32, device="npu")
               for key in keys if key.startswith("split")}
        launches[names[0]] = lambda: MODS["silu_split"].run(device[0], device[1], ys[names[0]], acc[names[0]], TILE)
        launches[names[0] + "_b"] = lambda: MODS["silu_split"].run(
            device[0], device[1], ys[names[0] + "_b"], acc[names[0] + "_b"], TILE)
        launches[names[1]] = lambda: MODS["silu_fused"].run(device[0], device[1], ys[names[1]], TILE)
        launches[names[1] + "_b"] = lambda: MODS["silu_fused"].run(device[0], device[1], ys[names[1] + "_b"], TILE)
    else:
        acc = {key: torch.empty(case["m"], case["n"], dtype=torch.float32, device="npu")
               for key in keys if key.startswith("split")}
        launches[names[0]] = lambda: MODS["residual_split"].run(
            device[0], device[1], device[2], ys[names[0]], acc[names[0]], TILE)
        launches[names[0] + "_b"] = lambda: MODS["residual_split"].run(
            device[0], device[1], device[2], ys[names[0] + "_b"], acc[names[0] + "_b"], TILE)
        launches[names[1]] = lambda: MODS["residual_fused"].run(
            device[0], device[1], device[2], ys[names[1]], TILE)
        launches[names[1] + "_b"] = lambda: MODS["residual_fused"].run(
            device[0], device[1], device[2], ys[names[1] + "_b"], TILE)
    return launches


def measure(launches, order, captures, replays):
    graphs = {}
    for name in order:
        for _ in range(3):
            launches[name]()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(captures):
                launches[name]()
        torch.npu.synchronize()
        graphs[name] = graph
    for name in order:
        graphs[name].replay()
    torch.npu.synchronize()
    samples = {name: [] for name in order}
    recorded = []
    for batch in range(replays):
        start_at = batch % len(order)
        seq = order[start_at:] + order[:start_at]
        recorded.append(seq)
        for name in seq:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            torch.npu.synchronize()
            start.record()
            graphs[name].replay()
            end.record()
            torch.npu.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0 / captures)
    return samples, recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--captures", type=int, default=20)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise SystemExit(f"expected one visible device, found {torch.npu.device_count()}")
    torch.npu.set_device(0)
    payload = {
        "session": args.session,
        "device": torch.npu.get_device_name(0),
        "check_only": args.check_only,
        "captures": args.captures,
        "replays": args.replays,
        "shapes": {},
    }
    failed = False
    for shape_id, case in CASES.items():
        ok, report = check_shape(case)
        entry = {"correct": ok, "checks": report}
        print(f"{shape_id} correct={ok}", flush=True)
        if not ok:
            failed = True
            payload["shapes"][shape_id] = entry
            continue
        if not args.check_only:
            tensors = cpu_inputs(case, "random", 11)
            names = case["names"]
            order = (names[0], names[0] + "_b", names[1], names[1] + "_b")
            samples, recorded = measure(launches_for(case, tensors), order, args.captures, args.replays)
            entry["samples_us"] = samples
            entry["order"] = recorded
            print(f"{shape_id} timed", flush=True)
        payload["shapes"][shape_id] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
