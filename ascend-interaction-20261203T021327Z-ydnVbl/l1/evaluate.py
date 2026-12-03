"""Correctness and device timing for one residual RMSNorm case."""

from __future__ import annotations

import time
from typing import Callable

import torch

from targets.rmsnorm import make_inputs, reference


def _errors(actual: torch.Tensor, expected: torch.Tensor, rel_floor: float) -> tuple[float, float]:
    abs_err = (actual.float() - expected.float()).abs()
    denom = torch.clamp(expected.float().abs(), min=rel_floor)
    rel_err = abs_err / denom
    return float(abs_err.max()), float(rel_err.max())


def _passes(max_abs: float, max_rel: float, atol: float, rtol: float, expected: torch.Tensor, actual: torch.Tensor) -> bool:
    limit = atol + rtol * expected.float().abs()
    return bool(torch.all((actual.float() - expected.float()).abs() <= limit))


def check_correctness(
    launch: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
    m: int,
    n: int,
    seed: int,
    eps: float,
    atol: float,
    rtol: float,
    rel_floor: float,
    kinds: tuple[str, ...] = ("random", "zeros", "large", "small"),
) -> dict[str, Any]:
    rows = []
    ok = True
    max_abs_all = 0.0
    max_rel_all = 0.0
    for index, kind in enumerate(kinds):
        x_cpu, residual_cpu, weight_cpu = make_inputs(kind, m, n, seed + index)
        expected = reference(x_cpu, residual_cpu, weight_cpu, eps)
        x = x_cpu.npu()
        residual = residual_cpu.npu()
        weight = weight_cpu.npu()
        y = torch.empty(m, n, dtype=torch.float16, device="npu")
        launch(x, residual, weight, y)
        torch.npu.synchronize()
        actual = y.cpu()
        max_abs, max_rel = _errors(actual, expected, rel_floor)
        passed = _passes(max_abs, max_rel, atol, rtol, expected, actual)
        ok = ok and passed
        max_abs_all = max(max_abs_all, max_abs)
        max_rel_all = max(max_rel_all, max_rel)
        rows.append({"kind": kind, "passed": passed, "max_abs_error": max_abs, "max_rel_error": max_rel})
    return {
        "correctness_ok": ok,
        "correctness_case_count": len(rows),
        "max_abs_error": max_abs_all,
        "max_rel_error": max_rel_all,
        "cases": rows,
    }


def _rotated(order: tuple[str, ...], batch: int) -> tuple[str, ...]:
    start_at = batch % len(order)
    return order[start_at:] + order[:start_at]


def measure_device_graph(
    launches: dict[str, Callable[[], None]],
    order: tuple[str, ...],
    warmup: int,
    captures: int,
    replays: int,
) -> dict[str, list[float]]:
    graphs = {}
    for name in order:
        for _ in range(warmup):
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
    device = {name: [] for name in order}
    for batch in range(replays):
        for name in _rotated(order, batch):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            torch.npu.synchronize()
            start.record()
            graphs[name].replay()
            end.record()
            torch.npu.synchronize()
            device[name].append(start.elapsed_time(end) * 1000.0 / captures)
    return device


def measure_host_eager(
    launches: dict[str, Callable[[], None]],
    order: tuple[str, ...],
    iters: int,
    batches: int,
) -> dict[str, list[float]]:
    host = {name: [] for name in order}
    for batch in range(batches):
        for name in _rotated(order, batch):
            torch.npu.synchronize()
            started = time.perf_counter()
            for _ in range(iters):
                launches[name]()
            torch.npu.synchronize()
            host[name].append((time.perf_counter() - started) * 1e6 / iters)
    return host
