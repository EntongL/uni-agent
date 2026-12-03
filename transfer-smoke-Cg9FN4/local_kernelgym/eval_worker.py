"""One KernelGYM-compatible evaluation on a single Ascend device.

Invoked as a subprocess so a bad candidate cannot take down the server.
Prints one JSON object to stdout.
"""
from __future__ import annotations

import ast
import json
import statistics
import sys
import traceback
from pathlib import Path

import torch

SEEDS = (11, 29, 47, 71, 83)
# Frozen before any model candidate is scored. Chosen from the operator, not
# from a candidate: FP16 row reduction, and the P1 GEMM cube gate.
GATES = {
    "row_center": (1e-2, 1e-2),
    "gemm_row_scale": (0.25, 0.05),
}
DEFAULT_GATE = (1e-2, 1e-2)


def gate_for(reference_code: str) -> tuple[float, float, str]:
    if "mean(dim=-1" in reference_code:
        return (*GATES["row_center"], "row_center")
    if "@" in reference_code:
        return (*GATES["gemm_row_scale"], "gemm_row_scale")
    return (*DEFAULT_GATE, "default")


def _is_triton_jit(dec: ast.expr) -> bool:
    func = dec.func if isinstance(dec, ast.Call) else dec
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "jit"
        and isinstance(func.value, ast.Name)
        and func.value.id == "triton"
    )


def reaches_triton(source: str) -> bool:
    """True when ModelNew.forward can call a @triton.jit function in this module."""
    tree = ast.parse(source)
    kernels = set()
    functions = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions[node.name] = node
            if any(_is_triton_jit(d) for d in node.decorator_list):
                kernels.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    functions[f"{node.name}.{item.name}"] = item
                    if any(_is_triton_jit(d) for d in item.decorator_list):
                        kernels.add(item.name)
    if not kernels or "ModelNew.forward" not in functions:
        return False

    def calls(node: ast.AST) -> set[str]:
        found = set()
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            if isinstance(func, ast.Name):
                found.add(func.id)
            elif isinstance(func, ast.Attribute):
                found.add(func.attr)
            elif isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name):
                found.add(func.value.id)
        return found

    seen = {"ModelNew.forward"}
    pending = ["ModelNew.forward"]
    reached = set()
    while pending:
        name = pending.pop()
        node = functions.get(name)
        if node is None:
            continue
        for callee in calls(node):
            if callee in kernels:
                reached.add(callee)
            for key in (callee, f"ModelNew.{callee}"):
                if key in functions and key not in seen:
                    seen.add(key)
                    pending.append(key)
    return bool(reached)


def _load(name: str, source: str, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _call(module, class_name: str, inputs):
    cls = getattr(module, class_name)
    init = []
    if hasattr(module, "get_init_inputs"):
        init = module.get_init_inputs()
    model = cls(*init).npu()
    model.eval()
    with torch.no_grad():
        return model(*inputs)


def _time_us(fn, trials: int) -> tuple[float, str]:
    import torch_npu  # noqa: F401
    warmup = 10
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    try:
        graph = torch.npu.NPUGraph()
        captures = 20
        with torch.npu.graph(graph):
            for _ in range(captures):
                fn()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        replays = max(1, trials // captures)
        samples = []
        for _ in range(replays):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            torch.npu.synchronize()
            samples.append(start.elapsed_time(end) * 1000.0 / captures)
        return statistics.median(samples), f"npu_graph captures={captures} replays={replays} median_us"
    except Exception:
        torch.npu.synchronize()
        samples = []
        for _ in range(trials):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.npu.synchronize()
            samples.append(start.elapsed_time(end) * 1000.0)
        return statistics.median(samples), f"npu_event trials={trials} median_us"


def evaluate(payload: dict, work: Path) -> dict:
    task_id = payload.get("task_id") or "task"
    reference_code = payload["reference_code"]
    kernel_code = payload["kernel_code"]
    trials = int(payload.get("num_correct_trials") or 5)
    perf_trials = int(payload.get("num_perf_trials") or 100)
    detect = bool(payload.get("enable_triton_detection", True))
    atol, rtol, gate_name = gate_for(reference_code)
    result = {
        "status": "completed",
        "compiled": False,
        "correctness": False,
        "decoy_kernel": False,
        "speedup": None,
        "reference_runtime": None,
        "kernel_runtime": None,
        "error_message": None,
        "metadata": {
            "latency_unit_runtime_fields": "milliseconds",
            "device_time_unit": "microseconds",
            "gate_atol": atol,
            "gate_rtol": rtol,
            "gate_name": gate_name,
            "task_id": task_id,
            "evaluator": "local-kernelgym-compatible",
        },
    }
    try:
        decoy = detect and not reaches_triton(kernel_code)
    except SyntaxError as exc:
        result["decoy_kernel"] = False
        result["error_message"] = f"syntax_error: {exc}"
        result["metadata"]["case_summary"] = {"total_cases": 0, "passed_cases": 0, "failed_cases": 0}
        return result
    result["decoy_kernel"] = decoy
    try:
        ref_mod = _load("reference_mod", reference_code, work / "ref")
        ker_mod = _load("kernel_mod", kernel_code, work / "ker")
    except Exception as exc:
        result["error_message"] = f"import_error: {type(exc).__name__}: {exc}"
        result["metadata"]["case_summary"] = {"total_cases": 0, "passed_cases": 0, "failed_cases": 0}
        return result
    if not hasattr(ker_mod, "ModelNew") or not hasattr(ref_mod, "Model"):
        result["error_message"] = "missing Model or ModelNew"
        result["metadata"]["case_summary"] = {"total_cases": 0, "passed_cases": 0, "failed_cases": 0}
        return result

    seeds = list(SEEDS)[:trials]
    rows = []
    passed = 0
    max_abs = 0.0
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            cpu_inputs = ref_mod.get_inputs()
            cpu_inputs = [t.detach().cpu().contiguous() if torch.is_tensor(t) else t for t in cpu_inputs]
            with torch.no_grad():
                expected = ref_mod.Model()(*cpu_inputs).detach().cpu()
            npu_inputs = [t.npu() if torch.is_tensor(t) else t for t in cpu_inputs]
            actual = _call(ker_mod, "ModelNew", npu_inputs).detach().cpu()
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                rows.append({"seed": seed, "passed": False, "reason": f"shape_or_dtype {tuple(actual.shape)} {actual.dtype} vs {tuple(expected.shape)} {expected.dtype}"})
                continue
            err = (actual.float() - expected.float()).abs()
            finite = bool(torch.isfinite(actual.float()).all())
            limit = atol + rtol * expected.float().abs()
            ok = finite and bool(torch.all(err <= limit))
            this_max = float(err.max()) if err.numel() else 0.0
            max_abs = max(max_abs, this_max)
            if ok:
                passed += 1
            rows.append({"seed": seed, "passed": ok, "max_abs_error": this_max, "finite": finite})
        result["compiled"] = True
    except Exception as exc:
        result["compiled"] = False
        result["error_message"] = f"{type(exc).__name__}: {exc}"
        result["metadata"]["traceback"] = traceback.format_exc()[-2000:]
        result["metadata"]["case_summary"] = {
            "total_cases": len(seeds), "passed_cases": passed, "failed_cases": len(seeds) - passed,
        }
        result["metadata"]["cases"] = rows
        return result

    result["correctness"] = passed == len(seeds) and len(seeds) > 0
    result["metadata"]["case_summary"] = {
        "total_cases": len(seeds), "passed_cases": passed, "failed_cases": len(seeds) - passed,
    }
    result["metadata"]["cases"] = rows
    result["metadata"]["max_abs_error"] = max_abs
    if not result["correctness"]:
        return result
    try:
        torch.manual_seed(seeds[0])
        sample = [t.detach().cpu().contiguous() if torch.is_tensor(t) else t for t in ref_mod.get_inputs()]
        ref_inputs = [t.npu() if torch.is_tensor(t) else t for t in sample]
        ker_inputs = [t.npu() if torch.is_tensor(t) else t for t in sample]
        ref_model = ref_mod.Model().npu().eval()
        ker_model = ker_mod.ModelNew(*(ker_mod.get_init_inputs() if hasattr(ker_mod, "get_init_inputs") else [])).npu().eval()

        def ref_fn():
            with torch.no_grad():
                ref_model(*ref_inputs)

        def ker_fn():
            with torch.no_grad():
                ker_model(*ker_inputs)

        ref_us, ref_method = _time_us(ref_fn, perf_trials)
        ker_us, ker_method = _time_us(ker_fn, perf_trials)
        result["reference_runtime"] = ref_us / 1000.0
        result["kernel_runtime"] = ker_us / 1000.0
        result["speedup"] = ref_us / ker_us if ker_us > 0 else None
        result["metadata"]["reference_device_us"] = ref_us
        result["metadata"]["kernel_device_us"] = ker_us
        result["metadata"]["timing"] = {"reference": ref_method, "kernel": ker_method, "baseline": "pytorch_eager_npu"}
    except Exception as exc:
        result["error_message"] = f"timing_error: {type(exc).__name__}: {exc}"
        result["metadata"]["timing_traceback"] = traceback.format_exc()[-2000:]
    return result


def main() -> int:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work = Path(sys.argv[2])
    import torch_npu  # noqa: F401
    assert torch.npu.is_available() and torch.npu.device_count() == 1
    result = evaluate(payload, work)
    Path(sys.argv[3]).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
