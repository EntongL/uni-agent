"""Method E timing. One task at a time, drafts interleaved with both reference schedules.

Stdout has no sample values. Only KernelGYM-correct drafts are timed.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REFS = {
    "row_softmax_m32": ("softmax_single", "softmax_two"),
    "row_softmax_m1": ("softmax_single", "softmax_two"),
    "gemm_silu_m128": ("silu_split", "silu_fused"),
    "gemm_silu_m32": ("silu_split", "silu_fused"),
    "gemm_res_m256": ("residual_split", "residual_fused"),
    "gemm_res_m16": ("residual_split", "residual_fused"),
}


def load_class(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ModelNew


def inputs_for(task):
    g = torch.Generator().manual_seed(11)
    if task.startswith("row_softmax"):
        m = 32 if task.endswith("m32") else 1
        return [torch.randn(m, 8192, generator=g, dtype=torch.float16)]
    if task.startswith("gemm_silu"):
        m = 128 if task.endswith("m128") else 32
        return [torch.randn(m, 1024, generator=g, dtype=torch.float16),
                torch.randn(1024, 1024, generator=g, dtype=torch.float16)]
    m = 256 if task.endswith("m256") else 16
    return [torch.randn(m, 2048, generator=g, dtype=torch.float16),
            torch.randn(2048, 2048, generator=g, dtype=torch.float16),
            torch.randn(m, 2048, generator=g, dtype=torch.float16)]


def protocol_ok(done):
    return done.get("finish_reason") == "stop" and not done.get("empty") and not done.get("tool_calls")


def time_block(fn, calls):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    torch.npu.synchronize()
    start.record()
    for _ in range(calls):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--replays", type=int, default=8)
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise SystemExit(f"expected one visible device, found {torch.npu.device_count()}")
    torch.npu.set_device(0)
    selected = {}
    for done_path in sorted(args.jobs.glob("*/done.json")):
        evaluation_path = done_path.parent / "evaluation.json"
        if not evaluation_path.is_file():
            continue
        done = json.loads(done_path.read_text(encoding="utf-8"))
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        if not (protocol_ok(done) and evaluation.get("correctness") is True and not evaluation.get("decoy_kernel")):
            continue
        task = json.loads((args.jobs / "requests.json").read_text())
        task_name = next(item["task"] for item in task if item["id"] == done_path.parent.name)
        selected.setdefault(task_name, []).append(done_path.parent)
    report = {"session": args.session, "method": "E", "tasks": {}}
    for task, jobs in selected.items():
        data = [tensor.npu() for tensor in inputs_for(task)]
        callables = {}
        errors = {}
        for job in jobs:
            try:
                model = load_class(job / "kernel_code.py", f"draft_{job.name}")().npu()
                callables[job.name] = lambda model=model, data=data: model(*data)
            except Exception as exc:
                errors[job.name] = type(exc).__name__ + ": " + str(exc)[:240]
        for stem in REFS[task]:
            model = load_class(HERE / "schedules" / f"{stem}.py", stem)().npu()
            callables[f"ref:{stem}"] = lambda model=model, data=data: model(*data)
        if callables:
            first = next(iter(callables))
            callables[first + "#aa"] = callables[first]
        names = list(callables)
        try:
            for name in names:
                for _ in range(2):
                    callables[name]()
            torch.npu.synchronize()
            samples = {name: [] for name in names}
            for batch in range(args.replays):
                start_at = batch % len(names)
                for name in names[start_at:] + names[:start_at]:
                    samples[name].append(time_block(callables[name], args.calls))
            print(f"{task} timed {len(jobs)}", flush=True)
        except Exception as exc:
            samples = {}
            errors["__task__"] = type(exc).__name__ + ": " + str(exc)[:240]
            print(f"{task} failed {type(exc).__name__}", flush=True)
        report["tasks"][task] = {"samples_us": samples, "errors": errors}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
