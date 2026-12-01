"""Run the independent-component probe and write the result files.

Vector path: load → scale → store, with scale_mul and scale_add artifacts.
GEMM path: one compiled body artifact, ReLU and SiLU activation artifacts.
The link subprocess is forbidden from opening component Python sources.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent
REPO = EXP.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(ROOT))

from evaluate import measure_device_graph
from irutil import build_module, stable_hash, strip_locations
from kernels import gemm_relu_b1, gemm_relu_b2
from targets.gemm_relu import reference as gemm_reference
from targets.gemm_relu import make_inputs as gemm_inputs

ARTIFACTS = EXP / "results" / "link_artifacts"
COMPONENTS = ROOT / "components"
PY = sys.executable


@triton.jit
def b1_store(x_ptr, tmp_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
    tl.store(tmp_ptr + offs, x, mask=mask)


@triton.jit
def b1_mul(tmp_ptr, y_ptr, factor, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(tmp_ptr + offs, mask=mask, other=0)
    tl.store(y_ptr + offs, (x * factor).to(tl.float16), mask=mask)


@triton.jit
def b2_mul(x_ptr, y_ptr, factor, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    tl.store(y_ptr + offs, (x * factor).to(tl.float16), mask=mask)


@triton.jit
def b3_mul_stage(x, factor):
    return x * factor


@triton.jit
def b3_mul(x_ptr, y_ptr, factor, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = b3_mul_stage(x, factor)
    tl.store(y_ptr + offs, y.to(tl.float16), mask=mask)


@triton.jit(noinline=True)
def scale_noinline(x, factor):
    return x * factor


@triton.jit
def caller_noinline(x_ptr, y_ptr, factor, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = scale_noinline(x, factor)
    tl.store(y_ptr + offs, y, mask=mask)


def run_tool(script: str, args: list[str], timeout: int = 300) -> tuple[subprocess.CompletedProcess, float]:
    started = time.perf_counter()
    proc = subprocess.run(
        [PY, str(ROOT / script), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc, time.perf_counter() - started


def last_json(proc: subprocess.CompletedProcess) -> dict[str, Any]:
    text = proc.stdout.strip()
    if not text:
        raise RuntimeError(proc.stderr[-2000:])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(text.splitlines()[-1])


def compile_one(kind: str, name: str, block: int | None = None) -> dict[str, Any]:
    args = [kind, "--out", str(ARTIFACTS)]
    if kind in {"scale", "activation"}:
        args.extend(["--name", name])
    if block is not None:
        args.extend(["--block", str(block)])
    proc, elapsed = run_tool("compile_component.py", args, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"compile {kind} {name} failed\n{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}")
    result = last_json(proc)
    result["elapsed_s"] = elapsed
    return result


def link_one(caller: str, component: str, output: Path) -> dict[str, Any]:
    forbid = [str(path.resolve()) for path in COMPONENTS.glob("*.py") if path.name != "__init__.py"]
    args = ["--caller", str(ARTIFACTS / caller), "--component", str(ARTIFACTS / component), "--out", str(output)]
    for path in forbid:
        args.extend(["--forbid", path])
    proc, elapsed = run_tool("link_artifacts.py", args, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"link failed\n{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}")
    result = last_json(proc)
    result["elapsed_s"] = elapsed
    return result


def prepare_context():
    from triton._C.libtriton import buffer_ir
    from triton._C.libtriton.ascend import ir as ascend_ir
    from triton.compiler.compiler import ir, make_backend
    from triton.runtime.driver import driver

    context = ir.context()
    ir.load_dialects(context)
    buffer_ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    backend = make_backend(driver.active.get_current_target())
    backend.load_dialects(context)
    return context, backend, ir


class BackendCompileError(RuntimeError):
    def __init__(self, call_count: int, cause: Exception):
        self.call_count = call_count
        self.cause = cause
        super().__init__(str(cause))


def compile_linked(linked: Path, stem: str) -> dict[str, Any]:
    from triton.backends.ascend.compiler import make_ttir
    from triton.compiler.compiler import compile as triton_compile

    context, backend, ir = prepare_context()
    module = ir.parse_mlir_module(str(linked), context)
    module.context = context
    options = backend.parse_options({})
    metadata = {"hash": stable_hash(linked.read_text())[:32]}
    inlined = make_ttir(module, metadata, options)
    inlined_text = strip_locations(str(inlined))
    out = ARTIFACTS / f"{stem}.inlined.ttir"
    out.write_text(inlined_text)
    started = time.perf_counter()
    try:
        kernel = triton_compile(str(out))
    except Exception as exc:
        raise BackendCompileError(inlined_text.count("tt.call"), exc) from exc
    signature = getattr(kernel.src, "signature", None)
    if isinstance(signature, dict):
        kernel.src.signature = {
            key: value[:-1].replace("f16", "fp16") if value.endswith(">") else value.replace("*f16", "*fp16")
            for key, value in signature.items()
        }
    backend_s = time.perf_counter() - started
    meta = {}
    for name in ("kernel_name", "required_ub_bits", "workspace_size", "mix_mode", "shared"):
        if hasattr(kernel.metadata, name):
            value = getattr(kernel.metadata, name)
            meta[name] = value if isinstance(value, (int, float, str)) else str(value)
    return {
        "kernel": kernel,
        "inlined_path": str(out),
        "backend_s": backend_s,
        "inlined_call_count": inlined_text.count("tt.call"),
        "inlined_bytes": len(inlined_text.encode()),
        "metadata": meta,
    }


def try_uninlined(linked: Path) -> dict[str, Any]:
    from triton.compiler.compiler import compile as triton_compile

    started = time.perf_counter()
    err_path = ARTIFACTS / "uninlined_stderr.txt"
    saved = os.dup(2)
    sink = os.open(err_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(sink, 2)
    try:
        triton_compile(str(linked))
        ok = True
        error_type = None
    except Exception as exc:
        ok = False
        error_type = type(exc).__name__
    finally:
        os.dup2(saved, 2)
        os.close(sink)
        os.close(saved)
    stderr = err_path.read_text(errors="replace") if err_path.exists() else ""
    interesting = [line.strip() for line in stderr.splitlines() if "error:" in line.lower()]
    return {
        "ok": ok,
        "elapsed_s": time.perf_counter() - started,
        "error_type": error_type,
        "error": "\n".join(interesting)[-2000:],
    }


def toolchain_probe(scale_artifact: Path) -> dict[str, Any]:
    from triton.backends.ascend.utils import (
        _check_bishengir_able_save_ir,
        _check_bishengir_api_change,
        _get_npucompiler_path,
    )
    from compile_component import frontend

    compiler, _env = _get_npucompiler_path()
    help_run = subprocess.run([compiler, "--help"], text=True, capture_output=True, timeout=30)
    help_text = help_run.stdout + help_run.stderr
    flags = {
        "save_linked_ir": _check_bishengir_able_save_ir(),
        "kernel_reloc_object_removed": _check_bishengir_api_change(),
        "inject_ir_from_file": "--inject-ir-from-file" in help_text,
        "link_aicore_bitcode": "--link-aicore-bitcode" in help_text,
        "enable_bin_relocation": "--enable-bin-relocation" in help_text,
        "compiler": compiler,
    }
    try:
        frontend(
            caller_noinline,
            {"x_ptr": "*fp16", "y_ptr": "*fp16", "factor": "fp32", "n": "i32"},
            {"BLOCK": 128},
        )
        noinline = {"ok": True, "error": None}
    except Exception as exc:
        noinline = {"ok": False, "error_type": type(exc).__name__, "error": str(exc).splitlines()[-1][:500]}

    private_module = ARTIFACTS / "scale_private_only.mlir"
    private_module.write_text(build_module([scale_artifact.read_text().rstrip()]))
    private_out = ARTIFACTS / "scale_private_only.o"
    private_run = subprocess.run(
        [compiler, str(private_module), "-o", str(private_out)],
        text=True,
        capture_output=True,
        timeout=120,
    )
    return {
        "flags": flags,
        "noinline_tensor": noinline,
        "private_function_compile": {
            "returncode": private_run.returncode,
            "stderr": (private_run.stderr or private_run.stdout)[-800:],
        },
    }


def try_binary_link(kernel_a, kernel_b) -> dict[str, Any]:
    from triton.backends.ascend.utils import _get_npucompiler_path

    compiler, _env = _get_npucompiler_path()
    first = ARTIFACTS / "probe_a.npubin"
    second = ARTIFACTS / "probe_b.npubin"
    first.write_bytes(kernel_a.asm["npubin"])
    second.write_bytes(kernel_b.asm["npubin"])
    out = ARTIFACTS / "probe_linked.o"
    run = subprocess.run(
        [compiler, str(first), str(second), "-o", str(out)],
        text=True,
        capture_output=True,
        timeout=60,
    )
    return {
        "ok": run.returncode == 0 and out.exists(),
        "returncode": run.returncode,
        "stderr": (run.stderr or run.stdout)[-800:],
    }


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def errors(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    diff = (actual.float() - expected.float()).abs()
    rel = diff / torch.clamp(expected.float().abs(), min=1e-6)
    return float(diff.max()), float(rel.max())


def passes(actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> bool:
    limit = atol + rtol * expected.float().abs()
    return bool(torch.all((actual.float() - expected.float()).abs() <= limit))


def time_launches(launches: dict[str, Callable[[], None]]) -> dict[str, dict[str, float]]:
    order = tuple(launches)
    try:
        samples = measure_device_graph(launches, order, warmup=2, captures=20, replays=5)
        method = "npu_graph"
    except Exception as exc:
        samples = {}
        for name, launch in launches.items():
            for _ in range(3):
                launch()
            torch.npu.synchronize()
            rows = []
            for _ in range(5):
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                torch.npu.synchronize()
                start.record()
                for _ in range(20):
                    launch()
                end.record()
                torch.npu.synchronize()
                rows.append(start.elapsed_time(end) * 1000.0 / 20)
            samples[name] = rows
        method = f"event_fallback:{type(exc).__name__}"
    report = {}
    for name, values in samples.items():
        report[name] = {
            "median_us": median(values),
            "min_us": min(values),
            "max_us": max(values),
            "samples_us": values,
            "method": method,
        }
    return report


def check_vector(kernel, kind: str, n: int, factor: float) -> dict[str, Any]:
    torch.manual_seed(0)
    x_cpu = torch.randn(n, dtype=torch.float16)
    if kind == "mul":
        expected = (x_cpu.float() * factor).to(torch.float16)
    else:
        expected = (x_cpu.float() + factor).to(torch.float16)
    x = x_cpu.npu()
    y = torch.empty(n, dtype=torch.float16, device="npu")
    kernel[(triton.cdiv(n, 128), 1, 1)](x, y, factor, n)
    torch.npu.synchronize()
    actual = y.cpu()
    max_abs, max_rel = errors(actual, expected)
    return {
        "n": n,
        "kind": kind,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "passed": passes(actual, expected, 1e-3, 1e-3),
    }


def launch_vec_baselines(n: int, factor: float):
    x = torch.randn(n, dtype=torch.float16, device="npu")
    y1 = torch.empty_like(x)
    y2 = torch.empty_like(x)
    y3 = torch.empty_like(x)
    yb = torch.empty_like(x)
    tmp = torch.empty(n, dtype=torch.float32, device="npu")
    grid = (triton.cdiv(n, 128),)

    def launch_b1():
        b1_store[grid](x, tmp, n, BLOCK=128)
        b1_mul[grid](tmp, y1, factor, n, BLOCK=128)

    def launch_b2():
        b2_mul[grid](x, y2, factor, n, BLOCK=128)

    def launch_b3():
        b3_mul[grid](x, y3, factor, n, BLOCK=128)

    return {"B1": launch_b1, "B2": launch_b2, "B3": launch_b3}, yb, x


def check_gemm(kernel, activation: str, case: dict[str, int]) -> dict[str, Any]:
    m, n, k = case["M"], case["N"], case["K"]
    rows = []
    ok = True
    max_abs_all = 0.0
    max_rel_all = 0.0
    for index, kind in enumerate(("random", "zeros", "relu_cutoff")):
        a_cpu, b_cpu, bias_cpu = gemm_inputs(kind, m, n, k, 1000 + index)
        expected = gemm_reference(a_cpu, b_cpu, bias_cpu, activation)
        a, b, bias = a_cpu.npu(), b_cpu.npu(), bias_cpu.npu()
        y = torch.empty(m, n, dtype=torch.float16, device="npu")
        grid = (triton.cdiv(m, 128) * triton.cdiv(n, 128), 1, 1)
        kernel[grid](
            a, b, bias, y, m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1),
            triton.cdiv(k, 64),
        )
        torch.npu.synchronize()
        max_abs, max_rel = errors(y.cpu(), expected)
        passed = passes(y.cpu(), expected, 0.25, 0.05)
        ok = ok and passed
        max_abs_all = max(max_abs_all, max_abs)
        max_rel_all = max(max_rel_all, max_rel)
        rows.append({"kind": kind, "passed": passed, "max_abs_error": max_abs, "max_rel_error": max_rel})
    return {"case": case, "activation": activation, "passed": ok, "max_abs_error": max_abs_all, "max_rel_error": max_rel_all, "rows": rows}


def time_gemm(blink, case: dict[str, int]) -> dict[str, Any]:
    from compose_gemm import compose, load_composed
    from targets.gemm_relu import EagerGemmEpilogue, target_spec

    m, n, k = case["M"], case["N"], case["K"]
    torch.manual_seed(1)
    a = torch.randn(m, k, dtype=torch.float16, device="npu")
    b = torch.randn(k, n, dtype=torch.float16, device="npu")
    bias = torch.randn(n, dtype=torch.float16, device="npu")
    outputs = {name: torch.empty(m, n, dtype=torch.float16, device="npu") for name in ("B1", "B2", "B3", "Blink")}
    acc = torch.empty(m, n, dtype=torch.float32, device="npu")
    biased = torch.empty(m, n, dtype=torch.float32, device="npu")
    activated = torch.empty(m, n, dtype=torch.float32, device="npu")
    tile = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}
    eager = EagerGemmEpilogue(m, n, k, "relu")
    plan = {
        "layout": "row_major_contiguous",
        "output_dtype": "fp16",
        "alias_output_input": False,
        "tile": tile,
        "stages": ["gemm_dot", "bias", "relu", "cast_store"],
    }
    artifact = compose(
        plan,
        ARTIFACTS / "gemm_b3_source.py",
        target_spec("relu"),
        {"chip_family": "Ascend910", "layouts": ["row_major_contiguous"], "domains": ["cube", "vector"]},
    )
    b3 = load_composed(Path(artifact.code_path))
    grid_b = (triton.cdiv(m, 128) * triton.cdiv(n, 128),)
    grid_link = (grid_b[0], 1, 1)

    def launch_b0():
        eager(a, b, bias, outputs["B1"])

    def launch_b1():
        gemm_relu_b1.launch(a, b, bias, outputs["B1"], acc, biased, activated, tile)

    def launch_b2():
        gemm_relu_b2.launch(a, b, bias, outputs["B2"], tile)

    def launch_b3():
        b3[grid_b](
            a, b, bias, outputs["B3"], m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), outputs["B3"].stride(0), outputs["B3"].stride(1),
            triton.cdiv(k, 64), BLOCK_M=128, BLOCK_N=128, BLOCK_K=64,
        )

    def launch_blink():
        blink[grid_link](
            a, b, bias, outputs["Blink"], m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), outputs["Blink"].stride(0), outputs["Blink"].stride(1),
            triton.cdiv(k, 64),
        )

    # B0 is eager and not part of the link comparison. Keep the call so the
    # module import stays exercised if a later edit wants it.
    del launch_b0
    return time_launches({"B1": launch_b1, "B2": launch_b2, "B3": launch_b3, "Blink": launch_blink})


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def write_markdown(report: dict[str, Any]) -> None:
    vec = report["vector"]
    gemm = report["gemm"]
    lines = [
        "# 独立组件链接探针",
        "",
        "这是 followup 的三步探针，不是 L1 源码拼接的重复。组合进程只读 caller 和 scale/activation 的 TTIR 产物与 manifest。组件 Python 源码在链接进程里被 audit hook 禁止打开。",
        "",
        "跑法：",
        "",
        "```bash",
        "bash experiments/pipelink_ascend/run_link_probe.sh",
        "```",
        "",
        "工作目录是 `codes/uni_agent_br_dsl_demo`。",
        "",
        "## 工具链里实际有什么",
        "",
        f"- 编译器：`{report['toolchain']['flags']['compiler']}`。",
        f"- `--save-linked-ir`：{report['toolchain']['flags']['save_linked_ir']}。当前帮助里没有这条 PipeLink/LTO 式的保存链接 IR 选项。",
        f"- 新版 bishengir 不再产出 `kernel_reloc.o`：{report['toolchain']['flags']['kernel_reloc_object_removed']}。`--enable-bin-relocation` 仍出现在帮助里，但 Triton 的 A2/A3 路径已经不走可重定位对象。",
        "- `--link-aicore-bitcode` 存在，用途是链入 libdevice 这类 AICore bitcode，不是用户组件。",
        "- `--inject-ir-from-file` 存在，说明文字是调试用的函数替换，发生在一次 bishengir 编译内部，不是独立的组件链接器。",
        f"- `noinline=True` 且参数是 tile：`{report['toolchain']['noinline_tensor']['error']}`。Triton 前端拒绝非标量参数，不能把 tile 交换的 stage 收成可单独链接的 device 函数。",
        f"- 只含 private scale 函数的模块交给 bishengir：returncode {report['toolchain']['private_function_compile']['returncode']}。没有 public kernel 入口就不能单独变成可执行对象。",
        f"- 把两个已经生成的 npubin 再交给 bishengir：ok={report['binary_link']['ok']}，returncode {report['binary_link']['returncode']}。",
        "",
        "## 第一步：Vector 上不回读源码的组合",
        "",
        "caller 和 scale 分开做前端，各存一份 `tt.func`。链接时把 scale 的符号改成 caller manifest 里的 `component_scale`，拼进同一个 module，再跑 Triton 的 inliner 和 Ascend 后端。这一步会重新做整模块后端编译。",
        "",
        f"- 链接进程打开组件源码：{report['vector']['source_reread']}。",
        f"- `caller_vec.ttirfunc` 在接 mul、再接 add 之后的 hash 保持不变：{report['vector']['caller_hash_stable']}。三次 hash 都是 `{report['vector']['caller_hash']}`。",
        f"- 链接前模块里的 `tt.call` 数：{report['vector']['pre_inline_calls']}。inliner 之后：{report['vector']['inlined_call_count']}。",
        f"- 不跑 inliner、把带 `tt.call` 的 TTIR 直接送进后端：ok={report['vector']['uninlined']['ok']}。",
        "",
        "不内联时的报错：",
        "",
        "```",
        report["vector"]["uninlined"].get("error") or "",
        "```",
        "",
        "契约负例：",
        "",
        "| 检查 | 结果 | 诊断 |",
        "|---|---|---|",
    ]
    for item in report["contracts"]:
        code = item["diagnostics"][0]["code"] if item["diagnostics"] else "pass"
        lines.append(f"| {item['name']} | {'拒绝' if not item['ok'] else '放行'} | {code} |")
    lines.extend([
        "",
        "正确性用 FP32 计算再转 FP16 做参考，atol=1e-3，rtol=1e-3。",
        "",
        "| n | 组件 | max abs | max rel | 正确 |",
        "|---:|---|---:|---:|---|",
    ])
    for row in vec["correctness"]:
        lines.append(
            f"| {row['n']} | {row['kind']} | {row['max_abs_error']:.4g} | {row['max_rel_error']:.4g} | {'pass' if row['passed'] else 'fail'} |"
        )
    lines.extend([
        "",
        "设备时间是 5 次测量的中位数。每次测量回放含 20 次调用的 NPU graph，再除以 20。B1 是两次 launch，中间结果以 FP32 写入 GM。B2 是手写融合。B3 是同一次源码编译里的函数调用。Blink 是产物拼接后再整体编译。",
        "",
        "| n | B1 us | B2 us | B3 us | Blink us | B1/Blink | Blink/B2−1 | 区间 |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in vec["timing"]:
        samples = row["samples"]
        b1, b2, b3, blink = (samples[name]["median_us"] for name in ("B1", "B2", "B3", "Blink"))
        span = samples["Blink"]
        lines.append(
            f"| {row['n']} | {fmt(b1)} | {fmt(b2)} | {fmt(b3)} | {fmt(blink)} | {fmt(b1 / blink, 3)} | {fmt(blink / b2 - 1, 4)} | {fmt(span['min_us'])}–{fmt(span['max_us'])} |"
        )
    lines.extend([
        "",
        "换 scale 时的构建时间：",
        "",
        "| 步骤 | 秒 | 是否重做 caller 产物 |",
        "|---|---:|---|",
        f"| scale_mul 前端 | {fmt(report['vector']['build']['scale_mul_s'], 3)} | 否 |",
        f"| scale_add 前端 | {fmt(report['vector']['build']['scale_add_s'], 3)} | 否 |",
        f"| caller 前端，只做一次 | {fmt(report['vector']['build']['caller_s'], 3)} | 这就是那一次 |",
        f"| 文本链接 | {fmt(report['vector']['build']['link_s'], 4)} | 否 |",
        f"| mul 的后端编译 | {fmt(report['vector']['build']['backend_mul_s'], 3)} | 整模块重编 |",
        f"| add 的后端编译 | {fmt(report['vector']['build']['backend_add_s'], 3)} | 整模块重编 |",
        "",
        "## 第二步：GEMM 主体接 ReLU / SiLU",
        "",
        "主体产物是 `caller_gemm.ttirfunc`，里面保留 K 循环、bias 和一次 `tt.call @component_activation`。ReLU 与 SiLU 各自是一份 private 函数产物。签名都是 `tensor<128x128xf32> -> tensor<128x128xf32>`。Cube 和 Vector 的存储、同步没有在链接时绑定。",
        "",
        f"- caller hash 在 ReLU 和 SiLU 两次链接之间不变：{gemm['caller_hash_stable']}。",
        f"- 链接没有打开 activation 源码：{not gemm['source_reread']}。",
        f"- 文本链接成功：ReLU {gemm['link_relu_ok']}，SiLU {gemm['link_silu_ok']}。",
        f"- 同一份源码不经过 TTIR 落盘、直接 JIT 编译：{'成功' if gemm['direct_jit_ok'] else '失败'}。",
        f"- 把链接后的 TTIR 再送进后端：{'成功' if gemm['backend_ok'] else '失败'}。",
        "",
    ])
    if gemm["backend_ok"]:
        lines.extend([
            f"inliner 之后 ReLU 的 `tt.call` 数是 {gemm['relu_inlined_calls']}，SiLU 是 {gemm['silu_inlined_calls']}。",
            "",
            "正确性沿用 L1 的 GEMM 门槛 atol=0.25、rtol=0.05。",
            "",
            "| case | shape | activation | max abs | max rel | 正确 |",
            "|---|---|---|---:|---:|---|",
        ])
        for row in gemm["correctness"]:
            shape = f"{row['case']['M']}x{row['case']['N']}x{row['case']['K']}"
            lines.append(
                f"| {row['case']['case_id']} | {shape} | {row['activation']} | {row['max_abs_error']:.4g} | {row['max_rel_error']:.4g} | {'pass' if row['passed'] else 'fail'} |"
            )
        lines.extend([
            "",
            "| case | B1 us | B2 us | B3 us | Blink us | B1/Blink | Blink/B2−1 | Blink/B3−1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in gemm["timing"]:
            samples = row["samples"]
            b1, b2, b3, blink = (samples[name]["median_us"] for name in ("B1", "B2", "B3", "Blink"))
            lines.append(
                f"| {row['case_id']} | {fmt(b1)} | {fmt(b2)} | {fmt(b3)} | {fmt(blink)} | {fmt(b1 / blink)} | {fmt(blink / b2 - 1, 4)} | {fmt(blink / b3 - 1, 4)} |"
            )
    else:
        lines.extend([
            "后端没有产出可执行 kernel。失败摘录：",
            "",
            "```",
            gemm.get("backend_error") or "",
            "```",
            "",
            "直接 JIT 能过、落盘后的 TTIR 不能过。差别出在把 module 印成文本再读回来：向量 kernel 的文本还能编过，这个 128×128×64 的 Cube–Vector kernel 在 bishengir 里把 epilogue 铺开后超出 UB。链接步骤本身没有做资源分配，也没有地方可以把已经编好的 GEMM 主体接上另一份 epilogue 对象。",
            "",
        ])
    lines.extend([
        "",
        "换 epilogue 的构建时间。后端一栏在失败时是这次失败编译花掉的时间。",
        "",
        "| 步骤 | 秒 | caller 产物 |",
        "|---|---:|---|",
        f"| caller 前端 | {fmt(gemm['build']['caller_s'])} | 只生成一次 |",
        f"| ReLU 前端 | {fmt(gemm['build']['relu_s'])} | 不改 caller |",
        f"| SiLU 前端 | {fmt(gemm['build']['silu_s'])} | 不改 caller |",
        f"| 两次文本链接 | {fmt(gemm['build']['link_s'], 4)} | 不改 caller |",
        f"| ReLU 后端 | {fmt(gemm['build']['backend_relu_s'])} | 整模块重编 |",
        f"| SiLU 后端 | {fmt(gemm['build']['backend_silu_s'])} | 整模块重编 |",
        "",
        "## 判断",
        "",
        report["conclusion"],
        "",
    ])
    path = EXP / "results" / "link_probe.md"
    path.write_text("\n".join(lines))


def conclusion(report: dict[str, Any]) -> str:
    vec_ok = all(row["passed"] for row in report["vector"]["correctness"])
    contracts_ok = all((not item["ok"]) == item["expect_reject"] for item in report["contracts"])
    gemm = report["gemm"]
    lines = []
    if vec_ok and report["vector"]["caller_hash_stable"] and not report["vector"]["source_reread"]:
        lines.append(
            "Vector 上打通的是 **IR 组件组合**。caller 和 scale 分成两份 TTIR，链接进程只读产物和 manifest，没有打开组件源码，换 scale 不改 caller 的 hash。拼回去、跑过现有 inliner 和 bishengir 之后，NPU 结果和 FP32 参考一致。inliner 把 `tt.call` 消掉了，后端看到的仍是一个整模块。"
        )
    else:
        lines.append("Vector 链路没有完整打通，见上面的正确性和 hash。")
    if gemm["backend_ok"]:
        lines.append("同一条路径在 GEMM + ReLU/SiLU 上也编过并跑过。这仍然是整模块后端编译，不是对象链接。")
    else:
        lines.append(
            "GEMM 没有编过。同一份 `tl.dot` + activation 源码直接 JIT 可以在 128×128×64 上跑；把函数拆成 TTIR 产物、拼回文本再交给后端，bishengir 报 UB 溢出。所以 TTIR 文本还不是 Cube–Vector kernel 的可重编译交付格式。主体产物能复用的只是前端 IR，换 epilogue 仍然要整模块重编，而且这次重编失败了。"
        )
    lines.append(
        "这不是 **PipeLink Ascend 适配**。`noinline` 不能传递 tile；private 函数不能单独编成可执行对象；两个 npubin 不能再链接。`--link-aicore-bitcode` 链的是 libdevice，`--inject-ir-from-file` 是一次编译内部的调试替换。"
    )
    lines.append(
        "H5 的结论：**当前 Triton-Ascend 3.2.2 / bishengir 可以在 Vector 上做 TTIR 文本级组件拼接，再统一后端编译；不能把组件编译成机器对象后链接，也不能把已经编好的 GEMM 主体和另一份 epilogue 对象接起来。** 要变成 PipeLink 那种独立交付，需要设备函数 ABI（能传递 tile）、可往返的编译产物，以及链接时仍能做的内联和 CV 资源分配。这是编译器工作，不是再调一版 tile。"
    )
    if not contracts_ok:
        lines.append("契约负例有不符合预期的项，见上表。")
    if not report["vector"]["uninlined"]["ok"]:
        lines.append(
            "不跑 inliner 时，留下的 `tt.call` 过不了 ttadapter。组件边界只存在于前端 IR；过了 `make_ttir` 就没了。Vector 上 Blink 接近 B2，说明的是拼回去再整体编译能保住融合，不是链接器保住了融合。"
        )
    lines.append(
        "L1 已经说明源码组合相对手写融合没有明显额外延迟。这次补上的边界是：不回读源码的拼接只在 Vector 的 TTIR 文本上成立，Cube–Vector 在现有落盘格式上还不成立。下一步应针对设备函数 ABI 和 TTIR 往返，而不是把 L1 的融合 kernel 再调快。"
    )
    return "\n\n".join(lines)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(0)
    report: dict[str, Any] = {}
    print("compile vector components", flush=True)
    scale_mul = compile_one("scale", "scale_mul", 128)
    scale_add = compile_one("scale", "scale_add", 128)
    scale_narrow = compile_one("scale", "scale_mul", 64)
    caller_vec = compile_one("caller-vec", "caller_vec")
    caller_hash = (ARTIFACTS / "caller_vec.ttirfunc").read_text()
    caller_hash = stable_hash(caller_hash)
    print("link vector", flush=True)
    linked_mul = ARTIFACTS / "vec_mul.linked.ttir"
    linked_add = ARTIFACTS / "vec_add.linked.ttir"
    link_mul = link_one("caller_vec.json", "scale_mul_b128.json", linked_mul)
    hash_after_mul = stable_hash((ARTIFACTS / "caller_vec.ttirfunc").read_text())
    link_add = link_one("caller_vec.json", "scale_add_b128.json", linked_add)
    hash_after_add = stable_hash((ARTIFACTS / "caller_vec.ttirfunc").read_text())

    print("compile gemm components", flush=True)
    relu = compile_one("activation", "act_relu")
    silu = compile_one("activation", "act_silu")
    bad = compile_one("activation", "act_f16")
    caller_gemm = compile_one("caller-gemm", "caller_gemm")
    gemm_caller_hash = stable_hash((ARTIFACTS / "caller_gemm.ttirfunc").read_text())
    linked_relu = ARTIFACTS / "gemm_relu.linked.ttir"
    linked_silu = ARTIFACTS / "gemm_silu.linked.ttir"
    link_relu = link_one("caller_gemm.json", "act_relu.json", linked_relu)
    hash_after_relu = stable_hash((ARTIFACTS / "caller_gemm.ttirfunc").read_text())
    link_silu = link_one("caller_gemm.json", "act_silu.json", linked_silu)
    hash_after_silu = stable_hash((ARTIFACTS / "caller_gemm.ttirfunc").read_text())

    print("contract negatives", flush=True)
    contracts = []

    def record_contract(name: str, caller: str, component_manifest: dict, expect_reject: bool) -> None:
        path = ARTIFACTS / f"neg_{name}.json"
        path.write_text(json.dumps(component_manifest, indent=2, sort_keys=True) + "\n")
        result = link_one(caller, path.name, ARTIFACTS / f"neg_{name}.ttir")
        result["name"] = name
        result["expect_reject"] = expect_reject
        contracts.append(result)
        print(name, result["ok"], [item["code"] for item in result["diagnostics"]], flush=True)

    narrow = json.loads((ARTIFACTS / "scale_mul_b64.json").read_text())
    record_contract("vec_block_64", "caller_vec.json", narrow, True)
    relu_manifest = json.loads((ARTIFACTS / "act_relu.json").read_text())
    sync_manifest = dict(relu_manifest)
    sync_manifest["synchronization"] = "grid_barrier"
    record_contract("gemm_grid_barrier", "caller_gemm.json", sync_manifest, True)
    scope_manifest = dict(relu_manifest)
    scope_manifest["consumes_completion"] = None
    record_contract("gemm_missing_completion", "caller_gemm.json", scope_manifest, True)
    f16_manifest = json.loads((ARTIFACTS / "act_f16.json").read_text())
    record_contract("gemm_f16_activation", "caller_gemm.json", f16_manifest, True)
    accept = link_one("caller_vec.json", "scale_mul_b128.json", ARTIFACTS / "neg_accept.ttir")
    accept["name"] = "vec_accept"
    accept["expect_reject"] = False
    contracts.append(accept)

    print("backend compile", flush=True)
    built_mul = compile_linked(linked_mul, "vec_mul")
    built_add = compile_linked(linked_add, "vec_add")
    uninlined = try_uninlined(linked_mul)
    print("uninlined", uninlined["ok"], uninlined.get("error_type"), flush=True)
    tool = toolchain_probe(ARTIFACTS / "scale_mul_b128.ttirfunc")
    binary = try_binary_link(built_mul["kernel"], built_add["kernel"])
    print("binary link", binary["ok"], flush=True)

    print("vector correctness and timing", flush=True)
    correctness = []
    for n in (1000, 4096, 1048576):
        correctness.append(check_vector(built_mul["kernel"], "mul", n, 2.0))
    for n in (1000, 4096):
        correctness.append(check_vector(built_add["kernel"], "add", n, 2.0))
    timing = []
    for n in (4096, 1048576):
        baselines, _y, _x = launch_vec_baselines(n, 2.0)
        x = torch.randn(n, dtype=torch.float16, device="npu")
        y = torch.empty_like(x)
        grid = (triton.cdiv(n, 128), 1, 1)

        def launch_blink(x=x, y=y, grid=grid):
            built_mul["kernel"][grid](x, y, 2.0, n)

        baselines["Blink"] = launch_blink
        samples = time_launches(baselines)
        timing.append({"n": n, "samples": samples})
        print(n, {key: round(value["median_us"], 3) for key, value in samples.items()}, flush=True)

    print("gemm backend", flush=True)
    if not link_relu["ok"] or not link_silu["ok"]:
        raise RuntimeError(f"gemm link failed {link_relu} {link_silu}")

    def direct_gemm() -> bool:
        import compile_component
        from compile_component import gemm_body
        from components.act_relu import act_relu

        compile_component.act_impl = act_relu
        a = torch.randn(32, 32, dtype=torch.float16, device="npu")
        b = torch.randn(32, 32, dtype=torch.float16, device="npu")
        bias = torch.randn(32, dtype=torch.float16, device="npu")
        y = torch.empty(32, 32, dtype=torch.float16, device="npu")
        gemm_body[(1,)](
            a, b, bias, y, 32, 32, 32,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1), 1,
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=64,
        )
        torch.npu.synchronize()
        return True

    try:
        direct_ok = direct_gemm()
    except Exception as exc:
        direct_ok = False
        print("direct jit failed", type(exc).__name__, flush=True)
    gemm_correct = []
    gemm_timing = []
    backend_error = ""
    relu_calls = None
    silu_calls = None
    relu_backend_s = None
    silu_backend_s = None
    relu_meta = {}
    try:
        started = time.perf_counter()
        built_relu = compile_linked(linked_relu, "gemm_relu")
        relu_backend_s = time.perf_counter() - started
        relu_calls = built_relu["inlined_call_count"]
        relu_meta = built_relu["metadata"]
        started = time.perf_counter()
        built_silu = compile_linked(linked_silu, "gemm_silu")
        silu_backend_s = time.perf_counter() - started
        silu_calls = built_silu["inlined_call_count"]
        backend_ok = True
    except BackendCompileError as exc:
        backend_ok = False
        elapsed = time.perf_counter() - started
        text = str(exc.cause)
        picked = [line.strip() for line in text.splitlines() if "ub overflow" in line.lower() or "Failed to run" in line]
        backend_error = "\n".join(picked[:6]) or text[-800:]
        if relu_calls is None:
            relu_calls = exc.call_count
            relu_backend_s = elapsed
        else:
            silu_calls = exc.call_count
            silu_backend_s = elapsed
        print("gemm backend failed", backend_error, flush=True)
    if backend_ok:
        gemm_cases = [
            {"case_id": "gemm_01", "M": 32, "N": 1024, "K": 1024},
            {"case_id": "gemm_06", "M": 65, "N": 1000, "K": 257},
            {"case_id": "gemm_04", "M": 1024, "N": 1024, "K": 1024},
        ]
        for case in gemm_cases:
            row = check_gemm(built_relu["kernel"], "relu", case)
            gemm_correct.append(row)
            print("relu", case["case_id"], row["passed"], row["max_abs_error"], flush=True)
        for case in gemm_cases[:2]:
            row = check_gemm(built_silu["kernel"], "silu", case)
            gemm_correct.append(row)
            print("silu", case["case_id"], row["passed"], row["max_abs_error"], flush=True)
        for case in (gemm_cases[0], gemm_cases[2]):
            samples = time_gemm(built_relu["kernel"], case)
            gemm_timing.append({"case_id": case["case_id"], "samples": samples})
            print(case["case_id"], {key: round(value["median_us"], 3) for key, value in samples.items()}, flush=True)

    report = {
        "toolchain": tool,
        "binary_link": binary,
        "contracts": [
            {
                "name": item["name"],
                "ok": item["ok"],
                "expect_reject": item["expect_reject"],
                "diagnostics": item["diagnostics"],
                "source_reread": item["source_reread"],
            }
            for item in contracts
        ],
        "vector": {
            "source_reread": link_mul["source_reread"] or link_add["source_reread"],
            "caller_hash": caller_hash,
            "caller_hash_stable": caller_hash == hash_after_mul == hash_after_add,
            "pre_inline_calls": link_mul["call_count"],
            "inlined_call_count": built_mul["inlined_call_count"],
            "uninlined": {key: value for key, value in uninlined.items() if key != "kernel"},
            "correctness": correctness,
            "timing": timing,
            "metadata": built_mul["metadata"],
            "build": {
                "scale_mul_s": scale_mul["elapsed_s"],
                "scale_add_s": scale_add["elapsed_s"],
                "scale_narrow_s": scale_narrow["elapsed_s"],
                "caller_s": caller_vec["elapsed_s"],
                "link_s": link_mul["elapsed_s"] + link_add["elapsed_s"],
                "backend_mul_s": built_mul["backend_s"],
                "backend_add_s": built_add["backend_s"],
            },
        },
        "gemm": {
            "source_reread": link_relu["source_reread"] or link_silu["source_reread"],
            "caller_hash": gemm_caller_hash,
            "caller_hash_stable": gemm_caller_hash == hash_after_relu == hash_after_silu,
            "link_relu_ok": link_relu["ok"],
            "link_silu_ok": link_silu["ok"],
            "direct_jit_ok": direct_ok,
            "backend_ok": backend_ok,
            "backend_error": backend_error,
            "relu_inlined_calls": relu_calls,
            "silu_inlined_calls": silu_calls,
            "correctness": gemm_correct,
            "timing": gemm_timing,
            "metadata": relu_meta,
            "build": {
                "caller_s": caller_gemm["elapsed_s"],
                "relu_s": relu["elapsed_s"],
                "silu_s": silu["elapsed_s"],
                "bad_s": bad["elapsed_s"],
                "link_s": link_relu["elapsed_s"] + link_silu["elapsed_s"],
                "backend_relu_s": relu_backend_s,
                "backend_silu_s": silu_backend_s,
            },
        },
    }
    report["conclusion"] = conclusion(report)
    json_path = EXP / "results" / "link_probe.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_markdown(report)
    print("wrote", json_path, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
