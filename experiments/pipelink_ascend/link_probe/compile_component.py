"""Compile one component or caller to a TTIR function artifact.

This process may read that component's Python source. The later link process
must not.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import triton
import triton.language as tl
from triton._C.libtriton.ascend import ir as ascend_ir
from triton.compiler.compiler import ASTSource, ast_to_ttir, ir
from triton.compiler.compiler import make_backend
from triton.runtime.driver import driver

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from irutil import extract_functions, retarget_symbol, stable_hash, strip_locations


LINK_SYMBOL = {
    "scale": "component_scale",
    "activation": "component_activation",
}


@triton.jit
def scale_stub(x, factor):
    return x * factor


@triton.jit
def load_scale_store(x_ptr, y_ptr, factor, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = scale_stub(x, factor)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def emit_scale(x_ptr, y_ptr, factor, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = scale_impl(x, factor)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def act_stub(acc):
    return acc + 0.0


@triton.jit
def gemm_body(
    a_ptr, b_ptr, bias_ptr, y_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_ym, stride_yn,
    num_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for step in range(num_k):
        k_left = K - step * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    acc = act_impl(acc)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(tl.float16), mask=mask)


def frontend(fn, signature, constants) -> str:
    source = ASTSource(fn, signature=signature, constants=constants)
    target = driver.active.get_current_target()
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    backend.load_dialects(context)
    module = ast_to_ttir(
        fn, source, context, options, backend.get_codegen_implementation(), backend.get_module_map()
    )
    return strip_locations(str(module))


def write_artifact(directory: Path, stem: str, function_text: str, manifest: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / f"{stem}.ttirfunc"
    artifact.write_text(function_text)
    manifest["artifact"] = str(artifact)
    manifest["artifact_hash"] = stable_hash(function_text)
    (directory / f"{stem}.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"stem": stem, "symbol": manifest.get("symbol"), "signature": manifest.get("signature") or manifest.get("expected_signature"), "hash": manifest["artifact_hash"]}))


def compile_scale(component: str, block: int, directory: Path) -> None:
    module = importlib.import_module(f"components.{component}")
    global scale_impl
    scale_impl = getattr(module, component)
    text = frontend(
        emit_scale,
        {"x_ptr": "*fp16", "y_ptr": "*fp16", "factor": "fp32", "n": "i32"},
        {"BLOCK": block},
    )
    functions = extract_functions(text)
    selected = [item for item in functions if item["name"].startswith(component + "__")]
    if len(selected) != 1:
        raise RuntimeError(f"{component} emitted {[item['name'] for item in functions]}")
    function = selected[0]
    private = [item for item in functions if item["kind"] == "private"]
    source_path = Path(module.__file__).resolve()
    write_artifact(
        directory,
        f"{component}_b{block}",
        "\n".join(item["text"] for item in private) + "\n",
        {
            "role": "scale",
            "component_id": component,
            "symbol": function["name"],
            "signature": function["signature"],
            "block": block,
            "consumes_completion": None,
            "sets_completion": None,
            "synchronization": "none",
            "execution_domain": "vector",
            "output_dtype": "fp32",
            "source_file": str(source_path),
            "source_hash": stable_hash(source_path.read_text()),
        },
    )


def compile_vec_caller(directory: Path) -> None:
    text = frontend(
        load_scale_store,
        {"x_ptr": "*fp16", "y_ptr": "*fp16", "factor": "fp32", "n": "i32"},
        {"BLOCK": 128},
    )
    functions = extract_functions(text)
    kernel = next(item for item in functions if item["kind"] == "public")
    stub = next(item for item in functions if item["name"].startswith("scale_stub__"))
    helpers = [
        item["text"]
        for item in functions
        if item["kind"] == "private" and item["name"] != stub["name"]
    ]
    caller_text = "\n".join([retarget_symbol(kernel["text"], stub["name"], LINK_SYMBOL["scale"]), *helpers]) + "\n"
    write_artifact(
        directory,
        "caller_vec",
        caller_text,
        {
            "role": "caller",
            "component_id": "caller_vec",
            "entry": kernel["name"],
            "call_symbol": LINK_SYMBOL["scale"],
            "expected_signature": stub["signature"],
            "requires_completion": None,
            "component_domain": "vector",
            "synchronization": "none",
            "source_file": str(Path(__file__).resolve()),
            "source_hash": stable_hash(Path(__file__).read_text()),
        },
    )


def compile_activation(component: str, directory: Path) -> None:
    module = importlib.import_module(f"components.{component}")
    global act_impl
    act_impl = getattr(module, component)
    text = frontend(
        gemm_body,
        {
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "bias_ptr": "*fp16",
            "y_ptr": "*fp16",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "stride_am": "i32",
            "stride_ak": "i32",
            "stride_bk": "i32",
            "stride_bn": "i32",
            "stride_ym": "i32",
            "stride_yn": "i32",
            "num_k": "i32",
        },
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},
    )
    functions = extract_functions(text)
    selected = [item for item in functions if item["name"].startswith(component + "__")]
    if len(selected) != 1:
        raise RuntimeError(f"{component} emitted {[item['name'] for item in functions]}")
    function = selected[0]
    private = [item for item in functions if item["kind"] == "private"]
    source_path = Path(module.__file__).resolve()
    domain = "vector"
    completion = "k_complete" if component != "act_f16" else None
    write_artifact(
        directory,
        component,
        "\n".join(item["text"] for item in private) + "\n",
        {
            "role": "activation",
            "component_id": component,
            "symbol": function["name"],
            "signature": function["signature"],
            "consumes_completion": completion,
            "sets_completion": completion,
            "synchronization": "none",
            "execution_domain": domain,
            "output_dtype": "fp16" if component == "act_f16" else "fp32",
            "source_file": str(source_path),
            "source_hash": stable_hash(source_path.read_text()),
        },
    )


def compile_gemm_caller(directory: Path) -> None:
    global act_impl
    act_impl = act_stub
    signature = {
        "a_ptr": "*fp16",
        "b_ptr": "*fp16",
        "bias_ptr": "*fp16",
        "y_ptr": "*fp16",
        "M": "i32",
        "N": "i32",
        "K": "i32",
        "stride_am": "i32",
        "stride_ak": "i32",
        "stride_bk": "i32",
        "stride_bn": "i32",
        "stride_ym": "i32",
        "stride_yn": "i32",
        "num_k": "i32",
    }
    text = frontend(
        gemm_body,
        signature,
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},
    )
    functions = extract_functions(text)
    kernel = next(item for item in functions if item["kind"] == "public")
    stub = next(item for item in functions if item["name"].startswith("act_stub__"))
    helpers = [
        item["text"]
        for item in functions
        if item["kind"] == "private" and item["name"] != stub["name"]
    ]
    caller_text = "\n".join([retarget_symbol(kernel["text"], stub["name"], LINK_SYMBOL["activation"]), *helpers]) + "\n"
    write_artifact(
        directory,
        "caller_gemm",
        caller_text,
        {
            "role": "caller",
            "component_id": "caller_gemm",
            "entry": kernel["name"],
            "call_symbol": LINK_SYMBOL["activation"],
            "expected_signature": stub["signature"],
            "requires_completion": "k_complete",
            "component_domain": "vector",
            "synchronization": "none",
            "tile": {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},
            "source_file": str(Path(__file__).resolve()),
            "source_hash": stable_hash(Path(__file__).read_text()),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["scale", "caller-vec", "activation", "caller-gemm"])
    parser.add_argument("--name", default="scale_mul")
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "scale":
        compile_scale(args.name, args.block, args.out)
    elif args.kind == "caller-vec":
        compile_vec_caller(args.out)
    elif args.kind == "activation":
        compile_activation(args.name, args.out)
    else:
        compile_gemm_caller(args.out)


if __name__ == "__main__":
    main()
