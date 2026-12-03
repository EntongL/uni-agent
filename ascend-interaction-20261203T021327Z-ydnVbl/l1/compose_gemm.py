"""Source composition for GEMM + bias + activation.

The generated kernel is compiled as one Triton translation unit. Stages are
not compiled separately.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from contracts.schema import (
    E_ALIAS,
    E_DTYPE,
    E_LAYOUT,
    E_REDUCTION_SCOPE,
    E_SYNC_UNSUPPORTED,
    E_TARGET,
    E_TILE,
    Diagnostic,
    GeneratedArtifact,
    ValidationResult,
    canonical_json,
    stable_hash,
)
from stages.gemm_relu import REGISTRY


def validate(plan: dict[str, Any], target_spec: dict[str, Any], device_caps: dict[str, Any]) -> ValidationResult:
    diagnostics: list[Diagnostic] = []
    if plan.get("layout") != target_spec["layout"] or plan.get("layout") not in device_caps["layouts"]:
        diagnostics.append(Diagnostic(E_LAYOUT, f"layout {plan.get('layout')} is outside row-major contiguous", edge="plan"))
    if plan.get("output_dtype") != target_spec["output_dtype"]:
        diagnostics.append(Diagnostic(E_DTYPE, f"plan output {plan.get('output_dtype')} does not match the target"))
    if plan.get("alias_output_input"):
        diagnostics.append(Diagnostic(E_ALIAS, "y aliases an input; the epilogue stores to a distinct buffer"))
    tile = plan.get("tile", {})
    for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K"):
        if tile.get(key) != target_spec["tile"][key]:
            diagnostics.append(Diagnostic(E_TILE, f"{key} {tile.get(key)} is outside the frozen tile", edge=key))

    produced: set[str] = set()
    completed: set[str] = set()
    seen_roles: dict[str, str] = {}
    chip = device_caps["chip_family"]
    for sid in plan.get("stages", []):
        stage = REGISTRY.get(sid)
        if stage is None:
            diagnostics.append(Diagnostic(E_TARGET, f"unknown stage {sid}", stage_id=sid))
            continue
        if chip not in stage.supported_chips:
            diagnostics.append(Diagnostic(E_TARGET, f"{sid} does not support {chip}", stage_id=sid))
        if stage.synchronization != "none":
            diagnostics.append(
                Diagnostic(E_SYNC_UNSUPPORTED, f"{sid} requests {stage.synchronization}", stage_id=sid)
            )
        if stage.execution_domain not in device_caps["domains"]:
            diagnostics.append(
                Diagnostic(E_TARGET, f"{sid} domain {stage.execution_domain} is not available", stage_id=sid)
            )
        previous = seen_roles.get(stage.role)
        if previous is not None:
            diagnostics.append(Diagnostic(E_TARGET, f"role {stage.role} is already provided by {previous}", stage_id=sid))
        else:
            seen_roles[stage.role] = sid
        for dep in stage.requires:
            if dep not in produced:
                diagnostics.append(
                    Diagnostic(E_REDUCTION_SCOPE, f"{sid} consumes {dep} before it is produced", stage_id=sid, edge=dep)
                )
        if stage.consumes_completion and stage.consumes_completion not in completed:
            diagnostics.append(
                Diagnostic(
                    E_REDUCTION_SCOPE,
                    f"{sid} needs reduction completion '{stage.consumes_completion}'",
                    stage_id=sid,
                    edge=stage.consumes_completion,
                )
            )
        if stage.produces:
            produced.add(stage.produces)
        if stage.sets_completion:
            completed.add(stage.sets_completion)
        if stage.produces == "y" and stage.output_dtype != target_spec["output_dtype"]:
            diagnostics.append(
                Diagnostic(E_DTYPE, f"{sid} writes {stage.output_dtype}", stage_id=sid, edge="y")
            )
    if "y" not in produced:
        diagnostics.append(Diagnostic(E_REDUCTION_SCOPE, "plan never produces y", edge="y"))
    return ValidationResult(ok=not diagnostics, diagnostics=diagnostics)


def _one(stage_ids: list[str], role: str):
    matches = [REGISTRY[sid] for sid in stage_ids if REGISTRY[sid].role == role]
    if len(matches) != 1:
        raise RuntimeError(f"plan needs exactly one {role} stage")
    return matches[0]


def _kernel_source(stage_ids: list[str]) -> str:
    dot = _one(stage_ids, "gemm_dot")
    bias = _one(stage_ids, "bias")
    activation = _one(stage_ids, "activation")
    store = _one(stage_ids, "cast_store")
    bodies = "\n".join(REGISTRY[sid].source.rstrip() for sid in stage_ids if REGISTRY[sid].role != "sync")
    return f'''import triton
import triton.language as tl

{bodies}

@triton.jit
def gemm_epilogue_composed(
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
        acc = {dot.call_name}(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    acc = {bias.call_name}(acc, bias[None, :])
    acc = {activation.call_name}(acc)
    {store.call_name}(acc, y_ptr, offs_m, offs_n, stride_ym, stride_yn, M, N)
'''


def compose(plan: dict[str, Any], output_path: Path, target_spec: dict[str, Any], device_caps: dict[str, Any]) -> GeneratedArtifact:
    result = validate(plan, target_spec, device_caps)
    if not result.ok:
        raise ValueError(result.to_dict())
    stage_ids = list(plan["stages"])
    for role in ("gemm_dot", "bias", "activation", "cast_store"):
        _one(stage_ids, role)
    source = _kernel_source(stage_ids)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(source)
    stage_versions = {sid: REGISTRY[sid].version for sid in stage_ids}
    stage_hashes = {sid: stable_hash(REGISTRY[sid].source) for sid in stage_ids}
    return GeneratedArtifact(
        group="B3",
        code_path=str(output_path),
        code_hash=stable_hash(source),
        plan_hash=stable_hash(canonical_json({"plan": plan, "stage_versions": stage_versions, "stage_hashes": stage_hashes})),
        stage_versions=stage_versions,
        stage_hashes=stage_hashes,
        compile_options={
            "BLOCK_M": plan["tile"]["BLOCK_M"],
            "BLOCK_N": plan["tile"]["BLOCK_N"],
            "BLOCK_K": plan["tile"]["BLOCK_K"],
            "backend": "triton-ascend",
            "linkage": "source_whole_compile",
        },
    )


def load_composed(code_path: Path):
    spec = importlib.util.spec_from_file_location(f"composed_{code_path.stem}", code_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {code_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.gemm_epilogue_composed
