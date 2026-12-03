"""Contract check and source-level kernel composition.

L1 compiles the stitched stage sources as one Triton kernel. It does not
compile stages to separate objects or link them.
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
from stages.rmsnorm import REGISTRY, Stage


def _role(stage_ids: list[str], role: str) -> Stage:
    matches = [REGISTRY[sid] for sid in stage_ids if REGISTRY[sid].role == role]
    if len(matches) != 1:
        raise RuntimeError(f"plan needs exactly one {role} stage, found {len(matches)}")
    return matches[0]


def validate(plan: dict[str, Any], target_spec: dict[str, Any], device_caps: dict[str, Any]) -> ValidationResult:
    diagnostics: list[Diagnostic] = []
    layout = plan.get("layout")
    if layout != target_spec["layout"] or layout not in device_caps["layouts"]:
        diagnostics.append(
            Diagnostic(E_LAYOUT, f"layout {layout} is outside the contiguous row-major target", edge="plan")
        )
    output_dtype = plan.get("output_dtype")
    if output_dtype != target_spec["output_dtype"]:
        diagnostics.append(
            Diagnostic(E_DTYPE, f"plan output {output_dtype} does not match target {target_spec['output_dtype']}")
        )
    if plan.get("alias_output_input"):
        diagnostics.append(Diagnostic(E_ALIAS, "y aliases an input; the first version stores to a distinct buffer"))
    block_n = plan.get("tile", {}).get("BLOCK_N")
    if block_n != target_spec["tile"]["BLOCK_N"]:
        diagnostics.append(
            Diagnostic(E_TILE, f"BLOCK_N {block_n} is outside the frozen tile {target_spec['tile']['BLOCK_N']}")
        )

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
            diagnostics.append(
                Diagnostic(E_TARGET, f"{sid} does not support {chip}", stage_id=sid)
            )
        if stage.synchronization != "none":
            diagnostics.append(
                Diagnostic(
                    E_SYNC_UNSUPPORTED,
                    f"{sid} requests {stage.synchronization}, which this combiner does not emit",
                    stage_id=sid,
                )
            )
        if stage.execution_domain not in device_caps["domains"]:
            diagnostics.append(
                Diagnostic(E_TARGET, f"{sid} domain {stage.execution_domain} is not available", stage_id=sid)
            )
        previous = seen_roles.get(stage.role)
        if previous is not None:
            diagnostics.append(
                Diagnostic(E_TARGET, f"role {stage.role} is already provided by {previous}", stage_id=sid)
            )
        else:
            seen_roles[stage.role] = sid
        for dep in stage.requires:
            if dep not in produced:
                diagnostics.append(
                    Diagnostic(
                        E_REDUCTION_SCOPE,
                        f"{sid} consumes {dep} before any selected stage produces it",
                        stage_id=sid,
                        edge=dep,
                    )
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
                Diagnostic(
                    E_DTYPE,
                    f"{sid} writes {stage.output_dtype}, target output is {target_spec['output_dtype']}",
                    stage_id=sid,
                    edge="y",
                )
            )

    if "y" not in produced:
        diagnostics.append(Diagnostic(E_REDUCTION_SCOPE, "plan never produces y", edge="y"))
    return ValidationResult(ok=not diagnostics, diagnostics=diagnostics)


def _kernel_source(stages: list[Stage]) -> str:
    by_role = {stage.role: stage for stage in stages}
    load_add = by_role["load_add"]
    square = by_role["square_partial"]
    row_mean = by_role["row_mean"]
    rsqrt = by_role["rsqrt_scale"]
    store = by_role["weight_cast_store"]
    bodies = "\n".join(stage.source.rstrip() for stage in stages)
    return f'''import triton
import triton.language as tl

{bodies}

@triton.jit
def residual_rmsnorm_composed(x_ptr, res_ptr, w_ptr, y_ptr, N, eps, num_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * N
    res_row = res_ptr + row * N
    y_row = y_ptr + row * N
    acc = 0.0
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        u = {load_add.call_name}(x_row, res_row, offs, mask)
        acc += {square.call_name}(u)
    mean = {row_mean.call_name}(acc, N)
    r = {rsqrt.call_name}(mean, eps)
    for blk in range(num_blocks):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        u = {load_add.call_name}(x_row, res_row, offs, mask)
        {store.call_name}(u, r, w_ptr, y_row, offs, mask)
'''


def compose(plan: dict[str, Any], output_path: Path, target_spec: dict[str, Any], device_caps: dict[str, Any]) -> GeneratedArtifact:
    result = validate(plan, target_spec, device_caps)
    if not result.ok:
        raise ValueError(result.to_dict())
    stage_ids = list(plan["stages"])
    selected = [REGISTRY[sid] for sid in stage_ids if REGISTRY[sid].role != "sync"]
    # Reject plans that do not have the five compute roles even if validate passed
    # because of an unusual but contract-legal order. The skeleton is joint.
    for role in ("load_add", "square_partial", "row_mean", "rsqrt_scale", "weight_cast_store"):
        _role(stage_ids, role)
    source = _kernel_source(selected)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(source)
    stage_versions = {sid: REGISTRY[sid].version for sid in stage_ids}
    stage_hashes = {sid: stable_hash(REGISTRY[sid].source) for sid in stage_ids}
    plan_record = {
        "plan": plan,
        "stage_versions": stage_versions,
        "stage_hashes": stage_hashes,
    }
    compile_options = {"BLOCK_N": plan["tile"]["BLOCK_N"], "backend": "triton-ascend", "linkage": "source_whole_compile"}
    return GeneratedArtifact(
        group="B3",
        code_path=str(output_path),
        code_hash=stable_hash(source),
        plan_hash=stable_hash(canonical_json(plan_record)),
        stage_versions=stage_versions,
        stage_hashes=stage_hashes,
        compile_options=compile_options,
    )


def load_kernel(code_path: Path):
    spec = importlib.util.spec_from_file_location(f"composed_{code_path.stem}", code_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {code_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.residual_rmsnorm_composed
