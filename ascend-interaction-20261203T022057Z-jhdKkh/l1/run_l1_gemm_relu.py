"""L1 GEMM + bias + ReLU: fixed Cube mainloop, composed Vector epilogue.

Round 1 keeps one GEMM tile. It does not search tiles and it does not claim an
object linker. Run:

    export ASCEND_RT_VISIBLE_DEVICES=0
    /SharePath/lientong/venv/bin/python experiments/pipelink_ascend/run_l1_gemm_relu.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import importlib.metadata as metadata
from pathlib import Path
from typing import Any, Callable

import torch
import torch_npu
import triton

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from compose_gemm import compose, load_composed, validate
from contracts.schema import stable_hash
from evaluate import measure_device_graph, measure_host_eager
from kernels import gemm_relu_b1, gemm_relu_b2
from stages.gemm_relu import DEFAULT_STAGE_IDS, REGISTRY
from targets.gemm_relu import TILE, EagerGemmEpilogue, make_inputs, reference, target_spec


GROUPS = ("B0", "B1", "B2", "B3")
KINDS = ("random", "zeros", "relu_cutoff", "bias_only")


def read_text(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def collect_env() -> dict[str, Any]:
    try:
        triton_ascend = metadata.version("triton_ascend")
    except metadata.PackageNotFoundError:
        triton_ascend = None
    try:
        smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        smi = f"unavailable: {exc}"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "triton": triton.__version__,
        "triton_ascend": triton_ascend,
        "npu_name": torch.npu.get_device_name(0),
        "npu_count_visible": torch.npu.device_count(),
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "cann_compiler_version_info": read_text(Path("/usr/local/Ascend/cann-9.1.0/compiler/version.info")),
        "driver_version_info": read_text(Path("/usr/local/Ascend/driver/version.info")),
        "npu_smi": smi,
    }


def device_caps() -> dict[str, Any]:
    name = torch.npu.get_device_name(0)
    family = "Ascend910" if name.startswith("Ascend910") else name
    return {
        "chip": name,
        "chip_family": family,
        "layouts": ["row_major_contiguous"],
        "domains": ["vector", "cube"],
        "dtypes": ["fp16"],
    }


def base_plan(stages: tuple[str, ...] | list[str] = DEFAULT_STAGE_IDS, tile: dict | None = None) -> dict[str, Any]:
    return {
        "target_id": "gemm_bias_relu",
        "layout": "row_major_contiguous",
        "output_dtype": "fp16",
        "alias_output_input": False,
        "tile": dict(tile or TILE),
        "stages": list(stages),
    }


def contract_checks(spec: dict[str, Any], caps: dict[str, Any]) -> list[dict[str, Any]]:
    bad_tile = dict(TILE)
    bad_tile["BLOCK_K"] = 32
    cases = [
        ("accept_default", base_plan(), True, None),
        ("skip_gemm", base_plan(("bias", "relu", "cast_store")), False, "E_REDUCTION_SCOPE"),
        ("fp32_store", base_plan(("gemm_dot", "bias", "relu", "fp32_store")), False, "E_DTYPE"),
        ("grid_barrier", base_plan(DEFAULT_STAGE_IDS + ("grid_barrier",)), False, "E_SYNC_UNSUPPORTED"),
        ("column_layout", {**base_plan(), "layout": "column_major"}, False, "E_LAYOUT"),
        ("alias_output", {**base_plan(), "alias_output_input": True}, False, "E_ALIAS"),
        ("wrong_tile", base_plan(tile=bad_tile), False, "E_TILE"),
    ]
    rows = []
    for name, plan, expect_ok, code in cases:
        result = validate(plan, spec, caps)
        codes = [item.code for item in result.diagnostics]
        passed = result.ok is expect_ok and (code is None or code in codes)
        rows.append({"name": name, "passed": passed, "ok": result.ok, "expected_code": code, "diagnostics": result.to_dict()["diagnostics"]})
        if not passed:
            raise RuntimeError(f"contract check failed: {name} {result.to_dict()}")
    return rows


def launch_composed(kernel, a, b, bias, y) -> None:
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, TILE["BLOCK_M"]) * triton.cdiv(n, TILE["BLOCK_N"]),)
    kernel[grid](
        a, b, bias, y, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), y.stride(0), y.stride(1),
        triton.cdiv(k, TILE["BLOCK_K"]),
        BLOCK_M=TILE["BLOCK_M"], BLOCK_N=TILE["BLOCK_N"], BLOCK_K=TILE["BLOCK_K"],
    )


def make_launches(b3_kernel, m: int, n: int, k: int):
    eager = EagerGemmEpilogue(m, n, k, "relu")
    acc = torch.empty(m, n, dtype=torch.float32, device="npu")
    biased = torch.empty(m, n, dtype=torch.float32, device="npu")
    activated = torch.empty(m, n, dtype=torch.float32, device="npu")

    def launch_b0(a, b, bias, y):
        eager(a, b, bias, y)

    def launch_b1(a, b, bias, y):
        gemm_relu_b1.launch(a, b, bias, y, acc, biased, activated, TILE)

    def launch_b2(a, b, bias, y):
        gemm_relu_b2.launch(a, b, bias, y, TILE)

    def launch_b3(a, b, bias, y):
        launch_composed(b3_kernel, a, b, bias, y)

    workspace = {
        "B0": eager.workspace_bytes(),
        "B1": int(3 * m * n * 4),
        "B2": 0,
        "B3": 0,
    }
    return {"B0": launch_b0, "B1": launch_b1, "B2": launch_b2, "B3": launch_b3}, workspace


def errors(actual: torch.Tensor, expected: torch.Tensor, rel_floor: float) -> tuple[float, float]:
    abs_err = (actual.float() - expected.float()).abs()
    rel = abs_err / torch.clamp(expected.float().abs(), min=rel_floor)
    return float(abs_err.max()), float(rel.max())


def passes(actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> bool:
    limit = atol + rtol * expected.float().abs()
    return bool(torch.all((actual.float() - expected.float()).abs() <= limit))


def check_all(launches, case, config) -> list[dict[str, Any]]:
    m, n, k = case["M"], case["N"], case["K"]
    per_group = {
        group: {"correctness_ok": True, "max_abs_error": 0.0, "max_rel_error": 0.0, "cases": [], "verification_time_s": 0.0}
        for group in GROUPS
    }
    for index, kind in enumerate(KINDS):
        a_cpu, b_cpu, bias_cpu = make_inputs(kind, m, n, k, config["seed"] + index)
        expected = reference(a_cpu, b_cpu, bias_cpu, "relu")
        a, b, bias = a_cpu.npu(), b_cpu.npu(), bias_cpu.npu()
        for group in GROUPS:
            y = torch.empty(m, n, dtype=torch.float16, device="npu")
            started = time.perf_counter()
            launches[group](a, b, bias, y)
            torch.npu.synchronize()
            per_group[group]["verification_time_s"] += time.perf_counter() - started
            actual = y.cpu()
            max_abs, max_rel = errors(actual, expected, config["rel_floor"])
            ok = passes(actual, expected, config["atol"], config["rtol"])
            per_group[group]["correctness_ok"] = per_group[group]["correctness_ok"] and ok
            per_group[group]["max_abs_error"] = max(per_group[group]["max_abs_error"], max_abs)
            per_group[group]["max_rel_error"] = max(per_group[group]["max_rel_error"], max_rel)
            per_group[group]["cases"].append({"kind": kind, "passed": ok, "max_abs_error": max_abs, "max_rel_error": max_rel})
    rows = []
    for group in GROUPS:
        item = per_group[group]
        rows.append({
            "experiment_id": config["experiment_id"],
            "task_id": "gemm_bias_relu",
            "case_id": case["case_id"],
            "shape": [m, n, k],
            "split": case["split"],
            "group": group,
            "correctness_ok": item["correctness_ok"],
            "correctness_case_count": len(KINDS),
            "max_abs_error": item["max_abs_error"],
            "max_rel_error": item["max_rel_error"],
            "cases": item["cases"],
            "verification_time_s": item["verification_time_s"],
            "error_type": None if item["correctness_ok"] else "correctness",
            "launch_count": {"B0": None, "B1": 4, "B2": 1, "B3": 1}[group],
            "workspace_bytes": launches["workspace"][group],
            "device_latency_us": None,
            "device_latency_samples_us": None,
            "host_latency_us": None,
            "profile_path": None,
        })
    return rows


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def file_artifact(group: str, path: Path) -> dict[str, Any]:
    text = path.read_text()
    return {
        "group": group,
        "code_path": str(path),
        "code_hash": stable_hash(text),
        "plan_hash": None,
        "compile_options": {**TILE, "backend": "triton-ascend", "linkage": "handwritten"},
    }


def write_summary(path: Path, rows: list[dict[str, Any]], replacements: list[dict[str, Any]], silu: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    lines = [
        "# L1 GEMM + bias + ReLU",
        "",
        "One frozen GEMM tile, source-composed epilogue, whole-kernel compile. This is not an object-link result.",
        "",
        "B0 is PyTorch eager FP32 matmul, bias and ReLU. B1 stores the FP32 accumulator, then runs bias, ReLU and cast as three row-wise launches. A standalone 128x128 FP32 ReLU overflowed UB, so those launches use 1024-wide chunks. B2 is the fused kernel. B3 calls the stage functions inside one kernel.",
        "",
        "| case | shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"], {})[row["group"]] = row
    for case_id, groups in by_case.items():
        def us(group: str) -> str:
            value = groups[group]["device_latency_us"]
            return "—" if value is None else f"{value:.2f}"

        b1 = groups["B1"]["device_latency_us"]
        b2 = groups["B2"]["device_latency_us"]
        b3 = groups["B3"]["device_latency_us"]
        fusion = "—" if not b1 or not b3 else f"{b1 / b3:.3f}"
        overhead = "—" if not b2 or b3 is None else f"{b3 / b2 - 1:.4f}"
        correct = "pass" if all(groups[g]["correctness_ok"] for g in GROUPS) else "fail"
        b2_samples = groups["B2"]["device_latency_samples_us"] or []
        b3_samples = groups["B3"]["device_latency_samples_us"] or []
        if b2_samples and b3_samples:
            overlap = not (max(b3_samples) < min(b2_samples) or max(b2_samples) < min(b3_samples))
            spread = "batch ranges overlap" if overlap else "batch ranges separate"
        else:
            spread = "—"
        shape = groups["B3"]["shape"]
        lines.append(
            f"| {case_id} | {shape[0]}x{shape[1]}x{shape[2]} | {groups['B3']['split']} | {us('B0')} | {us('B1')} | {us('B2')} | {us('B3')} | {fusion} | {overhead} | {correct} | {spread} |"
        )
    lines.extend(["", "## Same-semantic stage swap", ""])
    for item in replacements:
        lines.append(
            f"- {item['replaced_role']}: `{item['from_stage']}` -> `{item['to_stage']}`, "
            f"other hashes unchanged={item['other_hashes_unchanged']}, correct={item['correctness_ok']}"
        )
    lines.extend(["", "## SiLU epilogue smoke", "", silu.get("summary", ""), ""])
    lines.extend(["## Contract negatives", ""])
    for check in checks:
        lines.append(f"- {check['name']}: {'pass' if check['passed'] else 'fail'}")
    lines.append("")
    path.write_text("\n".join(lines))


def run_replacements(config, spec, caps, generated: Path) -> list[dict[str, Any]]:
    default_ids = list(DEFAULT_STAGE_IDS)
    default_hashes = {sid: stable_hash(REGISTRY[sid].source) for sid in default_ids}
    swaps = [("relu", "relu_where", "activation"), ("bias", "bias_commuted", "bias")]
    reports = []
    for src, dst, role in swaps:
        stages = [dst if sid == src else sid for sid in default_ids]
        artifact = compose(base_plan(stages), generated / f"gemm_b3_{dst}.py", spec, caps)
        kernel = load_composed(Path(artifact.code_path))
        unchanged = all(artifact.stage_hashes[sid] == default_hashes[sid] for sid in default_ids if sid != src)
        unchanged = unchanged and artifact.stage_hashes[dst] != default_hashes[src]
        ok = True
        cases = []
        for case in config["replacement_shapes"]:
            m, n, k = case["M"], case["N"], case["K"]
            a, b, bias = make_inputs("random", m, n, k, config["seed"])
            expected = reference(a, b, bias, "relu")
            y = torch.empty(m, n, dtype=torch.float16, device="npu")
            launch_composed(kernel, a.npu(), b.npu(), bias.npu(), y)
            torch.npu.synchronize()
            max_abs, max_rel = errors(y.cpu(), expected, config["rel_floor"])
            passed = passes(y.cpu(), expected, config["atol"], config["rtol"])
            ok = ok and passed
            cases.append({"case_id": case["case_id"], "passed": passed, "max_abs_error": max_abs, "max_rel_error": max_rel})
            print(f"replacement {dst} {case['case_id']} ok={passed} max_abs={max_abs}", flush=True)
        reports.append({
            "replaced_role": role,
            "from_stage": src,
            "to_stage": dst,
            "other_hashes_unchanged": unchanged,
            "correctness_ok": ok,
            "cases": cases,
            "artifact": artifact.to_dict(),
        })
    return reports


def run_silu(config, spec, caps, generated: Path) -> dict[str, Any]:
    stages = ["gemm_dot", "bias", "silu", "cast_store"]
    try:
        artifact = compose(base_plan(stages), generated / "gemm_b3_silu.py", spec, caps)
        kernel = load_composed(Path(artifact.code_path))
    except Exception as exc:
        return {"ok": False, "summary": f"SiLU composition failed: {type(exc).__name__}: {exc}"}
    rows = []
    ok = True
    for case in config["silu_shapes"]:
        m, n, k = case["M"], case["N"], case["K"]
        a, b, bias = make_inputs("random", m, n, k, config["seed"])
        expected = reference(a, b, bias, "silu")
        y = torch.empty(m, n, dtype=torch.float16, device="npu")
        launch_composed(kernel, a.npu(), b.npu(), bias.npu(), y)
        torch.npu.synchronize()
        max_abs, max_rel = errors(y.cpu(), expected, config["rel_floor"])
        passed = passes(y.cpu(), expected, config["atol"], config["rtol"])
        ok = ok and passed
        rows.append({"case_id": case["case_id"], "passed": passed, "max_abs_error": max_abs, "max_rel_error": max_rel})
        print(f"silu {case['case_id']} ok={passed} max_abs={max_abs}", flush=True)
    return {
        "ok": ok,
        "cases": rows,
        "artifact": artifact.to_dict(),
        "summary": f"Same GEMM and bias stages, activation replaced by SiLU, correct={ok} on {len(rows)} shapes.",
    }


def main() -> None:
    if not torch.npu.is_available() or torch.npu.device_count() < 1:
        raise SystemExit("No visible NPU. Export ASCEND_RT_VISIBLE_DEVICES, for example 0.")
    config = json.loads((ROOT / "configs" / "l1_gemm_relu.json").read_text())
    results = ROOT / "results"
    generated = results / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    env = collect_env()
    (results / "env_gemm.json").write_text(json.dumps(env, indent=2))
    caps = device_caps()
    spec = target_spec("relu")
    print("contract checks", flush=True)
    checks = contract_checks(spec, caps)
    artifact = compose(base_plan(), generated / "gemm_relu_b3.py", spec, caps)
    b3_kernel = load_composed(Path(artifact.code_path))
    shapes = [{**case, "split": "main"} for case in config["main_shapes"]]
    shapes += [{**case, "split": "holdout"} for case in config["holdout_shapes"]]
    rows: list[dict[str, Any]] = []
    b0_graph_note = None
    for case in shapes:
        print(f"correctness {case['split']} {case['case_id']}", flush=True)
        launches, workspace = make_launches(b3_kernel, case["M"], case["N"], case["K"])
        launches["workspace"] = workspace
        case_rows = check_all(launches, case, config)
        for row in case_rows:
            print(f"  {row['group']} ok={row['correctness_ok']} max_abs={row['max_abs_error']}", flush=True)
        rows.extend(case_rows)
        print(f"timing {case['case_id']}", flush=True)
        a, b, bias = make_inputs("random", case["M"], case["N"], case["K"], config["seed"])
        a, b, bias = a.npu(), b.npu(), bias.npu()
        outputs = {group: torch.empty(case["M"], case["N"], dtype=torch.float16, device="npu") for group in GROUPS}
        bound = {group: (lambda group=group: launches[group](a, b, bias, outputs[group])) for group in GROUPS}
        try:
            device = measure_device_graph(bound, GROUPS, config["warmup"], config["graph_captures"], config["batches"])
        except Exception as exc:
            b0_graph_note = f"{type(exc).__name__}: {exc}"
            print(f"  B0 graph failed, timing B1-B3 only: {b0_graph_note}", flush=True)
            device = measure_device_graph(
                {name: bound[name] for name in ("B1", "B2", "B3")},
                ("B1", "B2", "B3"),
                config["warmup"],
                config["graph_captures"],
                config["batches"],
            )
            device["B0"] = None
        host = measure_host_eager(bound, GROUPS, config["host_iters"], config["host_batches"])
        b3_us = None if device["B3"] is None else median(device["B3"])
        print(f"  B3 {b3_us}", flush=True)
        for row in case_rows:
            group = row["group"]
            samples = device[group]
            row["device_latency_us"] = None if samples is None else median(samples)
            row["device_latency_samples_us"] = samples
            row["host_latency_us"] = median(host[group])

    replacements = run_replacements(config, spec, caps, generated)
    silu = run_silu(config, spec, caps, generated)
    payload = {
        "config": config,
        "device_caps": caps,
        "contract_checks": checks,
        "artifacts": {
            "B1": file_artifact("B1", ROOT / "kernels" / "gemm_relu_b1.py"),
            "B2": file_artifact("B2", ROOT / "kernels" / "gemm_relu_b2.py"),
            "B3": artifact.to_dict(),
        },
        "rows": rows,
        "replacements": replacements,
        "silu": silu,
        "notes": {
            "linkage": "L1 source composition. B2 and B3 share the 128x128x64 tile. B1's vector stages use 1024-wide row chunks because a standalone 128x128 FP32 tile overflowed UB.",
            "b0_graph": b0_graph_note,
            "profile": "No profiler capture. Device time is NPU graph replay.",
            "holdout": "Holdout shapes were not used to choose the tile or the tolerance.",
        },
    }
    (results / "l1_gemm_relu.json").write_text(json.dumps(payload, indent=2))
    write_summary(results / "l1_gemm_relu_summary.md", rows, replacements, silu, checks)
    failed = [row for row in rows if not row["correctness_ok"]]
    failed += [item for item in replacements if not item["correctness_ok"] or not item["other_hashes_unchanged"]]
    if not silu.get("ok", False):
        failed.append(silu)
    print(f"wrote {results / 'l1_gemm_relu_summary.md'}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} correctness or replacement checks failed")


if __name__ == "__main__":
    main()
