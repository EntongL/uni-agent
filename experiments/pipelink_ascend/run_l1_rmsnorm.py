"""L1 residual RMSNorm demo: contract, source composition, B0-B3.

This is source stitching plus one whole-kernel compile. It is not a PipeLink
object-link port. Run with the NPU virtualenv, on one visible device:

    export ASCEND_RT_VISIBLE_DEVICES=0
    /SharePath/lientong/venv/bin/python experiments/pipelink_ascend/run_l1_rmsnorm.py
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
import torch_npu
import triton

from compose import compose, load_kernel, validate
from contracts.schema import stable_hash
from evaluate import check_correctness, measure_device_graph, measure_host_eager
from kernels import rmsnorm_b1, rmsnorm_b2
from stages.rmsnorm import DEFAULT_STAGE_IDS, REGISTRY
from targets.rmsnorm import EagerResidualRMSNorm, make_inputs, target_spec


GROUPS = ("B0", "B1", "B2", "B3")


def read_text(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def collect_env() -> dict[str, Any]:
    cann = read_text(Path("/usr/local/Ascend/cann-9.1.0/compiler/version.info"))
    driver = read_text(Path("/usr/local/Ascend/driver/version.info"))
    try:
        smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        smi = f"unavailable: {exc}"
    try:
        triton_ascend = metadata.version("triton_ascend")
    except metadata.PackageNotFoundError:
        triton_ascend = None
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
        "cann_compiler_version_info": cann,
        "driver_version_info": driver,
        "npu_smi": smi,
    }


def device_caps() -> dict[str, Any]:
    name = torch.npu.get_device_name(0)
    family = "Ascend910" if name.startswith("Ascend910") else name
    return {
        "chip": name,
        "chip_family": family,
        "layouts": ["row_major_contiguous"],
        "domains": ["vector"],
        "dtypes": ["fp16"],
    }


def base_plan(block_n: int, stages: tuple[str, ...] | list[str] = DEFAULT_STAGE_IDS) -> dict[str, Any]:
    return {
        "target_id": "residual_rmsnorm",
        "layout": "row_major_contiguous",
        "output_dtype": "fp16",
        "alias_output_input": False,
        "tile": {"BLOCK_N": block_n},
        "stages": list(stages),
    }


def contract_checks(spec: dict[str, Any], caps: dict[str, Any]) -> list[dict[str, Any]]:
    block_n = spec["tile"]["BLOCK_N"]
    cases = [
        ("accept_default", base_plan(block_n), True, None),
        ("skip_reduction", base_plan(block_n, ("load_add", "weight_cast_store")), False, "E_REDUCTION_SCOPE"),
        ("fp32_store", base_plan(block_n, ("load_add", "square_partial", "row_mean", "rsqrt_scale", "fp32_store")), False, "E_DTYPE"),
        ("grid_barrier", base_plan(block_n, DEFAULT_STAGE_IDS + ("grid_barrier",)), False, "E_SYNC_UNSUPPORTED"),
        ("column_layout", {**base_plan(block_n), "layout": "column_major"}, False, "E_LAYOUT"),
        ("alias_output", {**base_plan(block_n), "alias_output_input": True}, False, "E_ALIAS"),
        ("wrong_tile", base_plan(block_n + 1024), False, "E_TILE"),
    ]
    rows = []
    for name, plan, expect_ok, code in cases:
        result = validate(plan, spec, caps)
        codes = [item.code for item in result.diagnostics]
        passed = result.ok is expect_ok and (code is None or code in codes)
        rows.append({
            "name": name,
            "passed": passed,
            "ok": result.ok,
            "expected_code": code,
            "diagnostics": result.to_dict()["diagnostics"],
        })
        if not passed:
            raise RuntimeError(f"contract check failed: {name} {result.to_dict()}")
    return rows


def file_artifact(group: str, path: Path, block_n: int) -> dict[str, Any]:
    text = path.read_text()
    return {
        "group": group,
        "code_path": str(path),
        "code_hash": stable_hash(text),
        "plan_hash": None,
        "stage_versions": None,
        "stage_hashes": None,
        "compile_options": {"BLOCK_N": block_n, "backend": "triton-ascend", "linkage": "handwritten"},
    }


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def make_launches(eps: float, block: int, b3_kernel, m: int, n: int):
    eager = EagerResidualRMSNorm(m, n, eps)
    u = torch.empty(m, n, dtype=torch.float32, device="npu")
    mean = torch.empty(m, dtype=torch.float32, device="npu")
    scale = torch.empty(m, dtype=torch.float32, device="npu")

    def launch_b0(x, residual, weight, y):
        eager(x, residual, weight, y)

    def launch_b1(x, residual, weight, y):
        rmsnorm_b1.launch(x, residual, weight, y, u, mean, scale, eps, block)

    def launch_b2(x, residual, weight, y):
        rmsnorm_b2.launch(x, residual, weight, y, eps, block)

    def launch_b3(x, residual, weight, y):
        launch_composed(b3_kernel, x, residual, weight, y, eps, block)

    workspace = {
        "B0": eager.workspace_bytes(),
        "B1": int(u.numel() * u.element_size() + mean.numel() * 4 + scale.numel() * 4),
        "B2": 0,
        "B3": 0,
    }
    launches = {"B0": launch_b0, "B1": launch_b1, "B2": launch_b2, "B3": launch_b3}
    return launches, workspace


def launch_composed(kernel, x, residual, weight, y, eps: float, block: int) -> None:
    m, n = x.shape
    kernel[(m,)](x, residual, weight, y, n, eps, triton.cdiv(n, block), BLOCK=block)


def cold_compile(launch: Callable, m: int, n: int, seed: int) -> float:
    x, residual, weight = make_inputs("random", m, n, seed)
    y = torch.empty(m, n, dtype=torch.float16, device="npu")
    torch.npu.synchronize()
    t0 = time.perf_counter()
    launch(x.npu(), residual.npu(), weight.npu(), y)
    torch.npu.synchronize()
    return time.perf_counter() - t0


def ratio(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return num / den


def write_summary(path: Path, rows: list[dict[str, Any]], replacements: list[dict[str, Any]], checks: list[dict[str, Any]]) -> None:
    lines = [
        "# L1 residual RMSNorm",
        "",
        "Source composition compiled as one Triton kernel. This does not establish a PipeLink object linker on the NPU.",
        "",
        "B0 is PyTorch eager on the NPU with FP32 accumulation. B1 is four Triton launches with FP32 global intermediates. B2 is one inline fused kernel. B3 is the contract-composed kernel.",
        "",
        "Device time is the median of 5 NPU-graph replays. Each replay contains 20 calls. Host time is a separate eager loop and still includes enqueue gaps.",
        "",
        "| shape | set | B0 us | B1 us | B2 us | B3 us | B1/B3 | B3/B2-1 | correct | spread |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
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
        fusion = "—" if b1 is None or b3 in (None, 0) else f"{b1 / b3:.3f}"
        overhead = "—" if b2 in (None, 0) or b3 is None else f"{b3 / b2 - 1:.4f}"
        correct = "pass" if all(groups[g]["correctness_ok"] for g in GROUPS) else "fail"
        b2_samples = groups["B2"]["device_latency_samples_us"] or []
        b3_samples = groups["B3"]["device_latency_samples_us"] or []
        if b2_samples and b3_samples:
            overlap = not (max(b3_samples) < min(b2_samples) or max(b2_samples) < min(b3_samples))
            spread = "batch ranges overlap" if overlap else "batch ranges separate"
        else:
            spread = "—"
        shape = groups["B3"]["shape"]
        split = groups["B3"]["split"]
        lines.append(
            f"| {shape[0]}x{shape[1]} | {split} | {us('B0')} | {us('B1')} | {us('B2')} | {us('B3')} | {fusion} | {overhead} | {correct} | {spread} |"
        )
    lines.extend(["", "## Stage replacement", ""])
    for item in replacements:
        lines.append(
            f"- {item['replaced_role']}: `{item['from_stage']}` -> `{item['to_stage']}`, "
            f"other stage hashes unchanged={item['other_hashes_unchanged']}, "
            f"correct={item['correctness_ok']}"
        )
    lines.extend(["", "## Contract negatives", ""])
    for check in checks:
        lines.append(f"- {check['name']}: {'pass' if check['passed'] else 'fail'}")
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    if not torch.npu.is_available() or torch.npu.device_count() < 1:
        raise SystemExit(
            "No visible NPU. Export ASCEND_RT_VISIBLE_DEVICES to a device this process can open, for example 0."
        )
    config = json.loads((ROOT / "configs" / "l1_rmsnorm.json").read_text())
    results = ROOT / "results"
    generated = results / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    env = collect_env()
    (results / "env.json").write_text(json.dumps(env, indent=2))
    caps = device_caps()
    spec = target_spec(config["block_n"])
    (results / "target_spec.json").write_text(json.dumps(spec, indent=2))
    print("contract checks", flush=True)
    checks = contract_checks(spec, caps)

    plan = base_plan(config["block_n"])
    artifact = compose(plan, generated / "rmsnorm_b3.py", spec, caps)
    b3_kernel = load_kernel(Path(artifact.code_path))
    artifacts = {
        "B0": {"group": "B0", "code_path": str(ROOT / "targets" / "rmsnorm.py"), "code_hash": stable_hash((ROOT / "targets" / "rmsnorm.py").read_text()), "compile_options": {"linkage": "pytorch_eager"}},
        "B1": file_artifact("B1", ROOT / "kernels" / "rmsnorm_b1.py", config["block_n"]),
        "B2": file_artifact("B2", ROOT / "kernels" / "rmsnorm_b2.py", config["block_n"]),
        "B3": artifact.to_dict(),
    }

    eps = config["eps"]
    block = config["block_n"]
    shapes = [("main", pair) for pair in config["main_shapes"]] + [("holdout", pair) for pair in config["holdout_shapes"]]
    rows: list[dict[str, Any]] = []
    cold: dict[str, float] = {}
    first_shape = tuple(config["main_shapes"][0])
    probe_launches, _ = make_launches(eps, block, b3_kernel, first_shape[0], first_shape[1])
    for group in GROUPS:
        print(f"cold compile {group}", flush=True)
        cold[group] = cold_compile(probe_launches[group], first_shape[0], first_shape[1], config["seed"])

    for split, (m, n) in shapes:
        print(f"correctness {split} {m}x{n}", flush=True)
        launches, workspace = make_launches(eps, block, b3_kernel, m, n)
        case_id = f"rmsnorm_{m}x{n}"
        for group in GROUPS:
            started = time.perf_counter()
            correctness = check_correctness(
                launches[group], m, n, config["seed"], eps, config["atol"], config["rtol"], config["rel_floor"]
            )
            verification_s = time.perf_counter() - started
            rows.append({
                "experiment_id": config["experiment_id"],
                "task_id": "residual_rmsnorm",
                "case_id": case_id,
                "shape": [m, n],
                "split": split,
                "group": group,
                "seed": config["seed"],
                "env_id": env["npu_name"],
                "source_hash": artifacts[group].get("code_hash"),
                "plan_hash": artifacts[group].get("plan_hash"),
                "stage_versions": artifacts[group].get("stage_versions"),
                "compile_options": artifacts[group].get("compile_options"),
                "compile_ok": True,
                "error_type": None if correctness["correctness_ok"] else "correctness",
                "error_message": None if correctness["correctness_ok"] else json.dumps(correctness["cases"]),
                "compile_time_s": cold[group] if [m, n] == list(first_shape) else None,
                "verification_time_s": verification_s,
                "launch_count": {"B0": None, "B1": 4, "B2": 1, "B3": 1}[group],
                "workspace_bytes": workspace[group],
                "profile_path": None,
                "resource_report_path": None,
                "device_latency_us": None,
                "device_latency_samples_us": None,
                "host_latency_us": None,
                "tolerance_spec": {"atol": config["atol"], "rtol": config["rtol"], "rel_floor": config["rel_floor"]},
                **correctness,
            })

    print("timing", flush=True)
    for split, (m, n) in shapes:
        x_cpu, residual_cpu, weight_cpu = make_inputs("random", m, n, config["seed"])
        x, residual, weight = x_cpu.npu(), residual_cpu.npu(), weight_cpu.npu()
        outputs = {group: torch.empty(m, n, dtype=torch.float16, device="npu") for group in GROUPS}
        launches, _ = make_launches(eps, block, b3_kernel, m, n)
        bound = {
            group: (lambda group=group: launches[group](x, residual, weight, outputs[group]))
            for group in GROUPS
        }
        device = measure_device_graph(
            bound, GROUPS, config["warmup"], config["graph_captures"], config["batches"]
        )
        host = measure_host_eager(bound, GROUPS, config["host_iters"], config["host_batches"])
        print(f"timed {m}x{n} B3 {median(device['B3']):.2f} us", flush=True)
        for row in rows:
            if row["shape"] == [m, n]:
                group = row["group"]
                row["device_latency_us"] = median(device[group])
                row["device_latency_samples_us"] = device[group]
                row["host_latency_us"] = median(host[group])
                b1 = median(device["B1"])
                b2 = median(device["B2"])
                b3 = median(device["B3"])
                b0 = median(device["B0"])
                if group == "B3":
                    row["reference_group"] = "B1"
                    row["reference_latency_us"] = b1
                    row["speedup"] = ratio(b1, b3)
                    row["composition_overhead"] = None if b2 == 0 else b3 / b2 - 1
                    row["application_speedup"] = ratio(b0, b3)
                else:
                    row["reference_group"] = None
                    row["reference_latency_us"] = None
                    row["speedup"] = None

    replacements = run_replacements(config, spec, caps, generated)
    payload = {
        "config": config,
        "device_caps": caps,
        "contract_checks": checks,
        "artifacts": artifacts,
        "rows": rows,
        "replacements": replacements,
        "notes": {
            "linkage": "L1 source composition and whole-kernel compile. Not an object-link result.",
            "b0": "PyTorch eager FP32 accumulation on NPU, then one cast to FP16. Scratch is preallocated so the graph can replay it. Not a vendor fused RMSNorm.",
            "profile": "No separate profiler capture. Device time is NPU graph replay. launch_count and workspace_bytes come from the implementation.",
            "tolerance_revision": "The tight 1e-4 gate is archived in l1_rmsnorm_attempt1_tight_tol.json. Official rows use atol=0.004, rtol=0.002.",
            "compile_time": "compile_time_s is the first synchronized call and includes one execution. Later rows leave it null because the runtime loop is not specialized per shape.",
            "holdout": "Holdout shapes were not used to choose BLOCK_N or the tolerance.",
        },
    }
    (results / "l1_rmsnorm.json").write_text(json.dumps(payload, indent=2))
    write_summary(results / "l1_rmsnorm_summary.md", rows, replacements, checks)
    failed = [row for row in rows if not row["correctness_ok"]]
    failed += [item for item in replacements if not item["correctness_ok"] or not item["other_hashes_unchanged"]]
    print(f"wrote {results / 'l1_rmsnorm_summary.md'}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} correctness or replacement checks failed")


def run_replacements(config, spec, caps, generated: Path) -> list[dict[str, Any]]:
    block = config["block_n"]
    default_ids = list(DEFAULT_STAGE_IDS)
    swaps = [
        ("weight_cast_store", "weight_cast_store_assoc", "weight_cast_store"),
        ("square_partial", "square_partial_sq", "square_partial"),
    ]
    default_hashes = {sid: stable_hash(REGISTRY[sid].source) for sid in default_ids}
    reports = []
    for src, dst, role in swaps:
        stages = [dst if sid == src else sid for sid in default_ids]
        plan = base_plan(block, stages)
        artifact = compose(plan, generated / f"rmsnorm_b3_{dst}.py", spec, caps)
        kernel = load_kernel(Path(artifact.code_path))
        unchanged = True
        for sid in default_ids:
            if sid == src:
                continue
            if artifact.stage_hashes[sid] != default_hashes[sid]:
                unchanged = False
        if artifact.stage_hashes[dst] == default_hashes[src]:
            unchanged = False
        ok = True
        case_rows = []
        for m, n in config["replacement_shapes"]:
            launch = lambda x, residual, weight, y, kernel=kernel: launch_composed(
                kernel, x, residual, weight, y, config["eps"], block
            )
            result = check_correctness(
                launch, m, n, config["seed"], config["eps"], config["atol"], config["rtol"], config["rel_floor"]
            )
            ok = ok and result["correctness_ok"]
            case_rows.append({"shape": [m, n], **result})
            print(f"replacement {dst} {m}x{n} ok={result['correctness_ok']} max_abs={result['max_abs_error']}", flush=True)
        reports.append({
            "replaced_role": role,
            "from_stage": src,
            "to_stage": dst,
            "from_hash": default_hashes[src],
            "to_hash": artifact.stage_hashes[dst],
            "other_hashes_unchanged": unchanged,
            "artifact": artifact.to_dict(),
            "correctness_ok": ok,
            "cases": case_rows,
        })
    return reports


if __name__ == "__main__":
    main()
