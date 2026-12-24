"""cudaLLM source feasibility check for v5 Q3 item 0.

Read-only on production runs. CPU execution of trusted reference code is
allowed. Candidate kernels are not executed.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.edit_credit.io_util import sha256_file, utc_now, write_json, write_jsonl
from experiments.edit_credit.reconstruct_versions import USABLE_27, family_of

EDIT = Path(__file__).resolve().parent
TRAIN_PARQUET = Path(
    "/mnt/model/linkst/ascend-rl/uni-agent/var/datasets/"
    "benchmark-cudaLLM-full-split-20261124/train.parquet"
)
POOLS = REPO / "experiments/w0_ledger/pools.csv"
FORMAL = Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs/qwen38-27b-cudallm-formal-h2")
SEED = 20261224
OBSERVATION = {
    "level3/5_BMM_InstanceNorm_Sum_ResidualAdd_Multiply.py",
    "level1/3_LeakyReLU.py",
    "level1/19_Sum_reduction_over_a_dimension.py",
}
EVAL_POOLS = {"unseen_test", "holdout_family", "final_confirm"}
RAND_RE = re.compile(r"torch\.(?:rand|randn|randint|zeros|ones|empty)\(([^)]*)\)")


def wilson_interval(success: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = success / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


def load_eval_names() -> dict[str, set[str]]:
    names = {pool: set() for pool in EVAL_POOLS}
    with POOLS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pool = row.get("pool")
            if pool in names:
                names[pool].add(row.get("op") or "")
    return names


def normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def overlap_report(op_name: str, eval_names: dict[str, set[str]]) -> dict:
    target = normalize_name(op_name)
    exact = []
    near = []
    for pool, names in eval_names.items():
        for name in names:
            other = normalize_name(name)
            if not other:
                continue
            if other == target:
                exact.append({"pool": pool, "name": name})
            elif other in target or target in other:
                near.append({"pool": pool, "name": name})
    usable_hit = []
    for op_id in sorted(USABLE_27 | OBSERVATION):
        stem = Path(op_id).stem
        other = normalize_name(stem.split("_", 1)[-1] if "_" in stem else stem)
        if other and (other == target or other in target or target in other):
            usable_hit.append(op_id)
    return {"exact_eval": exact, "near_eval": near, "usable_or_observation": usable_hit}


def analyze_source(source: str) -> dict:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"parse_ok": False, "error": str(exc), "parameterizable": False}
    assigns = {}
    get_inputs = None
    get_init = None
    model_init = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                assigns[node.targets[0].id] = node.value.value
        if isinstance(node, ast.FunctionDef) and node.name == "get_inputs":
            get_inputs = node
        if isinstance(node, ast.FunctionDef) and node.name == "get_init_inputs":
            get_init = node
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    model_init = item
    shape_names = set()
    literal_shapes = 0
    linked = False
    if get_inputs is not None:
        for node in ast.walk(get_inputs):
            if isinstance(node, ast.Name) and node.id in assigns:
                shape_names.add(node.id)
            if isinstance(node, ast.Call):
                args = []
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                        args.append(arg.value)
                    elif isinstance(arg, ast.Name):
                        args.append(arg.id)
                if len(args) >= 2 and len(set(args)) < len(args):
                    linked = True
                if args and all(isinstance(item, int) for item in args):
                    literal_shapes += 1
    init_depends = False
    if get_init is not None:
        for node in ast.walk(get_init):
            if isinstance(node, ast.Name) and node.id in assigns:
                init_depends = True
    if model_init is not None:
        for node in ast.walk(model_init):
            if isinstance(node, ast.Name) and node.id in assigns:
                init_depends = True
    parameterizable = bool(shape_names) or literal_shapes > 0
    return {
        "parse_ok": True,
        "constants": assigns,
        "shape_names": sorted(shape_names),
        "literal_shape_calls": literal_shapes,
        "linked_dims": linked,
        "init_depends_on_shape": init_depends,
        "parameterizable": parameterizable,
        "has_get_inputs": get_inputs is not None,
        "has_model": "class Model" in source,
    }


def exec_reference(source: str, shapes: list[list[int]] | None = None) -> dict:
    ns: dict = {}
    try:
        exec(compile(source, "<cudallm_ref>", "exec"), ns, ns)  # noqa: S102
        import torch

        model = ns["Model"](*ns.get("get_init_inputs", lambda: [])())
        model.eval()
        inputs = ns["get_inputs"]()
        with torch.no_grad():
            output = model(*inputs)
        finite = True
        if torch.is_tensor(output) and output.is_floating_point():
            finite = bool(torch.isfinite(output).all().item())
        return {
            "ok": finite,
            "output_shape": list(output.shape) if torch.is_tensor(output) else None,
            "output_dtype": str(output.dtype) if torch.is_tensor(output) else type(output).__name__,
            "finite": finite,
            "device": "cpu",
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "device": "cpu"}


def scaled_source(source: str, analysis: dict) -> str | None:
    constants = analysis.get("constants") or {}
    names = analysis.get("shape_names") or []
    if not names:
        return None
    rewritten = source
    for name in names:
        value = constants.get(name)
        if not isinstance(value, int) or value <= 1:
            continue
        rewritten = re.sub(rf"\b{name}\s*=\s*{value}\b", f"{name} = {max(1, value // 2)}", rewritten, count=1)
    return rewritten if rewritten != source else None


def production_eval(op_name: str, level: str) -> dict:
    prefix = f"cudallm_{level}_{op_name}-"
    episodes = []
    if FORMAL.exists():
        episodes = [path for path in (FORMAL / "episodes").iterdir() if path.name.startswith(prefix)]
    n = 0
    ok = 0
    facility = 0
    missing = 0
    for episode in episodes:
        result = episode / "final-eval/result.json"
        if not result.exists():
            missing += 1
            continue
        n += 1
        try:
            payload = json.loads(result.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            facility += 1
            continue
        status = str(payload.get("status") or "")
        error = str(payload.get("error_code") or "")
        if payload.get("compiled") is True or payload.get("correctness") in {True, False}:
            ok += 1
        if "FACILITY" in error.upper() or status.lower() in {"error", "failed"} and payload.get("compiled") is None:
            facility += 1
    return {
        "n_episodes": len(episodes),
        "n_with_result": n,
        "n_evaluated": ok,
        "n_missing_result": missing,
        "n_facility_like": facility,
    }


def stratified_sample(rows: list[dict], seed: int = SEED, n: int = 30) -> list[dict]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        extra = row.get("extra_info") or {}
        instance = extra.get("instance_id") or ""
        parts = instance.split("/")
        level = parts[1] if len(parts) >= 3 else "unknown"
        name = parts[-1] if parts else instance
        family = family_of(name)
        buckets[(level, family)].append(row)
    for key in buckets:
        buckets[key] = sorted(buckets[key], key=lambda item: (item.get("extra_info") or {}).get("instance_id") or "")
        rng.shuffle(buckets[key])
    chosen = []
    keys = sorted(buckets)
    while len(chosen) < n and any(buckets[key] for key in keys):
        for key in keys:
            if len(chosen) >= n:
                break
            if buckets[key]:
                chosen.append(buckets[key].pop())
    return chosen


def run(out_dir: Path) -> dict:
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(TRAIN_PARQUET)
    rows = table.to_pylist()
    sample = stratified_sample(rows, SEED, 30)
    frozen = []
    for row in sample:
        extra = row.get("extra_info") or {}
        frozen.append(
            {
                "instance_id": extra.get("instance_id"),
                "level": extra.get("kernelbench_level") or extra.get("level"),
                "op_name": extra.get("op_name"),
                "data_source": row.get("data_source"),
            }
        )
    write_json(out_dir / "sample_frozen.json", {"seed": SEED, "n": len(frozen), "rows": frozen, "frozen_before_check": True})

    eval_names = load_eval_names()
    license_fields = {
        "data_source_values": sorted({row.get("data_source") for row in rows}),
        "columns": table.column_names,
        "license_field_present": any("licen" in name.lower() for name in table.column_names),
        "parquet_sha256": sha256_file(TRAIN_PARQUET),
        "n_rows": table.num_rows,
    }
    results = []
    for item, row in zip(frozen, sample, strict=True):
        extra = row.get("extra_info") or {}
        meta = ((extra.get("tools_kwargs") or {}).get("task") or {}).get("metadata") or {}
        source = meta.get("operator_src") or ""
        instance = extra.get("instance_id") or ""
        parts = instance.split("/")
        level = parts[1] if len(parts) >= 3 else str(item.get("level") or "unknown")
        op_name = parts[-1] if parts else str(item.get("op_name") or "")
        analysis = analyze_source(source)
        cpu_base = exec_reference(source) if source else {"ok": False, "error": "missing_operator_src"}
        scaled = scaled_source(source, analysis) if source else None
        cpu_scaled = exec_reference(scaled) if scaled else {"ok": False, "error": "no_scaled_shape"}
        overlap = overlap_report(op_name, eval_names)
        prod = production_eval(op_name, level)
        results.append(
            {
                "instance_id": instance,
                "level": level,
                "op_name": op_name,
                "family": family_of(op_name),
                "overlap": overlap,
                "parameterization": analysis,
                "cpu_reference_base": cpu_base,
                "cpu_reference_scaled": cpu_scaled,
                "production_eval": prod,
                "model_already_trained_on_cudallm": True,
                "license": license_fields,
            }
        )
    write_jsonl(out_dir / "cudallm_feasibility.jsonl", results)

    n = len(results)
    n_param = sum(1 for row in results if row["parameterization"].get("parameterizable"))
    n_cpu = sum(1 for row in results if row["cpu_reference_base"].get("ok"))
    n_cpu2 = sum(1 for row in results if row["cpu_reference_scaled"].get("ok"))
    n_exact = sum(1 for row in results if row["overlap"]["exact_eval"])
    n_near = sum(
        1
        for row in results
        if row["overlap"]["near_eval"] or row["overlap"]["usable_or_observation"]
    )
    lo, hi = wilson_interval(n_param, n)
    if n_param >= 24 and n_cpu >= 24 and n_exact == 0 and n_near == 0:
        verdict = "可用"
    elif n_param >= 15 and n_cpu >= 15:
        verdict = "部分可用"
    else:
        verdict = "不可用"
    summary = {
        "verdict": verdict,
        "n_sampled": n,
        "n_parameterizable": n_param,
        "parameterizable_rate": n_param / n if n else 0.0,
        "parameterizable_ci95": [lo, hi],
        "n_cpu_base_ok": n_cpu,
        "n_cpu_scaled_ok": n_cpu2,
        "n_exact_overlap": n_exact,
        "n_near_overlap": n_near,
        "license": license_fields,
        "created_utc": utc_now(),
        "npu_used": False,
        "candidate_code_executed": False,
        "reference_cpu_executed": True,
    }
    write_json(out_dir / "summary.json", summary)
    report = render_report(summary, results)
    report_path = EDIT / "reports" / "Q3_source_check.md"
    report_path.write_text(report, encoding="utf-8")
    return summary


def render_report(summary: dict, results: list[dict]) -> str:
    lo, hi = summary["parameterizable_ci95"]
    lines = [
        summary["verdict"],
        "",
        "# Q3 第 0 项｜cudaLLM 题源可行性",
        "",
        f"抽样种子 `{SEED}`，分层后冻结 30 题。可参数化 {summary['n_parameterizable']}/{summary['n_sampled']}，"
        f"比例 {summary['parameterizable_rate']:.3f}，95% 区间 [{lo:.3f}, {hi:.3f}]。",
        f"CPU 参考原 shape 通过 {summary['n_cpu_base_ok']}/30，缩放 shape 通过 {summary['n_cpu_scaled_ok']}/30。",
        f"与评测池精确重合 {summary['n_exact_overlap']} 题，名称近似重合 {summary['n_near_overlap']} 题。",
        "",
        "生产 27B checkpoint 已在 cudaLLM 训练集上训练过。若后续用 cudaLLM 做训练题，Q6 必须从原始 Qwen3.8-27B 起步，并在论文中披露。",
        "来源与许可只记录字段，不做判断。",
        "",
        f"parquet SHA-256 `{summary['license']['parquet_sha256']}`，行数 {summary['license']['n_rows']}，"
        f"data_source {summary['license']['data_source_values']}，许可字段存在：{summary['license']['license_field_present']}。",
        "",
        "| instance_id | 可参数化 | 联动 | init 依赖 shape | CPU 原 | CPU 缩放 | 评测池重合 | 生产评测 episode |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for row in results:
        overlap = "exact" if row["overlap"]["exact_eval"] else ("near" if row["overlap"]["near_eval"] or row["overlap"]["usable_or_observation"] else "none")
        lines.append(
            f"| {row['instance_id']} | {row['parameterization'].get('parameterizable')} | "
            f"{row['parameterization'].get('linked_dims')} | {row['parameterization'].get('init_depends_on_shape')} | "
            f"{row['cpu_reference_base'].get('ok')} | {row['cpu_reference_scaled'].get('ok')} | {overlap} | "
            f"{row['production_eval'].get('n_episodes')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EDIT / "q3")
    args = parser.parse_args()
    summary = run(args.out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
