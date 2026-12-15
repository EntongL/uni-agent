"""W0 台账：枚举 NPUKernelBench 算子，统计 shape 用例与轴变化，和 AscendKernelBench RL 题做名称重合检查。

输出 ledger.csv 与 summary.md，供 ascend_dsl_evolution_exp_plan_v3.md 的 W0 阶段使用。
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/ma-user/work/lientong")
NPUKB = ROOT / "codes/ascendc-kernelgen-data/npu-kernelbench/data/kernel_generator"
PARQUET = ROOT / "codes/AscendKernelBench/uniagent-training-data/kernelbench_level1.parquet"
OUT = Path(__file__).parent

# 族划分规则按 v3 §W0 的建议：Norm / Activation / Loss / Reduce / GMM，其余按语义归类
FAMILY_RULES = [
    ("Norm", r"norm|Norm"),
    ("Activation", r"relu|gelu|silu|swish|sigmoid|tanh|softmax|elu|hardswish|mish|Activation"),
    ("Loss", r"loss|Loss|entropy|Entropy"),
    ("GMM", r"[Mm]atmul|Gemm|GEMM|Mm$|Bmm|Linear|Quant.*Matmul"),
    ("Attention", r"Attention|Attn|Flash|Kda|Mla"),
    ("Conv", r"Conv|Col2Im|Im2Col|Deformable"),
    ("Reduce", r"Sum|Mean|Max|Min|Prod|Reduce|Argm|Cum|Var|Std"),
    ("Pool", r"Pool|Upsample|Resize|Interp|GridSample|Roi|CropAndResize"),
    ("Index", r"Gather|Scatter|Index|Sort|TopK|Topk|Unique|NonZero|Pad|Slice|Concat|Split|Transpose|Permute"),
    ("Elementwise", r"Add|Mul|Sub|Div|Abs|Sign|Clamp|Where|Exp|Log|Sqrt|Rsqrt|Pow|Foreach"),
]


def family_of(name: str, op_type: str) -> str:
    """definition.json 的 op_type 为准；level1 多数没有这个字段，退回按名字匹配。"""
    if op_type:
        return op_type
    for fam, pat in FAMILY_RULES:
        if re.search(pat, name):
            return fam.lower()
    return "other"


def axis_variability(workloads):
    """每个 shape 轴的取值个数。两种编码都要看：axes 字典，或 inputs[*].shape。"""
    values = defaultdict(set)
    for w in workloads:
        for k, v in (w.get("axes") or {}).items():
            values[k].add(v if isinstance(v, (int, float, str, bool)) else json.dumps(v))
        for name, spec in (w.get("inputs") or {}).items():
            if isinstance(spec, dict) and spec.get("shape") is not None:
                values[f"{name}.shape"].add(json.dumps(spec["shape"]))
            if isinstance(spec, dict) and spec.get("dtype") is not None:
                values[f"{name}.dtype"].add(spec["dtype"])
    # CASE_INDEX 只是源用例序号，不算 shape 轴
    values.pop("CASE_INDEX", None)
    return {k: len(v) for k, v in values.items()}


def dtype_values(workloads):
    dts = set()
    for w in workloads:
        for spec in (w.get("inputs") or {}).values():
            if isinstance(spec, dict) and spec.get("dtype"):
                dts.add(spec["dtype"])
        axes = w.get("axes") or {}
        if "DTYPE" in axes:
            dts.add({0: "float16", 1: "float32", 2: "bfloat16"}.get(axes["DTYPE"], str(axes["DTYPE"])))
    return dts


def main():
    rows = []
    for level_dir in sorted(NPUKB.iterdir()):
        if not level_dir.is_dir():
            continue
        for op_dir in sorted(level_dir.iterdir()):
            if not op_dir.is_dir():
                continue
            d_path, w_path = op_dir / "definition.json", op_dir / "workload.jsonl"
            if not d_path.exists() or not w_path.exists():
                rows.append({"level": level_dir.name, "op": op_dir.name, "status": "incomplete"})
                continue
            d = json.loads(d_path.read_text())
            workloads = [json.loads(line) for line in w_path.read_text().splitlines() if line.strip()]
            var = axis_variability(workloads)
            shape_axes = {k: n for k, n in var.items() if n > 1}
            dts = dtype_values(workloads)
            rows.append(
                {
                    "level": level_dir.name,
                    "op": op_dir.name,
                    "status": "ok",
                    "op_type": d.get("op_type", ""),
                    "family": family_of(op_dir.name, d.get("op_type", "")),
                    "n_workloads": len(workloads),
                    "n_axes": len(d.get("axes", {})),
                    "n_varying_axes": len(shape_axes),
                    "varying_axes": ";".join(f"{k}:{n}" for k, n in sorted(shape_axes.items())),
                    "shape_encoding": "axes" if (workloads and workloads[0].get("axes")) else "inputs",
                    "dtypes": ";".join(sorted(dts)),
                    "has_custom_inputs": bool(d.get("custom_inputs_entrypoint")),
                    "ref_chars": len(d.get("reference", "")),
                }
            )

    import csv

    with (OUT / "ledger.csv").open("w", newline="") as f:
        cols = sorted({k for r in rows for k in r})
        cols = ["level", "op", "family", "op_type", "n_workloads", "n_varying_axes", "varying_axes",
                "shape_encoding", "dtypes", "n_axes", "has_custom_inputs", "ref_chars", "status"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r.get("status") == "ok"]
    dyn = [r for r in ok if r["n_varying_axes"] >= 1]

    # 与 AscendKernelBench RL 题的名称重合（粗匹配，边界情况需人工复核）
    try:
        import pandas as pd

        df = pd.read_parquet(PARQUET)
        rl_ids = [i["instance_id"] for i in df["extra_info"]]
    except Exception as e:  # noqa: BLE001
        rl_ids, _ = [], print(f"parquet 读取失败: {e}")

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", s.lower())

    rl_norm = {rid: norm(rid.split("/", 1)[-1].split("_", 1)[-1]) for rid in rl_ids}
    overlap = []
    for r in ok:
        n = norm(r["op"])
        for rid, rn in rl_norm.items():
            if not n or not rn:
                continue
            # 短名子串容易误配（Cat ↔ matrixscalarmultiplication），要求被包含的一侧够长
            if n == rn or ((n in rn or rn in n) and min(len(n), len(rn)) >= 6):
                overlap.append((r["level"], r["op"], rid))

    lines = ["# W0 台账摘要：NPUKernelBench\n"]
    lines.append(f"- 算子目录总数：{len(rows)}，definition+workload 齐全：{len(ok)}")
    lines.append(f"- 至少一个轴在用例间变化（可作多 shape 隐藏集）：{len(dyn)}")
    lines.append(f"- 隐藏用例数合计：{sum(r['n_workloads'] for r in ok)}\n")

    lines.append("## 按 level\n")
    lines.append("| level | 算子数 | 用例数中位 | 用例数合计 |")
    lines.append("|---|---|---|---|")
    for lv in sorted({r["level"] for r in ok}):
        sub = [r for r in ok if r["level"] == lv]
        ns = sorted(r["n_workloads"] for r in sub)
        lines.append(f"| {lv} | {len(sub)} | {ns[len(ns) // 2]} | {sum(ns)} |")

    lines.append("\n## 按族（自动归类，需人工复核）\n")
    lines.append("| 族 | 算子数 | 其中多 shape | level 分布 |")
    lines.append("|---|---|---|---|")
    for fam, cnt in Counter(r["family"] for r in ok).most_common():
        sub = [r for r in ok if r["family"] == fam]
        lv = ", ".join(f"{k}:{v}" for k, v in sorted(Counter(r["level"] for r in sub).items()))
        lines.append(f"| {fam} | {cnt} | {sum(1 for r in sub if r['n_varying_axes'] >= 1)} | {lv} |")

    lines.append(f"\n## 与 AscendKernelBench RL 题的名称重合（粗匹配 {len(overlap)} 组）\n")
    for lv, op, rid in overlap:
        lines.append(f"- `{lv}/{op}` ↔ `{rid}`")

    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
