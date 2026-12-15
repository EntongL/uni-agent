"""按 v3 §W0 把 NPUKernelBench 算子分进五池。

决策（2026-12-15）：排除 attention 类（纯 Triton 从零实现不现实），配额改为
未见算子测试 40、留出族 10、最终确认 30，剩下的进缓冲池。

建库池与开发池不从这里出：按 §W0 的数据合同，它们来自 AscendKernelBench 的 50 道题，
NPUKernelBench 整体只作测试池，这样"库在一个 benchmark 上建、在另一个上测"本身就是跨
benchmark 证据。脚本末尾对两边做名称层面的污染检查，边界情况仍需人工复核。

输出 pools.csv 和 pools.md。分池结果一旦写进 manifest 就不再改动。
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
SEED = 20261215
# attention 类整体排除；linear_attention 同理
EXCLUDED_FAMILIES = {"attention", "linear_attention"}
# 留出族：整族不进建库池，用来测跨族迁移。conv 是 5 道 level3，加 pool/interpolate 凑够 10
HOLDOUT_FAMILIES = {"conv", "interpolate", "pool"}
QUOTA = {"unseen_test": 40, "final_confirm": 30}


def contamination_section(rows):
    """测试池 vs AscendKernelBench 的 50 道建库/RL 题，按算子名做粗匹配。"""
    import re

    import pandas as pd

    akb = Path("/home/ma-user/work/lientong/codes/AscendKernelBench/uniagent-training-data/kernelbench_all.parquet")
    if not akb.exists():
        return ["\n## 污染检查\n", f"未找到 {akb}，跳过。"]
    df = pd.read_parquet(akb)
    rl = {e["instance_id"]: e["tools_kwargs"]["task"]["metadata"]["op_name"] for e in df["extra_info"]}

    def norm(s):
        return re.sub(r"[^a-z0-9]", "", s.lower())

    hits = []
    test_pools = {"unseen_test", "holdout_family", "final_confirm"}
    for r in rows:
        if r["pool"] not in test_pools:
            continue
        n = norm(r["op"])
        for rid, op_name in rl.items():
            rn = norm(op_name)
            if n == rn or ((n in rn or rn in n) and min(len(n), len(rn)) >= 6):
                hits.append((r["pool"], f"{r['level']}/{r['op']}", rid))

    out = ["\n## 污染检查：测试池 vs AscendKernelBench 50 道（建库 + RL）\n"]
    if not hits:
        out.append("名称层面无重合。")
    else:
        out.append(f"粗匹配到 {len(hits)} 组，需人工复核；确认语义相同的，从建库/RL 侧剔除。\n")
        out.append("| 测试池 | NPUKernelBench | AscendKernelBench |")
        out.append("|---|---|---|")
        out += [f"| {p} | `{a}` | `{b}` |" for p, a, b in sorted(hits)]
    return out


def main():
    rows = [r for r in csv.DictReader((HERE / "ledger.csv").open()) if r["status"] == "ok"]
    kept = [r for r in rows if r["family"] not in EXCLUDED_FAMILIES]
    excluded = [r for r in rows if r["family"] in EXCLUDED_FAMILIES]

    holdout = [r for r in kept if r["family"] in HOLDOUT_FAMILIES]
    rest = [r for r in kept if r["family"] not in HOLDOUT_FAMILIES]

    # 在剩余算子里按族分层抽样，让每个池的族分布尽量接近
    by_family = defaultdict(list)
    for r in rest:
        by_family[r["family"]].append(r)
    rng = random.Random(SEED)
    for fam in by_family:
        by_family[fam].sort(key=lambda r: r["op"])
        rng.shuffle(by_family[fam])

    # 轮转发牌：先填未见算子测试，再填最终确认，剩下的进建库池
    order = []
    fams = sorted(by_family, key=lambda f: -len(by_family[f]))
    while any(by_family[f] for f in fams):
        for f in fams:
            if by_family[f]:
                order.append(by_family[f].pop())

    pools = {}
    i = 0
    for pool, n in QUOTA.items():
        for r in order[i : i + n]:
            pools[r["op"]] = pool
        i += n
    for r in order[i:]:
        pools[r["op"]] = "reserve"
    for r in holdout:
        pools[r["op"]] = "holdout_family"
    for r in excluded:
        pools[r["op"]] = "excluded_attention"

    for r in rows:
        r["pool"] = pools[r["op"]]

    with (HERE / "pools.csv").open("w", newline="") as f:
        cols = ["pool", "level", "op", "family", "n_workloads", "n_varying_axes", "dtypes"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["pool"], r["family"], r["op"])))

    lines = ["# NPUKernelBench 五池划分\n", f"随机种子 {SEED}；排除族 {sorted(EXCLUDED_FAMILIES)}；"
             f"留出族 {sorted(HOLDOUT_FAMILIES)}\n"]
    lines.append("| 池 | 算子数 | 隐藏用例数 | 族分布 |")
    lines.append("|---|---|---|---|")
    for pool in ["unseen_test", "holdout_family", "final_confirm", "reserve", "excluded_attention"]:
        sub = [r for r in rows if r["pool"] == pool]
        fam = defaultdict(int)
        for r in sub:
            fam[r["family"]] += 1
        dist = ", ".join(f"{k}:{v}" for k, v in sorted(fam.items(), key=lambda kv: -kv[1]))
        lines.append(f"| {pool} | {len(sub)} | {sum(int(r['n_workloads']) for r in sub)} | {dist} |")

    lines.append("\n## 各池算子清单\n")
    for pool in ["unseen_test", "holdout_family", "final_confirm", "reserve"]:
        sub = sorted((r for r in rows if r["pool"] == pool), key=lambda r: (r["family"], r["op"]))
        lines.append(f"### {pool}（{len(sub)}）\n")
        lines.append(", ".join(f"`{r['level']}/{r['op']}`" for r in sub) + "\n")

    lines += contamination_section(rows)

    (HERE / "pools.md").write_text("\n".join(lines) + "\n")
    (HERE / "pools.json").write_text(json.dumps(pools, indent=1, sort_keys=True) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
