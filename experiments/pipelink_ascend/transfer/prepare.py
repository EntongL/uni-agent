"""Build exploratory evidence packs from the archived P1 discovery session (CPU only)."""
import argparse
import ast
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parents[1] / "ascend-interaction-p1-20261203T030153Z-xfPWQO" / "p1"
ANCHORS = {"G": "g_gemm_04", "R": "r_main_32x8192"}
# These follow-up hypotheses were formulated after seeing P1.
EDITS = {
    "G": ("split GEMM and epilogue", "fuse epilogue into GEMM"),
    "R": ("single row kernel", "parallel partial sums and merge"),
}


def source_excerpt(manifest, file, names):
    source = (ROOT / file).read_text(encoding="utf-8")
    # Source archive was written on Linux; read_text normalizes checkout line endings.
    if hashlib.sha256(source.encode()).hexdigest() != manifest["source_hashes"][file]:
        raise ValueError(f"Source differs from measured version: {file}")
    lines = source.splitlines()
    funcs = {fn.name: fn for fn in ast.parse(source).body if isinstance(fn, ast.FunctionDef)}
    excerpts = []
    for name in names:
        fn = funcs[name]
        start = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
        excerpts.append("\n".join(lines[start - 1:fn.end_lineno]))
    return "\n\n".join(excerpts)


def implementations(manifest):
    g = "interaction/gemm_cells.py"
    r = "interaction/rmsnorm_cells.py"
    return {
        "G": [
            source_excerpt(manifest, g, ["gemm_store_fp32", "epilogue_bias_relu_cast", "launch_split"]),
            source_excerpt(manifest, g, ["gemm_fused_relu", "launch_fused"]),
        ],
        "R": [
            source_excerpt(manifest, "kernels/rmsnorm_b2.py", ["kernel", "launch"]),
            source_excerpt(manifest, r, ["partial_sq_kernel", "merge_norm_kernel", "launch_e1"]),
        ],
    }


def choose(quartets, seed):
    """Use only source-task metadata; timing values are loaded after selection."""
    rng = random.Random(seed)
    selection = {"A": {}, "B": {}, "C": {}}
    for family, anchor_id in ANCHORS.items():
        anchor = quartets[anchor_id]["shape"]
        options = sorted(q for q, row in quartets.items() if row["family"] == family and q != anchor_id)
        random_probe = rng.choice(options)
        disagreements = []
        for q in options:
            m, *dims = quartets[q]["shape"]
            if (family == "G" and m <= 32) or (family == "R" and m == 1 and dims[0] >= 4096):
                distance = sum(abs(math.log(x / y)) for x, y in zip(dims, anchor[1:]))
                disagreements.append((distance, q))
        _, probe = min(disagreements)
        for arm in selection:
            selection[arm][family] = [anchor_id, probe if arm == "C" else random_probe]
    return selection


def build(p1, seed):
    manifest = json.loads((p1 / "manifest.json").read_text(encoding="utf-8"))
    quartets = {q["quartet_id"]: q for q in manifest["quartets"] if q["split"] != "smoke"}
    selections = choose(quartets, seed)
    code = implementations(manifest)
    times = defaultdict(dict)
    for line in (p1 / "blocks.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["session"] != "discovery" or row["control_kind"] != "ab" or row["c"] != 0:
            continue
        group = times[row["quartet_id"], row["e"]]
        b = row["block_id"]
        value = row["device_us"]
        if b in group or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid sample: {row}")
        group[b] = value
    valid = set()
    for line in (p1 / "attempts.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["session"] == "discovery" and r["role"] == "cell" and r["status"] == "ok" and r["c"] == 0:
            valid.add((r["quartet_id"], r["e"]))
    packs = {"Z": "No prior measured examples."}
    for arm, families in selections.items():
        cards = []
        for family, ids in families.items():
            included = set()
            facts = []
            for q in ids:
                samples = [times[q, e] for e in range(2)]
                if any((q, e) not in valid or set(s) != set(range(12)) for e, s in enumerate(samples)):
                    raise ValueError(f"Incomplete measured pair: {q}")
                latencies = [median(s.values()) for s in samples]
                shown = [latencies.index(min(latencies))] if arm == "A" else [0, 1]
                included.update(shown)
                results = ", ".join(f"implementation {e}: {latencies[e]:.3f} us" for e in shown)
                if arm == "A":
                    results = "fastest measured: " + results
                facts.append(f"shape {quartets[q]['shape']}: {results}")
            settings = ("FP16 GEMM + bias + ReLU, (M,N,K), FP32 accumulator, "
                        "BLOCK_M/N/K=128/128/64, VECTOR_BLOCK=1024") if family == "G" else (
                        "FP16 residual RMSNorm, (M,N), FP32 accumulator, BLOCK=1024, eps=1e-6")
            cards.append(settings + "\n" + "\n".join(facts))
            for e in sorted(included):
                cards.append(f"Implementation {e}: {EDITS[family][e]}\n{code[family][e]}")
        packs[arm] = "\n\n".join(cards)
    return {"seed": seed, "manifest_hash": manifest["manifest_hash"], "source_context": 0,
            "selections": selections, "evidence": packs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p1", type=Path, default=SOURCE)
    parser.add_argument("--seed", type=int, default=1704)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = build(args.p1, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print(json.dumps(result["selections"], indent=2))
