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
PROD_RUNS = [
    Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs/qwen38-27b-cudallm-formal-h2"),
    Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs/qwen38-27b-cudallm-klfix-h2"),
    Path("/mnt/model/linkst/ascend-rl/uni-agent/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800"),
]
SEED = 20261224
HOLDOUT_FAMILY_TOKENS = {
    "conv": ("conv", "conv1d", "conv2d", "conv3d", "depthwise", "convtranspose"),
    "interpolate": ("interpolate", "upsample", "resize"),
    "pool": ("pool", "maxpool", "avgpool", "adaptiveavgpool", "adaptivemaxpool"),
}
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


def overlap_report(op_name: str, eval_names: dict[str, set[str]], holdout_families: set[str]) -> dict:
    target = normalize_name(op_name)
    exact = []
    for pool, names in eval_names.items():
        for name in names:
            other = normalize_name(name)
            if other and other == target:
                exact.append({"pool": pool, "name": name})
    family_hits = []
    lowered = op_name.lower()
    for family in sorted(holdout_families):
        tokens = HOLDOUT_FAMILY_TOKENS.get(family, (family,))
        if any(token in lowered for token in tokens):
            family_hits.append(family)
    observation_hit = []
    for op_id in sorted(OBSERVATION):
        stem = Path(op_id).stem
        other = normalize_name(stem.split("_", 1)[-1] if "_" in stem else stem)
        if other and other == target:
            observation_hit.append(op_id)
    usable_hit = []
    for op_id in sorted(USABLE_27):
        stem = Path(op_id).stem
        other = normalize_name(stem.split("_", 1)[-1] if "_" in stem else stem)
        if other and other == target:
            usable_hit.append(op_id)
    return {
        "exact_eval": exact,
        "holdout_family": family_hits,
        "observation": observation_hit,
        "usable_27": usable_hit,
    }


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
    local_assigns = {}
    if get_inputs is not None:
        for node in ast.walk(get_inputs):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                    local_assigns[node.targets[0].id] = node.value.value
    known = {**assigns, **local_assigns}
    shape_names = set()
    literal_shapes = 0
    linked = False
    if get_inputs is not None:
        for node in ast.walk(get_inputs):
            if isinstance(node, ast.Name) and node.id in known:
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
        if local_assigns:
            shape_names.update(local_assigns)
            assigns = {**assigns, **local_assigns}
        tuple_names = set()
        for node in list(tree.body) + list(ast.walk(get_inputs)):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, (ast.Tuple, ast.List))
            ):
                tuple_names.add(node.targets[0].id)
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Tuple)
            ):
                for elt in node.targets[0].elts:
                    if isinstance(elt, ast.Name):
                        tuple_names.add(elt.id)
        for node in ast.walk(get_inputs):
            if isinstance(node, ast.Name) and node.id in tuple_names:
                shape_names.add(node.id)
            if isinstance(node, ast.Call) and (
                _call_name(node) == "get_init_inputs" or any(isinstance(arg, ast.Subscript) for arg in node.args)
            ):
                literal_shapes += 1
    init_depends = False
    if get_init is not None:
        for node in ast.walk(get_init):
            if isinstance(node, ast.Name) and node.id in known:
                init_depends = True
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value > 1:
                init_depends = True
    if model_init is not None:
        for node in ast.walk(model_init):
            if isinstance(node, ast.Name) and node.id in known:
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


TENSOR_CTORS = {"rand", "randn", "zeros", "ones", "empty", "randint", "randperm", "normal"}


def _call_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _size_nodes(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, (ast.Tuple, ast.List)):
        out = []
        for elt in node.elts:
            out.extend(_size_nodes(elt))
        return out
    return [node]


def _tensor_shape_nodes(call: ast.Call) -> list[ast.AST]:
    name = _call_name(call)
    if name not in TENSOR_CTORS:
        return []
    args = list(call.args)
    if name == "randint":
        if len(args) >= 3:
            return _size_nodes(args[2])
        if len(args) == 2 and isinstance(args[1], (ast.Tuple, ast.List)):
            return _size_nodes(args[1])
        return []
    if name == "randperm":
        return args[:1]
    nodes = []
    for arg in args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
            nodes.append(arg)
        elif isinstance(arg, ast.Name):
            nodes.append(arg)
        elif isinstance(arg, (ast.Tuple, ast.List)):
            nodes.extend(_size_nodes(arg))
    return nodes


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _non_power(value: int) -> int:
    if value <= 1:
        return 3
    if _is_power_of_two(value):
        return value - 1 if value > 2 else 3
    return value


def _scale_int(value: int, scale: float) -> int:
    if value <= 1:
        return value
    return max(1, int(round(value * scale)))


def _function_by_name(tree: ast.AST, name: str) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _int_assigns(nodes: list[ast.AST]) -> dict[str, ast.AST]:
    """Map names to the Constant node that holds their integer value."""
    found: dict[str, ast.AST] = {}
    for node in nodes:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        value = node.value
        if isinstance(target, ast.Name) and isinstance(value, ast.Constant) and isinstance(value.value, int):
            found[target.id] = value
        elif (
            isinstance(target, ast.Tuple)
            and isinstance(value, ast.Tuple)
            and len(target.elts) == len(value.elts)
        ):
            for name_node, value_node in zip(target.elts, value.elts, strict=True):
                if (
                    isinstance(name_node, ast.Name)
                    and isinstance(value_node, ast.Constant)
                    and isinstance(value_node.value, int)
                ):
                    found[name_node.id] = value_node
    return found


def _tuple_assigns(nodes: list[ast.AST]) -> dict[str, ast.AST]:
    found = {}
    for node in nodes:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, (ast.Tuple, ast.List))
        ):
            found[node.targets[0].id] = node.value
    return found


def _expand_shape_nodes(nodes: list[ast.AST], tuples: dict[str, ast.AST]) -> list[ast.AST]:
    expanded = []
    for node in nodes:
        if isinstance(node, ast.Name) and node.id in tuples:
            expanded.extend(_size_nodes(tuples[node.id]))
        else:
            expanded.append(node)
    return expanded


def rewrite_shapes(source: str, scale: float, force_non_power_last: bool) -> str | None:
    """Scale tensor shapes in get_inputs, linked get_init_inputs values, and shape constants."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    get_inputs = _function_by_name(tree, "get_inputs")
    get_init = _function_by_name(tree, "get_init_inputs")
    if get_inputs is None:
        return None

    module_assigns = _int_assigns(tree.body)
    local_assigns = _int_assigns(list(ast.walk(get_inputs)))
    init_assigns = _int_assigns(list(ast.walk(get_init))) if get_init is not None else {}
    tuple_assigns = {}
    tuple_assigns.update(_tuple_assigns(tree.body))
    tuple_assigns.update(_tuple_assigns(list(ast.walk(get_inputs))))
    if get_init is not None:
        tuple_assigns.update(_tuple_assigns(list(ast.walk(get_init))))

    shape_nodes: list[ast.AST] = []
    last_nodes: list[ast.AST] = []
    used_names: set[str] = set()
    original_shape_values: set[int] = set()

    def _collect_from_call(call: ast.Call, record_last: bool) -> None:
        nodes = _expand_shape_nodes(_tensor_shape_nodes(call), tuple_assigns)
        if not nodes:
            # get_inputs may build tensors from get_init_inputs()[i].
            if any(isinstance(arg, ast.Subscript) for arg in call.args):
                return
            return
        shape_nodes.extend(nodes)
        if record_last:
            last_nodes.append(nodes[-1])
        for item in nodes:
            if isinstance(item, ast.Name):
                used_names.add(item.id)
            elif isinstance(item, ast.Constant) and isinstance(item.value, int):
                original_shape_values.add(item.value)

    uses_init_shapes = False
    for node in ast.walk(get_inputs):
        if isinstance(node, ast.Call):
            if _call_name(node) == "get_init_inputs" or any(isinstance(arg, ast.Subscript) for arg in node.args):
                uses_init_shapes = True
            _collect_from_call(node, True)
    if get_init is not None:
        for node in ast.walk(get_init):
            if isinstance(node, ast.Call):
                _collect_from_call(node, False)
        if uses_init_shapes or not shape_nodes:
            for node in ast.walk(get_init):
                if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value > 1:
                    shape_nodes.append(node)
                    original_shape_values.add(node.value)
            used_names.update(init_assigns)
            if init_assigns:
                last_nodes.append(next(reversed(list(init_assigns.values()))))

    assign_nodes = []
    for name in used_names:
        for table in (local_assigns, module_assigns, init_assigns):
            if name in table:
                assign_nodes.append(table[name])
                value = table[name].value
                if isinstance(value, int):
                    original_shape_values.add(value)

    # Linked init integers such as Linear in_features must move with the input last dim.
    init_link_nodes: list[ast.AST] = []
    shape_node_ids = {id(node) for node in shape_nodes}
    if get_init is not None:
        for node in ast.walk(get_init):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, int)
                and node.value in original_shape_values
                and id(node) not in shape_node_ids
            ):
                init_link_nodes.append(node)
            if isinstance(node, ast.Name) and node.id in init_assigns:
                value = init_assigns[node.id].value
                if isinstance(value, int) and value in original_shape_values:
                    assign_nodes.append(init_assigns[node.id])

    if not shape_nodes and not assign_nodes:
        return None

    def _current_int(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            for table in (local_assigns, module_assigns, init_assigns):
                if node.id in table and isinstance(table[node.id].value, int):
                    return table[node.id].value
        return None

    changed = False
    for node in shape_nodes + init_link_nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            new_value = _scale_int(node.value, scale)
            if new_value != node.value:
                node.value = new_value
                changed = True
    seen_assigns = set()
    for assign in assign_nodes:
        marker = id(assign)
        if marker in seen_assigns:
            continue
        seen_assigns.add(marker)
        value = assign.value
        if isinstance(value, int):
            new_value = _scale_int(value, scale)
            if new_value != value:
                assign.value = new_value
                changed = True

    last_values = []
    if force_non_power_last:
        mapping = {}
        for node in last_nodes:
            current = _current_int(node)
            if current is None:
                continue
            target = _non_power(current)
            if target != current:
                mapping[current] = target
            last_values.append(target)
        if mapping:
            for node in shape_nodes + init_link_nodes:
                if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value in mapping:
                    node.value = mapping[node.value]
                    changed = True
            for assign in assign_nodes:
                value = assign.value
                if isinstance(value, int) and value in mapping:
                    assign.value = mapping[value]
                    changed = True
        elif last_values and all(not _is_power_of_two(value) for value in last_values):
            changed = True

    if not changed:
        return None
    rewritten = ast.unparse(tree)
    return rewritten if rewritten != source else rewritten + "\n"


def _last_dims_are_non_power(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    get_inputs = _function_by_name(tree, "get_inputs")
    if get_inputs is None:
        return False
    assigns = {name: node.value for name, node in _int_assigns(list(tree.body) + list(ast.walk(get_inputs))).items()}
    tuples = {}
    tuples.update(_tuple_assigns(tree.body))
    tuples.update(_tuple_assigns(list(ast.walk(get_inputs))))
    lasts = []
    for node in ast.walk(get_inputs):
        if isinstance(node, ast.Call):
            shape_nodes = _expand_shape_nodes(_tensor_shape_nodes(node), tuples)
            if not shape_nodes:
                continue
            last = shape_nodes[-1]
            if isinstance(last, ast.Constant) and isinstance(last.value, int):
                lasts.append(last.value)
            elif isinstance(last, ast.Name) and last.id in assigns:
                lasts.append(assigns[last.id])
    if not lasts:
        get_init = _function_by_name(tree, "get_init_inputs")
        if get_init is not None:
            init_assigns = _int_assigns(list(ast.walk(get_init)))
            if init_assigns:
                lasts.append(next(reversed(list(init_assigns.values()))).value)
    return bool(lasts) and any(not _is_power_of_two(value) for value in lasts)


def scaled_sources(source: str, analysis: dict) -> list[dict]:
    variants = []
    half = rewrite_shapes(source, 0.5, False)
    if half:
        variants.append(
            {
                "name": "scale_half",
                "source": half,
                "non_power_last": _last_dims_are_non_power(half),
            }
        )
    odd = rewrite_shapes(source, 0.5, True)
    if odd:
        variants.append({"name": "scale_half_non_power_last", "source": odd, "non_power_last": True})
    if len({item["source"] for item in variants}) < 2:
        quarter = rewrite_shapes(source, 0.25, False)
        if quarter:
            variants.append(
                {
                    "name": "scale_quarter",
                    "source": quarter,
                    "non_power_last": _last_dims_are_non_power(quarter),
                }
            )
    unique = []
    seen = set()
    for item in variants:
        if item["source"] in seen:
            continue
        seen.add(item["source"])
        unique.append(item)
    return unique


def _rewrite_get_inputs_literals(source: str, scale: float, force_non_power_last: bool) -> str | None:
    return rewrite_shapes(source, scale, force_non_power_last)


def production_eval(op_name: str, level: str) -> dict:
    prefix = f"cudallm_{level}_{op_name}-"
    episodes = []
    for run in PROD_RUNS:
        episode_root = run / "episodes"
        if episode_root.exists():
            episodes.extend(path for path in episode_root.iterdir() if path.name.startswith(prefix))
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
    frozen_path = out_dir / "sample_frozen.json"
    if frozen_path.exists():
        frozen_payload = json.loads(frozen_path.read_text(encoding="utf-8"))
        frozen = frozen_payload["rows"]
        by_id = {}
        for row in rows:
            extra = row.get("extra_info") or {}
            by_id[extra.get("instance_id")] = row
        sample = [by_id[item["instance_id"]] for item in frozen]
    else:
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
        write_json(frozen_path, {"seed": SEED, "n": len(frozen), "rows": frozen, "frozen_before_check": True})

    eval_names = load_eval_names()
    holdout_families = set()
    with POOLS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("pool") == "holdout_family" and row.get("family"):
                holdout_families.add(row["family"])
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
        scaled_runs = []
        if source:
            for item in scaled_sources(source, analysis):
                scaled_runs.append(
                    {
                        "name": item["name"],
                        "non_power_last": item["non_power_last"],
                        "cpu": exec_reference(item["source"]),
                    }
                )
        cpu_scaled_ok = bool(scaled_runs) and all(item["cpu"].get("ok") for item in scaled_runs) and len(scaled_runs) >= 2
        if scaled_runs and not any(item.get("non_power_last") for item in scaled_runs):
            cpu_scaled_ok = False
        overlap = overlap_report(op_name, eval_names, holdout_families)
        prod = production_eval(op_name, level)
        usable = bool(
            analysis.get("parameterizable")
            and cpu_scaled_ok
            and not overlap["exact_eval"]
            and not overlap["holdout_family"]
        )
        results.append(
            {
                "instance_id": instance,
                "level": level,
                "op_name": op_name,
                "family": family_of(op_name),
                "overlap": overlap,
                "parameterization": analysis,
                "cpu_reference_base": cpu_base,
                "cpu_reference_scaled_runs": scaled_runs,
                "cpu_reference_scaled_ok": cpu_scaled_ok,
                "usable": usable,
                "production_eval": prod,
                "model_already_trained_on_cudallm": True,
                "license": license_fields,
            }
        )
    write_jsonl(out_dir / "cudallm_feasibility.jsonl", results)

    n = len(results)
    n_param = sum(1 for row in results if row["parameterization"].get("parameterizable"))
    n_cpu = sum(1 for row in results if row["cpu_reference_base"].get("ok"))
    n_cpu2 = sum(1 for row in results if row.get("cpu_reference_scaled_ok"))
    n_exact = sum(1 for row in results if row["overlap"]["exact_eval"])
    n_family = sum(1 for row in results if row["overlap"]["holdout_family"])
    n_obs = sum(1 for row in results if row["overlap"]["observation"])
    n_usable27 = sum(1 for row in results if row["overlap"]["usable_27"])
    n_usable = sum(1 for row in results if row.get("usable"))
    lo, hi = wilson_interval(n_usable, n)
    plo, phi = wilson_interval(n_param, n)
    if n_usable == n and n > 0:
        verdict = "可用"
    elif n_usable >= 15:
        verdict = "部分可用"
    else:
        verdict = "不可用"
    summary = {
        "verdict": verdict,
        "n_sampled": n,
        "n_parameterizable": n_param,
        "parameterizable_rate": n_param / n if n else 0.0,
        "parameterizable_ci95": [plo, phi],
        "n_usable": n_usable,
        "usable_rate": n_usable / n if n else 0.0,
        "usable_ci95": [lo, hi],
        "n_cpu_base_ok": n_cpu,
        "n_cpu_scaled_ok": n_cpu2,
        "n_exact_overlap": n_exact,
        "n_holdout_family_overlap": n_family,
        "n_observation_overlap": n_obs,
        "n_usable_27_overlap": n_usable27,
        "license": license_fields,
        "created_utc": utc_now(),
        "npu_used": False,
        "candidate_code_executed": False,
        "reference_cpu_executed": True,
        "sample_unchanged": True,
    }
    write_json(out_dir / "summary.json", summary)
    report = render_report(summary, results)
    report_path = EDIT / "reports" / "Q3_source_check.md"
    report_path.write_text(report, encoding="utf-8")
    return summary


def render_report(summary: dict, results: list[dict]) -> str:
    lo, hi = summary["usable_ci95"]
    plo, phi = summary["parameterizable_ci95"]
    lines = [
        summary["verdict"],
        "",
        "# Q3 第 0 项｜cudaLLM 题源可行性（第三轮修正）",
        "",
        f"同一批冻结 30 题，种子 `{SEED}`。可用 {summary['n_usable']}/{summary['n_sampled']}，"
        f"比例 {summary['usable_rate']:.3f}，95% 区间 [{lo:.3f}, {hi:.3f}]。",
        "可用口径：可参数化、至少 2 个缩放点且 CPU 通过（含最后一维非 2 的幂）、与评测池无精确重合、与 holdout_family 无族级重合。",
        f"可参数化 {summary['n_parameterizable']}/{summary['n_sampled']}，比例 {summary['parameterizable_rate']:.3f}，"
        f"95% 区间 [{plo:.3f}, {phi:.3f}]。",
        f"CPU 参考原 shape 通过 {summary['n_cpu_base_ok']}/30，缩放检查通过 {summary['n_cpu_scaled_ok']}/30。",
        f"评测池精确重合 {summary['n_exact_overlap']}，holdout_family 族级重合 {summary['n_holdout_family_overlap']}，"
        f"观察题重合 {summary['n_observation_overlap']}。与 27 道训练题重合 {summary['n_usable_27_overlap']}，单列不进入结论。",
        "",
        "生产 27B checkpoint 已在 cudaLLM 训练集上训练过。若后续用 cudaLLM 做训练题，Q6 必须从原始 Qwen3.8-27B 起步，并在论文中披露。",
        "来源与许可只记录字段，不做判断。生产评测合并 formal-h2、klfix-h2、knee05。",
        "",
        f"parquet SHA-256 `{summary['license']['parquet_sha256']}`，行数 {summary['license']['n_rows']}，"
        f"data_source {summary['license']['data_source_values']}，许可字段存在：{summary['license']['license_field_present']}。",
        "",
        "| instance_id | 可参数化 | 可用 | CPU 原 | CPU 缩放 | 精确重合 | 族级重合 | 观察题 | 27题重合 | 生产评测 episode |",
        "|---|---|---|---|---|---|---|---|---|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['instance_id']} | {row['parameterization'].get('parameterizable')} | {row.get('usable')} | "
            f"{row['cpu_reference_base'].get('ok')} | {row.get('cpu_reference_scaled_ok')} | "
            f"{bool(row['overlap']['exact_eval'])} | {','.join(row['overlap']['holdout_family']) or 'none'} | "
            f"{bool(row['overlap']['observation'])} | {bool(row['overlap']['usable_27'])} | "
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
