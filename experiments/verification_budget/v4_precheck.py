"""Offline P0 cohort, pool revision, and group-ledger checks for v4.

The selection seed and exclusion rules are the pre-registered ones in the v4
plan. This module does not execute candidate kernels and does not read hidden
evaluation inputs.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261215
SCHEMA_VERSION = "v4.1"
ELEMENT_CAP = 67_108_864
STRATUM_SCALE = (("small", 0.25), ("medium", 1.0), ("large", 2.0))
PILOT_FAMILIES = ("elementwise", "reduce", "norm", "gemm")

# Training-side files that are the same operator as a sealed NPUKernelBench item.
EXACT_SEALED_FILES = {
    ("level1", "7_GELU_.py"),
    ("level1", "25_cumsum.py"),
    ("level2", "6_LayerNorm.py"),
    ("level2", "8_GroupNorm_.py"),
}
SEALED_FAMILIES = {"pool", "conv", "interpolate", "attention"}
DIAGNOSTIC_OPS = {
    "Abs",
    "GELU",
    "FusedAddRmsnorm",
    "TanhGatedResidualAddBackward",
}
# Name collisions from pools.md that are not the same operator.
FALSE_POSITIVE_OVERLAPS = (
    {
        "test_pool": "final_confirm",
        "test_op": "EmbeddingWithInitialLayernormBackward",
        "train_op": "level2/6_LayerNorm.py",
        "judgment": "false_positive",
        "reason": "backward embedding-layernorm fusion is not forward LayerNorm",
    },
    {
        "test_pool": "final_confirm",
        "test_op": "GroupNormSwish",
        "train_op": "level2/8_GroupNorm_.py",
        "judgment": "near_not_identical",
        "reason": "extra Swish fusion; the plain GroupNorm file is still an exact seal",
    },
    {
        "test_pool": "final_confirm",
        "test_op": "KvRmsnormRopeCache",
        "train_op": "level2/9_RMSNorm_.py",
        "judgment": "false_positive",
        "reason": "rope-cache fusion is not RMSNorm; RMSNorm stays eligible and is disclosed",
    },
    {
        "test_pool": "final_confirm",
        "test_op": "MoeGatingTopKSoftmax",
        "train_op": "level1/8_Softmax.py",
        "judgment": "false_positive",
        "reason": "MoE routing is not the Softmax operator",
    },
    {
        "test_pool": "unseen_test",
        "test_op": "FusedAddRmsnorm",
        "train_op": "level2/9_RMSNorm_.py",
        "judgment": "near_not_identical",
        "reason": "smoked fused add-rmsnorm is not RMSNorm; disclose, do not treat as unseen",
    },
    {
        "test_pool": "unseen_test",
        "test_op": "FusedResidualRmsNormBackward",
        "train_op": "level2/9_RMSNorm_.py",
        "judgment": "false_positive",
        "reason": "backward residual norm is not forward RMSNorm",
    },
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
            if isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]


def ast_hash(source: str) -> str:
    tree = ast.parse(source)
    _strip_docstrings(tree)
    dumped = ast.dump(tree, include_attributes=False)
    return sha256_text(dumped)


def family_of(category: str) -> str:
    return {
        "elementwise": "elementwise",
        "activations": "elementwise",
        "reduce": "reduce",
        "simple_norm": "norm",
        "complex_norm": "norm",
        "matmul": "gemm",
        "cv_fusion": "gemm",
        "softmax": "softmax",
        "scan": "scan",
        "simple_loss": "loss",
        "complex_loss": "loss",
        "pooling": "pool",
        "conv": "conv",
        "conv_fusion": "conv",
        "attention": "attention",
    }.get(category, "other")


def semantic_group(level: str, filename: str, category: str) -> str:
    stem = filename.split("_", 1)[-1] if filename[:1].isdigit() else filename
    stem = stem[:-3] if stem.endswith(".py") else stem
    if category == "matmul":
        if "Batched" in filename:
            return "bmm"
        if "vector" in filename:
            return "gemv"
        return "matmul_2d"
    if category == "scan" and "cumsum" in stem:
        return "scan:cumsum"
    if category in {"pooling", "conv", "conv_fusion", "attention"}:
        return family_of(category)
    return f"{family_of(category)}:{stem}"


def _constant(node: ast.AST, constants: dict[str, float]) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add, ast.Sub, ast.FloorDiv, ast.Div)):
        left = _constant(node.left, constants)
        right = _constant(node.right, constants)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.FloorDiv):
            return left // right if right else None
        return left / right if right else None
    return None


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else ""
        return f"{base}.{func.attr}"
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _shape_literal(node: ast.AST, constants: dict[str, float], tuples: dict[str, list]):
    number = _constant(node, constants)
    if number is not None:
        return number
    if isinstance(node, ast.Name) and node.id in tuples:
        return list(tuples[node.id])
    if isinstance(node, ast.Tuple):
        parts = [_shape_literal(elt, constants, tuples) for elt in node.elts]
        if parts and all(isinstance(part, (int, float)) for part in parts):
            return [int(part) for part in parts]
    return None


def _factory_shapes(node: ast.AST, constants: dict[str, float], tuples: dict[str, list]) -> list[list[int]]:
    if isinstance(node, ast.BinOp):
        return _factory_shapes(node.left, constants, tuples) + _factory_shapes(node.right, constants, tuples)
    if isinstance(node, (ast.List, ast.Tuple)):
        found = []
        for elt in node.elts:
            found.extend(_factory_shapes(elt, constants, tuples))
        return found
    if not isinstance(node, ast.Call):
        return []
    called = _call_name(node)
    if not called.startswith("torch."):
        return []
    name = called.split(".", 1)[1]
    if name == "randint" and node.args:
        size = _shape_literal(node.args[-1], constants, tuples)
        if isinstance(size, list):
            return [[int(dim) for dim in size]]
        if isinstance(size, (int, float)):
            return [[int(size)]]
        return []
    if name not in {"rand", "randn", "zeros", "empty", "ones"}:
        return []
    dims = []
    for arg in node.args:
        if isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name) and arg.value.id in tuples:
            dims.extend(int(dim) for dim in tuples[arg.value.id])
            continue
        resolved = _constant(arg, constants)
        if resolved is None:
            return []
        dims.append(int(resolved))
    return [dims] if dims else []


def published_interface(source: str) -> dict:
    """Read the file's published shapes without calling get_inputs()."""
    tree = ast.parse(source)
    constants: dict[str, float] = {}
    tuples: dict[str, list] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        value = _constant(node.value, constants)
        if value is not None:
            constants[name] = value
        shape = _shape_literal(node.value, constants, tuples)
        if isinstance(shape, list):
            tuples[name] = shape
    shapes: list[list[int]] = []
    scalars: dict[str, float] = {}
    init_args: list = []

    def visit_function(name: str, body: list[ast.stmt]) -> None:
        local = dict(constants)
        local_tuples = dict(tuples)
        for stmt in body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target = stmt.targets[0].id
                value = _constant(stmt.value, local)
                if value is not None and not isinstance(stmt.value, ast.Call):
                    local[target] = value
                    if name == "get_inputs" and isinstance(value, float):
                        scalars[target] = value
                shape = _shape_literal(stmt.value, local, local_tuples)
                if isinstance(shape, list):
                    local_tuples[target] = shape
                shapes.extend(_factory_shapes(stmt.value, local, local_tuples))
            elif isinstance(stmt, ast.Return) and name == "get_inputs":
                shapes.extend(_factory_shapes(stmt.value, local, local_tuples))
            elif isinstance(stmt, ast.Return) and name == "get_init_inputs" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                for item in stmt.value.elts:
                    resolved = _shape_literal(item, local, local_tuples)
                    if resolved is not None:
                        init_args.append(resolved)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {"get_inputs", "get_init_inputs"}:
            visit_function(node.name, node.body)
    return {
        "constants": {key: constants[key] for key in sorted(constants)},
        "shapes": shapes,
        "scalar_literals": {key: scalars[key] for key in sorted(scalars)},
        "init_args": init_args,
        "fixed_shape_source": True,
    }


def _scale_dim(dim: int, scale: float) -> int:
    return max(1, int(math.floor(dim * scale)))


def _variants(shape: list[int], *, exact: bool) -> list[list[int]]:
    base = list(shape) if exact else [max(1, dim) for dim in shape]
    last = len(base) - 1
    tail = list(base)
    tail[last] = base[last] + 1
    boundary = list(base)
    boundary[last] = base[last] - 1 if base[last] > 1 else base[last] + 3
    align = list(base)
    if align[0] % 16 == 0:
        align[0] = align[0] + 1
    elif align[0] > 1:
        align[0] = align[0] - 1
    return [base, tail, boundary, align]


def _product(shape: list[int]) -> int:
    product = 1
    for dim in shape:
        product *= dim
    return product


def _under_cap(shape: list[int]) -> bool:
    return _product(shape) <= ELEMENT_CAP


def _fit(shape: list[int]) -> list[int]:
    fitted = [max(1, int(dim)) for dim in shape]
    while not _under_cap(fitted) and any(dim > 1 for dim in fitted):
        fitted = [max(1, dim // 2) for dim in fitted]
    return fitted


def build_inputs(interface: dict, op_index: int) -> tuple[list[dict], dict]:
    shapes = interface["shapes"] or [[128, 128]]
    notes = []
    if not interface["shapes"]:
        notes.append("no published torch factory call; contract uses an explicit 128x128 stand-in")
    published = shapes
    medium = [_fit(shape) for shape in published]
    small = []
    for shape in medium:
        reduced = [_scale_dim(dim, 0.25) for dim in shape]
        while _product(reduced) >= _product(shape) and any(dim > 1 for dim in reduced):
            reduced = [max(1, dim // 2) for dim in reduced]
        small.append(reduced)
    large = [_fit([dim * 2 for dim in shape]) for shape in medium]
    if large == medium:
        notes.append("large stratum stays at the capped medium shape")
    if medium != published:
        notes.append("published shape exceeds the element cap and is correctness-only, not a performance point")
    stratum_shapes = {"small": small, "medium": medium, "large": large}
    inputs = []
    for stratum, scale in STRATUM_SCALE:
        del scale
        base = stratum_shapes[stratum]
        exact = stratum == "medium" and medium == published
        variants = _variants(base[0], exact=exact)
        # Additional published tensors keep the same scale; only the first tensor carries the boundary edit.
        for offset, first in enumerate(variants):
            tensors = [first]
            for extra in base[1:]:
                tensors.append(list(extra))
            seed = (SEED * 1_000_003 + op_index * 10_007 + {"small": 1, "medium": 2, "large": 3}[stratum] * 97 + offset) % (2**31 - 1)
            inputs.append(
                {
                    "input_id": f"{stratum}-{offset}",
                    "stratum": stratum,
                    "role": "performance",
                    "anchor": stratum == "medium" and offset == 0,
                    "shape": tensors,
                    "dtype": "float32",
                    "layout": "contiguous",
                    "scalar_args": {
                        "literals": interface["scalar_literals"],
                        "init_args": interface["init_args"],
                    },
                    "seed": seed,
                    "stratum_weight": 1 / 3,
                    "within_weight": 1 / 4,
                    "weight": 1 / 12,
                }
            )
    return inputs, {
        "notes": notes,
        "element_cap": ELEMENT_CAP,
        "rewritten_dynamic": True,
        "published_shapes": published,
        "performance_anchor_is_published": medium == published,
    }


def load_training_ops(bench_root: Path) -> list[dict]:
    manifest = json.loads((bench_root / "manifest.json").read_text(encoding="utf-8"))
    ops = []
    for level, block in manifest["levels"].items():
        for item in block["operators"]:
            path = bench_root / level / item["file"]
            source = path.read_text(encoding="utf-8")
            category = item["category"]
            ops.append(
                {
                    "level": level,
                    "file": item["file"],
                    "path": str(path),
                    "category": category,
                    "family": family_of(category),
                    "semantic_group": semantic_group(level, item["file"], category),
                    "source_origin": item.get("source", ""),
                    "ast_hash": ast_hash(source),
                    "reference_sha256": sha256_text(source),
                    "interface": published_interface(source),
                    "source": source,
                }
            )
    return ops


def _exclude_reason(op: dict) -> str | None:
    if (op["level"], op["file"]) in EXACT_SEALED_FILES:
        return "exact_sealed_overlap"
    if op["family"] in SEALED_FAMILIES:
        return f"sealed_family:{op['family']}"
    return None


def build_cohort(bench_root: Path) -> dict:
    ops = load_training_ops(bench_root)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for op in ops:
        by_group[op["semantic_group"]].append(op)
    excluded_groups = set()
    exclusions = []
    for op in ops:
        reason = _exclude_reason(op)
        if reason:
            excluded_groups.add(op["semantic_group"])
            exclusions.append({"op_id": f"{op['level']}/{op['file']}", "semantic_group": op["semantic_group"], "reason": reason})
    for group, members in by_group.items():
        if group in excluded_groups:
            for op in members:
                if not _exclude_reason(op):
                    exclusions.append(
                        {
                            "op_id": f"{op['level']}/{op['file']}",
                            "semantic_group": group,
                            "reason": "near_duplicate_of_sealed_group",
                        }
                    )
    eligible = []
    for group in sorted(by_group):
        if group in excluded_groups:
            continue
        members = sorted(by_group[group], key=lambda op: (op["level"], op["file"]))
        eligible.append({"semantic_group": group, "family": members[0]["family"], "members": members})
    rng = random.Random(SEED)
    pilot = []
    used = set()
    substitutions = []
    for family in PILOT_FAMILIES:
        choices = [item for item in eligible if item["family"] == family and item["semantic_group"] not in used]
        rng.shuffle(choices)
        if not choices:
            substitutions.append({"wanted": family, "replacement": None, "reason": "family_absent"})
            continue
        chosen = choices[0]
        used.add(chosen["semantic_group"])
        pilot.append(chosen)
    if len(pilot) < 4:
        rest = [item for item in eligible if item["semantic_group"] not in used]
        rng.shuffle(rest)
        for item in rest:
            if len(pilot) == 4:
                break
            wanted = PILOT_FAMILIES[len(pilot)]
            substitutions.append({"wanted": wanted, "replacement": item["family"], "reason": "filled_from_remaining_family"})
            used.add(item["semantic_group"])
            pilot.append(item)
    remaining = [item for item in eligible if item["semantic_group"] not in used]
    buckets = defaultdict(list)
    for item in remaining:
        buckets[item["family"]].append(item)
    for family in buckets:
        rng.shuffle(buckets[family])
    order = sorted(buckets, key=lambda family: (-len(buckets[family]), family))
    screen = []
    while len(screen) < 24 and any(buckets[family] for family in order):
        for family in order:
            if buckets[family] and len(screen) < 24:
                screen.append(buckets[family].pop())
    observation = [item for family in order for item in buckets[family]]
    return {
        "seed": SEED,
        "training_ops": len(ops),
        "eligible_groups": len(eligible),
        "pilot": pilot,
        "screen": screen,
        "observation": observation,
        "substitutions": substitutions,
        "exclusions": exclusions,
        "false_positive_overlaps": list(FALSE_POSITIVE_OVERLAPS),
    }


def _contract(item: dict, role: str, ordinal: int) -> dict:
    primary = item["members"][0]
    siblings = [f"{op['level']}/{op['file']}" for op in item["members"][1:]]
    inputs, generation = build_inputs(primary["interface"], ordinal)
    tags = []
    if primary["file"] == "9_RMSNorm_.py":
        tags.append("near_smoked_fused_add_rmsnorm")
    if "GELU" in primary["file"]:
        tags.append("contains_seen_gelu_epilogue")
    if primary["family"] == "softmax":
        tags.append("near_historical_t2a_row_softmax")
    if "Gemm_Add" in primary["file"] or "residual" in primary["file"].lower():
        tags.append("near_historical_t2a_gemm_epilogue")
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": f"v4-{role}-{ordinal:02d}-{item['semantic_group']}",
        "op_id": f"{primary['level']}/{primary['file']}",
        "role": role,
        "semantic_group": item["semantic_group"],
        "family": item["family"],
        "category": primary["category"],
        "shape_domain": "dynamic_rewrite_of_fixed_source",
        "collapsed_shape_variants": siblings,
        "dtype": "float32",
        "layout": "contiguous",
        "scalar_args": inputs[0]["scalar_args"],
        "reference_hash": primary["reference_sha256"],
        "ast_hash": primary["ast_hash"],
        "generator_hash": sha256_text(json.dumps(generation, sort_keys=True)),
        "tolerance": {"dtype": "float32", "rtol": 2**-13, "atol": 1e-5, "source": "kernelgym sandbox_v3 float32"},
        "seed": SEED,
        "weights": {"stratum": [1 / 3, 1 / 3, 1 / 3], "within_stratum": [1 / 4, 1 / 4, 1 / 4, 1 / 4]},
        "anchor": "medium-0" if generation["performance_anchor_is_published"] else "published-correctness-only",
        "strata": ["small", "medium", "large"],
        "inputs": inputs,
        "generation": generation,
        "disclosure_tags": tags,
        "historical_candidates": False,
        "rescore_old_candidates": False,
    }


def contracts_from_cohort(cohort: dict) -> list[dict]:
    rows = []
    for ordinal, item in enumerate(cohort["pilot"]):
        rows.append(_contract(item, "pilot", ordinal))
    for ordinal, item in enumerate(cohort["screen"]):
        rows.append(_contract(item, "screen", ordinal))
    for ordinal, item in enumerate(cohort["observation"]):
        rows.append(_contract(item, "observation", ordinal))
    return rows


def revise_pools(pools_csv: Path) -> list[dict]:
    rows = list(csv.DictReader(pools_csv.open(encoding="utf-8")))
    revised = []
    reserve = []
    for row in rows:
        item = dict(row)
        item["pool_v3"] = row["pool"]
        item["family_v3"] = row["family"]
        item["pool_v4"] = row["pool"]
        item["family_v4"] = row["family"]
        item["review"] = ""
        op = row["op"]
        if op in DIAGNOSTIC_OPS:
            item["pool_v4"] = "dev_diagnostic"
            item["review"] = "seen_in_w0_smoke_or_named_diagnostic"
        elif op == "MaxPool3d":
            item["pool_v4"] = "sealed_holdout_conflict"
            item["family_v4"] = "pool"
            item["review"] = "ledger family was reduce; operator is pooling and conflicts with the pool holdout"
        elif op == "ResizeNearest":
            item["pool_v4"] = "sealed_holdout_conflict"
            item["family_v4"] = "interpolate"
            item["review"] = "nearest resize is interpolation; it does not stay in the unseen pool"
        elif op == "Cat":
            item["review"] = "only tensors.dtype varies; not a dynamic-shape task"
        elif row["pool"] == "reserve":
            reserve.append(item)
        revised.append(item)
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for item in reserve:
        buckets[item["family_v4"]].append(item)
    for family in buckets:
        buckets[family].sort(key=lambda item: item["op"])
        rng.shuffle(buckets[family])
    order = sorted(buckets, key=lambda family: (-len(buckets[family]), family))
    queue = []
    while any(buckets[family] for family in order):
        for family in order:
            if buckets[family]:
                queue.append(buckets[family].pop())

    def count(pool: str) -> int:
        return sum(item["pool_v4"] == pool for item in revised)

    for item in queue:
        if count("unseen_test") < 40:
            item["pool_v4"] = "unseen_test"
            item["review"] = "backfill_from_reserve_to_restore_unseen"
        elif count("final_confirm") < 40:
            item["pool_v4"] = "final_confirm"
            item["review"] = "backfill_from_reserve_toward_confirm_40"
        else:
            item["review"] = "reserve_unused"
    return revised


def pool_counts(rows: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row[key]] += 1
    return dict(sorted(counts.items()))


class GroupLedgerError(ValueError):
    pass


def validate_group(members: list[dict], *, planned_m: int, run_id: str) -> dict:
    """Keep incomplete and failed groups. Reject duplicates and cross-run profiles."""
    if planned_m < 2:
        raise GroupLedgerError("GRPO group size must be at least 2")
    if not members:
        return {"status": "incomplete", "reason": "no_members", "members": []}
    uids = {member["uid"] for member in members}
    op_ids = {member["op_id"] for member in members}
    if len(uids) != 1 or len(op_ids) != 1:
        raise GroupLedgerError("refusing to merge members that do not share uid and op_id")
    uuids = [member["uuid"] for member in members]
    if len(uuids) != len(set(uuids)):
        raise GroupLedgerError("duplicate UUID in group")
    if any(member.get("run_id") not in {None, run_id} for member in members):
        raise GroupLedgerError("refusing a profile whose run id is not the current run")
    status = "complete" if len(members) == planned_m else "incomplete"
    return {
        "status": status,
        "reason": None if status == "complete" else "observed_count_differs_from_plan",
        "uid": members[0]["uid"],
        "op_id": members[0]["op_id"],
        "observed": len(members),
        "planned_m": planned_m,
        "members": members,
    }


def reject_stale_profile(block: dict, *, current_run_id: str) -> None:
    if block.get("run_id") != current_run_id:
        raise GroupLedgerError("refusing a profile from another run")
    if block.get("reference_pid") != block.get("candidate_pid"):
        raise GroupLedgerError("refusing a cross-PID reference/candidate pair")


def occluded_action(history: dict) -> str:
    """Choose an action from paid observations only."""
    paid = history.get("paid", ())
    if "wrong" in paid:
        return "stop"
    if len(paid) < 3:
        return "expand"
    return "stop"


def assert_occlusion(policy, paid: tuple, unpaid_values: list) -> None:
    baseline = None
    for unpaid in unpaid_values:
        action = policy({"paid": paid, "unpaid": unpaid})
        baseline = action if baseline is None else baseline
        if action != baseline:
            raise GroupLedgerError("action changed when an unpaid cell changed")


def charge(spent_s: float, cost_s: float, budget_s: float) -> dict:
    if spent_s + cost_s > budget_s:
        return {"status": "over_budget", "spent_s": spent_s, "attempted_s": cost_s, "dropped": False}
    return {"status": "charged", "spent_s": spent_s + cost_s, "attempted_s": cost_s, "dropped": False}


def session_cost_keys(trajectories: list[dict]) -> list[str]:
    """One verification charge per session, even if the trainer expands several segments."""
    return sorted({f"{row['uid']}:{row['session_index']}" for row in trajectories})


def replay_grpo(rewards: list[float], *, mask: list[list[int]] | None = None):
    """Call the installed verl GRPO outcome advantage on one group."""
    import numpy as np
    import torch
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    width = max((len(row) for row in mask), default=1) if mask else 1
    token_rewards = torch.zeros((len(rewards), width), dtype=torch.float32)
    response_mask = torch.ones_like(token_rewards)
    for row, reward in enumerate(rewards):
        if mask is not None:
            response_mask[row, :] = 0
            for col, bit in enumerate(mask[row]):
                response_mask[row, col] = bit
            if int(response_mask[row].sum()) == 0:
                continue
            last = int(response_mask[row].nonzero()[-1])
            token_rewards[row, last] = reward
        else:
            token_rewards[row, -1] = reward
    advantages, _returns = compute_grpo_outcome_advantage(
        token_rewards,
        response_mask,
        np.array(["g"] * len(rewards)),
        epsilon=1e-6,
        norm_adv_by_std_in_grpo=True,
    )
    return advantages
