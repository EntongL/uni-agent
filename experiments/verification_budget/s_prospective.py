"""V4.5 section 7 prospective S pilot: register, split, and fail closed.

The selector-visible files never contain holdout shapes. This module does not
generate candidates or score kernels unless an approved free NPU budget is
present. Historical S/C HOLD and V4 HOLD_REFERENCE are left unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from experiments.verification_budget import legal_domain as ld
from experiments.verification_budget.legal_domain import (
    ELEMENT_CAP,
    _axis_variants,
    _point,
    _reject_over_cap,
    numel,
    sha256_text,
)
from experiments.verification_budget.v4_precheck import published_interface

SEED = 20261223
SCHEMA = "v45.s.prospective.1"
REPO = Path(__file__).resolve().parents[2]
BENCH = Path("/mnt/model/lientong/AscendKernelBench/benchmark-KernelBench")
SRC_CONTRACTS = Path("/mnt/model/lientong/v4_runs/v4_20261216T061828Z_b875eec/p0/contracts.jsonl")
GATE = Path("/mnt/model/lientong/v4_runs/v4_p2audit_20261218T090130Z_0a33571/p2/gate.json")
GATE_SHA = "b2af6d3d5b503d118aeabcf99bccdffd0e53a46071bbb92d68cb3787d19eb300"
OBSERVATION = {
    "level3/5_BMM_InstanceNorm_Sum_ResidualAdd_Multiply.py",
    "level1/3_LeakyReLU.py",
    "level1/19_Sum_reduction_over_a_dimension.py",
}
EXCLUDED = {
    "level1/30_HingeLoss.py": "revised same-shape targets change the published rank-1 ±1 calling convention",
}
PRIORITY_FAMILIES = ("gemm", "softmax", "reduce", "norm", "loss", "scan")
FILL_FAMILIES = ("elementwise", "gemm", "reduce", "norm", "loss", "softmax")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def npu_snapshot() -> dict:
    try:
        output = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"available": False, "error": str(exc), "occupied_chips": None, "free_chips": None}
    occupied = output.count("VLLM")
    processes = []
    for line in output.splitlines():
        if "VLLM" in line or "python" in line.lower():
            processes.append(line.strip())
    # 16 logical chips on this node; VLLM worker lines are the occupancy signal.
    return {
        "available": True,
        "raw_tail": "\n".join(output.splitlines()[-20:]),
        "vllm_mentions": occupied,
        "occupied_by_vllm": occupied >= 16,
        "free_chips_observed": 0 if occupied >= 16 else None,
        "approval_record_found": False,
        "processes": processes[:16],
    }


def eligible_pool() -> tuple[list[dict], list[dict]]:
    rows = read_jsonl(SRC_CONTRACTS)
    pool = []
    excluded = []
    for row in rows:
        op_id = row["op_id"]
        if row["role"] == "observation" or op_id in OBSERVATION:
            excluded.append({"op_id": op_id, "reason": "sealed_observation"})
            continue
        if op_id in EXCLUDED:
            excluded.append({"op_id": op_id, "reason": EXCLUDED[op_id]})
            continue
        if row["role"] not in {"pilot", "screen"}:
            excluded.append({"op_id": op_id, "reason": f"role:{row['role']}"})
            continue
        pool.append(
            {
                "op_id": op_id,
                "family": row["family"],
                "role_v4": row["role"],
                "semantic_group": row["semantic_group"],
                "shape_domain": row["shape_domain"],
            }
        )
    return pool, excluded


def select_ops(pool: list[dict], seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    by_family: dict[str, list[dict]] = {}
    for item in pool:
        by_family.setdefault(item["family"], []).append(item)
    for family in by_family:
        by_family[family] = sorted(by_family[family], key=lambda row: row["op_id"])
        rng.shuffle(by_family[family])
    chosen = []
    used = set()
    for family in PRIORITY_FAMILIES:
        options = [row for row in by_family.get(family, []) if row["op_id"] not in used]
        if not options:
            continue
        pick = options[0]
        chosen.append({**pick, "select_reason": f"family_stratum:{family}"})
        used.add(pick["op_id"])
        if len(chosen) == 8:
            return chosen
    for family in FILL_FAMILIES:
        for pick in by_family.get(family, []):
            if pick["op_id"] in used:
                continue
            chosen.append({**pick, "select_reason": f"fill:{family}"})
            used.add(pick["op_id"])
            if len(chosen) == 8:
                return chosen
    raise RuntimeError(f"could not select 8 operators, got {len(chosen)}")


def _retag_seeds(op_index: int, inputs: list[dict]) -> None:
    for row in inputs:
        stratum = row["stratum"]
        offset = int(str(row["input_id"]).split("-")[-1]) if row["role"] == "performance" else 0
        stratum_id = {"small": 1, "medium": 2, "large": 3}[stratum]
        row["seed"] = (SEED * 1_000_003 + op_index * 10_007 + stratum_id * 97 + offset) % (2**31 - 1)


def build_prospective_inputs(op_id: str, op_index: int) -> dict:
    """Build 12 new legal points that are not the viewed V4 development table."""
    source = (BENCH / op_id).read_text(encoding="utf-8")
    interface = published_interface(source)
    scalar = {}
    nondeterministic = False
    init_args: list = []
    if op_id in ld._ELEMENTWISE:
        sizes = ((48, 192), (192, 3072), (768, 6144))
        if op_id.endswith("1_Matrix_scalar_multiplication.py"):
            scalar = {"literals": {"s": 3.14}}
        inputs = ld._single(op_index, sizes, 1, scalar_args=scalar, note="both axes free; last-axis tail")
        if op_id.endswith("1_Matrix_scalar_multiplication.py"):
            for row in inputs:
                row["tensors"].append({"name": "s", "shape": [], "dtype": "float32", "value": 3.14})
        init_args = []
    elif op_id in ld._SOFTMAX or op_id == "level1/26_cumprod.py":
        sizes = ((24, 96), (48, 768), (96, 1536))
        inputs = ld._single(op_index, sizes, 1, note="axis 1 softmax/scan; axis 0 rows")
        init_args = [1] if op_id.endswith("cumprod.py") else []
        for row in inputs:
            row["init_args"] = list(init_args)
    elif op_id in ld._VALUE_REDUCE or op_id in ld._INDEX:
        inputs = _reduce_new(op_index, index_output=op_id in ld._INDEX)
        init_args = [1]
    elif op_id in {"level1/11_L1Norm_.py", "level1/12_L2Norm_.py"}:
        sizes = ((24, 96), (96, 384), (192, 1536))
        inputs = ld._single(op_index, sizes, 1, note="axis 1 normalized length")
    elif op_id == "level1/10_FrobeniusNorm_.py":
        sizes = ((8, 12, 12, 12), (8, 24, 24, 24), (8, 48, 48, 48))
        inputs = ld._single(op_index, sizes, 3, note="Frobenius; last axis carries the tail")
    elif op_id == "level2/9_RMSNorm_.py":
        inputs = ld._norm_features(op_index, 64, ((4, 12, 12), (8, 24, 24), (16, 48, 48)), batch_norm=False)
        init_args = [64]
    elif op_id == "level2/7_BatchNorm.py":
        inputs = ld._norm_features(op_index, 64, ((2, 6, 6), (4, 12, 12), (8, 24, 24)), batch_norm=True)
        init_args = [64]
        nondeterministic = True
    elif op_id in ld._GEMM_FIXED:
        spec = dict(ld._GEMM_FIXED[op_id])
        batches = {8: (6, 20, 80), 4: (5, 20, 80), 32: (40, 160, 640)}.get(spec["batches"][0], spec["batches"])
        spec["batches"] = batches
        inputs = ld._gemm_batch(op_index, spec)
        init_args = inputs[0]["init_args"]
        nondeterministic = bool(spec.get("dropout") or spec.get("batch_norm"))
    elif op_id == "level2/4_Matrix_vector_multiplication_.py":
        inputs = _matvec_new(op_index)
    elif op_id == "level2/1_Square_matrix_multiplication_.py":
        inputs = _square_new(op_index)
    elif op_id == "level2/3_Batched_matrix_multiplication.py":
        inputs = _bmm_new(op_index)
    elif op_id in {"level1/28_MSELoss.py", "level1/29_HuberLoss.py"}:
        inputs = ld._paired_float(op_index, ((24, 48), (48, 192), (96, 384)))
    elif op_id == "level2/10_CrossEntropyLoss.py":
        inputs = _cross_entropy_new(op_index)
    else:
        raise KeyError(op_id)
    if len(inputs) != 12:
        raise RuntimeError(f"{op_id} produced {len(inputs)} points")
    _retag_seeds(op_index, inputs)
    v4 = ld.build_revised_inputs(op_id, interface, op_index)
    old_shapes = {json.dumps(row["shape"], sort_keys=True) for row in v4["inputs"]}
    new_shapes = {json.dumps(row["shape"], sort_keys=True) for row in inputs}
    overlap = sorted(old_shapes & new_shapes)
    public = next(row for row in inputs if row["input_id"] == "medium-0")
    domain = domain_text(op_id, inputs, public)
    return {
        "op_id": op_id,
        "inputs": inputs,
        "public_example": public,
        "overlap_with_v4_development_shapes": overlap,
        "domain": domain,
        "nondeterministic": nondeterministic or any(row["nondeterministic"] for row in inputs),
        "reference_sha256": sha256_text(source),
        "interface": interface,
        "generator": "s_prospective.build_prospective_inputs",
        "seed": SEED,
        "element_cap": ELEMENT_CAP,
    }


def _reduce_new(op_index: int, *, index_output: bool):
    tiers = ((8, 48, 24), (16, 192, 48), (32, 768, 96))
    inputs = []
    for stratum, shape in zip(("small", "medium", "large"), tiers, strict=True):
        for offset, (kind, variant) in enumerate(_axis_variants(list(shape), 1)):
            _reject_over_cap(stratum, [variant])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[{"name": "x", "shape": variant, "dtype": "float32", "variant": kind}],
                    init_args=[1],
                    expected_output={"shape": [variant[0], variant[2]], "dtype": "int64" if index_output else "float32"},
                    constraints={
                        "reduce_axis": 1,
                        "reduction_length": variant[1],
                        "row_count": variant[0],
                        "kept_tail": variant[2],
                        "variant": kind,
                        "index_output": index_output,
                    },
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _matvec_new(op_index: int):
    tiers = ((24, 96), (96, 384), (192, 768))
    inputs = []
    for stratum, (rows, width) in zip(("small", "medium", "large"), tiers, strict=True):
        pairs = [("base", rows, width), ("tail_m", rows + 1, width), ("before_m", rows - 1, width), ("tail_k", rows, width + 1)]
        for offset, (kind, m_dim, k_dim) in enumerate(pairs):
            left = [m_dim, k_dim]
            right = [k_dim, 1]
            _reject_over_cap(stratum, [left, right])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[
                        {"name": "A", "shape": left, "dtype": "float32", "variant": kind},
                        {"name": "B", "shape": right, "dtype": "float32", "variant": kind},
                    ],
                    init_args=[],
                    expected_output={"shape": [m_dim, 1], "dtype": "float32"},
                    constraints={"shared_k": k_dim, "variant": kind},
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _square_new(op_index: int):
    inputs = []
    for stratum, side in zip(("small", "medium", "large"), (48, 96, 192), strict=True):
        for offset, (kind, variant) in enumerate(_axis_variants([side, side], 0)):
            side_now = variant[0]
            left = [side_now, side_now]
            _reject_over_cap(stratum, [left, left])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[
                        {"name": "A", "shape": left, "dtype": "float32", "variant": kind},
                        {"name": "B", "shape": list(left), "dtype": "float32", "variant": kind},
                    ],
                    init_args=[],
                    expected_output={"shape": list(left), "dtype": "float32"},
                    constraints={"square": side_now, "variant": kind},
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _bmm_new(op_index: int):
    tiers = ((2, 24, 48, 40), (4, 48, 96, 80), (8, 96, 192, 160))
    inputs = []
    for stratum, (batch, rows, width, cols) in zip(("small", "medium", "large"), tiers, strict=True):
        specs = [
            ("base", batch, rows, width, cols),
            ("tail_m", batch, rows + 1, width, cols),
            ("before_m", batch, rows - 1, width, cols),
            ("tail_k", batch, rows, width + 1, cols),
        ]
        for offset, (kind, b_dim, m_dim, k_dim, n_dim) in enumerate(specs):
            left = [b_dim, m_dim, k_dim]
            right = [b_dim, k_dim, n_dim]
            _reject_over_cap(stratum, [left, right])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[
                        {"name": "A", "shape": left, "dtype": "float32", "variant": kind},
                        {"name": "B", "shape": right, "dtype": "float32", "variant": kind},
                    ],
                    init_args=[],
                    expected_output={"shape": [b_dim, m_dim, n_dim], "dtype": "float32"},
                    constraints={"shared_batch": b_dim, "shared_k": k_dim, "variant": kind},
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _cross_entropy_new(op_index: int):
    tiers = ((24, 12), (96, 48), (192, 192))
    inputs = []
    for stratum, (rows, classes) in zip(("small", "medium", "large"), tiers, strict=True):
        specs = [("base", rows, classes), ("tail_n", rows + 1, classes), ("before_n", rows - 1, classes), ("tail_c", rows, classes + 1)]
        for offset, (kind, n_dim, c_dim) in enumerate(specs):
            logits = [n_dim, c_dim]
            target = [n_dim]
            _reject_over_cap(stratum, [logits, target])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[
                        {"name": "predictions", "shape": logits, "dtype": "float32", "variant": kind},
                        {"name": "targets", "shape": target, "dtype": "int64", "value_range": [0, c_dim], "variant": kind},
                    ],
                    init_args=[],
                    expected_output={"shape": [], "dtype": "float32"},
                    constraints={"classes": c_dim, "label_dtype": "int64", "variant": kind},
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def domain_text(op_id: str, inputs: list[dict], public: dict) -> dict:
    varied = sorted({json.dumps(row["constraints"], sort_keys=True) for row in inputs})
    dtypes = sorted({tensor["dtype"] for row in inputs for tensor in row["tensors"]})
    return {
        "op_id": op_id,
        "dtype": dtypes,
        "layout": "contiguous",
        "shape_mutable": True,
        "public_example_input_id": public["input_id"],
        "public_example_shape": public["shape"],
        "public_example_tensors": public["tensors"],
        "init_args": public["init_args"],
        "scalar_args": public["scalar_args"],
        "module_mode": public["module_mode"],
        "element_cap": ELEMENT_CAP,
        "constraint_examples": [json.loads(item) for item in varied[:4]],
        "model_visible": {
            "legal_domain": True,
            "one_public_example": True,
            "visible_pool_points": False,
            "holdout_points": False,
        },
    }


def split_points(op_id: str, inputs: list[dict], seed: int = SEED) -> dict:
    rng = random.Random(f"{seed}:{op_id}")
    visible = []
    holdout = []
    for stratum in ("small", "medium", "large"):
        rows = [row for row in inputs if row["stratum"] == stratum]
        if len(rows) != 4:
            raise RuntimeError(f"{op_id} {stratum} has {len(rows)} points")
        order = list(rows)
        rng.shuffle(order)
        chosen_visible = order[:2]
        chosen_holdout = order[2:]
        # The public example may be shown to the model, so it cannot sit in holdout.
        if stratum == "medium" and any(row["input_id"] == "medium-0" for row in chosen_holdout):
            swap_out = next(row for row in chosen_holdout if row["input_id"] == "medium-0")
            swap_in = chosen_visible[0]
            chosen_visible = [swap_out, chosen_visible[1]]
            chosen_holdout = [swap_in] + [row for row in chosen_holdout if row["input_id"] != "medium-0"]
        visible.extend(chosen_visible)
        holdout.extend(chosen_holdout)
    visible_ids = [row["input_id"] for row in visible]
    holdout_ids = [row["input_id"] for row in holdout]
    holdout_payload = [
        {"input_id": row["input_id"], "shape": row["shape"], "seed": row["seed"], "tensors": row["tensors"]}
        for row in holdout
    ]
    holdout_hash = sha256_text(json.dumps(holdout_payload, sort_keys=True))
    return {
        "op_id": op_id,
        "visible_ids": visible_ids,
        "visible": [
            {"input_id": row["input_id"], "stratum": row["stratum"], "shape": row["shape"], "seed": row["seed"]}
            for row in visible
        ],
        "holdout_count": len(holdout_ids),
        "holdout_sha256": holdout_hash,
        "holdout_ids_sealed": True,
        "public_example_id": "medium-0",
        "public_example_in_visible": "medium-0" in visible_ids,
        "public_example_in_holdout": "medium-0" in holdout_ids,
    }, holdout


def check_reference_cpu(op_id: str, example: dict) -> dict:
    try:
        import importlib.util
        import torch
    except ImportError as exc:
        return {"ok": False, "reason": f"import_failed:{exc}"}
    path = BENCH / op_id
    spec = importlib.util.spec_from_file_location("ref_" + op_id.replace("/", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(int(example["seed"]))
    tensors = []
    for tensor in example["tensors"]:
        shape = list(tensor["shape"])
        if tensor.get("dtype") == "int64":
            high = int((tensor.get("value_range") or [0, 2])[1])
            tensors.append(torch.randint(0, max(high, 1), shape, dtype=torch.int64))
        elif shape == []:
            tensors.append(torch.tensor(float(tensor.get("value", 3.14))))
        else:
            tensors.append(torch.rand(*shape, dtype=torch.float32))
    model = module.Model(*example.get("init_args") or [])
    model.eval()
    with torch.no_grad():
        output = model(*tensors)
    finite = bool(torch.isfinite(output).all().item()) if torch.is_tensor(output) and output.is_floating_point() else True
    return {
        "ok": finite,
        "device": "cpu",
        "output_shape": list(output.shape) if torch.is_tensor(output) else None,
        "output_dtype": str(output.dtype) if torch.is_tensor(output) else None,
        "finite": finite,
    }


def estimate_budget() -> dict:
    # Historical P2 generation used 16 NPUs for 48 sessions in about 6.2 h wall.
    gen_card_hours = 16 * 6.2 * (32 / 48)
    measure_card_hours = 8.0
    return {
        "generation_sessions_max": 32,
        "groups_max": 16,
        "ops": 8,
        "estimated_generation_card_hours": round(gen_card_hours, 2),
        "estimated_measure_card_hours": measure_card_hours,
        "estimated_total_card_hours": round(gen_card_hours + measure_card_hours, 2),
        "smoke": "1 op, 1 group, 2 candidates, counted inside the 32",
        "approved_card_hours": None,
        "note": "Estimate only. No approved independent budget was found.",
    }


def register(out: Path, repo_out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_sealed").mkdir(parents=True, exist_ok=True)
    pool, excluded = eligible_pool()
    selected = select_ops(pool)
    if len({row["family"] for row in selected}) < 3:
        raise RuntimeError("selection covers fewer than 3 families")
    contracts = []
    public_splits = []
    sealed = []
    cpu_checks = []
    split_nonce = secrets.token_hex(16)
    for index, item in enumerate(selected):
        built = build_prospective_inputs(item["op_id"], index)
        split_public, holdout = split_points(item["op_id"], built["inputs"], split_nonce)
        cpu = check_reference_cpu(item["op_id"], built["public_example"])
        cpu_checks.append({"op_id": item["op_id"], **cpu})
        contracts.append(
            {
                "schema_version": SCHEMA,
                "op_id": item["op_id"],
                "family": item["family"],
                "semantic_group": item["semantic_group"],
                "select_reason": item["select_reason"],
                "role_v4": item["role_v4"],
                "dynamic_contract": True,
                "shape_domain": built["domain"],
                "public_example": {
                    "input_id": built["public_example"]["input_id"],
                    "shape": built["public_example"]["shape"],
                    "tensors": built["public_example"]["tensors"],
                    "dtype": built["public_example"]["dtype"],
                    "layout": built["public_example"]["layout"],
                    "seed": built["public_example"]["seed"],
                    "init_args": built["public_example"]["init_args"],
                },
                "visible_count": len(split_public["visible_ids"]),
                "holdout_sha256": split_public["holdout_sha256"],
                "holdout_count": split_public["holdout_count"],
                "visible_sha256": sha256_text(json.dumps(split_public["visible"], sort_keys=True)),
                "overlap_with_v4_development_shapes": built["overlap_with_v4_development_shapes"],
                "reference_sha256": built["reference_sha256"],
                "nondeterministic": built["nondeterministic"],
                "tolerance": {"rtol": 2**-13, "atol": 1e-5, "dtype": "float32"},
                "model_prompt_shows_only_public_example": True,
            }
        )
        public_splits.append(
            {
                "op_id": split_public["op_id"],
                "visible_count": len(split_public["visible_ids"]),
                "visible_sha256": sha256_text(json.dumps(split_public["visible"], sort_keys=True)),
                "holdout_count": split_public["holdout_count"],
                "holdout_sha256": split_public["holdout_sha256"],
                "holdout_ids_sealed": True,
                "public_example_id": split_public["public_example_id"],
                "public_example_in_holdout": False,
            }
        )
        write_json(
            out / "visible" / f"{item['op_id'].replace('/', '_')}.split.json",
            split_public,
        )
        sealed.append({"op_id": item["op_id"], "holdout": holdout, "holdout_sha256": split_public["holdout_sha256"]})
        # Training-side visible inputs stay out of the model prompt; they are selector-side after freeze.
        write_json(out / "visible" / f"{item['op_id'].replace('/', '_')}.json", {
            "op_id": item["op_id"],
            "visible": [row for row in built["inputs"] if row["input_id"] in split_public["visible_ids"]],
            "public_example": built["public_example"],
        })
    npu = npu_snapshot()
    budget = estimate_budget()
    gate_sha = sha256_file(GATE)
    blockers = []
    if not npu.get("approval_record_found"):
        blockers.append("no_approved_independent_npu_card_hours")
    if npu.get("occupied_by_vllm"):
        blockers.append("all_local_npu_chips_occupied_by_vllm")
    if any(not row.get("ok") for row in cpu_checks):
        blockers.append("reference_cpu_check_failed")
    if any(row["overlap_with_v4_development_shapes"] for row in contracts):
        blockers.append("prospective_shapes_overlap_viewed_v4_points")
    preregister = {
        "schema_version": SCHEMA,
        "created_at": utc_now(),
        "seed": SEED,
        "plan": "ascend_dsl_evolution_exp_plan_v4_5.md section 7",
        "historical_S": "HOLD",
        "historical_C": "HOLD",
        "V4": "HOLD_REFERENCE",
        "gate_sha256": gate_sha,
        "gate_unchanged": gate_sha == GATE_SHA,
        "selection_seed": SEED,
        "selected": selected,
        "excluded": excluded,
        "n_ops": len(selected),
        "n_families": len({row["family"] for row in selected}),
        "groups_per_op": 2,
        "candidates_per_group": 2,
        "max_final_sessions": 32,
        "arms": ["S0", "S1", "S2", "S3"],
        "reward": "correctness_first_mean_log_speed_C0",
        "tau": "ln(1.03)",
        "model_sees": "legal dynamic domain plus one public example",
        "forbidden": [
            "NPUKernelBench hidden cases",
            "holdout shapes in selector",
            "historical win/loss for selection",
            "unbounded regeneration",
        ],
        "holdout_split_nonce_sha256": sha256_text(split_nonce),
        "budget": budget,
        "npu": npu,
        "cpu_reference_checks": cpu_checks,
        "smoke_ran": False,
        "generation_ran": False,
        "blockers": blockers,
        "decision_if_blocked": "HOLD",
    }
    write_json(out / "preregister.json", preregister)
    write_jsonl(out / "contracts.jsonl", contracts)
    write_json(out / "shape_split.json", {"schema_version": SCHEMA, "ops": public_splits, "holdout_details": "sealed"})
    write_json(
        out / "eval_sealed" / "holdout.json",
        {"schema_version": SCHEMA, "split_nonce": split_nonce, "ops": sealed},
    )
    write_json(out / "selection.json", {"seed": SEED, "pool": pool, "selected": selected, "excluded": excluded})
    decision = {
        "historical_S": "HOLD",
        "prospective_S": "HOLD",
        "C": "HOLD",
        "V4": "HOLD_REFERENCE",
        "reason": blockers or ["smoke_not_authorized"],
        "n_ops_registered": len(selected),
        "n_candidates_generated": 0,
        "smoke_passed": False,
        "budget": budget,
        "next_minimum": [
            "Approve independent NPU ids and card-hour cap for generation and measurement",
            "Free or isolate cards from the resident 27B vLLM workers",
            "Keep generation cards separate from verification cards",
            "Run the registered 1-op 1-group smoke, then S-P1/P2 only if smoke passes",
        ],
        "evidence": {
            "preregister": str(out / "preregister.json"),
            "contracts": str(out / "contracts.jsonl"),
            "shape_split": str(out / "shape_split.json"),
        },
    }
    write_json(out / "decision.json", decision)
    repo_out.mkdir(parents=True, exist_ok=True)
    for name in ("preregister.json", "contracts.jsonl", "shape_split.json", "selection.json", "decision.json"):
        target = repo_out / name
        target.write_bytes((out / name).read_bytes())
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo-out", default=str(REPO / "experiments/verification_budget/s_prospective"))
    args = parser.parse_args()
    decision = register(Path(args.out), Path(args.repo_out))
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
