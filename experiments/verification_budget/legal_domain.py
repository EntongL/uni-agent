"""Revised legal inputs for the v4 cohort.

The original ``build_inputs`` helper scaled every published dimension, so a
Linear layer lost its fixed K and several boundary points crossed the element
cap. This module rebuilds the 12 performance points from the reference
interface. It does not execute kernels and it does not decide whether an old
candidate may be scored on the new points.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ELEMENT_CAP = 67_108_864
SEED = 20261215
PERFORMANCE_PER_OP = 12

# Files whose constructor, not the caller, fixes one or more axes.
_GEMM_FIXED = {
    "level3/4_Gemm_Add_ReLU.py": {
        "in_features": 8192,
        "out_features": 8192,
        "bias_shape": [8192],
        "batches": (32, 128, 512),
    },
    "level3/3_Gemm_BatchNorm_GELU_ReLU.py": {
        "in_features": 4096,
        "out_features": 4096,
        "bias_shape": None,
        "batches": (8, 32, 128),
        "batch_norm": True,
    },
    "level3/6_Matmul_Dropout_Softmax.py": {
        "in_features": 16384,
        "out_features": 16384,
        "dropout_p": 0.2,
        "batches": (4, 16, 64),
        "dropout": True,
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def numel(shape: list[int]) -> int:
    product = 1
    for dim in shape:
        product *= int(dim)
    return product


def _under_cap(shape: list[int]) -> bool:
    return numel(shape) <= ELEMENT_CAP


def _seed(op_index: int, stratum: str, offset: int) -> int:
    stratum_id = {"small": 1, "medium": 2, "large": 3}[stratum]
    return (SEED * 1_000_003 + op_index * 10_007 + stratum_id * 97 + offset) % (2**31 - 1)


def _point(
    *,
    op_index: int,
    stratum: str,
    offset: int,
    tensors: list[dict],
    init_args: list,
    expected_output: dict,
    constraints: dict,
    module_mode: str,
    nondeterministic: bool,
    scalar_args: dict | None = None,
    anchor: bool = False,
    role: str = "performance",
) -> dict:
    shapes = [list(item["shape"]) for item in tensors]
    return {
        "input_id": f"{stratum}-{offset}" if role == "performance" else f"anchor-{offset}",
        "stratum": stratum,
        "role": role,
        "anchor": anchor or (stratum == "medium" and offset == 0 and role == "performance"),
        "shape": shapes,
        "tensors": tensors,
        "dtype": "float32",
        "layout": "contiguous",
        "scalar_args": scalar_args or {},
        "init_args": init_args,
        "seed": _seed(op_index, stratum if role == "performance" else "medium", offset),
        "stratum_weight": 1 / 3 if role == "performance" else 0,
        "within_weight": 1 / 4 if role == "performance" else 0,
        "weight": 1 / 12 if role == "performance" else 0,
        "expected_output": expected_output,
        "constraints": constraints,
        "module_mode": module_mode,
        "nondeterministic": nondeterministic,
    }


def _axis_variants(shape: list[int], axis: int) -> list[tuple[str, list[int]]]:
    """Base, tail (+1), pre-alignment (-1), and a second off-grid point."""
    base = [int(dim) for dim in shape]
    length = base[axis]
    tail = list(base)
    tail[axis] = length + 1
    before = list(base)
    before[axis] = length - 1 if length > 1 else length + 3
    off = list(base)
    off[axis] = length + 17 if length % 16 == 0 else length + (16 - (length % 16))
    return [("base", base), ("tail", tail), ("before", before), ("offgrid", off)]


def _three(sizes: tuple[int, int, int]) -> list[tuple[str, int]]:
    return list(zip(("small", "medium", "large"), sizes, strict=True))


def _reject_over_cap(label: str, shapes: list[list[int]]) -> None:
    for shape in shapes:
        if not _under_cap(shape):
            raise ValueError(f"{label} performance shape {shape} exceeds {ELEMENT_CAP}")


def _single(op_index: int, sizes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], axis: int, *, scalar_args=None, output_dtype="float32", output_drop_axis=None, note=""):
    inputs = []
    constraints = {
        "varied_axis": axis,
        "note": note,
    }
    for stratum, shape in zip(("small", "medium", "large"), sizes, strict=True):
        for offset, (kind, variant) in enumerate(_axis_variants(list(shape), axis)):
            _reject_over_cap(stratum, [variant])
            out_shape = list(variant)
            if output_drop_axis is not None:
                out_shape.pop(output_drop_axis)
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[{"name": "x", "shape": variant, "dtype": "float32", "variant": kind}],
                    init_args=[],
                    expected_output={"shape": out_shape, "dtype": output_dtype},
                    constraints={**constraints, "variant": kind},
                    module_mode="train",
                    nondeterministic=False,
                    scalar_args=scalar_args or {},
                )
            )
    return inputs


def _paired_float(op_index: int, sizes):
    inputs = []
    for stratum, shape in zip(("small", "medium", "large"), sizes, strict=True):
        for offset, (kind, variant) in enumerate(_axis_variants(list(shape), len(shape) - 1)):
            _reject_over_cap(stratum, [variant, variant])
            tensors = [
                {"name": "predictions", "shape": variant, "dtype": "float32", "variant": kind},
                {"name": "targets", "shape": list(variant), "dtype": "float32", "variant": kind},
            ]
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=tensors,
                    init_args=[],
                    expected_output={"shape": [], "dtype": "float32"},
                    constraints={"linked": ["predictions", "targets"], "variant": kind, "broadcast": False},
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _gemm_batch(op_index: int, spec: dict):
    inputs = []
    k = spec["in_features"]
    n = spec["out_features"]
    init = [k, n]
    if "dropout_p" in spec:
        init.append(spec["dropout_p"])
    elif spec.get("bias_shape") is not None:
        init.append(list(spec["bias_shape"]))
    nondeterministic = bool(spec.get("dropout"))
    for stratum, batch in _three(spec["batches"]):
        for offset, (kind, variant) in enumerate(_axis_variants([batch, k], 0)):
            if variant[1] != k:
                raise ValueError("GEMM revision changed K")
            _reject_over_cap(stratum, [variant])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[{"name": "x", "shape": variant, "dtype": "float32", "variant": kind}],
                    init_args=init,
                    expected_output={"shape": [variant[0], n], "dtype": "float32"},
                    constraints={
                        "fixed_k": k,
                        "fixed_n": n,
                        "fixed_bias": spec.get("bias_shape"),
                        "varied_axis": 0,
                        "variant": kind,
                        "batch_norm": bool(spec.get("batch_norm")),
                        "dropout_p": spec.get("dropout_p"),
                    },
                    module_mode="train",
                    nondeterministic=nondeterministic,
                    scalar_args={"dropout_p": spec["dropout_p"]} if "dropout_p" in spec else {},
                )
            )
    return inputs


def _matvec(op_index: int):
    tiers = ((32, 128), (128, 512), (256, 1024))
    inputs = []
    for stratum, (rows, width) in zip(("small", "medium", "large"), tiers, strict=True):
        pairs = [
            ("base", rows, width),
            ("tail_m", rows + 1, width),
            ("before_m", rows - 1, width),
            ("tail_k", rows, width + 1),
        ]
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


def _square(op_index: int):
    inputs = []
    for stratum, side in _three((64, 128, 256)):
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


def _bmm(op_index: int):
    tiers = ((2, 32, 64, 48), (4, 64, 128, 96), (8, 128, 256, 192))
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


def _norm_features(op_index: int, features: int, spatial: tuple[tuple[int, ...], ...], *, batch_norm: bool):
    inputs = []
    for stratum, spatial_shape in zip(("small", "medium", "large"), spatial, strict=True):
        base = [spatial_shape[0], features, *spatial_shape[1:]]
        # Vary the last spatial axis. Feature count stays on axis 1.
        for offset, (kind, variant) in enumerate(_axis_variants(base, len(base) - 1)):
            if variant[1] != features:
                raise ValueError("normalization features changed")
            if batch_norm and variant[0] < 2:
                raise ValueError("BatchNorm performance point needs a batch of at least 2")
            _reject_over_cap(stratum, [variant])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[{"name": "x", "shape": variant, "dtype": "float32", "variant": kind}],
                    init_args=[features],
                    expected_output={"shape": list(variant), "dtype": "float32"},
                    constraints={
                        "fixed_features": features,
                        "norm_axis": 1,
                        "eps": 1e-5,
                        "variant": kind,
                        "batch_norm": batch_norm,
                    },
                    module_mode="train",
                    nondeterministic=batch_norm,
                )
            )
    return inputs


def _hinge(op_index: int):
    tiers = ((32, 64), (128, 256), (256, 1024))
    inputs = []
    for stratum, (rows, width) in zip(("small", "medium", "large"), tiers, strict=True):
        for offset, (kind, variant) in enumerate(_axis_variants([rows, width], 1)):
            target = list(variant)
            _reject_over_cap(stratum, [variant, target])
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[
                        {"name": "predictions", "shape": variant, "dtype": "float32", "variant": kind},
                        {"name": "targets", "shape": target, "dtype": "float32", "values": "[-1, 1]", "variant": kind},
                    ],
                    init_args=[],
                    expected_output={"shape": [], "dtype": "float32"},
                    constraints={
                        "broadcast": False,
                        "target_values": [-1.0, 1.0],
                        "note": "published rank-1 targets only broadcast when N equals D; revised points use the same shape",
                        "variant": kind,
                    },
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _cross_entropy(op_index: int):
    tiers = ((32, 16), (128, 64), (256, 256))
    inputs = []
    for stratum, (rows, classes) in zip(("small", "medium", "large"), tiers, strict=True):
        specs = [
            ("base", rows, classes),
            ("tail_n", rows + 1, classes),
            ("before_n", rows - 1, classes),
            ("tail_c", rows, classes + 1),
        ]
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
                        {
                            "name": "targets",
                            "shape": target,
                            "dtype": "int64",
                            "value_range": [0, c_dim],
                            "variant": kind,
                        },
                    ],
                    init_args=[],
                    expected_output={"shape": [], "dtype": "float32"},
                    constraints={"classes": c_dim, "label_dtype": "int64", "variant": kind},
                    module_mode="train",
                    nondeterministic=False,
                )
            )
    return inputs


def _reduce(op_index: int, *, index_output: bool):
    # batch, reduction length, kept tail. Reduction axis stays 1, matching get_init_inputs().
    tiers = ((8, 64, 32), (16, 256, 64), (32, 1024, 128))
    inputs = []
    for stratum, shape in zip(("small", "medium", "large"), tiers, strict=True):
        for offset, (kind, variant) in enumerate(_axis_variants(list(shape), 1)):
            _reject_over_cap(stratum, [variant])
            out = [variant[0], variant[2]]
            inputs.append(
                _point(
                    op_index=op_index,
                    stratum=stratum,
                    offset=offset,
                    tensors=[{"name": "x", "shape": variant, "dtype": "float32", "variant": kind}],
                    init_args=[1],
                    expected_output={"shape": out, "dtype": "int64" if index_output else "float32"},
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


def _published_anchor(op_index: int, interface: dict, init_args: list, output: dict, *, nondeterministic: bool, note: str) -> dict | None:
    shapes = interface.get("shapes") or []
    if not shapes:
        return None
    over = [shape for shape in shapes if not _under_cap(shape)]
    return _point(
        op_index=op_index,
        stratum="medium",
        offset=0,
        tensors=[
            {"name": f"published_{index}", "shape": list(shape), "dtype": "float32"}
            for index, shape in enumerate(shapes)
        ],
        init_args=init_args,
        expected_output=output,
        constraints={"published": True, "over_cap": bool(over), "note": note},
        module_mode="train",
        nondeterministic=nondeterministic,
        role="correctness_anchor",
        anchor=True,
    )


_ELEMENTWISE = {
    "level1/6_Swish.py",
    "level1/5_Tanh.py",
    "level1/2_ReLU.py",
    "level1/4_Sigmoid.py",
    "level1/1_Matrix_scalar_multiplication.py",
}
_SOFTMAX = {"level1/8_Softmax.py", "level1/9_LogSoftmax.py"}
_INDEX = {"level1/22_Argmax_over_a_dimension.py", "level1/23_Argmin_over_a_dimension.py"}
_VALUE_REDUCE = {
    "level1/21_Max_reduction_over_a_dimension.py",
    "level1/24_Min_reduction_over_a_dimension.py",
    "level1/20_Mean_reduction_over_a_dimension.py",
}


def build_revised_inputs(op_id: str, interface: dict, op_index: int) -> dict:
    """Return 12 performance inputs plus the published shape as a separate anchor."""
    scalar = {}
    nondeterministic = False
    init_args: list = []
    if op_id in _ELEMENTWISE:
        sizes = ((64, 256), (256, 4096), (1024, 8192))
        if op_id.endswith("1_Matrix_scalar_multiplication.py"):
            scalar = {"literals": {"s": 3.14}}
        inputs = _single(op_index, sizes, 1, scalar_args=scalar, note="both axes are free; tail is on the last axis")
        if op_id.endswith("1_Matrix_scalar_multiplication.py"):
            for row in inputs:
                row["tensors"].append({"name": "s", "shape": [], "dtype": "float32", "value": 3.14})
        output = {"shape": list(sizes[1]), "dtype": "float32"}
    elif op_id in _SOFTMAX or op_id == "level1/26_cumprod.py":
        sizes = ((32, 64), (64, 512), (128, 2048))
        inputs = _single(op_index, sizes, 1, note="axis 1 is the softmax or scan axis; axis 0 is the row count")
        output = {"shape": list(sizes[1]), "dtype": "float32"}
        # LogSoftmax publishes an empty get_init_inputs(); dim defaults to 1.
        # cumprod requires the scan axis from get_init_inputs().
        init_args = [1] if op_id.endswith("cumprod.py") else []
        for row in inputs:
            row["init_args"] = list(init_args)
    elif op_id in _VALUE_REDUCE or op_id in _INDEX:
        inputs = _reduce(op_index, index_output=op_id in _INDEX)
        output = {"shape": [16, 64], "dtype": "int64" if op_id in _INDEX else "float32"}
        init_args = [1]
    elif op_id in {"level1/11_L1Norm_.py", "level1/12_L2Norm_.py"}:
        sizes = ((32, 64), (128, 512), (256, 2048))
        inputs = _single(op_index, sizes, 1, note="axis 1 is the normalized length")
        output = {"shape": list(sizes[1]), "dtype": "float32"}
    elif op_id == "level1/10_FrobeniusNorm_.py":
        sizes = ((8, 16, 16, 16), (8, 32, 32, 32), (8, 64, 64, 64))
        inputs = _single(op_index, sizes, 3, note="full-tensor Frobenius norm; last axis carries the tail")
        output = {"shape": list(sizes[1]), "dtype": "float32"}
    elif op_id == "level2/9_RMSNorm_.py":
        inputs = _norm_features(
            op_index,
            64,
            ((4, 16, 16), (8, 32, 32), (16, 64, 64)),
            batch_norm=False,
        )
        output = {"shape": [8, 64, 32, 32], "dtype": "float32"}
        init_args = [64]
    elif op_id == "level2/7_BatchNorm.py":
        inputs = _norm_features(
            op_index,
            64,
            ((2, 8, 8), (4, 16, 16), (8, 32, 32)),
            batch_norm=True,
        )
        output = {"shape": [4, 64, 16, 16], "dtype": "float32"}
        init_args = [64]
        nondeterministic = True
    elif op_id in _GEMM_FIXED:
        spec = _GEMM_FIXED[op_id]
        inputs = _gemm_batch(op_index, spec)
        output = {"shape": [spec["batches"][1], spec["out_features"]], "dtype": "float32"}
        init_args = inputs[0]["init_args"]
        nondeterministic = bool(spec.get("dropout") or spec.get("batch_norm"))
    elif op_id == "level2/4_Matrix_vector_multiplication_.py":
        inputs = _matvec(op_index)
        output = {"shape": [128, 1], "dtype": "float32"}
    elif op_id == "level2/1_Square_matrix_multiplication_.py":
        inputs = _square(op_index)
        output = {"shape": [128, 128], "dtype": "float32"}
    elif op_id == "level2/3_Batched_matrix_multiplication.py":
        inputs = _bmm(op_index)
        output = {"shape": [4, 64, 96], "dtype": "float32"}
    elif op_id in {"level1/28_MSELoss.py", "level1/29_HuberLoss.py"}:
        inputs = _paired_float(op_index, ((32, 64), (64, 256), (128, 512)))
        output = {"shape": [], "dtype": "float32"}
    elif op_id == "level1/30_HingeLoss.py":
        inputs = _hinge(op_index)
        output = {"shape": [], "dtype": "float32"}
    elif op_id == "level2/10_CrossEntropyLoss.py":
        inputs = _cross_entropy(op_index)
        output = {"shape": [], "dtype": "float32"}
    else:
        raise KeyError(f"No revised domain for {op_id}")

    if len(inputs) != PERFORMANCE_PER_OP:
        raise RuntimeError(f"{op_id} produced {len(inputs)} performance inputs")
    anchor = _published_anchor(
        op_index,
        interface,
        init_args,
        output,
        nondeterministic=nondeterministic,
        note="published get_inputs shape; not part of the 12-point performance table",
    )
    if op_id == "level2/10_CrossEntropyLoss.py" and anchor is not None and len(anchor["tensors"]) >= 2:
        classes = int(anchor["tensors"][0]["shape"][1])
        anchor["tensors"][1]["dtype"] = "int64"
        anchor["tensors"][1]["value_range"] = [0, classes]
    if op_id.endswith("1_Matrix_scalar_multiplication.py") and anchor is not None:
        anchor["tensors"].append({"name": "s", "shape": [], "dtype": "float32", "value": 3.14})
    bases = []
    for stratum in ("small", "medium", "large"):
        first = next(row for row in inputs if row["stratum"] == stratum and row["input_id"].endswith("-0"))
        bases.append(tuple(first["shape"][0]))
    return {
        "inputs": inputs,
        "anchor": anchor,
        "base_shapes": bases,
        "nondeterministic": nondeterministic or any(row["nondeterministic"] for row in inputs),
        "generator": "legal_domain.build_revised_inputs",
    }


def assert_revision_invariants(op_id: str, revised: dict) -> None:
    """Fail closed on the defects called out in the v4 plan."""
    rows = revised["inputs"]
    if len(rows) != 12:
        raise AssertionError(op_id)
    bases = revised["base_shapes"]
    if len(set(bases)) != 3:
        raise AssertionError(f"{op_id} stratum bases are not distinct: {bases}")
    workloads = [numel(shape) for shape in bases]
    if workloads != sorted(workloads) or len(set(workloads)) != 3:
        raise AssertionError(f"{op_id} workloads are not strictly ordered: {workloads}")
    for row in rows:
        for shape in row["shape"]:
            if not _under_cap(shape):
                raise AssertionError(f"{op_id} {row['input_id']} {shape} over cap")
    if op_id == "level3/4_Gemm_Add_ReLU.py":
        for row in rows:
            if row["shape"] != [[row["shape"][0][0], 8192]]:
                raise AssertionError(f"Gemm K drifted: {row['shape']}")
            if row["init_args"][:2] != [8192, 8192] or list(row["init_args"][2]) != [8192]:
                raise AssertionError(f"Gemm init drifted: {row['init_args']}")
            if row["expected_output"]["shape"][1] != 8192:
                raise AssertionError("Gemm output N drifted")
    if op_id == "level2/4_Matrix_vector_multiplication_.py":
        for row in rows:
            left, right = row["shape"]
            if left[1] != right[0] or right[1] != 1:
                raise AssertionError(f"matvec shared K broken: {row['shape']}")
    if op_id == "level2/1_Square_matrix_multiplication_.py":
        for row in rows:
            left, right = row["shape"]
            if left != right or left[0] != left[1]:
                raise AssertionError(f"square broken: {row['shape']}")
    if op_id == "level2/3_Batched_matrix_multiplication.py":
        for row in rows:
            left, right = row["shape"]
            if left[0] != right[0] or left[2] != right[1]:
                raise AssertionError(f"bmm shared axes broken: {row['shape']}")
    if op_id in _VALUE_REDUCE or op_id in _INDEX:
        lengths = set()
        for row in rows:
            constraints = row["constraints"]
            if constraints["reduction_length"] == constraints["row_count"]:
                raise AssertionError("reduction length collapsed onto the row count")
            lengths.add(constraints["reduction_length"] % 16)
        if 0 not in lengths or not any(value != 0 for value in lengths):
            raise AssertionError("reduction axis missed an aligned or tail length")
    if op_id == "level2/10_CrossEntropyLoss.py":
        for row in rows:
            labels = row["tensors"][1]
            if labels["dtype"] != "int64":
                raise AssertionError("cross entropy labels were cast to float")
            if labels["shape"][0] != row["tensors"][0]["shape"][0]:
                raise AssertionError("cross entropy batch drifted")
    if op_id in {"level1/28_MSELoss.py", "level1/29_HuberLoss.py"}:
        for row in rows:
            if row["tensors"][0]["shape"] != row["tensors"][1]["shape"]:
                raise AssertionError("loss pair is not linked")
    if op_id in {"level3/6_Matmul_Dropout_Softmax.py", "level2/7_BatchNorm.py", "level3/3_Gemm_BatchNorm_GELU_ReLU.py"}:
        if not revised["nondeterministic"]:
            raise AssertionError(f"{op_id} must stay marked nondeterministic in train mode")
        if any(row["module_mode"] != "train" for row in rows):
            raise AssertionError(f"{op_id} mode was changed")


def dynamic_prompt_evidence(text: str) -> dict:
    """Say whether a rendered prompt actually requires more than one shape."""
    lowered = text.lower()
    markers = (
        "multiple shape",
        "multi-shape",
        "multi shape",
        "varying shape",
        "dynamic shape",
        "any shape",
        "arbitrary shape",
        "多种 shape",
        "动态",
        "不同 shape",
        "get_input_groups",
    )
    found = [marker for marker in markers if marker in lowered or marker in text]
    return {
        "dynamic_requirement_seen": bool(found),
        "markers": found,
    }


def generator_hash(revised: dict) -> str:
    payload = {
        "bases": revised["base_shapes"],
        "inputs": [
            {
                "input_id": row["input_id"],
                "shape": row["shape"],
                "init_args": row["init_args"],
                "expected_output": row["expected_output"],
            }
            for row in revised["inputs"]
        ],
    }
    return sha256_text(json.dumps(payload, sort_keys=True))


def source_declares_fixed_get_inputs(source: str) -> bool:
    tree = ast.parse(source)
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    return "get_inputs" in names and "get_input_groups" not in names


# The shown get_inputs() uses rank-1 ±1 targets. Same-shape targets are a
# different calling convention, so those revised points are not a redraw.
SEMANTIC_CHANGE = {
    "level1/30_HingeLoss.py": (
        "revised targets have the same shape as predictions; the reference "
        "file the model was told to read builds rank-1 ±1 targets"
    ),
}


def forward_doc(source: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "forward":
                    return " ".join((ast.get_docstring(item) or "").split())
    return ""


def shown_domain_covers(op_id: str, source: str) -> dict:
    """Whether the revised 12 points stay inside the reference the episode shows.

    The user prompt does not list those 12 shapes. Coverage comes from the
    reference source the prompt tells the model to read: forward's rank and
    dtype, constructor-fixed axes, and shared dimensions. A change of calling
    convention is not an in-domain redraw.
    """
    markers = dynamic_prompt_evidence(source)
    doc = forward_doc(source)
    if op_id in SEMANTIC_CHANGE:
        return {
            "covered": False,
            "reason": "revision_changes_task_semantics",
            "detail": SEMANTIC_CHANGE[op_id],
            "reference_markers": markers["markers"],
            "forward_doc": doc[:400],
        }
    return {
        "covered": True,
        "reason": "reference_interface_covers_revised_points",
        "detail": (
            "performance points keep the shown rank, dtype, constructor-fixed "
            "axes and shared dimensions; over-cap points and drifted K or N were removed"
        ),
        "reference_markers": markers["markers"],
        "forward_doc": doc[:400],
    }


def revision_for_contract(contract: dict, source: str, op_index: int) -> dict:
    from experiments.verification_budget.v4_precheck import published_interface

    interface = published_interface(source)
    revised = build_revised_inputs(contract["op_id"], interface, op_index)
    assert_revision_invariants(contract["op_id"], revised)
    return revised


def load_bench_source(bench_root: Path, op_id: str) -> str:
    path = bench_root / op_id
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8")
