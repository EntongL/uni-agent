"""Residual RMSNorm stage sources and manifests.

Each stage is a Triton device function. The composer emits these sources into
one file and compiles that file as a single kernel. A logical tile value does
not live across the row loop unless a stage materializes it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    stage_id: str
    version: str
    source: str
    call_name: str
    produces: str | None
    requires: tuple[str, ...]
    consumes_completion: str | None
    sets_completion: str | None
    output_dtype: str | None
    synchronization: str
    execution_domain: str
    placement: str
    supported_chips: tuple[str, ...]
    role: str

    def manifest(self) -> dict:
        return {
            "stage_id": self.stage_id,
            "version": self.version,
            "produces": self.produces,
            "requires": list(self.requires),
            "consumes_completion": self.consumes_completion,
            "sets_completion": self.sets_completion,
            "output_dtype": self.output_dtype,
            "synchronization": self.synchronization,
            "execution_domain": self.execution_domain,
            "placement": self.placement,
            "supported_chips": list(self.supported_chips),
            "storage": "logical_tile" if self.placement == "tile" else "row_scalar",
            "side_effects": "store_y" if self.produces == "y" else "none",
        }


def _stage(stage_id: str, version: str, source: str, **kwargs) -> Stage:
    return Stage(stage_id=stage_id, version=version, source=source.strip() + "\n", **kwargs)


LOAD_ADD = _stage(
    "load_add",
    "v1",
    """
@triton.jit
def stage_load_add(x_row, res_row, offs, mask):
    x = tl.load(x_row + offs, mask=mask, other=0).to(tl.float32)
    residual = tl.load(res_row + offs, mask=mask, other=0).to(tl.float32)
    return x + residual
""",
    call_name="stage_load_add",
    produces="u",
    requires=(),
    consumes_completion=None,
    sets_completion=None,
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="tile",
    supported_chips=("Ascend910",),
    role="load_add",
)

SQUARE_PARTIAL = _stage(
    "square_partial",
    "v1",
    """
@triton.jit
def stage_square_partial(u):
    return tl.sum(u * u, axis=0)
""",
    call_name="stage_square_partial",
    produces="partial",
    requires=("u",),
    consumes_completion=None,
    sets_completion="partial",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="tile",
    supported_chips=("Ascend910",),
    role="square_partial",
)

SQUARE_PARTIAL_SQ = _stage(
    "square_partial_sq",
    "v1",
    """
@triton.jit
def stage_square_partial_sq(u):
    sq = u * u
    return tl.sum(sq, axis=0)
""",
    call_name="stage_square_partial_sq",
    produces="partial",
    requires=("u",),
    consumes_completion=None,
    sets_completion="partial",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="tile",
    supported_chips=("Ascend910",),
    role="square_partial",
)

ROW_MEAN = _stage(
    "row_mean",
    "v1",
    """
@triton.jit
def stage_row_mean(acc, n_cols):
    return acc / n_cols
""",
    call_name="stage_row_mean",
    produces="mean",
    requires=("partial",),
    consumes_completion="partial",
    sets_completion="row_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="row",
    supported_chips=("Ascend910",),
    role="row_mean",
)

RSQRT_SCALE = _stage(
    "rsqrt_scale",
    "v1",
    """
@triton.jit
def stage_rsqrt_scale(mean, eps):
    return tl.rsqrt(mean + eps)
""",
    call_name="stage_rsqrt_scale",
    produces="r",
    requires=("mean",),
    consumes_completion="row_complete",
    sets_completion="row_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="row",
    supported_chips=("Ascend910",),
    role="rsqrt_scale",
)

WEIGHT_CAST_STORE = _stage(
    "weight_cast_store",
    "v1",
    """
@triton.jit
def stage_weight_cast_store(u, r, w_ptr, y_row, offs, mask):
    w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
    y = (u * r * w).to(tl.float16)
    tl.store(y_row + offs, y, mask=mask)
""",
    call_name="stage_weight_cast_store",
    produces="y",
    requires=("u", "r"),
    consumes_completion="row_complete",
    sets_completion="row_complete",
    output_dtype="fp16",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="weight_cast_store",
)

WEIGHT_CAST_STORE_ASSOC = _stage(
    "weight_cast_store_assoc",
    "v1",
    """
@triton.jit
def stage_weight_cast_store_assoc(u, r, w_ptr, y_row, offs, mask):
    w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
    y = ((u * w) * r).to(tl.float16)
    tl.store(y_row + offs, y, mask=mask)
""",
    call_name="stage_weight_cast_store_assoc",
    produces="y",
    requires=("u", "r"),
    consumes_completion="row_complete",
    sets_completion="row_complete",
    output_dtype="fp16",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="weight_cast_store",
)

FP32_STORE = _stage(
    "fp32_store",
    "v1",
    """
@triton.jit
def stage_fp32_store(u, r, w_ptr, y_row, offs, mask):
    w = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32)
    tl.store(y_row + offs, (u * r * w).to(tl.float32), mask=mask)
""",
    call_name="stage_fp32_store",
    produces="y",
    requires=("u", "r"),
    consumes_completion="row_complete",
    sets_completion="row_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="weight_cast_store",
)

GRID_BARRIER = _stage(
    "grid_barrier",
    "v1",
    """
@triton.jit
def stage_grid_barrier():
    return 0.0
""",
    call_name="stage_grid_barrier",
    produces=None,
    requires=(),
    consumes_completion=None,
    sets_completion=None,
    output_dtype=None,
    synchronization="grid_barrier",
    execution_domain="vector",
    placement="row",
    supported_chips=("Ascend910",),
    role="sync",
)

REGISTRY: dict[str, Stage] = {
    stage.stage_id: stage
    for stage in (
        LOAD_ADD,
        SQUARE_PARTIAL,
        SQUARE_PARTIAL_SQ,
        ROW_MEAN,
        RSQRT_SCALE,
        WEIGHT_CAST_STORE,
        WEIGHT_CAST_STORE_ASSOC,
        FP32_STORE,
        GRID_BARRIER,
    )
}

DEFAULT_STAGE_IDS = (
    "load_add",
    "square_partial",
    "row_mean",
    "rsqrt_scale",
    "weight_cast_store",
)
