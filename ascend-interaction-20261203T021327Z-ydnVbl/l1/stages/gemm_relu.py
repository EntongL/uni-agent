"""GEMM + bias + ReLU stage sources.

The composer owns the K loop and the 128x128x64 tile. `gemm_dot` is one K
step and is marked complete only because the skeleton runs every K tile before
the epilogue. Bias, ReLU and the cast see a finished FP32 accumulator.
"""

from stages.rmsnorm import Stage


def _stage(stage_id: str, version: str, source: str, **kwargs) -> Stage:
    return Stage(stage_id=stage_id, version=version, source=source.strip() + "\n", **kwargs)


GEMM_DOT = _stage(
    "gemm_dot",
    "v1",
    """
@triton.jit
def stage_gemm_dot(a, b, acc):
    return tl.dot(a, b, acc)
""",
    call_name="stage_gemm_dot",
    produces="acc",
    requires=(),
    consumes_completion=None,
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="cube",
    placement="k_loop",
    supported_chips=("Ascend910",),
    role="gemm_dot",
)

BIAS = _stage(
    "bias",
    "v1",
    """
@triton.jit
def stage_bias(acc, bias):
    return acc + bias
""",
    call_name="stage_bias",
    produces="biased",
    requires=("acc",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="bias",
)

BIAS_COMMUTED = _stage(
    "bias_commuted",
    "v1",
    """
@triton.jit
def stage_bias_commuted(acc, bias):
    return bias + acc
""",
    call_name="stage_bias_commuted",
    produces="biased",
    requires=("acc",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="bias",
)

RELU = _stage(
    "relu",
    "v1",
    """
@triton.jit
def stage_relu(acc):
    return tl.maximum(acc, 0)
""",
    call_name="stage_relu",
    produces="activated",
    requires=("biased",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="activation",
)

RELU_WHERE = _stage(
    "relu_where",
    "v1",
    """
@triton.jit
def stage_relu_where(acc):
    return tl.where(acc > 0, acc, 0.0)
""",
    call_name="stage_relu_where",
    produces="activated",
    requires=("biased",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="activation",
)

SILU = _stage(
    "silu",
    "v1",
    """
@triton.jit
def stage_silu(acc):
    return acc * tl.sigmoid(acc)
""",
    call_name="stage_silu",
    produces="activated",
    requires=("biased",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="activation",
)

CAST_STORE = _stage(
    "cast_store",
    "v1",
    """
@triton.jit
def stage_cast_store(acc, y_ptr, offs_m, offs_n, stride_ym, stride_yn, M, N):
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(tl.float16), mask=mask)
""",
    call_name="stage_cast_store",
    produces="y",
    requires=("activated",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp16",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="cast_store",
)

FP32_STORE = _stage(
    "fp32_store",
    "v1",
    """
@triton.jit
def stage_fp32_store(acc, y_ptr, offs_m, offs_n, stride_ym, stride_yn, M, N):
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc, mask=mask)
""",
    call_name="stage_fp32_store",
    produces="y",
    requires=("activated",),
    consumes_completion="k_complete",
    sets_completion="k_complete",
    output_dtype="fp32",
    synchronization="none",
    execution_domain="vector",
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="cast_store",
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
    placement="epilogue",
    supported_chips=("Ascend910",),
    role="sync",
)

REGISTRY = {
    stage.stage_id: stage
    for stage in (
        GEMM_DOT,
        BIAS,
        BIAS_COMMUTED,
        RELU,
        RELU_WHERE,
        SILU,
        CAST_STORE,
        FP32_STORE,
        GRID_BARRIER,
    )
}

DEFAULT_STAGE_IDS = ("gemm_dot", "bias", "relu", "cast_store")
