import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(y):
    # tanh(y) = (e^{2y} - 1) / (e^{2y} + 1); stable via exp(-2|y|)
    ay = tl.abs(y)
    # e^{-2|y|} in [0,1];  e^{2y} = e^{2|y|} * sign handled by:
    # tanh(y) = (e^{2|y|} - 1) / (e^{2|y|} + 1) * sign(y)
    # rewrite with t = e^{-2|y|}: (1 - t) / (1 + t)
    t = tl.exp(-2.0 * ay)
    mag = (1.0 - t) / (1.0 + t)
    return tl.where(y >= 0.0, mag, -mag)


@triton.jit
def _mish(x):
    # mish(x) = x * tanh(softplus(x)); softplus(x) = log(1 + exp(x))
    # stable softplus: x + log(1 + exp(-|x|)) - max(x, 0)
    ax = tl.abs(x)
    softplus = x + tl.log(1.0 + tl.exp(-ax)) - tl.maximum(x, 0.0)
    return x * _tanh(softplus)


@triton.jit
def _mish_avg_pool1d_kernel(
    X,
    OUT,
    M,          # number of rows (batch)
    K,          # number of columns in x
    HALF,       # number of output columns = K // 2
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    row_mask = rm < M
    col_mask = rn < HALF

    in_off = rm[:, None] * K + 2 * rn[None, :]
    in_mask = row_mask[:, None] & col_mask[None, :]

    x0 = tl.load(X + in_off, mask=in_mask, other=0.0)
    x1 = tl.load(X + in_off + 1, mask=in_mask, other=0.0)

    m0 = _mish(x0)
    m1 = _mish(x1)

    res = 0.5 * (m0 + m1)

    out_off = rm[:, None] * HALF + rn[None, :]
    tl.store(OUT + out_off, res, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        HALF = K // 2
        out = torch.empty((M, HALF), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(HALF, BLOCK_N))
        _mish_avg_pool1d_kernel[grid](x, out, M, K, HALF, BLOCK_M, BLOCK_N)
        return out
