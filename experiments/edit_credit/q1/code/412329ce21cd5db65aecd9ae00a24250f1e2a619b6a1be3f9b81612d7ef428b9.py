import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    # mish(x) = x * tanh(softplus(x))
    # stable softplus(x) = max(x, 0) + log(1 + exp(-|x|))
    # tl.tanh / tl.log1p are absent on this backend; build tanh from exp:
    #   tanh(a) = (1 - exp(-2|a|)) / (1 + exp(-2|a|)) * sign(a)
    ax = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))
    t = tl.exp(-2.0 * tl.abs(sp))
    mag = (1.0 - t) / (1.0 + t)
    th = tl.where(sp >= 0.0, mag, -mag)
    return x * th


@triton.jit
def _mish_avg_pool1d_kernel(
    X,
    OUT,
    M,          # rows (batch)
    K,          # columns in x
    HALF,       # output columns = K // 2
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

    res = 0.5 * (_mish(x0) + _mish(x1))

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
