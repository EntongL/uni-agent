import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(X, Y, n_cols, BLOCK_SIZE: tl.constexpr):
    LOG2E: tl.constexpr = 1.4426950408889634
    SQRT_HALF: tl.constexpr = 0.7071067811865476
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask, other=float('-inf'))

    xmax = tl.max(x, axis=0)
    exp = tl.exp2((x - xmax) * LOG2E)
    sumexp = tl.sum(exp, axis=0)
    # log_softmax = x - xmax - log(sumexp)
    lsm = x - xmax - tl.log(sumexp)

    # GELU (erf form, matches torch.nn.functional.gelu default)
    gelu = 0.5 * lsm * (1.0 + tl.erf(lsm * SQRT_HALF))

    tl.store(Y + row * n_cols + offs, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _logsoftmax_gelu_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
