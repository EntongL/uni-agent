import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_row(X, Out, M, N, stride_xm, stride_xn, stride_om, stride_on, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    base = X + row * stride_xm
    x = tl.load(base + offs * stride_xn, mask=mask, other=0.0)

    # inclusive cumsum along the row
    x_cs = tl.cumsum(x, 0)

    # Set masked positions to -inf so they don't affect softmax
    x_cs = tl.where(mask, x_cs, float('-inf'))

    # softmax along the row
    x_max = tl.max(x_cs, 0)
    exp_x = tl.exp(x_cs - x_max)
    sum_exp = tl.sum(exp_x, 0)
    result = exp_x / sum_exp

    out_base = Out + row * stride_om
    tl.store(out_base + offs * stride_on, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty_like(x)
        _cumsum_softmax_row[(M,)](x, out, M, N, x.stride(0), x.stride(1), out.stride(0), out.stride(1), BLOCK_SIZE=BLOCK_SIZE)
        return out
