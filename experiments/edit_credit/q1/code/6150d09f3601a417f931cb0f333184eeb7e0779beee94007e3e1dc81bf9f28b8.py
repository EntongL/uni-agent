import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumsum_softmax_kernel(X, Out, S, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < S
    x = tl.load(X + row * S + cols, mask=mask, other=0.0)
    # cumsum along dim=1
    x_cumsum = tl.cumsum(x, 0)
    # softmax along dim=1
    x_max = tl.max(x_cumsum, 0)
    exp_x = tl.exp(x_cumsum - x_max)
    sum_exp = tl.sum(exp_x, 0)
    result = exp_x / sum_exp
    tl.store(Out + row * S + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(S)
        _cumsum_softmax_kernel[(B,)](x, out, S, BLOCK_SIZE=BLOCK_SIZE)
        return out
