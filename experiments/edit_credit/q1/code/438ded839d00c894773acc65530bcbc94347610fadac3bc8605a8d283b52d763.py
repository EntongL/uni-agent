import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # zero out masked lanes for sum
    exp = tl.where(mask, exp, 0.0)
    sum_exp = tl.sum(exp, axis=0)
    result = (x - x_max) - tl.log(sum_exp)
    tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        out = torch.empty_like(x)
        n = x.size(1)
        BLOCK_N = 128
        _clamp_log_softmax_kernel[(x.size(0),)](x, out, n, BLOCK_N=BLOCK_N)
        return out
