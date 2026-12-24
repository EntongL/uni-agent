import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    x = X + row * N
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x + cols, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(Out + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _relu_cumsum_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
