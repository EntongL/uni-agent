import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_nan_to_num_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    y = tl.sin(x)
    # nan_to_num: replace NaN with 0, +inf with finfo.max, -inf with -finfo.max
    y = tl.where(y != y, 0.0, y)
    y = tl.where(y == float('inf'), 3.4028234663852886e38, y)
    y = tl.where(y == float('-inf'), -3.4028234663852886e38, y)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _sin_nan_to_num_kernel[grid](x, out, n, BLOCK=block)
        return out
