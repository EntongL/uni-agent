import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_nan_to_num_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # log1p(x) = log(x + 1)
    # For x < -1, result should be 0 (nan_to_num of NaN)
    # For x >= -1, result is log(x+1)
    # Strategy: compute log of (x+1) only where x+1 > 0, else 0
    # Use: arg = x + 1; if arg <= 0, set arg to 1 (log(1)=0), then mask result
    arg = x + 1.0
    # ensure arg is positive for log
    arg_safe = arg + (arg <= 0) * 1.0
    y = tl.log(arg_safe)
    y = y * (arg > 0)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _log1p_nan_to_num_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
