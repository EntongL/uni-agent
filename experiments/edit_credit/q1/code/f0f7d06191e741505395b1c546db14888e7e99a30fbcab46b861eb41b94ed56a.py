import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_nan_to_num_kernel(X, Out, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    arg = x + 1.0
    # if arg <= 0, replace with 1.0 (log(1) = 0)
    # arg_safe = arg if arg > 0 else 1.0
    # = arg * (arg > 0) + 1.0 * (arg <= 0)
    arg_safe = arg * (arg > 0) + 1.0 * (arg <= 0)
    y = tl.log(arg_safe)
    # only keep result where arg > 0 (i.e., x > -1)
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
