import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log1p_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    y = tl.log(1.0 + x)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _clamp_log1p_kernel[grid](x, out, n, BLOCK=block)
        return out
