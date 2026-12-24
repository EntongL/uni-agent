import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_floor_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    # floor(acos(x)): acos in [0, pi], floor gives 0, 1, 2, or 3
    # cos(1) ~ 0.5403023058681398, cos(2) ~ -0.4161468365471424, cos(3) ~ -0.9899924966004454
    result = tl.where(x > 0.5403023058681398, 0.0,
              tl.where(x > -0.4161468365471424, 1.0,
              tl.where(x > -0.9899924966004454, 2.0, 3.0)))
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _acos_floor_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
