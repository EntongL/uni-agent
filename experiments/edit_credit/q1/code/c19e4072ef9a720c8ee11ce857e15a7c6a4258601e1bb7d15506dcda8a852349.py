import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_kernel(X, Y, Out, scaling_factor, numel,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    xv = tl.load(X + offs, mask=mask, other=0.0)
    yv = tl.load(Y + offs, mask=mask, other=0.0)

    res = xv * yv * scaling_factor
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()

        out = torch.empty_like(x)

        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _mul_kernel[grid](x, y, out, scaling_factor, numel, BLOCK=BLOCK)
        return out
