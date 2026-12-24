import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_log10_kernel(X, OUT, numel, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask)
    s = x * tl.sigmoid(x)
    y = tl.log(s) * (1.0 / 2.30258509299404568402)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = ((numel + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _silu_log10_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
