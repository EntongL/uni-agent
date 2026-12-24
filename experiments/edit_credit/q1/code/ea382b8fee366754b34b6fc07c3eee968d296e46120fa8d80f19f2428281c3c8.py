import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(XP, YP, OP, Z_SCALAR, numel,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(XP + offs, mask=mask, other=0.0)
    y = tl.load(YP + offs, mask=mask, other=0.0)
    m = tl.minimum(x, y)
    res = tl.log2(m + Z_SCALAR)
    tl.store(OP + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        z_scalar = float(z)
        _min_log2_kernel[grid](x, y, out, z_scalar, numel,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
