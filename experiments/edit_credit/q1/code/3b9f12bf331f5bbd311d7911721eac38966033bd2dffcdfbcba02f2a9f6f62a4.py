import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(Xp, Yp, Op, z, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(Xp + offs, mask=mask)
    yv = tl.load(Yp + offs, mask=mask)
    m = tl.minimum(xv, yv)
    r = tl.log2(m + z)
    tl.store(Op + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        if isinstance(z, torch.Tensor):
            z = z.item()
        z = float(z)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_log2_kernel[grid](x, y, out, z, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
