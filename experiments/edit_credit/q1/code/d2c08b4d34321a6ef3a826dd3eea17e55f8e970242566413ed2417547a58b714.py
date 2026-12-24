import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(X, Y, Zp, Out, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)
    z = tl.load(Zp)
    mn = tl.minimum(x, y)
    res = tl.log2(mn + z)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        if isinstance(z, torch.Tensor):
            z = z.contiguous()
            zp = z
        else:
            zp = torch.tensor([float(z)], device=x.device, dtype=x.dtype)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _min_log2_kernel[grid](x, y, zp, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
