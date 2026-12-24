import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_log2_kernel(XP, YP, OP, Z, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xv = tl.load(XP + offsets, mask=mask)
    yv = tl.load(YP + offsets, mask=mask)
    mn = tl.minimum(xv, yv)
    zval = tl.full((1,), Z, dtype=xv.dtype)
    res = tl.log2(mn + zval)
    tl.store(OP + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        y2 = y.reshape(-1)
        out = torch.empty_like(x2)
        n = x2.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        zf = float(z)
        _min_log2_kernel[grid](x2, y2, out, zf, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
