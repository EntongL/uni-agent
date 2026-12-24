import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_flat(X, OUT, scaling_factor,
                         C, H, W, HW, total,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # flat index over [B, C, H, W] row-major
    w = offs % W
    t1 = offs // W
    h = t1 % H
    plane = t1 // H          # b*C + c, not needed separately

    ptr = X + offs
    val = tl.load(ptr, mask=mask, other=0.0)

    keep = w <= h
    tril_val = tl.where(keep, val, 0.0)
    res = tl.maximum(val, tril_val) * scaling_factor

    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tril_max_scale_flat[grid](
            x, out, self.scaling_factor,
            C, H, W, H * W, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
