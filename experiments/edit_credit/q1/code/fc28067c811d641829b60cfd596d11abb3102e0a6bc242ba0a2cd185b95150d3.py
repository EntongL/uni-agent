import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr,
                         B, C, HW,
                         s,
                         BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    base = x_ptr + b * C * HW
    maxv = tl.full((), float('-inf'), dtype=tl.float32)
    for c in tl.static_range(C):
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < HW
        xv = tl.load(base + c * HW + offs, mask=mask, other=float('-inf'))
        maxv = tl.maximum(maxv, tl.max(xv, 0))
    for c in tl.static_range(C):
        offs = tl.arange(0, BLOCK_HW)
        mask = offs < HW
        xv = tl.load(base + c * HW + offs, mask=mask, other=0.0)
        yv = xv * s * maxv
        tl.store(out_ptr + b * C * HW + c * HW + offs, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_HW = 1024
        while BLOCK_HW < HW:
            BLOCK_HW *= 2
        out = torch.empty_like(x)
        _max_multiply_kernel[(B,)](
            x, out, B, C, HW, float(self.scaling_factor),
            BLOCK_HW=BLOCK_HW,
        )
        return out
