import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(x_ptr, out_ptr,
                         C, HW,
                         s,
                         NT: tl.constexpr,
                         BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // NT
    base = x_ptr + b * C * HW
    maxv = tl.full((), float('-inf'), dtype=tl.float32)
    for c in range(C):
        t0 = 0
        while t0 < HW:
            offs = t0 + tl.arange(0, BLOCK_T)
            mask = offs < HW
            xv = tl.load(base + c * HW + offs, mask=mask, other=float('-inf'))
            maxv = tl.maximum(maxv, tl.max(xv, 0))
            t0 += BLOCK_T
    out_base = out_ptr + b * C * HW
    for c in range(C):
        t0 = 0
        while t0 < HW:
            offs = t0 + tl.arange(0, BLOCK_T)
            mask = offs < HW
            xv = tl.load(base + c * HW + offs, mask=mask, other=0.0)
            yv = xv * s * maxv
            tl.store(out_base + c * HW + offs, yv, mask=mask)
            t0 += BLOCK_T


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_T = 1024
        NT = (HW + BLOCK_T - 1) // BLOCK_T
        grid = (B * NT,)
        out = torch.empty_like(x)
        _max_multiply_kernel[grid](
            x, out, C, HW, float(self.scaling_factor), NT,
            BLOCK_T=BLOCK_T,
        )
        return out
