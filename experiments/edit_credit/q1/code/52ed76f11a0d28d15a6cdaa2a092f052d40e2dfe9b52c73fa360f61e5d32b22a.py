import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def mish_prod_kernel(x_ptr, out_ptr, C, H, W):
    b = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)
    # x layout: [B, C, H, W]; reduce over H (dim 2) for a fixed (b, c, w).
    base = x_ptr + ((b * C + c) * H + 0) * W + w
    o = 1.0
    for h in tl.range(0, H):
        xv = tl.load(base + h * W)
        # mish(x) = x * sigmoid(x); sigmoid avoids exp overflow for large |x|.
        m = xv * tl.sigmoid(xv)
        o = o * m
    # out layout: [B, C, 1, W] -> offset (b*C + c)*W + w.
    tl.store(out_ptr + (b * C + c) * W + w, o)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, 1, W), dtype=x.dtype, device=x.device)
        mish_prod_kernel[(B, C, W)](x, out, C, H, W)
        return out
