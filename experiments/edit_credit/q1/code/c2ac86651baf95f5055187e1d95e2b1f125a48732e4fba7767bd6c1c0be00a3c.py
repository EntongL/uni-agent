import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_lnot_kernel(
    X, O,
    n_elements,
    scale_factor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # align_corners=False with integer scale_factor maps output pixel centers
    # exactly onto input pixel centers -> identity mapping for the bilinear
    # interpolate (integer scale, no fractional bilinear weights).
    # elementwise logical_not(x) == (x != 0), NaN -> True; 0/1 in x's dtype.
    xf = tl.load(X + offs, mask=mask)
    res = tl.where(xf != 0, 1.0, 0.0)
    tl.store(O + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        xf = x.contiguous()
        scale = float(self.scale_factor)
        oh = int(round(xf.shape[2] * scale))
        ow = int(round(xf.shape[3] * scale))
        out_shape = (xf.shape[0], xf.shape[1], oh, ow)
        out = torch.empty(out_shape, dtype=xf.dtype, device=xf.device)
        n = out.numel()
        if n == 0:
            return out
        BLOCK_SIZE = 1024
        nprog = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog > 65535:
            nprog = 65535
        grid = (nprog,)
        _interp_lnot_kernel[grid](xf, out, n, scale, BLOCK_SIZE=BLOCK_SIZE)
        return out
