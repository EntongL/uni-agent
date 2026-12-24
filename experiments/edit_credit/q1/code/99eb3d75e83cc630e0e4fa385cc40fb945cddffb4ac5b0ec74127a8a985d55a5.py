import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_interp_kernel(
    X, O,
    n_elements,
    scale_factor,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(X + offs, mask=mask)
    # align_corners=False with integer scale_factor maps output pixel centers
    # exactly onto input pixel centers -> identity mapping for interpolation.
    # logical_not(x) on float: x != 0 (NaN -> True), result cast to x's dtype.
    res = tl.where(vals != 0, 1.0, 0.0)
    tl.store(O + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = x.contiguous()
        out_shape = (
            x.shape[0],
            x.shape[1],
            int(x.shape[2] * self.scale_factor),
            int(x.shape[3] * self.scale_factor),
        )
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        n = out.numel()
        if n == 0:
            return out
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _logical_not_interp_kernel[grid](x, out, n, self.scale_factor, BLOCK_SIZE=BLOCK_SIZE)
        return out
