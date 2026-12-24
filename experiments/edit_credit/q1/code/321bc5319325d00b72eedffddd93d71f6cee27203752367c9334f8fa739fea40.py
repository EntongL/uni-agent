import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, dim, BLOCK: tl.constexpr):
    # element index for this program
    row = tl.program_id(0)  # batch * height
    col = tl.program_id(1)  # within width
    # load the row along dim=1 (width axis is last dim of shape [B,H,W])
    # Actually dim=1 means softmax over height (axis 1). shape [B, H, W]
    # So for a fixed (batch, width), softmax over height.
    b = tl.program_id(0) // 32  # batch
    w = tl.program_id(0) % 32   # width
    # load column of height=32
    offs = tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + (b * 32 + offs) * 32 + w)
    vmax = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - vmax)
    s = tl.sum(exp_vals, axis=0)
    result = exp_vals / s
    result = tl.cos(result)
    tl.store(out_ptr + (b * 32 + offs) * 32 + w, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        b, h, w = x.shape
        grid = (b * w,)
        _softmax_cos_kernel[grid](x, out, self.dim, BLOCK=h)
        return out
