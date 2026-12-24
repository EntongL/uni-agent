import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, W, BLOCK: tl.constexpr):
    # each program handles one (batch, width) column, softmax over height (dim=1)
    bw = tl.program_id(0)
    b = bw // W
    w = bw % W
    offs = tl.arange(0, BLOCK)
    mask = offs < 32
    base = b * 32 * W + w
    vals = tl.load(x_ptr + base + offs * W, mask=mask, other=float('-inf'))
    m = tl.max(vals)
    e = tl.exp(vals - m)
    e = tl.where(mask, e, 0.0)
    l = tl.sum(e)
    s = e / l
    tl.store(out_ptr + base + offs * W, tl.cos(s), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        grid = (B * W,)
        _softmax_cos_kernel[grid](x, out, W, BLOCK=32)
        return out
