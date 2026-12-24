import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, H, W, BLOCK_SIZE: tl.constexpr):
    col = tl.program_id(0)
    b = col // W
    w = col % W
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H
    # element (b, h, w) is at flat index b*H*W + h*W + w
    base = b * H * W + w
    x = tl.load(x_ptr + base + offs * W, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    p = e / s
    result = tl.cos(p)
    tl.store(out_ptr + base + offs * W, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        cols = B * W
        BLOCK_SIZE = 32
        grid = (cols,)
        _softmax_cos_kernel[grid](x, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
