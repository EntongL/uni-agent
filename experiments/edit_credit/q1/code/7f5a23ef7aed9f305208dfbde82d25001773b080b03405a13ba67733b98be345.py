import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, H, W, BLOCK: tl.constexpr):
    # Each program handles one (batch, width) column, reducing over height (dim=1)
    bw = tl.program_id(0)
    w = bw % W
    b = bw // W
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(X + (b * H + offs) * W + w, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    p = e / tl.sum(e, axis=0)
    tl.store(Out + (b * H + offs) * W + w, tl.cos(p), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        grid = (B * W,)
        _softmax_cos_kernel[grid](x, out, H, W, BLOCK=64)
        return out
