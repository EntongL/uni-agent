import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, H, W, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_W)
    x = tl.load(X + row * W + cols)
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    s = exp / tl.sum(exp, axis=0)
    y = tl.cos(s)
    tl.store(Out + row * W + cols, y)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        H, W = x.shape[-2], x.shape[-1]
        n_rows = x.numel() // W
        grid = (n_rows,)
        _softmax_cos_kernel[grid](x, out, H, W, BLOCK_W=W)
        return out
