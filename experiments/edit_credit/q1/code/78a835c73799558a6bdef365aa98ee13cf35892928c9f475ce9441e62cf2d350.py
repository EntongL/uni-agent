import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, ROWS, COLS, ClampVal, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    x = tl.load(X + row * COLS + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -ClampVal), ClampVal)
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    out = exp / tl.sum(exp, axis=0)
    tl.store(Out + row * COLS + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = 128
        grid = (rows,)
        _clamp_softmax_kernel[grid](x, out, rows, cols, self.clamp_val, BLOCK=BLOCK)
        return out
