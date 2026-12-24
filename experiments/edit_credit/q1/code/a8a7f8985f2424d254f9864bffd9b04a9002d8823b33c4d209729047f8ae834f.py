import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out, clamp_val, ROWS, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * COLS
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < COLS

    x = tl.load(X + base + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    out = e / denom

    tl.store(Out + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_SIZE = triton.next_power_of_2(cols)
        _clamp_softmax_kernel[(rows,)](
            x, out, self.clamp_val, rows, cols, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
