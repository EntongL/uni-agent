import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(X, OUT, COLS, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < COLS
    vals = tl.load(X + row * COLS + offs, mask=mask, other=float('inf'))
    m = tl.min(vals)
    out = tl.sigmoid(m)
    tl.store(OUT + row, out)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        rows, cols = x.shape
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(cols)
        _min_sigmoid_kernel[(rows,)](x, out, cols, BLOCK_C)
        return out
