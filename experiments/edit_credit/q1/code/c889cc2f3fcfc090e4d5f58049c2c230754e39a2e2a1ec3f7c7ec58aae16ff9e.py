import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, N, BLOCK: tl.constexpr):
    # x shape (batch, height, width); softmax along dim=1 (height)
    # total elements N = batch * height * width
    # each program handles a full row (width elements) of one (batch, height) slice
    # row index in [0, batch*height); within row, width columns
    pid = tl.program_id(0)
    row = pid  # each program = one row of width elements
    cols = tl.arange(0, BLOCK)
    mask = cols < N  # N here is width
    ptr = X + row * N + cols
    vals = tl.load(ptr, mask=mask, other=float('-inf'))
    vals = vals - tl.max(vals, axis=0)
    exp = tl.exp(vals)
    out = exp / tl.sum(exp, axis=0)
    out = tl.cos(out)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        # x shape (batch, height, width); softmax along dim=1
        batch, height, width = x.shape
        rows = batch * height
        BLOCK = triton.next_power_of_2(width)
        _softmax_cos_kernel[(rows,)](x, out, width, BLOCK=BLOCK)
        return out
