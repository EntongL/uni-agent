import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, S, stride_row, BLOCK_SIZE: tl.constexpr):
    # One program per row. Row-major: element (b, h, w) -> flat row = b*width + h.
    # Softmax over the last (inner) axis of length S.
    row = tl.program_id(0)
    base = x_ptr + row * stride_row
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    y = e / s
    out_base = out_ptr + row * stride_row
    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        S = shape[self.dim]
        outer = 1
        for i in range(self.dim):
            outer *= shape[i]
        inner = 1
        for i in range(self.dim + 1, len(shape)):
            inner *= shape[i]
        out = torch.empty_like(x)
        row = outer * inner
        stride_row = inner
        BLOCK_SIZE = triton.next_power_of_2(S)
        _softmax_kernel[(row,)](x, out, S, stride_row, BLOCK_SIZE=BLOCK_SIZE)
        return torch.cos(out)
