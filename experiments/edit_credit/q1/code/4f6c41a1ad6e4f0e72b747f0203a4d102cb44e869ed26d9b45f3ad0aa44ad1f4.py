import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    vals = tl.load(base + offs, mask=mask, other=float("inf"))
    m = tl.min(vals, axis=0)
    s = tl.sigmoid(m)
    tl.store(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty(n_rows, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _min_sigmoid_kernel[(n_rows,)](x, out, n_rows, n_cols, BLOCK_SIZE=BLOCK_SIZE)
        return out
