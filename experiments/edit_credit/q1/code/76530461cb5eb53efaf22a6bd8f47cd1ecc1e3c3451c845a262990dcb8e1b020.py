import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(x_ptr, out_ptr,
                     n_rows, N,
                     BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    y = e / s
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[self.dim]
        n_rows = x.numel() // N
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_kernel[(n_rows,)](x, out, n_rows, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
