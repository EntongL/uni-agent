import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_row_kernel(X, OUT, N, DD: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # one program = one row (contiguous reduction axis of length N).
    # unbiased sample std (torch.std default): divide by n-1 when N>1.
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(base + offs)
    m = tl.sum(x, 0) / N
    dx = x - m
    var = tl.sum(dx * dx, 0) / (N - 1 if DD else N)
    s = tl.sqrt(var)
    tl.store(OUT + row, tl.sin(s))


@triton.jit
def _std_sin_col_kernel(X, OUT, R, DD: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # one program = one column; reduction axis 0 has stride R, length R.
    col = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + r * R + col)
    m = tl.sum(x, 0) / R
    dx = x - m
    var = tl.sum(dx * dx, 0) / (R - 1 if DD else R)
    s = tl.sqrt(var)
    tl.store(OUT + col, tl.sin(s))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        d = self.dim
        if d < 0:
            d = d + 2
        if d == 0:
            out = torch.empty(N, device=x.device, dtype=x.dtype)
            DD = 1 if M > 1 else 0
            BLOCK = triton.next_power_of_2(M)
            _std_sin_col_kernel[(N,)](x, out, M, DD, BLOCK_SIZE=BLOCK)
            return out
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        DD = 1 if N > 1 else 0
        BLOCK = triton.next_power_of_2(N)
        _std_sin_row_kernel[(M,)](x, out, N, DD, BLOCK_SIZE=BLOCK)
        return out
