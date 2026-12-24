import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _prod1d_kernel(X1, X2, OUT, M, N, ROWS: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * ROWS
    r = tl.arange(0, ROWS)
    c = tl.arange(0, C)
    rm = row0 + r < M
    cm = c < N
    m = rm[:, None] & cm[None, :]
    base = (row0 + r)[:, None] * N + c[None, :]
    x1 = tl.load(X1 + base, mask=m, other=0.0)
    x2 = tl.load(X2 + base, mask=m, other=0.0)
    x = x1 - x2
    x = tl.where(m, x, 1.0)
    prod = tl.reduce(x, 1, _mul)
    tl.store(OUT + row0 + r, prod, mask=rm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        C = triton.next_power_of_2(N)
        ROWS = 1
        grid = (triton.cdiv(M, ROWS),)
        _prod1d_kernel[grid](x1, x2, out, M, N, ROWS=ROWS, C=C)
        return out
