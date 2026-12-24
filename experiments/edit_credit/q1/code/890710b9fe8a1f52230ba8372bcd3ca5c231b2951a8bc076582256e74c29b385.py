import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_main(X, Bias, Out, M, N, BASE, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    row0 = BASE + pid * BLOCK_M
    rows = row0 + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=rows[:, None] < M, other=0.0)
    any_val = tl.max(x, axis=1)
    bias = tl.load(Bias)
    y = any_val + bias
    y = y * 0.5 * (1.0 + tl.math.erf(y * 0.7071067811865475))
    tl.store(Out + rows * N + 0, y, mask=rows < M)


@triton.jit
def _gelu_tail(X, Bias, Out, M, N, BASE, ROWS: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = BASE + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=rows[:, None] < M, other=0.0)
    any_val = tl.max(x, axis=1)
    bias = tl.load(Bias)
    y = any_val + bias
    y = y * 0.5 * (1.0 + tl.math.erf(y * 0.7071067811865475))
    tl.store(Out + rows * N + 0, y, mask=rows < M)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        m, n = x.shape
        out = torch.empty(m, 1, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        main_blocks = m // BLOCK_M
        base = main_blocks * BLOCK_M
        tail_rows = m - base
        _gelu_main[(main_blocks,)](x, self.bias, out, m, n, 0, BLOCK_M=BLOCK_M, BLOCK_N=n)
        if tail_rows > 0:
            _gelu_tail[(1,)](x, self.bias, out, m, n, base, ROWS=tail_rows, BLOCK_N=n)
        return out
