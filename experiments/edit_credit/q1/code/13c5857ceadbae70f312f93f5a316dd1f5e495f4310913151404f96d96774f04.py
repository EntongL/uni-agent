import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_1d_kernel(X, S, n, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0)
    offs = base * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    tl.store(S + offs, x * tl.sigmoid(x), mask=mask)


@triton.jit
def _outer_sum_kernel(SX, SY, OUT, X, Y, BLOCK_SIZE: tl.constexpr):
    # 1D index -> row r = idx // Y, col c = idx % Y
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = idx // Y
    c = idx % Y
    sx = tl.load(SX + r)
    sy = tl.load(SY + c)
    tl.store(OUT + idx, sx + sy)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        device = x.device
        x = x.contiguous()
        y = y.contiguous()
        sx = torch.empty_like(x)
        sy = torch.empty_like(y)
        X = x.numel()
        Y = y.numel()
        out = torch.empty((X, Y), dtype=x.dtype, device=device)

        BLOCK = 256
        _silu_1d_kernel[(triton.cdiv(X, BLOCK),)](x, sx, X, BLOCK_SIZE=BLOCK)
        _silu_1d_kernel[(triton.cdiv(Y, BLOCK),)](y, sy, Y, BLOCK_SIZE=BLOCK)

        total = X * Y
        _outer_sum_kernel[(triton.cdiv(total, BLOCK),)](sx, sy, out, X, Y, BLOCK_SIZE=BLOCK)
        return out
