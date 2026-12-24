import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_kernel(X, C, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = pid * C
    mask = offs < C
    x = tl.load(X + base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    tl.store(OUT + pid, m)


@triton.jit
def _mul_kernel(X, M, SF, OUT, H, W, C, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    row = M + pid * H * W + offs
    x = tl.load(X + row, mask=mask)
    res = x * SF * tl.load(M + pid)
    tl.store(OUT + row, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        maxv = torch.empty(B, dtype=x.dtype, device=x.device)

        BLOCK_MAX = 64
        while BLOCK_MAX < C:
            BLOCK_MAX *= 2
        _max_kernel[(B,)](x, C, maxv, BLOCK_SIZE=BLOCK_MAX)

        BLOCK_MUL = 128
        while BLOCK_MUL < W:
            BLOCK_MUL *= 2
        _mul_kernel[(B * H,)](x, maxv, self.scaling_factor, out, H, W, C, BLOCK_SIZE=BLOCK_MUL)
        return out
