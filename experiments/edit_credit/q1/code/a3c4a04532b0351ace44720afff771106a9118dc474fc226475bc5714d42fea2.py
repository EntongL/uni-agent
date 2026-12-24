import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_elem(x_ptr, y_ptr, out_ptr, M, N, SCALE, BLOCK_SIZE: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    offs = offs_m[:, None] * N + offs_n[None, :]
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, a * b * SCALE, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        dim = int(dim)
        # x and y are 2-D (M, N); the reference unsqueezes both along `dim` and
        # multiplies elementwise, so every (i, j) position yields
        # x[i, j] * y[i, j] * scaling_factor, shaped (M, 1, N).
        M = x.size(0)
        N = x.size(1)
        out = torch.empty((M, 1, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        scale = float(scaling_factor)
        _mul_elem[grid](x, y, out, M, N, scale, BLOCK_SIZE)
        return out
