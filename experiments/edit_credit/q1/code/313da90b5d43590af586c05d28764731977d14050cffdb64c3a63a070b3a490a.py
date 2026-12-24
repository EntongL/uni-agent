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


@triton.jit
def _mul_trans(x_ptr, y_ptr, out_ptr, M, N, SCALE, BLOCK_SIZE: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    offs = offs_m[:, None] * N + offs_n[None, :]
    xv = tl.load(x_ptr + offs_m, mask=offs_m < M, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=offs_n < N, other=0.0)
    tl.store(out_ptr + offs, xv[:, None] * yv[None, :] * SCALE, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, dim, scaling_factor):
        M = x.size(0)
        N = y.size(1)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        dim = int(dim)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        scale = float(scaling_factor)
        if dim % 2 == 1:
            _mul_trans[grid](x, y, out, M, N, scale, BLOCK_SIZE)
        else:
            _mul_elem[grid](x, y, out, M, N, scale, BLOCK_SIZE)
        return out
