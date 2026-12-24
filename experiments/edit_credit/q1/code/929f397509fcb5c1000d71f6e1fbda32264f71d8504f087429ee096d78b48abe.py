import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_flip_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = M * N
    mask = offs < total
    # out[m, n] = floor(x[M-1-m, N-1-n])
    # linear index i = m*N + n  ->  m = i // N, n = i % N
    m = offs // N
    n = offs % N
    src_m = M - 1 - m
    src_n = N - 1 - n
    src_idx = src_m * N + src_n
    x = tl.load(X + src_idx, mask=mask)
    y = tl.floor(x)
    tl.store(Y + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _floor_flip_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
