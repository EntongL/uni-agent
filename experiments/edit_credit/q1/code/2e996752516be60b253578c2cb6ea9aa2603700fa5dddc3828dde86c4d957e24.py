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
    # row-major index -> (i, j)
    i = offs // N
    j = offs % N
    # flip on both dims: out[i, j] = floor(x[M-1-i, N-1-j])
    src_i = M - 1 - i
    src_j = N - 1 - j
    src_off = src_i * N + src_j
    x = tl.load(X + src_off, mask=mask)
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
