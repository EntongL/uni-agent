import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_transpose_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # offs indexes into the flattened (M, N) input in row-major order
    i = offs // N
    j = offs % N
    mask = offs < M * N
    x = tl.load(X + offs, mask=mask)
    y = tl.log(x + 1.0)
    # output is transposed: Y[j, i] = log1p(X[i, j])
    tl.store(Y + j * M + i, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _log1p_transpose_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
