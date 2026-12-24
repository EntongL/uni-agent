import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_transpose_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # offs indexes the flattened output (transposed) tensor of shape (N, M)
    # output element (i, j) = log1p(x[j, i]) where x is (M, N)
    # flattened output index k = i * M + j  -> i = k // M, j = k % M
    i = offs // M
    j = offs % M
    mask = offs < (M * N)
    # x[j, i] is at flat index j * N + i
    xptr = X + (j * N + i)
    val = tl.load(xptr, mask=mask)
    val = tl.log(val + 1.0)
    yptr = Y + offs
    tl.store(yptr, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        total = M * N
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _log1p_transpose_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
