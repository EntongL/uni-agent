import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = offs // N
    j = offs % N
    src_i = (N - 1) - i
    src_j = (N - 1) - j
    xptr = X + src_i * N + src_j
    mask = offs < N * N
    val = tl.load(xptr, mask=mask)
    keep = (j >= i) & mask
    val = tl.where(keep, val, 0.0)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        total = N * N
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tril_flip_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
