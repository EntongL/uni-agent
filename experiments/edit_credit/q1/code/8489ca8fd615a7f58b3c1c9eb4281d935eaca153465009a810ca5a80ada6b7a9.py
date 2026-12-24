import torch
import triton
import triton.language as tl


@triton.jit
def _tril_flip_kernel(X, Y, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = offs // N
    j = offs % N
    src_i = M - 1 - i
    src_j = N - 1 - j
    mask = offs < (M * N)
    tril_mask = (src_i >= src_j) & mask
    x = tl.load(X + src_i * N + src_j, mask=tril_mask, other=0.0)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _tril_flip_kernel[grid](x, y, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
