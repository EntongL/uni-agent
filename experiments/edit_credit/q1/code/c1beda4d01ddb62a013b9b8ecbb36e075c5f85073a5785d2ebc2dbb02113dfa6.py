import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(X, OUT, DIAG, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs, mask=mask, other=0.0)

    # triu with diagonal offset: keep x where col - row >= DIAG
    keep = (offs_n[None, :] - offs_m[:, None]) >= DIAG
    x = tl.where(keep, x, 0.0)

    # torch.remainder (floor semantics): r = x - floor(x/3)*3
    q = tl.floor(x / 3.0)
    r = x - q * 3.0

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _triu_remainder_kernel[grid](
            x, out, self.diagonal, M, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
