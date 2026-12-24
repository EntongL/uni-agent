import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(X, Y, M, N, DIAG, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # triu with diagonal: keep element if (col - row) >= diagonal
    keep = (offs_n[None, :] - offs_m[:, None]) >= DIAG
    out = tl.where(keep, -x, 0.0)

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super(ModelNew, self).__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _triu_neg_kernel[grid](x, y, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return y
