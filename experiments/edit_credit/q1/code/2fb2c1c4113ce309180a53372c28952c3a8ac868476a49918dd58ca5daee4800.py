import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(X, Y, diagonal,
                     M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    xptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)

    # torch.triu(x, diagonal=k) keeps element (i, j) when j - i >= k
    keep = (offs_n[None, :] - offs_m[:, None]) >= diagonal
    res = tl.where(keep, -x, 0.0)

    yptr = Y + offs_m[:, None] * N + offs_n[None, :]
    tl.store(yptr, res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        y = torch.empty_like(x)

        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_neg_kernel[grid](x, y, self.diagonal, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
