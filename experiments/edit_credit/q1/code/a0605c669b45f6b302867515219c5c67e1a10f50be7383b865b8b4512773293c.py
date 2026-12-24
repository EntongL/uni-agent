import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(X, OUT, diagonal,
                     M, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    xptr = X + rm[:, None] * N + rn[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)

    # triu keeps elements where col - row >= diagonal
    keep = (rn[None, :] - rm[:, None]) >= diagonal
    val = tl.where(keep & mask2d, x, 0.0)
    val = -val

    optr = OUT + rm[:, None] * N + rn[None, :]
    tl.store(optr, val, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super().__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_neg_kernel[grid](x, out, self.diagonal, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
