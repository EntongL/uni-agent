import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, OUT, M, N, DIAG,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0)

    # logical_not: x is a 0/1 bool tensor, so NOT x = 1 - x
    x_not = (1 - x)

    # tril with diagonal = DIAG: keep element if (row - col) <= DIAG
    tril_mask = (offs_m[:, None] - offs_n[None, :]) <= DIAG

    out = tl.where(tril_mask & mask, x_not, 0)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        _logical_not_tril_kernel[grid](x, out, M, N, self.input_dim,
                                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
