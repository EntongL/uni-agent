import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Out, M, N, DIAG,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0)

    # logical_not on a boolean tensor: invert the bits (0<->1)
    x_not = tl.where(x != 0, 0, 1)

    # tril with diagonal: keep element (i, j) when j <= i + DIAG
    keep = (offs_n[None, :] <= (offs_m[:, None] + DIAG))
    out = tl.where(keep & mask, x_not, 0)

    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _logical_not_tril_kernel[grid](
            x, out, M, N, self.input_dim,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
