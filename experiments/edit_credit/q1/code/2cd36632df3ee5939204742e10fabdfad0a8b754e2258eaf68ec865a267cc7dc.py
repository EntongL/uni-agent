import torch
import triton
import triton.language as tl


@triton.jit
def _logical_not_tril_kernel(X, Y, M, N, diag, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0)

    result = 1 - x
    tril_mask = offs_n[None, :] <= (offs_m[:, None] + diag)
    result = tl.where(tril_mask, result, 0)

    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _logical_not_tril_kernel[grid](x, y, M, N, self.input_dim, BLOCK_SIZE=BLOCK_SIZE)
        return y
