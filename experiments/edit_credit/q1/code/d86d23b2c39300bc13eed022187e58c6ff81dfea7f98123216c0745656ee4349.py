import torch
import triton
import triton.language as tl


@triton.jit
def _triu_neg_kernel(x_ptr, out_ptr, M, N, diagonal,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    # element (i, j) kept if j - i >= diagonal  =>  j >= i + diagonal
    keep = (offs_n[None, :] - offs_m[:, None]) >= diagonal
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                   mask=mask, other=0.0)
    result = tl.where(keep & mask, -vals, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size, diagonal):
        super(ModelNew, self).__init__()
        self.diagonal = diagonal
        self.size = size

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 16
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _triu_neg_kernel[grid](x, out, M, N, self.diagonal,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
