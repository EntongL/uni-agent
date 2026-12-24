import torch
import triton
import triton.language as tl


@triton.jit
def _tril_cos_kernel(x_ptr, out_ptr, M, N, diagonal, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # keep elements where row - col >= diagonal  (i.e. col <= row - diagonal)
    keep = (offs_m[:, None] - offs_n[None, :]) >= diagonal
    x = tl.where(keep, x, 0.0)
    y = tl.cos(x)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, diagonal):
        super(ModelNew, self).__init__()
        self.diagonal = diagonal

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _tril_cos_kernel[grid](x, out, M, N, self.diagonal, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
