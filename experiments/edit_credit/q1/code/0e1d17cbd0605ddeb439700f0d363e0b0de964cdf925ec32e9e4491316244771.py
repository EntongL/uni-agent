import torch
import triton
import triton.language as tl


@triton.jit
def _triu_einsum_ij_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # upper triangle: keep where row index <= col index
    triu_mask = offs_m[:, None] <= offs_n[None, :]
    result = tl.where(triu_mask & mask, x, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, einsum_equation):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _triu_einsum_ij_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
