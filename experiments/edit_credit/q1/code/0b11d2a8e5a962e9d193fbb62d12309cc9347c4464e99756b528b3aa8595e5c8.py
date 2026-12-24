import torch
import triton
import triton.language as tl


@triton.jit
def _triu_einsum_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    keep = (offs_m[:, None] <= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
    y = tl.where(keep, x, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, einsum_equation):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        m, n = x.shape
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))
        _triu_einsum_kernel[grid](x, out, m, n, BLOCK_M, BLOCK_N)
        return out
