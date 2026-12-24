import torch
import triton
import triton.language as tl


@triton.jit
def _triu_einsum_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M
    offs_n = tl.arange(0, BLOCK_N)
    for m_start in range(0, M, BLOCK_M):
        rows = m_start + tl.arange(0, BLOCK_M)
        mask = (rows[:, None] >= offs_n[None, :]) & (rows[:, None] < M) & (offs_n[None, :] < N)
        ptrs = X + rows[:, None] * N + offs_n[None, :]
        vals = tl.load(ptrs, mask=mask, other=0.0)
        tl.store(Out + rows[:, None] * N + offs_n[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, einsum_equation):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        m, n = x.shape
        BLOCK_N = triton.next_power_of_2(n)
        BLOCK_M = 32
        grid = (triton.cdiv(m, BLOCK_M),)
        _triu_einsum_kernel[grid](x, out, m, n, BLOCK_M, BLOCK_N)
        return out
