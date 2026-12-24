import torch
import triton
import triton.language as tl


@triton.jit
def _triu_einsum_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)
    triu_mask = mask & (offs_m[:, None] >= offs_n[None, :])
    vals = tl.where(triu_mask, vals, 0.0)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim=None, einsum_equation=None):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        m, n = x.shape
        BLOCK_N = triton.next_power_of_2(n)
        BLOCK_M = triton.next_power_of_2(m)
        grid = (1,)
        _triu_einsum_kernel[grid](x, out, m, n, BLOCK_M, BLOCK_N)
        return out
