import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    X1, X2, Out,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    base1 = X1 + b * M * K + m * K
    base2 = X2 + b * K * N + n

    offs_k = tl.arange(0, K_BLOCK)
    mask = offs_k < K

    a = tl.load(base1 + offs_k, mask=mask, other=0.0)
    bv = tl.load(base2 + offs_k * N, mask=mask, other=0.0)

    dot = tl.sum(a * bv)
    val = tl.exp(dot)
    tl.store(Out + b * M * N + m * N + n, val)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape

        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        K_BLOCK = _next_pow2(K)
        grid = (B, M, N)
        _bmm_exp_kernel[grid](x1, x2, out, M=M, N=N, K=K, K_BLOCK=K_BLOCK)
        return out
