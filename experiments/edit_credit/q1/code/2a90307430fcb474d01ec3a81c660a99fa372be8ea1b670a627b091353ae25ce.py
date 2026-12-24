import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    B, M, N, K,
                    BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_ptrs = X1 + b * M * K + offs_m[:, None] * K + offs_k[None, :]
    x2_ptrs = X2 + b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x1_ptrs)
        bmat = tl.load(x2_ptrs)
        acc += tl.dot(a, bmat)
        x1_ptrs += BLOCK_K
        x2_ptrs += BLOCK_K * N

    res = tl.exp(acc)

    out_ptrs = Out + b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res.to(Out.dtype.element_ty))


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
        _, K2, N = x2.shape
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BLOCK_M = min(_next_pow2(M), 64)
        BLOCK_N = min(_next_pow2(N), 64)
        BLOCK_K = min(_next_pow2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_exp_kernel[grid](x1, x2, out, B, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
