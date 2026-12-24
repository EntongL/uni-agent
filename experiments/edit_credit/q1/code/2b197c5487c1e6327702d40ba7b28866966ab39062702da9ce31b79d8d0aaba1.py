import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    M, N, K,
                    BM: tl.constexpr,
                    BN: tl.constexpr,
                    BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x1_ptrs = X1 + b * M * K + offs_m[:, None] * K + offs_k[None, :]
    x2_ptrs = X2 + b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x1_ptrs)
        bmat = tl.load(x2_ptrs)
        acc += tl.sum(a[:, :, None] * bmat[None, :, :], axis=1)
        x1_ptrs += BK
        x2_ptrs += BK * N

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

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 64)
        BK = min(_next_pow2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K,
                              BM=BM, BN=BN, BK=BK)
        return out
