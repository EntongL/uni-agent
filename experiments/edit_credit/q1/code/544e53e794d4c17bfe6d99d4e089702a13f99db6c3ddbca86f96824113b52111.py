import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(A, B, C, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _min_reduce_kernel(C, Out, N,
                       BN: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    mask = offs_n < N
    c = tl.load(C + pid_m * N + offs_n, mask=mask, other=float('inf'))
    val = tl.min(c)
    tl.store(Out + pid_m, val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = self.out_features

        prod = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _matmul_kernel[grid](x, weight, prod, M, N, K, BM=BM, BN=BN, BK=BK)

        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        RBN = max(1, min(triton.next_power_of_2(N), 256))
        _min_reduce_kernel[(M,)](prod, out, N, BN=RBN)

        return out
