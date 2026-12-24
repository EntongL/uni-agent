import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(BIAS, A, B, C, OUT,
                       M, N, K,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + pid_b * (M * K) + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + pid_b * (K * N) + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    bias_ptrs = BIAS + pid_b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bias_ptrs).to(tl.float32)
    c_ptrs = C + pid_b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    c = tl.load(c_ptrs).to(tl.float32)

    x = bias + acc
    ne = (x != c)
    out_ptrs = OUT + pid_b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, ne)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        bs = A.shape[0]
        M = A.shape[1]
        K = A.shape[2]
        N = B.shape[2]

        dev = A.device
        out = torch.empty((bs, M, N), device=dev, dtype=torch.bool)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), bs)
        _baddbmm_ne_kernel[grid](self.bias, A, B, C, out,
                                 M, N, K,
                                 BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
