import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    A_ptr, B_ptr, C_ptr, bias_ptr, out_ptr,
    Bb, M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    A_off = (b * M + rm)[:, None] * K + rk[None, :]
    B_off = (b * K + rk)[:, None] * N + rn[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)
    for _k in range(0, K, BLOCK_K):
        a = tl.load(A_ptr + A_off)
        bb = tl.load(B_ptr + B_off)
        acc += tl.dot(a, bb)
        A_off += BLOCK_K
        B_off += BLOCK_K * N

    cm = rm[:, None]
    cn = rn[None, :]
    bias_off = (b * M + cm) * N + cn
    C_off = (b * M + cm) * N + cn

    bias = tl.load(bias_ptr + bias_off)
    c = tl.load(C_ptr + C_off)

    x = acc + bias
    res = (x != c)
    tl.store(out_ptr + bias_off, res)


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
        Bb, M, N, K = A.shape
        out = torch.empty((Bb, M, N), device=A.device, dtype=torch.bool)
        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        grid = (M // BM, N // BN, Bb)
        _baddbmm_ne_kernel[grid](A, B, C, self.bias, out, Bb, M, N, K,
                                 BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
        return out
