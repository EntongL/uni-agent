import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(BIAS, A, B, C, OUT,
                       M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    mb = (rm < M)[:, None]
    nb = (rn < N)[None, :]
    mn = mb & nb
    rk_a = (rk < K)[None, :]
    rk_b = (rk < K)[:, None]

    base = pid_b * (M * N)
    bias_ptr = BIAS + base + rm[:, None] * N + rn[None, :]
    c_ptr = C + base + rm[:, None] * N + rn[None, :]
    out_ptr = OUT + base + rm[:, None] * N + rn[None, :]

    bias = tl.load(bias_ptr, mask=mn, other=0.0)
    c = tl.load(c_ptr, mask=mn, other=0.0)

    a_base = A + pid_b * (M * K) + rm[:, None] * K + rk[None, :]
    b_base = B + pid_b * (K * N) + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        a_ptr = a_base + _k
        b_ptr = b_base + _k * N
        a = tl.load(a_ptr, mask=mb & rk_a, other=0.0)
        b = tl.load(b_ptr, mask=rk_b & nb, other=0.0)
        acc += tl.dot(a, b)

    res = (bias + acc) != c
    tl.store(out_ptr, res, mask=mn)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        batch_size, M, K = A.shape
        N = B.shape[2]

        BLOCK_M = triton.next_power_of_2(M)
        if BLOCK_M < 16:
            BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        if BLOCK_N < 16:
            BLOCK_N = 16
        BLOCK_K = triton.next_power_of_2(K)
        if BLOCK_K < 16:
            BLOCK_K = 16

        OUT = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), batch_size)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, OUT,
            M, N, K,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
        return OUT
