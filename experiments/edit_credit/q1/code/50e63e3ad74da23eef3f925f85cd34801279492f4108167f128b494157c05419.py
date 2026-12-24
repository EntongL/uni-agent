import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(BIAS, A, B, C, OUT,
                       M, N, K,
                       BLOCK_M, BLOCK_N, BLOCK_K,
                       EVEN_M: tl.constexpr,
                       EVEN_K: tl.constexpr,
                       EVEN_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    bias_ptr = BIAS + pid_b * (M * N) + rm[:, None] * N + rn[None, :]
    a_ptr = A + pid_b * (M * K) + rm[:, None] * K + rk[None, :]
    b_ptr = B + pid_b * (K * N) + rk[:, None] * N + rn[None, :]
    c_ptr = C + pid_b * (M * N) + rm[:, None] * N + rn[None, :]
    out_ptr = OUT + pid_b * (M * N) + rm[:, None] * N + rn[None, :]

    if EVEN_M and EVEN_K and EVEN_N:
        bias = tl.load(bias_ptr)
        c = tl.load(c_ptr)
    else:
        mask_m = rm < M
        mask_n = rn < N
        mask_mk = mask_m[:, None]
        mask_nk = mask_n[None, :]
        mask_mn = mask_m[:, None] & mask_n[None, :]
        bias = tl.load(bias_ptr, mask=mask_mn, other=0.0)
        c = tl.load(c_ptr, mask=mask_mn, other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_K):
        if EVEN_M and EVEN_K:
            a = tl.load(a_ptr)
        else:
            a = tl.load(a_ptr, mask=mask_mk, other=0.0)
        if EVEN_K and EVEN_N:
            b = tl.load(b_ptr)
        else:
            b = tl.load(b_ptr, mask=mask_nk, other=0.0)
        acc += tl.dot(a, b)
        a_ptr += BLOCK_K
        b_ptr += BLOCK_K * N

    x = bias.to(tl.float32) + acc
    res = x != c.to(tl.float32)

    if EVEN_M and EVEN_N:
        tl.store(out_ptr, res)
    else:
        tl.store(out_ptr, res, mask=mask_mn)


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

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        EVEN_M = (M % BLOCK_M == 0)
        EVEN_K = (K % BLOCK_K == 0)
        EVEN_N = (N % BLOCK_N == 0)

        OUT = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)

        grid = (triton.cdiv(M, BLOCK_M), batch_size)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, OUT,
            M, N, K,
            BLOCK_M, BLOCK_N, BLOCK_K,
            EVEN_M, EVEN_K, EVEN_N,
        )
        return OUT
