import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(BIAS, A, B, C, OUT,
                       M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                       EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    bias_ptr = BIAS + pid_b * (M * N) + rm[:, None] * N + rn[None, :]
    c_ptr = C + pid_b * (M * N) + rm[:, None] * N + rn[None, :]
    a_ptr = A + pid_b * (M * K) + rm[:, None] * K + rk[None, :]
    b_ptr = B + pid_b * (K * N) + rk[:, None] * N + rn[None, :]
    out_ptr = OUT + pid_b * (M * N) + rm[:, None] * N + rn[None, :]

    mb = (rm < M)[:, None]
    nb = (rn < N)[None, :]
    mn = mb & nb

    bias = tl.load(bias_ptr, mask=mn, other=0.0).to(tl.float32)
    c = tl.load(c_ptr, mask=mn, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.static_range(K // BLOCK_K):
        if EVEN_K:
            a = tl.load(a_ptr).to(tl.float32)
            b = tl.load(b_ptr).to(tl.float32)
        else:
            kma = mb & ((rk < K)[None, :])
            kmb = nb & ((rk < K)[:, None])
            a = tl.load(a_ptr, mask=kma, other=0.0).to(tl.float32)
            b = tl.load(b_ptr, mask=kmb, other=0.0).to(tl.float32)
        acc += tl.dot(a, b)
        a_ptr += BLOCK_K
        b_ptr += BLOCK_K * N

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

        BLOCK_M = min(64, max(16, triton.next_power_of_2(M)))
        BLOCK_N = min(64, max(16, triton.next_power_of_2(N)))
        BLOCK_K = min(64, max(16, triton.next_power_of_2(K)))

        EVEN_M = (M % BLOCK_M == 0)
        EVEN_N = (N % BLOCK_N == 0)
        EVEN_K = (K % BLOCK_K == 0)

        OUT = torch.empty((batch_size, M, N), dtype=torch.bool, device=A.device)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), batch_size)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, OUT,
            M, N, K,
            BLOCK_M, BLOCK_N, BLOCK_K,
            EVEN_M, EVEN_N, EVEN_K,
        )
        return OUT
