import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(A_ptr, B_ptr, C_ptr, bias_ptr, out_ptr,
                       batch_size, M, N, K,
                       BM, BN, BK,
                       EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # pointer bases for this batch
    Abase = A_ptr + pid_b * M * K
    Bbase = B_ptr + pid_b * K * N
    Cbase = C_ptr + pid_b * M * N
    bbase = bias_ptr + pid_b * M * N

    offs_k = tl.arange(0, BK)
    if EVEN_K:
        a_ptrs = Abase + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = Bbase + offs_k[:, None] * N + offs_n[None, :]
    else:
        a_ptrs = Abase + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = Bbase + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            a = tl.load(a_ptrs, mask=(offs_k[None, :] < K), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    # load bias and C
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    bias = tl.load(bbase + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    c = tl.load(Cbase + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    x = acc + bias
    res = (x != c).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        batch_size = A.shape[0]
        M, K = A.shape[1], A.shape[2]
        N = B.shape[2]

        out = torch.empty((batch_size, M, N), device=A.device, dtype=torch.bool)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)
        # dot requires dims >= 16
        BK = 16 if K <= 16 else BK

        EVEN_K = (K % BK) == 0

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), batch_size)
        _baddbmm_ne_kernel[grid](
            A, B, C, self.bias, out,
            batch_size, M, N, K,
            BM, BN, BK,
            EVEN_K=EVEN_K,
        )
        return out
