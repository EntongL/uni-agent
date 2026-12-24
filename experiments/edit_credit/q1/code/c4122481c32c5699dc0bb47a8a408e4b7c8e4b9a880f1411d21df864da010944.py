import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_kernel(
    A_ptr, B_ptr, C_ptr, D_ptr,
    M, N, K,
    s_ab, s_am, s_ak,
    s_bb, s_bk, s_bn,
    s_cb, s_cm, s_cn,
    s_db, s_dm, s_dn,
    alpha, beta,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + b * s_ab + offs_m[:, None] * s_am + offs_k[None, :] * s_ak
    b_ptrs = B_ptr + b * s_bb + offs_k[:, None] * s_bk + offs_n[None, :] * s_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BK * s_ak
        b_ptrs += BK * s_bk

    c_ptrs = C_ptr + b * s_cb + offs_m[:, None] * s_cm + offs_n[None, :] * s_cn
    c = tl.load(c_ptrs)
    result = alpha * acc + beta * c

    d_ptrs = D_ptr + b * s_db + offs_m[:, None] * s_dm + offs_n[None, :] * s_dn
    tl.store(d_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self, start, end, steps, batch_size, m, n, k):
        super().__init__()
        self.start = start
        self.end = end
        self.steps = steps
        self.batch_size = batch_size
        self.m = m
        self.n = n
        self.k = k

    def forward(self, A, B, C):
        alpha = torch.linspace(self.start, self.end, self.steps)[0]
        beta = torch.linspace(self.start, self.end, self.steps)[1]
        alpha = float(alpha)
        beta = float(beta)

        batch_size, m, k = A.shape
        _, _, n = B.shape

        D = torch.empty_like(C)

        BM = 16
        BN = 16
        BK = 16

        grid = (m // BM, n // BN, batch_size)
        _baddbmm_kernel[grid](
            A, B, C, D,
            m, n, k,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            D.stride(0), D.stride(1), D.stride(2),
            alpha, beta,
            BM=BM, BN=BN, BK=BK,
        )

        return alpha * D
