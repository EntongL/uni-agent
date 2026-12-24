import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_kernel(
    A_ptr, B_ptr, C_ptr, O_ptr,
    alpha, beta,
    M, N, K,
    sam, sak,  # A strides (m, k)
    sbk, sbn,  # B strides (k, n)
    scm, scn,  # C strides (m, n)
    som, son,  # out strides (m, n)
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_base = A_ptr + pid_b * (M * K)
    b_base = B_ptr + pid_b * (K * N)
    c_base = C_ptr + pid_b * (M * N)
    o_base = O_ptr + pid_b * (M * N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a_ptrs = a_base + offs_m[:, None] * sam + (k0 + offs_k)[None, :] * sak
        b_ptrs = b_base + (k0 + offs_k)[:, None] * sbk + offs_n[None, :] * sbn
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    c_ptrs = c_base + offs_m[:, None] * scm + offs_n[None, :] * scn
    c = tl.load(c_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    res = alpha * acc + beta * c

    o_ptrs = o_base + offs_m[:, None] * som + offs_n[None, :] * son
    tl.store(o_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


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
        alpha = alpha.item()
        beta = beta.item()

        batch_size, m, k = A.shape
        n = B.shape[2]
        out = torch.empty_like(C)

        BM = min(16, m)
        BN = min(16, n)
        BK = min(16, k)
        grid = (triton.cdiv(m, BM), triton.cdiv(n, BN), batch_size)
        _baddbmm_kernel[grid](
            A, B, C, out,
            alpha, beta,
            m, n, k,
            A.stride(1), A.stride(2),
            B.stride(1), B.stride(2),
            C.stride(1), C.stride(2),
            out.stride(1), out.stride(2),
            BM=BM, BK=BK, BN=BN,
            num_warps=4,
        )
        return out
