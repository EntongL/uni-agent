import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_baddbmm_kernel(
    A_ptr, B_ptr, C_ptr, D_ptr,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    stride_db, stride_dm, stride_dn,
    alpha, beta,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        bmat = tl.load(b_ptrs)
        acc = tl.dot(a, bmat, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = C_ptr + b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c = tl.load(c_ptrs)
    result = alpha * acc + beta * c

    d_ptrs = D_ptr + b * stride_db + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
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

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (m // BLOCK_M, n // BLOCK_N, batch_size)
        _linspace_baddbmm_kernel[grid](
            A, B, C, D,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            D.stride(0), D.stride(1), D.stride(2),
            alpha, beta,
            k,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )

        return alpha * D
