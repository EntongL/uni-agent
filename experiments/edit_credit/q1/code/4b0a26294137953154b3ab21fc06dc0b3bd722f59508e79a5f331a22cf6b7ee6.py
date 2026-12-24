import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_alpha_kernel(
    A_ptr, B_ptr, C_ptr, Out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    stride_om, stride_on,
    alpha, beta,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # Address the (B, M, K) / (B, K, N) / (B, M, N) tensors as a flat
    # (B*M, K) / (B*K, N) / (B*M, N) layout using a contiguous row offset
    # (b*M + m).  This is robust and avoids relying on the batch stride.
    a_row = pid_b * M + rm
    b_row = pid_b * K + rk
    c_row = pid_b * M + rm
    o_row = pid_b * M + rm

    a_ptrs = A_ptr + a_row[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B_ptr + b_row[:, None] * stride_bk + rn[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs).to(tl.float32)
        b = tl.load(b_ptrs).to(tl.float32)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = C_ptr + c_row[:, None] * stride_cm + rn[None, :] * stride_cn
    c = tl.load(c_ptrs).to(tl.float32)

    # Replicate the reference exactly: alpha * baddbmm(C, A, B, beta, alpha)
    # where baddbmm = alpha * (A @ B) + beta * C.  Folding the outer alpha in
    # means the result is exactly zero whenever alpha == 0 (matching the
    # reference's 0.0 * baddbmm), which is required to stay within tolerance.
    res = alpha * (alpha * acc + beta * c)

    o_ptrs = Out_ptr + o_row[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(o_ptrs, res)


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
        alpha = torch.linspace(self.start, self.end, self.steps)[0].item()
        beta = torch.linspace(self.start, self.end, self.steps)[1].item()

        batch_size = A.shape[0]
        m = A.shape[1]
        k = A.shape[2]
        n = B.shape[2]

        out = torch.empty_like(C)

        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(m, BM), triton.cdiv(n, BN), batch_size)

        _baddbmm_alpha_kernel[grid](
            A, B, C, out,
            m, n, k,
            A.stride(1), A.stride(2),
            B.stride(1), B.stride(2),
            C.stride(1), C.stride(2),
            out.stride(1), out.stride(2),
            alpha, beta,
            BM=BM, BN=BN, BK=BK,
        )
        return out
