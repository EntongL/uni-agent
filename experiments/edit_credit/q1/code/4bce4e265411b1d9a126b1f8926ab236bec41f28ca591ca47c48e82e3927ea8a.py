import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_kernel(
    A_ptr, B_ptr, C_ptr, O_ptr,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    stride_ob, stride_om, stride_on,
    beta, alpha, out_alpha,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = C_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c = tl.load(c_ptrs).to(tl.float32)
    res = beta * c + alpha * acc

    o_ptrs = O_ptr + pid_b * stride_ob + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, res * out_alpha)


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
        alpha_val = float(alpha)
        beta_val = float(beta)

        out = torch.empty_like(C)
        M, N, K = self.m, self.n, self.k
        BM, BN, BK = 32, 32, 32
        grid = (M // BM, N // BN, self.batch_size)
        _baddbmm_kernel[grid](
            A, B, C, out,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            beta_val, alpha_val, alpha_val,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
