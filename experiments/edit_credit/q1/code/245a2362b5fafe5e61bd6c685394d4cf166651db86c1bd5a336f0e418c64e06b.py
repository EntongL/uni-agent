import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    bias_ptr, A_ptr, B_ptr, C_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_base = A_ptr + b * (M * K)
    b_base = B_ptr + b * (K * N)

    if NEED_MASK:
        mask_m = offs_m < M
        mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_kk = k + offs_k
        if NEED_MASK:
            mask_k = offs_kk < K
            a_ptrs = a_base + offs_m[:, None] * K + offs_kk[None, :]
            b_ptrs = b_base + offs_kk[:, None] * N + offs_n[None, :]
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            bm = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        else:
            a_ptrs = a_base + offs_m[:, None] * K + offs_kk[None, :]
            b_ptrs = b_base + offs_kk[:, None] * N + offs_n[None, :]
            a = tl.load(a_ptrs)
            bm = tl.load(b_ptrs)
        acc = tl.dot(a, bm, acc)

    mask2d = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    bias_ptrs = bias_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    if NEED_MASK:
        bias_val = tl.load(bias_ptrs, mask=mask2d, other=0.0)
    else:
        bias_val = tl.load(bias_ptrs)

    result = acc.to(bias_val.dtype) + bias_val

    c_ptrs = C_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    if NEED_MASK:
        c_val = tl.load(c_ptrs, mask=mask2d, other=0.0)
    else:
        c_val = tl.load(c_ptrs)
    out = (result != c_val).to(tl.int8)

    out_ptrs = out_ptr + b * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    if NEED_MASK:
        tl.store(out_ptrs, out, mask=mask2d)
    else:
        tl.store(out_ptrs, out)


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
        Bsz, M, N, K = self.batch_size, self.M, self.N, self.K
        out = torch.empty((Bsz, M, N), dtype=torch.int8, device=A.device)

        BM = max(16, _next_pow2(M))
        BN = max(16, _next_pow2(N))
        BK = max(16, _next_pow2(K))
        if BM > 128:
            BM = 128
        if BN > 128:
            BN = 128
        if BK > 128:
            BK = 128

        need_mask = (BM != M) or (BN != N) or (BK != K)
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, Bsz)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            NEED_MASK=need_mask,
        )
        return out
