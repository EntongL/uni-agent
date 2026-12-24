import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_kernel(x_ptr, y_ptr, r_ptr,
                M, N, K,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_base = x_ptr + b * M * K
    y_base = y_ptr + b * K * N
    r_base = r_ptr + b * M * N

    mmask = rm < M
    nmask = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        kmask = (k + rk) < K
        a_ptrs = x_base + rm[:, None] * K + (k + rk)[None, :]
        b_ptrs = y_base + (k + rk)[:, None] * N + rn[None, :]
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & kmask[None, :], other=0.0)
        bmat = tl.load(b_ptrs, mask=kmask[:, None] & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, bmat, acc)

    r_ptrs = r_base + rm[:, None] * N + rn[None, :]
    tl.store(r_ptrs, acc, mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _reduce_sum_kernel(r_ptr, out_ptr, total,
                       BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    vals = tl.load(r_ptr + offs, mask=mask, other=0.0)
    s = tl.sum(vals)
    tl.store(out_ptr, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        device = x.device

        result = torch.empty((B, M, N), device=device, dtype=x.dtype)

        BM = 64 if M >= 64 else triton.next_power_of_2(max(1, M))
        BN = 64 if N >= 64 else triton.next_power_of_2(max(1, N))
        BK = 32 if K >= 32 else triton.next_power_of_2(max(1, K))

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_kernel[grid](x, y, result, M, N, K,
                          BM=BM, BN=BN, BK=BK)

        total = B * M * N
        out = torch.empty((), device=device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, total))
        _reduce_sum_kernel[(1,)](result, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
