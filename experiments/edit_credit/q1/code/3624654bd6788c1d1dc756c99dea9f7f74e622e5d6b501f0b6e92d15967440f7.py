import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x1_base = x1_ptr + b * M * K
    x2_base = x2_ptr + b * K * N
    out_base = out_ptr + b * M * N

    acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        km = k0 + offs_k
        km_mask = km < K
        # A tile: (BM, BK)
        a_ptrs = x1_base + offs_m[:, None] * K + km[None, :]
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (km_mask[None, :]), other=0.0)
        # B tile: (BK, BN)
        b_ptrs = x2_base + km[:, None] * N + offs_n[None, :]
        bmat = tl.load(b_ptrs, mask=km_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        # (BM, BK) x (BK, BN) -> (BM, BK, BN) -> sum over k -> (BM, BN)
        prod = a[:, :, None] * bmat[None, :, :]
        acc += tl.sum(prod, 1)

    acc = acc * 0.5

    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc, mask=mask)


def _next_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2

        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        num_pid_m = triton.cdiv(M, BM)
        num_pid_n = triton.cdiv(N, BN)
        grid = (num_pid_m, num_pid_n, B)

        _bmm_div_kernel[grid](x1, x2, out, M, N, K,
                              BM=BM, BN=BN, BK=BK)
        return out
