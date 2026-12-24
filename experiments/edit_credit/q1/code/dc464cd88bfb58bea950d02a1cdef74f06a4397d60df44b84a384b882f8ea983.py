import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, OUT,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    base = pid_b.to(tl.int64) * (M * K)
    base_y = pid_b.to(tl.int64) * (K * N)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mask_k = rk < K

        x_ptrs = X + base + rm[:, None] * K + rk[None, :]
        y_ptrs = Y + base_y + rk[:, None] * N + rn[None, :]

        x_tile = tl.load(x_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        y_tile = tl.load(y_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)

        acc += tl.dot(x_tile, y_tile)

    out_ptrs = OUT + pid_b * (M * N) + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(v):
    n = max(1, v)
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    return n + 1


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        K = K2
        out = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        BM = min(BM, 128)
        BN = min(BN, 128)
        BK = min(BK, 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return torch.sum(out)
