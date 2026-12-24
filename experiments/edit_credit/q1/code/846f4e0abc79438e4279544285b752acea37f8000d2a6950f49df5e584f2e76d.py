import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, OUT,
                    M, K, N,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    m_mask = rm < M
    n_mask = rn < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + rk
        k_mask = k_off < K
        # a: (BM, BK)
        a_ptrs = X1 + b * M * K + rm[:, None] * K + k_off[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # c: (BK, BN)
        c_ptrs = X2 + b * K * N + k_off[:, None] * N + rn[None, :]
        c = tl.load(c_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(a[:, :, None] * c[None, :, :], 1)

    acc = acc / 2.0

    out_ptrs = OUT + b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


def _next_pow2(x):
    return max(1, 1 << (x - 1).bit_length())


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        B, M, K = x1.shape
        _, _, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=torch.float32)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_div_kernel[grid](x1, x2, out, M, K, N,
                              BM=BM, BN=BN, BK=BK)
        return out
