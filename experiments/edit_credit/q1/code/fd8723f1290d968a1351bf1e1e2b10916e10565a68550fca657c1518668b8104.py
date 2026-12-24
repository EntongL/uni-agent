import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, OUT,
                    B, M, K, N,
                    BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    num_m = tl.cdiv(M, BLOCK_M)
    b = pid // (num_m * num_n)
    rem = pid % (num_m * num_n)
    pm = rem // num_n
    pn = rem % num_n

    off_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    off_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    off_k = tl.arange(0, BLOCK_K)

    m_mask = off_m < M
    n_mask = off_n < N
    k_mask = off_k < K

    a_base = X1 + b * M * K
    c_base = X2 + b * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a_ptrs = a_base + off_m[:, None] * K + (k + off_k)[None, :]
        c_ptrs = c_base + (k + off_k)[:, None] * N + off_n[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        c = tl.load(c_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, c)

    out_ptrs = OUT + b * M * N + off_m[:, None] * N + off_n[None, :]
    tl.store(out_ptrs, acc * 0.5, mask=m_mask[:, None] & n_mask[None, :])


def _next_pow2(x):
    x = max(1, x)
    r = 1
    while r < x:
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

        grid = (B * triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _bmm_div_kernel[grid](
            x1, x2, out,
            B, M, K, N,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )
        return out
