import torch
import triton
import triton.language as tl


@triton.jit
def _pad_a_kernel(X, A, M, K, BM: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pk = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rk = pk * BK + tl.arange(0, BK)
    m_mask = rm < M
    k_mask = rk < K
    a = tl.load(X + b * M * K + rm[:, None] * K + rk[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    tl.store(A + b * BM * BK + rm[:, None] * BK + rk[None, :], a)


@triton.jit
def _pad_b_kernel(Y, B, K, N, BK: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    pk = tl.program_id(1)
    pn = tl.program_id(2)
    rk = pk * BK + tl.arange(0, BK)
    rn = pn * BN + tl.arange(0, BN)
    k_mask = rk < K
    n_mask = rn < N
    a = tl.load(Y + b * K * N + rk[:, None] * N + rn[None, :],
                mask=k_mask[:, None] & n_mask[None, :], other=0.0)
    tl.store(B + b * BK * BN + rk[:, None] * BN + rn[None, :], a)


@triton.jit
def _mm_square_kernel(A, B, Out, M, N,
                      BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(A + b * BM * BK + rm[:, None] * BK + rk[None, :])
    bmat = tl.load(B + b * BK * BN + rk[:, None] * BN + rn[None, :])
    c = tl.dot(a, bmat)
    out = c * c
    out_ptrs = Out + b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out.to(Out.dtype.element_ty),
             mask=(rm < M)[:, None] & (rn < N)[None, :])


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, _, N = y.shape
        dev = x.device
        dt = x.dtype
        BM = _next_pow2(max(M, 16))
        BN = _next_pow2(max(N, 16))
        BK = _next_pow2(max(K, 16))
        out = torch.empty((B, M, N), device=dev, dtype=dt)
        A = torch.empty((B, BM, BK), device=dev, dtype=dt)
        Bp = torch.empty((B, BK, BN), device=dev, dtype=dt)
        _pad_a_kernel[(B, triton.cdiv(M, BM), triton.cdiv(K, BK))](
            x, A, M, K, BM=BM, BK=BK)
        _pad_b_kernel[(B, triton.cdiv(K, BK), triton.cdiv(N, BN))](
            y, Bp, K, N, BK=BK, BN=BN)
        _mm_square_kernel[(B, 1, 1)](
            A, Bp, out, M, N, BM=BM, BK=BK, BN=BN)
        return out
