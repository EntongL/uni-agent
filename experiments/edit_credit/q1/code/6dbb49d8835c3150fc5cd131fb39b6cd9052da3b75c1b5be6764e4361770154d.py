import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, Out, M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    m_mask = rm < M
    n_mask = rn < N
    k_mask = rk < K

    a = tl.load(X + b * M * K + rm[:, None] * K + rk[None, :],
                mask=m_mask[:, None] & k_mask[None, :], other=0.0)
    bmat = tl.load(Y + b * K * N + rk[:, None] * N + rn[None, :],
                   mask=k_mask[:, None] & n_mask[None, :], other=0.0)

    c = tl.dot(a, bmat)
    out = c * c

    out_ptrs = Out + b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out.to(Out.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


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
        _bmm_square_kernel[(B, M // BM, N // BN)](x, y, out, M, N, K,
                                                  BM=BM, BN=BN, BK=BK)
        return out
